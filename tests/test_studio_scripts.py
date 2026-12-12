"""The Dergham studio's CDP entry scripts: argument contract and output shape, offline."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gflow_cli.api.image import Aspect, Model
from gflow_cli.api.video import Mode, VideoModel
from gflow_cli.errors import UiSelectorDriftError

_DEV = Path(__file__).resolve().parents[1] / "scripts" / "dev"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _DEV / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


studio_render = _load("studio_render")
sys.modules["studio_render"] = studio_render
studio_edit = _load("studio_edit")
studio_video = _load("studio_video")

PROJECT = "ff537a09-26f1-4da0-a908-227d18939755"
MEDIA = "0b5e8f39-8c43-4c39-9f5a-1f0f7f2d6a11"
TARGET = f"https://flow.google.com/project/{PROJECT}"


class FakeLocator:
    def __init__(self, n: int) -> None:
        self.n = n

    async def count(self) -> int:
        return self.n


class FakePage:
    def __init__(self, url: str, *, consent: bool = False, visible: bool = True) -> None:
        self.url = url
        self.consent = consent
        self.visible = visible
        self.closed = False
        self.navigations: list[str] = []

    async def evaluate(self, expression: str) -> object:
        assert expression == "document.visibilityState"
        return "visible" if self.visible else "hidden"

    async def close(self) -> None:
        self.closed = True

    async def goto(self, url: str, **kwargs: object) -> None:
        self.navigations.append(url)
        self.url = url

    def locator(self, selector: str) -> FakeLocator:
        return FakeLocator(int(self.consent and selector == studio_render.UPLOAD_CONSENT_DIALOG))


class FakeContext:
    def __init__(self, *pages: FakePage) -> None:
        self.pages = list(pages)
        self.created: list[FakePage] = []

    async def new_page(self) -> FakePage:
        page = FakePage("about:blank")
        self.created.append(page)
        return page


def test_session_problem_classifies_landing_urls() -> None:
    mod = studio_render
    assert mod.session_problem(TARGET, PROJECT) is None
    assert isinstance(
        mod.session_problem("https://flow.google.com/about?returnUrl=%2Fproject%2Fx", PROJECT),
        mod.FlowSignedOutError,
    )
    gone = mod.session_problem("https://flow.google.com/404?reason=project", PROJECT)
    assert isinstance(gone, mod.FlowProjectNotFoundError)
    assert PROJECT in str(gone)
    assert "wrong page" in str(mod.session_problem("https://weather.com/london/today", PROJECT))


def test_flow_page_prefers_the_project_tab() -> None:
    project = FakePage(TARGET)
    context = FakeContext(FakePage("https://weather.com/x"), project)
    page, owned = asyncio.run(studio_render.flow_page(context, PROJECT))
    assert (page, owned, context.created) == (project, False, [])


def test_flow_page_never_drives_a_hidden_flow_tab() -> None:
    # A hidden tab is not painted (every click expires); the old fix raised the window
    # over the user's work on each render. A hidden tab is closed and replaced instead.
    hidden = FakePage(TARGET, visible=False)
    context = FakeContext(hidden)
    page, owned = asyncio.run(studio_render.flow_page(context, PROJECT))
    assert hidden.closed is True
    assert page is not hidden
    assert page is context.created[0] and owned is True  # no CDP browser in the fake


def test_flow_page_opens_its_own_tab_when_no_flow_tab_exists() -> None:
    context = FakeContext(FakePage("https://weather.com/london/today"))
    page, owned = asyncio.run(studio_render.flow_page(context, PROJECT))
    assert owned is True
    assert page is context.created[0]


def test_ensure_flow_session_rejects_dead_project() -> None:
    page = FakePage("https://weather.com/london/today")

    async def dead_goto(url: str, **kwargs: object) -> None:
        page.navigations.append(url)
        page.url = "https://flow.google.com/404?reason=project"

    page.goto = dead_goto  # type: ignore[method-assign]
    with pytest.raises(studio_render.FlowProjectNotFoundError):
        asyncio.run(studio_render.ensure_flow_session(page, PROJECT))
    assert page.navigations == [TARGET]


def test_ensure_flow_session_accepts_a_ready_project() -> None:
    page = FakePage(TARGET)
    asyncio.run(studio_render.ensure_flow_session(page, PROJECT))
    assert page.navigations == []


def test_pending_upload_consent_is_named_not_drift() -> None:
    with pytest.raises(studio_render.FlowUploadConsentError, match="Rights to use this image"):
        asyncio.run(studio_render.ensure_flow_session(FakePage(TARGET, consent=True), PROJECT))


@pytest.mark.parametrize(
    ("label", "model"),
    [
        ("Nano Banana Pro", Model.GEM_PIX_2),
        ("Nano Banana 2", Model.NARWHAL),
        ("nano-pro", Model.GEM_PIX_2),
        ("Nano Banana 3", Model.BELUGA_THINKING_MED),
    ],
)
def test_studio_model_labels_map_to_wire_models(label: str, model: Model) -> None:
    assert studio_render.image_model(label) is model


def test_render_parser_defaults_match_flow_engine() -> None:
    args = studio_render.build_parser().parse_args(
        ["--project", PROJECT, "--out-file", "o.png", "--reference", "a", "--reference", "b"]
    )
    assert (args.model, args.aspect, args.cdp, args.media_id) == (
        "Nano Banana Pro",
        "16:9",
        "http://127.0.0.1:9333",
        None,
    )
    assert args.reference == ["a", "b"]


def _run_render(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: list[str]
) -> tuple[int, dict[str, Any]]:
    seen: dict[str, Any] = {}

    async def fake_with_flow_page(args: object, work: Any) -> int:
        return await work(FakePage(TARGET))

    async def fake_run_images(page: object, request: Any, *, project_id: str) -> list[Any]:
        seen["request"], seen["project_id"] = request, project_id
        return [SimpleNamespace(media_name=MEDIA, fife_url="https://flow-content.google/x")]

    async def fake_fetch(page: object, url: str, media_id: str) -> bytes:
        return b"PNG"

    async def fake_upscale(page: object, **kwargs: Any) -> bytes:
        seen["upscale"] = kwargs
        return b"2K"

    monkeypatch.setattr(studio_render, "_with_flow_page", fake_with_flow_page)
    monkeypatch.setattr(studio_render, "run_images", fake_run_images)
    monkeypatch.setattr(studio_render, "_fetch_image", fake_fetch)
    monkeypatch.setattr(studio_render, "upscale_image_migrated", fake_upscale)
    out = tmp_path / "sub" / "out.png"
    result = tmp_path / "r.json"
    argv = ["--project", PROJECT, "--out-file", str(out), "--result-json", str(result), *extra]
    rc = studio_render.main(argv)
    seen["out"], seen["result"] = out, json.loads(result.read_text(encoding="utf-8"))
    return rc, seen


def test_render_writes_out_file_result_json_and_prints_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"x")
    rc, seen = _run_render(monkeypatch, tmp_path, ["--prompt", "villa", "--reference", str(ref)])
    assert rc == 0
    assert seen["out"].read_bytes() == b"PNG"
    assert seen["result"] == {"project_id": PROJECT, "media_id": MEDIA}
    assert capsys.readouterr().out.strip() == str(seen["out"])
    request = seen["request"]
    assert (request.model, request.aspect, request.ref_paths) == (
        Model.GEM_PIX_2,
        Aspect.LANDSCAPE,
        (ref,),
    )


def test_media_id_downloads_google_2k(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    rc, seen = _run_render(monkeypatch, tmp_path, ["--media-id", MEDIA])
    assert rc == 0
    assert seen["out"].read_bytes() == b"2K"
    assert seen["upscale"]["media_id"] == MEDIA
    assert seen["result"] == {"project_id": PROJECT, "media_id": MEDIA}


@pytest.mark.parametrize("count", [0, 9])
def test_edit_validation_rejects_wrong_item_count(count: int) -> None:
    with pytest.raises(ValueError, match="1..8"):
        studio_edit.validate_edits([{"x": 0.5, "y": 0.5, "text": "x"}] * count)


@pytest.mark.parametrize(
    "item",
    [
        {"x": -0.1, "y": 0.5, "text": "x"},
        {"x": 0.5, "y": 1.1, "text": "x"},
        {"x": 0.5, "y": 0.5, "text": ""},
        {"x": 0.5, "y": 0.5, "text": "x" * 301},
    ],
)
def test_edit_validation_rejects_bad_coordinates_or_text(item: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        studio_edit.validate_edits([item])


def test_edit_validation_keeps_boxes() -> None:
    edits = studio_edit.validate_edits([
        {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4, "text": " sofa "},
        {"x": 0.5, "y": 0.5, "text": "lamp"},
    ])
    assert edits == [
        {"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4, "text": "sofa"},
        {"x": 0.5, "y": 0.5, "text": "lamp"},
    ]


@pytest.mark.parametrize(
    "box",
    [{"w": 0.3}, {"h": 0.3}, {"w": 0, "h": 0.3}, {"w": 0.8, "h": 0.3}, {"w": 0.3, "h": True}],
)
def test_edit_validation_rejects_bad_boxes(box: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="box"):
        studio_edit.validate_edits([{"x": 0.5, "y": 0.5, "text": "x", **box}])


def test_edit_fraction_to_pixel_mapping() -> None:
    assert studio_edit.fraction_to_pixel(
        {"x": 100, "y": 50, "width": 800, "height": 600}, 0.25, 0.75
    ) == (300, 500)


def test_edit_result_json_shape() -> None:
    assert studio_edit.result_json(PROJECT, "new-media", MEDIA) == {
        "project_id": PROJECT,
        "media_id": "new-media",
        "source_media_id": MEDIA,
    }


PNG_MAGIC = bytes.fromhex("89504e470d0a1a0a")


def _png(width: int, height: int) -> bytes:
    return PNG_MAGIC + (13).to_bytes(4, "big") + b"IHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big")


def test_edit_png_size_reads_ihdr_and_rejects_non_png() -> None:
    assert studio_edit.png_size(_png(1344, 756)) == (1344, 756)
    with pytest.raises(studio_edit.FlowSessionError, match="not a PNG"):
        studio_edit.png_size(bytes.fromhex("ffd8ffe0") + b"0" * 40)


def test_edit_to_png_passes_png_through() -> None:
    data = _png(10, 10)
    assert studio_edit._to_png(data) == data


def test_edit_debug_dir_is_opt_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STUDIO_EDIT_DEBUG_DIR", raising=False)
    assert studio_edit._debug("x.png") is None
    monkeypatch.setenv("STUDIO_EDIT_DEBUG_DIR", str(tmp_path / "dbg"))
    assert studio_edit._debug("x.png") == tmp_path / "dbg" / "x.png"


def test_render_failure_is_exit_1_with_type_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nope.png"
    argv = [
        "--project",
        PROJECT,
        "--out-file",
        str(tmp_path / "o.png"),
        "--reference",
        str(missing),
    ]
    assert studio_render.main(argv) == 1
    assert capsys.readouterr().err.startswith("FileNotFoundError: Reference image not found")


def _video_args(*extra: str) -> Any:
    return studio_video.build_parser().parse_args(
        ["--project", PROJECT, "--out-file", "o.mp4", "--prompt", "pan", *extra]
    )


def test_video_requires_image_or_reference() -> None:
    with pytest.raises(SystemExit) as exc:
        studio_video.main(["--project", PROJECT, "--out-file", "o.mp4"])
    assert exc.value.code == 2


def test_video_frames_request(tmp_path: Path) -> None:
    request = studio_video.build_request(_video_args("--image", str(tmp_path / "f.png")))
    assert (request.mode, request.model, request.duration) == (Mode.I2V, VideoModel.OMNI_FLASH, 10)


def test_video_ingredients_require_exactly_8s(tmp_path: Path) -> None:
    ref = tmp_path / "r.png"
    ref.write_bytes(b"x")
    with pytest.raises(ValueError, match="exactly 8s"):
        studio_video.build_request(_video_args("--reference", str(ref)))
    request = studio_video.build_request(_video_args("--reference", str(ref), "--duration", "8"))
    assert (request.mode, request.reference_images) == (Mode.R2V, (ref,))


def test_video_refuses_frame_plus_references(tmp_path: Path) -> None:
    ref = tmp_path / "r.png"
    ref.write_bytes(b"x")
    args = _video_args("--image", str(ref), "--reference", str(ref), "--duration", "8")
    with pytest.raises(ValueError, match="Ingredients mode takes references only"):
        studio_video.build_request(args)


class FakeKeyboard:
    def __init__(self) -> None:
        self.pressed: list[str] = []

    async def press(self, key: str) -> None:
        self.pressed.append(key)


class FakeRetryPage(FakePage):
    def __init__(self, url: str) -> None:
        super().__init__(url)
        self.front_calls = 0
        self.waits: list[int] = []
        self.keyboard = FakeKeyboard()

    async def bring_to_front(self) -> None:
        self.front_calls += 1

    async def wait_for_timeout(self, ms: int) -> None:
        self.waits.append(ms)


def _patch_playwright(monkeypatch: pytest.MonkeyPatch, context: FakeContext) -> None:
    class FakePW:
        def __init__(self) -> None:
            self.chromium = SimpleNamespace(connect_over_cdp=self._connect)

        async def _connect(self, url: str) -> Any:
            return SimpleNamespace(contexts=[context])

        async def __aenter__(self) -> FakePW:
            return self

        async def __aexit__(self, *args: object) -> bool:
            return False

    monkeypatch.setattr(studio_video, "async_playwright", FakePW)


def _video_result(out_file: Path) -> SimpleNamespace:
    return SimpleNamespace(
        status=SimpleNamespace(succeeded=True, media_id=MEDIA, error_message=None),
        project_id=PROJECT,
        local_path=out_file,
    )


def test_video_retries_pre_submit_chooser_drift_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A chooser that never opened spends nothing, so one focus-restored retry is safe."""
    page = FakeRetryPage(TARGET)
    _patch_playwright(monkeypatch, FakeContext(page))
    out, identity = tmp_path / "v.mp4", tmp_path / "v.json"
    frame = tmp_path / "f.png"
    frame.write_bytes(b"x")
    calls: list[Any] = []

    async def flaky_run_video(page: Any, request: Any, **kwargs: Any) -> Any:
        calls.append(request)
        if len(calls) == 1:
            raise UiSelectorDriftError(
                detail="migrated host: the upload entry opened no file chooser within 8s"
            )
        await kwargs["save"](MEDIA, b"MP4")
        return _video_result(out)

    monkeypatch.setattr(studio_video, "run_video", flaky_run_video)
    args = studio_video.build_parser().parse_args(
        [
            "--project", PROJECT, "--out-file", str(out), "--result-json", str(identity),
            "--prompt", "slow pan", "--image", str(frame),
        ]
    )
    assert asyncio.run(studio_video.render_video(args)) == 0
    assert len(calls) == 2
    assert page.front_calls == 2
    assert page.keyboard.pressed == ["Escape"]
    assert page.waits == [500]
    assert out.read_bytes() == b"MP4"
    assert json.loads(identity.read_text(encoding="utf-8")) == {
        "project_id": PROJECT,
        "media_id": MEDIA,
    }
    assert "retrying once" in capsys.readouterr().err


def test_video_does_not_retry_other_selector_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    page = FakeRetryPage(TARGET)
    _patch_playwright(monkeypatch, FakeContext(page))
    calls: list[Any] = []

    async def broken_run_video(page: Any, request: Any, **kwargs: Any) -> Any:
        calls.append(request)
        raise UiSelectorDriftError(detail="migrated host: the prompt box is missing")

    monkeypatch.setattr(studio_video, "run_video", broken_run_video)
    args = _video_args("--image", str(tmp_path / "f.png"))
    with pytest.raises(UiSelectorDriftError, match="prompt box"):
        asyncio.run(studio_video.render_video(args))
    assert len(calls) == 1
    assert page.front_calls == 1


def _render_args(tmp_path: Path, model: str) -> SimpleNamespace:
    return SimpleNamespace(
        out_file=str(tmp_path / 'out.png'), reference=None, prompt='p', aspect='16:9',
        model=model, project=PROJECT, result_json=None, cdp='http://127.0.0.1:9',
    )


def _fake_flow(monkeypatch: pytest.MonkeyPatch, offered_nb3: bool) -> list[Model]:
    asked: list[Model] = []

    async def run_images(page: Any, request: Any, project_id: str) -> list[Any]:
        asked.append(request.model)
        if request.model is Model.BELUGA_THINKING_MED and not offered_nb3:
            raise RuntimeError("image model 'BELUGA_THINKING_MED' matched 0 entries on the migrated host")
        return [SimpleNamespace(fife_url='u', media_name='m')]

    async def with_page(args: Any, work: Any) -> int:
        return await work(object())

    async def fetch(page: Any, url: str, media: str) -> bytes:
        return b'png'

    monkeypatch.setattr(studio_render, 'run_images', run_images)
    monkeypatch.setattr(studio_render, '_with_flow_page', with_page)
    monkeypatch.setattr(studio_render, '_fetch_image', fetch)
    return asked


def test_render_uses_nano_banana_3_when_offered(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked = _fake_flow(monkeypatch, offered_nb3=True)
    assert asyncio.run(studio_render.render(_render_args(tmp_path, 'Nano Banana 3'))) == 0
    assert asked == [Model.BELUGA_THINKING_MED]


def test_render_falls_back_to_21_where_nano_banana_3_is_not_offered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    asked = _fake_flow(monkeypatch, offered_nb3=False)
    assert asyncio.run(studio_render.render(_render_args(tmp_path, 'Nano Banana 3'))) == 0
    assert asked == [Model.BELUGA_THINKING_MED, Model.NARWHAL]
