"""The Dergham studio's CDP entry scripts: argument contract and output shape, offline."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gflow_cli.api.image import Aspect, Model
from gflow_cli.api.video import Mode, VideoModel

_DEV = Path(__file__).resolve().parents[1] / "scripts" / "dev"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _DEV / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


studio_render = _load("studio_render")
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
    def __init__(self, url: str, *, consent: bool = False) -> None:
        self.url = url
        self.consent = consent
        self.navigations: list[str] = []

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
