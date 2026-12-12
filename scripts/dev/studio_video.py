"""Render one video on Google Flow for the Dergham Studio.

Called as a subprocess by the studio so Playwright stays inside this virtualenv.
Attaches to an already-signed-in Chrome over CDP; it never handles credentials.

Exit codes: 0 rendered, 1 failed (reason on stderr).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from playwright.async_api import async_playwright

from gflow_cli.api.transports._mc_common import R2V_DURATION_S
from gflow_cli.api.transports.migrated_composer import run_video
from gflow_cli.api.video import (
    Aspect,
    GenerateVideoRequest,
    Mode,
    VideoModel,
    reference_cap_for,
    validate_duration_for_model,
)
from gflow_cli.errors import UiSelectorDriftError
from gflow_cli.observability import configure_logging

DEFAULT_CDP = "http://127.0.0.1:9333"

#: Flow's toolbar upload sometimes opens no file chooser on the first click. Measured
#: 2026-11-30: 2 of 5 clips failed this way, before submit (nothing charged). A tab in
#: the same browser context taking focus is a known cause
#: (docs/superpowers/spikes/2026-10-27-lost-video-submit-recovery.md). Restore focus and
#: try once more; a second drift is a real failure, not something to loop on.
_CHOOSER_DRIFT_MARKERS = (
    "upload entry opened no file chooser",
    "toolbar menu rendered no upload entry",
)
_CHOOSER_ATTEMPTS = 2


def build_request(args: argparse.Namespace) -> GenerateVideoRequest:
    """Validate before any browser work: every refusal here spends nothing."""
    start_image = Path(args.image) if args.image else None
    references = tuple(Path(p) for p in (args.reference or []))
    model = VideoModel.from_cli(args.model) or VideoModel.OMNI_FLASH
    aspect = Aspect.from_cli(args.aspect) if args.aspect else Aspect.LANDSCAPE
    duration = int(args.duration)
    # Flow renders 4/6/8, plus 10 on omni-flash alone.
    validate_duration_for_model(model, duration)
    if references:
        if start_image is not None:
            raise ValueError(
                "Ingredients mode takes references only — a start frame belongs to "
                "Frames (i2v). Pass one or the other, not both."
            )
        cap = reference_cap_for(model)
        if len(references) > cap:
            raise ValueError(
                f"{model.value} accepts at most {cap} reference(s); got {len(references)}."
            )
        missing = [str(p) for p in references if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Reference image not found: {', '.join(missing)}")
        # EXACTLY 8s: at any other length the host degrades Ingredients to plain t2v and
        # drops every reference instead of refusing — at full price (#639).
        if duration != R2V_DURATION_S:
            raise ValueError(
                f"Ingredients runs render at exactly {R2V_DURATION_S}s on this host; "
                f"at any other length Flow drops the references and bills a "
                f"text-to-video clip. Got {duration}s."
            )
    return GenerateVideoRequest(
        prompt=args.prompt,
        mode=Mode.R2V if references else Mode.I2V,
        aspect=aspect,
        model=model,
        duration=duration,
        start_image=None if references else start_image,
        reference_images=references,
    )


async def render_video(args: argparse.Namespace) -> int:
    request = build_request(args)
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    async def save(_media_id: str, body: bytes) -> Path:
        out_file.write_bytes(body)
        return out_file

    async with async_playwright() as pw:
        browser = await pw.chromium.connect_over_cdp(args.cdp)
        if not browser.contexts:
            raise RuntimeError("No browser context — is the Flow Chrome running?")
        context = browser.contexts[0]
        page = context.pages[0] if context.pages else await context.new_page()
        for attempt in range(_CHOOSER_ATTEMPTS):
            await page.bring_to_front()
            try:
                result = await run_video(
                    page,
                    request,
                    project_id=args.project,
                    save=save,
                    poll_timeout_s=args.timeout,
                    download=True,
                    on_started=None,
                )
                break
            except UiSelectorDriftError as exc:
                last = attempt == _CHOOSER_ATTEMPTS - 1
                if last or not any(m in str(exc) for m in _CHOOSER_DRIFT_MARKERS):
                    raise
                print(
                    "Flow's upload entry opened no file chooser; retrying once with focus restored",
                    file=sys.stderr,
                )
                await page.keyboard.press("Escape")  # close the menu left open by the click
                await page.wait_for_timeout(500)

    if not result.status.succeeded or result.local_path is None:
        reason = result.status.error_message or result.status.status
        print(f"Flow reported status {reason}", file=sys.stderr)
        return 1
    if args.result_json:
        Path(args.result_json).write_text(
            json.dumps({"project_id": result.project_id, "media_id": result.status.media_id}),
            encoding="utf-8",
        )
    print(str(out_file))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--image", help="Frames (i2v): path to the start frame")
    parser.add_argument(
        "--reference",
        action="append",
        default=None,
        help="Ingredients (r2v): a reference image; repeat for up to 7 on omni-flash",
    )
    parser.add_argument("--model", default="omni-flash")
    parser.add_argument("--aspect", default="16:9")
    parser.add_argument("--duration", type=int, default=10, choices=(4, 6, 8, 10))
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--result-json", default=None, help="Control file written by the caller")
    parser.add_argument("--cdp", default=DEFAULT_CDP)
    parser.add_argument("--timeout", type=float, default=600.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.image and not args.reference:
        parser.error("pass --image (Frames) or at least one --reference (Ingredients)")
    configure_logging()  # structlog to stderr: stdout carries only the out-file path
    try:
        return asyncio.run(render_video(args))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
