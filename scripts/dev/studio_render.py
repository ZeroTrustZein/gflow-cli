"""Render one image on Google Flow for the Dergham Studio.

Called as a subprocess by the studio so Playwright stays inside this virtualenv.
Attaches to an already-signed-in Chrome over CDP; it never handles credentials.

    python scripts/dev/studio_render.py --project <id> --prompt "..." \
        [--reference a.png ...] --out-file out.png [--result-json r.json]
    python scripts/dev/studio_render.py --project <id> --media-id <id> --out-file 2k.png

Exit codes: 0 rendered, 1 failed (``ExcType: message`` on stderr).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID

from playwright.async_api import async_playwright

from gflow_cli.api._flow_generation import _validate_fife_url
from gflow_cli.api.image import Aspect, GenerateImageRequest, Model
from gflow_cli.api.image_upscale import TargetResolution
from gflow_cli.api.transports._common import get_signed_media
from gflow_cli.api.transports.migrated_composer import run_images
from gflow_cli.api.transports.migrated_upscale import upscale_image_migrated
from gflow_cli.observability import configure_logging

DEFAULT_CDP = "http://127.0.0.1:9333"
FLOW_ORIGIN = "https://flow.google.com"
#: The studio passes Flow's menu labels; gflow's own aliases are accepted as-is.
STUDIO_MODEL_LABELS: dict[str, Model] = {
    "nano banana pro": Model.GEM_PIX_2,
    "nano banana 2": Model.NARWHAL,
    "nano banana 2 lite": Model.HARBOR_SEAL,
    "nano banana 3": Model.BELUGA_THINKING_MED,
    "imagen 4": Model.IMAGEN_3_5,
}


class FlowSessionError(RuntimeError):
    """A Flow session that cannot render until someone fixes it, not a driver bug."""


class FlowSignedOutError(FlowSessionError):
    """Flow redirected to its signed-out /about page."""


class FlowProjectNotFoundError(FlowSessionError):
    """Flow answered /404?reason=project for the configured project."""


class FlowUploadConsentError(FlowSessionError):
    """Flow's one-time 'Rights to use this image' dialog is waiting for the account owner."""


#: The dialog component's tag — structural, not its translated copy.
UPLOAD_CONSENT_DIALOG = "flow-upload-consent-dialog"
UPLOAD_CONSENT_MESSAGE = (
    "Google Flow is waiting for you to accept its one-time 'Rights to use this image' "
    "dialog in the studio's Flow tab. Accept it there (only you can affirm you hold the "
    "rights to your uploads), then retry. Nothing was spent."
)


def project_url(project_id: str) -> str:
    return f"{FLOW_ORIGIN}/project/{project_id}"


def image_model(label: str) -> Model:
    return STUDIO_MODEL_LABELS.get(label.strip().lower()) or Model.from_cli(label)


def session_problem(url: str, project_id: str) -> FlowSessionError | None:
    """Classify a landing URL before a button wait turns it into fake 'selector drift'."""
    url = str(url or "")
    if url.startswith(f"{FLOW_ORIGIN}/about") or "/about?" in url:
        return FlowSignedOutError(
            f"Google Flow is signed out in the studio's browser (landed on {url}). "
            "Sign in to Google there, then retry."
        )
    if "/404" in url or "reason=project" in url:
        return FlowProjectNotFoundError(
            f"The studio's Flow project ({project_id}) no longer exists — Flow showed {url}. "
            "Open a project in Flow, copy its id from the URL into FLOW_PROJECT_ID in .env, "
            "restart the studio, then retry."
        )
    if url and not url.startswith(FLOW_ORIGIN):
        return FlowSessionError(
            f"The studio's Flow browser is on the wrong page ({url}). "
            "Leave a Google Flow project tab open and retry."
        )
    return None


async def ensure_flow_session(page: Any, project_id: str) -> None:
    """Open the configured project in the Flow tab and reject dead sessions early."""
    url = str(getattr(page, "url", "") or "")
    # An /edit/<media> page also starts with the project URL but has no prompt composer.
    if not url.startswith(project_url(project_id)) or "/edit/" in url:
        await page.goto(project_url(project_id), wait_until="domcontentloaded", timeout=45_000)
    problem = session_problem(page.url, project_id)
    if problem is not None:
        raise problem
    # A consent dialog left open by an earlier upload covers the whole editor; every
    # later click then times out as fake "selector drift". Close it with Cancel (never
    # "I agree": only the account owner may affirm rights) so text-only renders still
    # work; an upload in this run will raise it again and fail with a clear message.
    if await _consent_pending(page):
        await _dismiss_consent(page)
        if await _consent_pending(page):
            raise FlowUploadConsentError(UPLOAD_CONSENT_MESSAGE)


async def _dismiss_consent(page: Any) -> None:
    """Close Flow's upload rights dialog with its Cancel button, if it is open."""
    try:
        dialog = page.locator(UPLOAD_CONSENT_DIALOG)
        cancel = dialog.get_by_role("button", name="Cancel")
        if await cancel.count():
            await cancel.first.click(timeout=5_000)
        else:
            await page.keyboard.press("Escape")
        await page.wait_for_timeout(500)
    except Exception:  # noqa: BLE001 - best effort; the caller re-checks
        pass


async def _consent_pending(page: Any) -> bool:
    try:
        return bool(await page.locator(UPLOAD_CONSENT_DIALOG).count())
    except Exception:  # noqa: BLE001 - a probe is never the failure it reports
        return False


async def flow_page(context: Any, project_id: str) -> tuple[Any, bool]:
    """Reuse a Flow tab; never drive an unrelated one (weather.com, GitHub, ...).

    Returns ``(page, owned)``. An owned page is opened for this render only and
    closed afterwards, so a broken session leaves no trail of tabs behind.
    """
    # A hidden tab (not the active tab of its window) is not painted: Playwright's
    # "stable" check never passes and every click expires (2026-12-06). bring_to_front()
    # fixed that but raised the window over whatever Zein was doing on every render.
    # So: drive a Flow tab only while it is visible, else give Flow its own window
    # opened in the background (active tab of its window = painted, never focused).
    target = project_url(project_id)
    pages = list(getattr(context, "pages", ()) or ())
    flow = [p for p in pages if str(getattr(p, "url", "") or "").startswith(FLOW_ORIGIN)]
    flow.sort(key=lambda p: not str(getattr(p, "url", "")).startswith(target))
    hidden = []
    # A tab left on an image's /edit/ page (a crashed region edit, a manual look) is reused
    # like any other; ensure_flow_session navigates it back. Skipping it opened one more
    # window per render until the taskbar filled up (2026-12-09).
    for page in flow:
        if await _is_visible(page):
            return page, False
        hidden.append(page)
    for page in hidden:  # stale, unpainted Flow tabs: never driven, so not kept
        try:
            await page.close()
        except Exception:  # noqa: BLE001 - best effort
            pass
    page = await _background_window(context)
    if page is not None:
        return page, False  # kept and reused: no new window per render
    return await context.new_page(), True


async def _is_visible(page: Any) -> bool:
    try:
        return await page.evaluate("document.visibilityState") == "visible"
    except Exception:  # noqa: BLE001 - a page we cannot read is not one to drive
        return False


async def _background_window(context: Any) -> Any | None:
    """A new window, opened without activating it, holding one blank tab; None on failure."""
    browser = getattr(context, "browser", None)
    if browser is None or not hasattr(browser, "new_browser_cdp_session"):
        return None
    try:
        before = set(context.pages)
        cdp = await browser.new_browser_cdp_session()
        await cdp.send(
            "Target.createTarget", {"url": "about:blank", "newWindow": True, "background": True}
        )
        for _ in range(40):
            fresh = [p for p in context.pages if p not in before]
            if fresh:
                return fresh[0]
            await asyncio.sleep(0.1)
    except Exception as exc:  # noqa: BLE001 - fall back to a plain tab
        print(f"background window failed: {exc!s:.200}", file=sys.stderr)
    return None


def write_result(args: argparse.Namespace, project_id: str, media_id: str) -> None:
    if args.result_json:
        Path(args.result_json).write_text(
            json.dumps({"project_id": project_id, "media_id": media_id}), encoding="utf-8"
        )
    print(str(args.out_file))


async def _fetch_image(page: Any, url: str, media_id: str) -> bytes:
    _validate_fife_url(url)
    resp = await get_signed_media(
        page,
        url,
        media_id=media_id,
        route="studio_render",
        max_redirects=5,
        remediation="Re-run the render; the image is in the Flow project.",
    )
    if resp.status >= 400:
        raise RuntimeError(f"image download answered HTTP {resp.status} for {media_id}")
    return await resp.body()


async def _connect(pw: Any, cdp: str, attempts: int = 3, timeout_ms: int = 30_000) -> Any:
    """Attach to the Flow browser, retrying a hung attach.

    The browser's CDP endpoint sometimes answers but the attach to its tabs stalls
    (seen 29 Nov 2026: two 180 s hangs while /json/version replied instantly; a fresh
    attach right after took 0.6 s). Short attempts recover; the default 180 s one fails
    the customer's render.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await pw.chromium.connect_over_cdp(cdp, timeout=timeout_ms)
        except Exception as exc:  # noqa: BLE001 - retried, then re-raised
            last = exc
            print(f"connect_over_cdp attempt {attempt} failed: {exc!s:.200}", file=sys.stderr)
            await asyncio.sleep(2)
    assert last is not None
    raise last


async def _with_flow_page(args: argparse.Namespace, work: Any) -> int:
    async with async_playwright() as pw:
        browser = await _connect(pw, args.cdp)
        if not browser.contexts:
            raise FlowSessionError("No browser context — is the Flow Chrome running?")
        page, owned = await flow_page(browser.contexts[0], args.project)
        try:
            await ensure_flow_session(page, args.project)
            try:
                return await work(page)
            except FlowSessionError:
                raise
            except Exception as exc:
                # A dead session surfaces as a selector timeout; name the real cause.
                problem = session_problem(page.url, args.project)
                if problem is not None:
                    raise problem from exc
                if await _consent_pending(page):
                    await _dismiss_consent(page)
                    raise FlowUploadConsentError(UPLOAD_CONSENT_MESSAGE) from exc
                raise
        finally:
            # Never leave the rights dialog covering the editor for the next render.
            if await _consent_pending(page):
                await _dismiss_consent(page)
            if owned:
                await page.close()


async def upscale(args: argparse.Namespace) -> int:
    project = str(UUID(args.project))
    media = str(UUID(args.media_id))
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    async def work(page: Any) -> int:
        body = await upscale_image_migrated(
            page, project_id=project, media_id=media, target_resolution=TargetResolution.RES_2K
        )
        out_file.write_bytes(body)
        write_result(args, project, media)
        return 0

    return await _with_flow_page(args, work)


async def render(args: argparse.Namespace) -> int:
    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    references = tuple(Path(path) for path in (args.reference or []))
    missing = [str(p) for p in references if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Reference image not found: {', '.join(missing)}")
    request = GenerateImageRequest(
        prompt=args.prompt,
        aspect=Aspect.from_cli(args.aspect),
        model=image_model(args.model),
        ref_paths=references,
    )

    async def work(page: Any) -> int:
        try:
            images = await run_images(page, request, project_id=args.project)
        except Exception as exc:
            # Nano Banana 3 reaches Flow accounts one by one: where the menu does not
            # offer it yet, render with Nano Banana 2.1 instead of failing the job.
            if (
                request.model is not Model.BELUGA_THINKING_MED
                or "matched 0 entries" not in str(exc)
            ):
                raise
            print(
                "Nano Banana 3 not offered on this account; using Nano Banana 2.1",
                file=sys.stderr,
            )
            images = await run_images(
                page, replace(request, model=Model.NARWHAL), project_id=args.project
            )
        if not images:
            raise RuntimeError("Flow returned no image")
        image = images[0]
        out_file.write_bytes(await _fetch_image(page, image.fife_url, image.media_name))
        write_result(args, args.project, image.media_name)
        return 0

    return await _with_flow_page(args, work)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--media-id", default=None, help="Download Google 2K for this asset")
    parser.add_argument("--reference", action="append", default=None)
    parser.add_argument("--model", default="Nano Banana Pro")
    parser.add_argument("--aspect", default="16:9")
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--result-json", default=None, help="Control file written by the caller")
    parser.add_argument("--cdp", default=DEFAULT_CDP)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging()  # structlog to stderr: stdout carries only the out-file path
    try:
        return asyncio.run(upscale(args) if args.media_id else render(args))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
