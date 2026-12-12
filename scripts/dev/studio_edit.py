"""Edit selected image regions in Google Flow for the Dergham Studio.

Each edit is a point {x, y, text} (Flow selects the object there) or a box
{x, y, w, h, text} (top-left corner and size; Flow edits that area). All are fractions.

    python scripts/dev/studio_edit.py --project <id> --media-id <id> \
        --edits-json edits.json --out-file edited.png [--result-json result.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from studio_render import (
    DEFAULT_CDP,
    FLOW_ORIGIN,
    FlowSessionError,
    _connect,
    _fetch_image,
    flow_page,
    project_url,
    session_problem,
)
from playwright.async_api import async_playwright

EDIT_TIMEOUT_MS = 180_000
_UUID = re.compile(r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_TEXTBOX = "[aria-label^='Describe changes for the']:visible"
_APPLY = re.compile(r"Apply (\d+) changes?")
#: The editor draws the main image on a canvas, so the DOM has no big <img>. Its history
#: panel lists every version as a tile whose <img> carries the Flow media id
#: (data-media-id) and whose container is ``selected`` for the version on screen.
_TILES_JS = """() => [...document.querySelectorAll('flow-image-tile img.clickable')].map(i => ({
    id: (i.dataset.mediaId || '').toLowerCase(), src: i.currentSrc || i.src,
    w: i.naturalWidth, h: i.naturalHeight,
    selected: !!(i.closest('flow-tile-container') || {classList: {contains: () => false}}).classList.contains('selected')}))"""


async def _tiles(page: Any) -> list[dict[str, Any]]:
    try:
        return await page.evaluate(_TILES_JS)
    except Exception:  # noqa: BLE001 - the page is navigating to the new version
        return []


def _debug(name: str) -> Path | None:
    """Opt-in debug artifacts: set STUDIO_EDIT_DEBUG_DIR to keep screenshots and logs."""
    folder = os.environ.get("STUDIO_EDIT_DEBUG_DIR")
    if not folder:
        return None
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    return path / name


async def _shot(page: Any, name: str) -> None:
    target = _debug(name)
    if target is not None:
        await page.screenshot(path=str(target))


async def _open_editor(page: Any, project: str, media: str, wait_ms: int = 45_000) -> Any:
    """Open /edit/<media> and return the image bounds locator once the editor drew its image.

    The main image lives on a Konva canvas, so the DOM has no big <img>; the transparent
    ``.stage-image-bounds`` box is laid exactly over the drawn image. A media id that is
    not the head version of its asset (or is gone) renders an empty editor: say so.
    """
    await page.goto(f"{FLOW_ORIGIN}/project/{project}/edit/{media}", wait_until="domcontentloaded", timeout=45_000)
    bounds = page.locator(".stage-image-bounds").first
    try:
        await bounds.wait_for(state="visible", timeout=wait_ms)
    except Exception as exc:  # noqa: BLE001 - classified below
        problem = session_problem(page.url, project)
        if problem is not None:
            raise problem from exc
        raise FlowSessionError(
            f"Flow's editor did not open media {media}: it is not an editable (latest) version of an image in this project"
        ) from exc
    # canvas painted + history panel loaded: a version tile has pixels
    await page.wait_for_function(
        "() => [...document.querySelectorAll('flow-image-tile img.clickable')].some(i => i.naturalWidth > 0)",
        timeout=45_000,
    )
    return bounds


def validate_edits(value: Any) -> list[dict[str, float | str]]:
    if not isinstance(value, list) or not 1 <= len(value) <= 8:
        raise ValueError("edits JSON must be a list containing 1..8 edits")
    edits: list[dict[str, float | str]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise ValueError(f"edit {index + 1} must be an object")
        x, y, text = item.get("x"), item.get("y"), item.get("text")
        if (isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1
                or isinstance(y, bool) or not isinstance(y, (int, float)) or not 0 <= y <= 1):
            raise ValueError(f"edit {index + 1} x and y must be fractions from 0 to 1")
        if not isinstance(text, str) or not text.strip() or len(text) > 300:
            raise ValueError(f"edit {index + 1} text must be non-empty and at most 300 characters")
        clean: dict[str, float | str] = {"x": float(x), "y": float(y), "text": text.strip()}
        w, h = item.get("w"), item.get("h")
        if w is not None or h is not None:
            # A box: (x, y) is its top-left corner and w, h its size, all fractions of the image.
            if (isinstance(w, bool) or not isinstance(w, (int, float))
                    or isinstance(h, bool) or not isinstance(h, (int, float))
                    or not 0.01 <= w <= 1 or not 0.01 <= h <= 1
                    or x + w > 1.0001 or y + h > 1.0001):
                raise ValueError(f"edit {index + 1} box w and h must be fractions that keep it inside the image")
            clean.update(w=float(w), h=float(h))
        edits.append(clean)
    return edits


def fraction_to_pixel(box: dict[str, float], x: float, y: float) -> tuple[float, float]:
    return box["x"] + x * box["width"], box["y"] + y * box["height"]


def result_json(project_id: str, new_media_id: str, source_media_id: str) -> dict[str, str]:
    return {"project_id": project_id, "media_id": new_media_id, "source_media_id": source_media_id}


async def _drag_box(page: Any, x0: float, y0: float, x1: float, y1: float) -> None:
    """Drag with Flow's Select tool: a drag (not a click) selects a rectangular area."""
    await page.mouse.move(x0, y0)
    await page.mouse.down()
    for step in range(1, 11):
        await page.mouse.move(x0 + (x1 - x0) * step / 10, y0 + (y1 - y0) * step / 10)
        await page.wait_for_timeout(30)
    await page.mouse.up()


async def _stage_edit(page: Any, bounds: Any, edit: dict[str, float | str]) -> None:
    box = await bounds.bounding_box()
    if not box or box["width"] <= 0 or box["height"] <= 0:
        raise FlowSessionError("Flow editor main image has no displayed bounds")
    x, y = fraction_to_pixel(box, float(edit["x"]), float(edit["y"]))
    is_box = "w" in edit
    if is_box:
        x1, y1 = fraction_to_pixel(box, float(edit["x"]) + float(edit["w"]), float(edit["y"]) + float(edit["h"]))
    textbox = page.locator(_TEXTBOX).last
    # "Finding segments" runs after the editor opens; a click before it ends opens nothing.
    for attempt in range(4):
        if is_box:
            await _drag_box(page, x, y, x1, y1)
        else:
            await page.mouse.click(x, y)
        try:
            await textbox.wait_for(state="visible", timeout=15_000)
            break
        except Exception:  # noqa: BLE001 - retry the click, then fail below
            if attempt == 3:
                what = "the box" if is_box else "an object"
                raise FlowSessionError(
                    f"Flow did not select {what} at ({edit['x']:.2f}, {edit['y']:.2f}) of the image"
                ) from None
    await textbox.click()
    await page.keyboard.type(str(edit["text"]))
    await page.get_by_role("button", name="Start generation").click()


async def _staged_count(page: Any) -> int:
    buttons = page.get_by_role("button", name=_APPLY)
    await buttons.last.wait_for(state="visible", timeout=15_000)
    label = await buttons.last.get_attribute("aria-label") or await buttons.last.inner_text()
    found = _APPLY.search(label or "")
    if found is None:
        raise FlowSessionError(f"Could not read the staged edit count from {label!r}")
    return int(found.group(1))


_ERROR_TOAST_JS = r"""() => [...document.querySelectorAll('[role=alert],[role=status],[aria-live]')]
    .map(e => (e.innerText || '').trim()).filter(t => /^error\b/i.test(t))
    .map(t => t.replace(/^error\s*/i, '').replace(/\s*Dismiss$/i, '').trim())"""


async def _flow_error(page: Any, wait_ms: int) -> str | None:
    """Text of an error toast Flow shows within ``wait_ms`` (its toasts start with an 'error' icon)."""
    deadline = time.monotonic() + wait_ms / 1000
    while True:
        try:
            found = await page.evaluate(_ERROR_TOAST_JS)
        except Exception:  # noqa: BLE001 - the page is navigating
            found = []
        if found:
            return " ".join(found[0].split())
        if time.monotonic() >= deadline:
            return None
        await page.wait_for_timeout(500)


async def _download(page: Any, src: str, media_id: str) -> bytes:
    """Fetch an editor history image with the browser's session (flow.google.com/asb/...)."""
    if src.startswith(f"{FLOW_ORIGIN}/"):
        resp = await page.context.request.get(src, timeout=60_000)
        if resp.status >= 400:
            raise FlowSessionError(f"edited image download answered HTTP {resp.status} for {media_id}")
        return await resp.body()
    return await _fetch_image(page, src, media_id)


def _to_png(data: bytes) -> bytes:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return data
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.open(BytesIO(data)).convert("RGB").save(buf, "PNG")
    return buf.getvalue()


def png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        raise FlowSessionError("Edited image is not a PNG")
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


async def _grid_head_ids(page: Any, project: str, limit: int = 6) -> list[str]:
    await page.goto(project_url(project), wait_until="domcontentloaded", timeout=45_000)
    try:
        await page.wait_for_function(
            "() => document.querySelector('flow-image-tile img[data-media-id]')", timeout=30_000
        )
    except Exception:  # noqa: BLE001 - empty grid: nothing to find yet
        return []
    ids = await page.evaluate(
        "() => [...document.querySelectorAll('flow-image-tile img[data-media-id]')]"
        ".map(i => i.dataset.mediaId.toLowerCase())"
    )
    return list(dict.fromkeys(ids))[:limit]


async def _select_version(page: Any, version: dict[str, Any]) -> None:
    """Make ``version`` the editor's selected version; only a selected one opens at /edit/<id>."""
    if version["selected"]:
        return
    await page.locator(f"flow-image-tile img.clickable[data-media-id='{version['id']}']").first.click()
    await page.wait_for_timeout(2500)  # the old id's editor may go blank: reopened and checked later


async def _find_edited(
    page: Any, project: str, source: str, known: set[str]
) -> dict[str, Any] | None:
    """The version Flow made from ``source``: a history entry that did not exist before Apply.

    Flow files it under the source's editor, or under the group's newest tile when the
    source stopped opening (superseded). Either way the entry sits next to ``source``.
    """
    for opener in dict.fromkeys([source, *await _grid_head_ids(page, project)]):
        try:
            await _open_editor(page, project, opener)
        except FlowSessionError:
            continue
        tiles = await _tiles(page)
        if not any(t["id"] == source for t in tiles):
            continue
        new = [t for t in tiles if t["id"] not in known and t["w"]]
        if new:
            await _select_version(page, new[-1])
            return {**new[-1], "selected": True}
    return None


async def _prove_chainable(page: Any, project: str, new_media: str) -> None:
    """The new id must open on its own as the selected version (Flow persists the pick with a lag)."""
    for _ in range(8):
        try:
            await _open_editor(page, project, new_media, wait_ms=10_000)
            if any(t["id"] == new_media and t["selected"] for t in await _tiles(page)):
                return
        except FlowSessionError:
            pass
        await page.wait_for_timeout(3000)
    raise FlowSessionError(f"Media {new_media} does not open as the edited version in Flow's editor")


async def _main_edit(page: Any, project: str, media: str, edits: list[dict[str, float | str]], out: Path) -> str:
    bounds = await _open_editor(page, project, media)
    before = await _tiles(page)
    source_tile = next((t for t in before if t["id"] == media), None) or next((t for t in before if t["selected"]), None)
    if source_tile is None or not source_tile["w"]:
        raise FlowSessionError(f"Flow editor shows no loaded version of media {media}")
    known = {t["id"] for t in before}
    source_size = (source_tile["w"], source_tile["h"])

    for edit in edits:
        await _stage_edit(page, bounds, edit)
        await page.wait_for_timeout(500)
    await _shot(page, "staged.png")
    staged = await _staged_count(page)
    if staged != len(edits):
        raise FlowSessionError(f"Flow staged {staged} of {len(edits)} edits; nothing was applied")
    await page.get_by_role("button", name=_APPLY).last.click()
    await page.get_by_role("button", name=_APPLY).last.wait_for(state="hidden", timeout=30_000)
    # Flow refuses some edits outright (usage limit, policy) with an error toast within seconds.
    refusal = await _flow_error(page, 6_000)
    if refusal:
        await _shot(page, "refused.png")
        raise FlowSessionError(f"Flow refused the edit: {refusal}")

    # Flow edits the image server-side and, in a tab that is not in front, never repaints the
    # editor: it stays blank on the superseded source id. So poll the project grid instead:
    # the edited version is the grid tile whose editor history holds the source and shows
    # the tile itself as the selected version.
    deadline = time.monotonic() + EDIT_TIMEOUT_MS / 1000
    fresh: dict[str, Any] | None = None
    while time.monotonic() < deadline and fresh is None:
        await page.wait_for_timeout(8000)
        fresh = await _find_edited(page, project, media, known)
    if fresh is None:
        await _shot(page, "timeout.png")
        raise FlowSessionError(f"Flow did not finish the edit within {EDIT_TIMEOUT_MS // 1000}s")
    await _shot(page, "done.png")
    new_media = fresh["id"]
    if new_media in (media, project) or not _UUID.fullmatch(new_media):
        raise FlowSessionError(f"Flow reported an unusable new media id {new_media!r}")

    data = await _download(page, fresh["src"], new_media)
    png = _to_png(data)
    width, height = png_size(png)
    if abs(width - source_size[0]) > 64 or abs(height - source_size[1]) > 64:
        raise FlowSessionError(f"Edited image is {width}x{height}, expected about {source_size[0]}x{source_size[1]}")
    if png == _to_png(await _download(page, source_tile["src"], media)):
        raise FlowSessionError("Edited image is identical to the source; Flow changed nothing")
    await _prove_chainable(page, project, new_media)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(png)
    return new_media


async def edit(args: argparse.Namespace) -> int:
    project, source = str(UUID(args.project)), str(UUID(args.media_id))
    edits = validate_edits(json.loads(Path(args.edits_json).read_text(encoding="utf-8")))
    out = Path(args.out_file)

    async def work(page: Any) -> int:
        new_media = await _main_edit(page, project, source, edits, out)
        if args.result_json:
            Path(args.result_json).write_text(
                json.dumps(result_json(project, new_media, source)), encoding="utf-8"
            )
        print(str(out))
        return 0

    async with async_playwright() as pw:
        browser = await _connect(pw, args.cdp)
        if not browser.contexts:
            raise FlowSessionError("No browser context — is the Flow Chrome running?")
        context = browser.contexts[0]
        page, owned = await flow_page(context, project)
        try:
            return await work(page)
        finally:
            if page.url.startswith(f"{FLOW_ORIGIN}/project/{project}/edit/"):
                await page.goto(project_url(project), wait_until="domcontentloaded", timeout=45_000)
            if owned:
                await page.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--media-id", required=True)
    parser.add_argument("--edits-json", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--cdp", default=DEFAULT_CDP)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(edit(args))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
