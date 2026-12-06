"""Flow's settings pane: an aspect dropdown sits above the model dropdown.

Upstream (#1772) binds the aspect through ``button.aspect-ratio-menu-trigger`` and its
``menuitemradio`` items (see ``test_image_aspect_dropdown.py``); the model picker must
skip that trigger. The fork's field fix kept on top: the image model menu is read from
visible items and retried, since the pane re-renders while saving and can close the
menu mid-pick.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from gflow_cli.api.image import Model as ImageModel
from gflow_cli.api.transports._mc_common import IMAGE_ASPECT_MENU_TRIGGER, _visible_model_picker
from gflow_cli.api.transports._mc_settings_pane import aspect_token_pattern
from gflow_cli.api.transports.migrated_composer import MigratedComposer
from gflow_cli.errors import UiSelectorDriftError


class El:
    def __init__(
        self, text: str, *, aspect: bool = False, clicks_raise: int = 0
    ) -> None:
        self.text, self.aspect, self.clicks_raise, self.clicks = text, aspect, clicks_raise, 0
        self.on_click: Any = None


class Loc:
    def __init__(self, els: list[El], page: FakePage | None = None) -> None:
        self._els, self.page = els, page

    @property
    def els(self) -> list[El]:
        # Lazy like a real locator: a menu locator held across a click sees the new DOM.
        if self.page is not None and self.page.menu_locator is self:
            return self.page.items if self.page.open else []
        return self._els

    def locator(self, css: str) -> Loc:
        if css == f"button:not({IMAGE_ASPECT_MENU_TRIGGER})":
            return Loc(
                [e for e in self.els if not e.aspect and "arrow_drop_down" in e.text]
            )
        if css == "button":
            return Loc([e for e in self.els if "arrow_drop_down" in e.text])
        raise AssertionError(css)

    def filter(self, *, has: Any = None, has_text: Any = None, has_not_text: Any = None) -> Loc:
        els = self.els
        if has is not None:  # the arrow_drop_down ligature
            els = [e for e in els if "arrow_drop_down" in e.text]
        if has_text is not None:
            els = [e for e in els if re.compile(has_text).search(e.text)]
        if has_not_text is not None:
            els = [e for e in els if not re.compile(has_not_text).search(e.text)]
        return Loc(els, self.page)

    @property
    def first(self) -> Loc:
        return Loc(self.els[:1], self.page)

    def nth(self, i: int) -> Loc:
        return Loc(self.els[i : i + 1], self.page)

    async def count(self) -> int:
        return len(self.els)

    async def text_content(self) -> str:
        return self.els[0].text

    async def all_text_contents(self) -> list[str]:
        return [e.text for e in self.els]

    async def wait_for(self, *, state: str = "visible", timeout: float = 0) -> None:
        if not self.els:
            raise PlaywrightTimeoutError("not visible")

    async def click(self, **_: Any) -> None:
        el = self.els[0]
        el.clicks += 1
        if el.clicks_raise:
            el.clicks_raise -= 1
            raise PlaywrightTimeoutError("not clickable")
        if el.on_click:
            el.on_click()


class Keyboard:
    def __init__(self) -> None:
        self.keys: list[str] = []

    async def press(self, key: str) -> None:
        self.keys.append(key)


class FakePage:
    def __init__(self, items: list[El] | None = None) -> None:
        self.items, self.open, self.keyboard = items or [], False, Keyboard()
        self.menu_locator: Loc | None = None

    def locator(self, css: str) -> Loc:
        if css == "mat-icon":
            return Loc([])
        if css == "[role='menuitem']:visible":
            loc = Loc([], self)
            self.menu_locator = loc
            return loc
        raise AssertionError(css)


@pytest.mark.asyncio
async def test_model_picker_skips_the_aspect_dropdown() -> None:
    aspect = El("16:9 arrow_drop_down", aspect=True)
    model = El("Nano Banana Pro arrow_drop_down")
    page = FakePage()
    picked = await _visible_model_picker(page, Loc([aspect, model]), what="image model picker")
    assert picked.els == [model]


def test_aspect_token_pattern_matches_whole_ratios_only() -> None:
    pattern = aspect_token_pattern("1:1")
    assert pattern.search("1:1 Profile")
    assert not pattern.search("21:1")
    assert not pattern.search("Nano Banana 2.1")


@pytest.mark.asyncio
async def test_image_model_menu_retries_when_the_first_item_click_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("gflow_cli.api.transports._mc_settings_pane.asyncio.sleep", _no_sleep)
    button = El("Nano Banana Pro arrow_drop_down")
    items = [El("Nano Banana 2", clicks_raise=1), El("Nano Banana Pro")]
    page = FakePage(items)
    button.on_click = lambda: setattr(page, "open", True)
    items[0].on_click = lambda: (
        setattr(button, "text", "Nano Banana 2 arrow_drop_down"),
        setattr(page, "open", False),
    )
    pane = Loc([button])
    await MigratedComposer()._select_image_model(page, pane, ImageModel.NARWHAL)  # noqa: SLF001
    assert items[0].clicks == 2
    assert button.clicks == 2
    assert page.keyboard.keys == ["Escape"]


@pytest.mark.asyncio
async def test_image_model_menu_never_opening_is_selector_drift_after_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("gflow_cli.api.transports._mc_settings_pane.asyncio.sleep", _no_sleep)
    button = El("Nano Banana Pro arrow_drop_down")
    page = FakePage([El("Nano Banana 2")])
    button.on_click = lambda: None  # the menu never opens
    pane = Loc([button])
    with pytest.raises(UiSelectorDriftError, match="image model menu"):
        await MigratedComposer()._select_image_model(page, pane, ImageModel.NARWHAL)  # noqa: SLF001
    assert button.clicks == 3
    assert page.keyboard.keys == ["Escape", "Escape"]
