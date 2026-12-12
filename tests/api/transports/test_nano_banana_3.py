"""Nano Banana 3 on the migrated host: upstream wire ``BELUGA_THINKING_MED`` (#1772-era).

The fork originally modelled NB3 as an unmeasured ``NANO_BANANA_3`` token; upstream
measured the real token, so these pins now assert the upstream enum, matcher and
whole-token body check (``BELUGA`` for nano2 must never satisfy an NB3 request).
"""

from __future__ import annotations

from gflow_cli.api.image import Model
from gflow_cli.api.transports._mc_common import IMAGE_MODEL_MENU_MATCHERS, _body_carries_model


def test_menu_matcher_picks_only_nano_banana_3() -> None:
    matcher = IMAGE_MODEL_MENU_MATCHERS[Model.BELUGA_THINKING_MED]
    menu = ["🍌 Nano Banana 2 Lite", "🍌 Nano Banana 2.1", "🍌 Nano Banana 3"]
    assert [m for m in menu if matcher.matches(m)] == ["🍌 Nano Banana 3"]


def test_nano_banana_2_matcher_does_not_take_3() -> None:
    assert not IMAGE_MODEL_MENU_MATCHERS[Model.NARWHAL].matches("Nano Banana 3")


def test_cli_aliases() -> None:
    for alias in ("nano3", "nano-banana-3", "NanoBanana3"):
        assert Model.from_cli(alias) is Model.BELUGA_THINKING_MED


def test_body_with_an_older_model_token_is_refused() -> None:
    assert not _body_carries_model(
        '{"imageModelName":"BELUGA"}', None, Model.BELUGA_THINKING_MED
    )
    assert not _body_carries_model(
        '{"imageModelName":"GEM_PIX_2"}', None, Model.BELUGA_THINKING_MED
    )


def test_body_with_the_nb3_token_is_accepted() -> None:
    assert _body_carries_model(
        '{"imageModelName":"BELUGA_THINKING_MED"}', None, Model.BELUGA_THINKING_MED
    )


def test_parsed_body_models_must_all_be_the_requested_one() -> None:
    assert _body_carries_model(
        "", (set(), set(), ["BELUGA_THINKING_MED"]), Model.BELUGA_THINKING_MED
    )
    assert not _body_carries_model("", (set(), set(), ["BELUGA"]), Model.BELUGA_THINKING_MED)


def test_measured_models_still_need_their_own_token() -> None:
    assert _body_carries_model('{"imageModelName":"BELUGA"}', None, Model.NARWHAL)
    assert not _body_carries_model('{"imageModelName":"BELUGA_THINKING_MED"}', None, Model.NARWHAL)
