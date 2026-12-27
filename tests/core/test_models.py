from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from app.core.models import CardColor, GuessRecord, GuessResult, GameRecord, VodMeta


def test_typed_models_validate_core_constraints() -> None:
    VodMeta(
        vod_id="vod-001",
        streamer_login="tiewhy",
        created_at=datetime.now(timezone.utc),
        title="Test VOD",
        url="https://twitch.tv/videos/1",
        duration_seconds=3600,
    )

    with pytest.raises(ValidationError):
        GameRecord(
            vod_id="vod-001",
            game_index=0,
            start_sec=0,
            end_sec=10,
            parse_confidence=1.5,
        )


def test_guess_record_can_expose_selector_attribution_fields() -> None:
    guess = GuessRecord(
        player_name="unknown",
        word="LEPRECHAUN",
        card_color=CardColor.BLUE,
        result=GuessResult.CORRECT,
        timestamp_sec=278.0,
        confidence=0.9,
        selector_name="ty",
        selector_source="selector_crop",
        selector_confidence=0.87,
    )

    payload = guess.model_dump(mode="json")

    assert payload["selector_name"] == "ty"
    assert payload["selector_source"] == "selector_crop"
    assert payload["selector_confidence"] == 0.87
