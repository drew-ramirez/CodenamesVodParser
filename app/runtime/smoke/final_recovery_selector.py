"""Pure helpers for endgame final-recovery vote selection."""

from __future__ import annotations

from collections import defaultdict
from typing import cast

from app.core.models import CardColor, TeamColor
from app.parsers.gamelog import GuessEvent

RECENT_PREFERRED_WINDOW_SEC = 1.5


def _preferred_card_color(team_color: TeamColor | None) -> CardColor | None:
    if team_color is TeamColor.BLUE:
        return CardColor.BLUE
    if team_color is TeamColor.RED:
        return CardColor.RED
    return None


def _weighted_vote(event: GuessEvent, source: str) -> float:
    weight = float(event.confidence)
    if source == "visible_log":
        weight *= 1.15
    if event.card_color is CardColor.NEUTRAL:
        weight *= 0.7
    return weight


def record_final_recovery_vote(
    vote_state: dict[tuple[int, int], dict[str, object]],
    *,
    key: tuple[int, int],
    event: GuessEvent,
    source: str,
) -> None:
    entry = vote_state.setdefault(
        key,
        {
            "event": event,
            "key": key,
            "word": event.word,
            "seen_count": 0,
            "color_weights": defaultdict(float),
            "color_counts": defaultdict(int),
            "best_events": {},
            "latest_events": {},
            "source_counts": defaultdict(int),
            "latest_timestamp": event.timestamp_sec,
            "first_timestamp": event.timestamp_sec,
            "vote_records_by_color": defaultdict(list),
        },
    )
    weight = _weighted_vote(event, source)

    color_weights: defaultdict[CardColor, float] = entry["color_weights"]  # type: ignore[assignment]
    color_counts: defaultdict[CardColor, int] = entry["color_counts"]  # type: ignore[assignment]
    best_events: dict[CardColor, GuessEvent] = entry["best_events"]  # type: ignore[assignment]
    latest_events: dict[CardColor, GuessEvent] = entry["latest_events"]  # type: ignore[assignment]
    source_counts: defaultdict[str, int] = entry["source_counts"]  # type: ignore[assignment]
    vote_records_by_color: defaultdict[CardColor, list[dict[str, object]]] = entry["vote_records_by_color"]  # type: ignore[assignment]

    entry["seen_count"] = int(entry["seen_count"]) + 1
    entry["latest_timestamp"] = max(float(entry["latest_timestamp"]), event.timestamp_sec)
    entry["first_timestamp"] = min(float(entry["first_timestamp"]), event.timestamp_sec)
    color_weights[event.card_color] += weight
    color_counts[event.card_color] += 1
    source_counts[source] += 1
    vote_records_by_color[event.card_color].append(
        {
            "timestamp_sec": event.timestamp_sec,
            "weight": weight,
            "confidence": float(event.confidence),
            "source": source,
        }
    )

    existing_best = best_events.get(event.card_color)
    if existing_best is None or event.confidence >= existing_best.confidence:
        best_events[event.card_color] = event
    existing_latest = latest_events.get(event.card_color)
    if existing_latest is None or event.timestamp_sec >= existing_latest.timestamp_sec:
        latest_events[event.card_color] = event
    if event.confidence >= cast(GuessEvent, entry["event"]).confidence:
        entry["event"] = event


def _recent_vote_stats(
    vote_records: list[dict[str, object]],
    *,
    latest_timestamp: float,
    window_sec: float = RECENT_PREFERRED_WINDOW_SEC,
) -> dict[str, float | int | None]:
    recent_records = [
        record
        for record in vote_records
        if float(record["timestamp_sec"]) >= latest_timestamp - window_sec
    ]
    if not recent_records:
        return {
            "weight": 0.0,
            "count": 0,
            "best_confidence": 0.0,
            "latest_timestamp": None,
        }
    return {
        "weight": float(sum(float(record["weight"]) for record in recent_records)),
        "count": len(recent_records),
        "best_confidence": max(float(record["confidence"]) for record in recent_records),
        "latest_timestamp": max(float(record["timestamp_sec"]) for record in recent_records),
    }


def _build_final_recovery_candidate(
    entry: dict[str, object],
    *,
    preferred_team_color: TeamColor | None,
) -> dict[str, object] | None:
    preferred_card_color = _preferred_card_color(preferred_team_color)
    color_weights: defaultdict[CardColor, float] = entry["color_weights"]  # type: ignore[assignment]
    color_counts: defaultdict[CardColor, int] = entry["color_counts"]  # type: ignore[assignment]
    best_events: dict[CardColor, GuessEvent] = entry["best_events"]  # type: ignore[assignment]
    latest_events: dict[CardColor, GuessEvent] = entry["latest_events"]  # type: ignore[assignment]
    source_counts: defaultdict[str, int] = entry["source_counts"]  # type: ignore[assignment]
    vote_records_by_color: defaultdict[CardColor, list[dict[str, object]]] = entry["vote_records_by_color"]  # type: ignore[assignment]
    latest_timestamp = float(entry["latest_timestamp"])
    first_timestamp = float(entry["first_timestamp"])

    best_color = max(
        color_weights,
        key=lambda color: (
            color_weights[color],
            color_counts[color],
            latest_events.get(color).timestamp_sec if latest_events.get(color) is not None else 0.0,
        ),
        default=None,
    )
    if best_color is None:
        return None

    selected_color = best_color
    late_flip_to_preferred_team = False
    preferred_total_weight = 0.0
    preferred_total_count = 0
    preferred_latest_timestamp: float | None = None
    preferred_best_confidence = 0.0
    late_preferred_weight = 0.0
    late_preferred_count = 0
    late_preferred_best_confidence = 0.0
    late_preferred_latest_timestamp: float | None = None
    late_neutral_weight = 0.0
    late_neutral_count = 0
    late_neutral_best_confidence = 0.0
    late_neutral_latest_timestamp: float | None = None

    if preferred_card_color is not None:
        preferred_total_weight = float(color_weights.get(preferred_card_color, 0.0))
        preferred_total_count = int(color_counts.get(preferred_card_color, 0))
        preferred_best_confidence = float(
            best_events.get(preferred_card_color).confidence
            if best_events.get(preferred_card_color) is not None
            else 0.0
        )
        preferred_latest_timestamp = (
            float(latest_events[preferred_card_color].timestamp_sec)
            if preferred_card_color in latest_events
            else None
        )
        late_preferred = _recent_vote_stats(
            vote_records_by_color.get(preferred_card_color, []),
            latest_timestamp=latest_timestamp,
        )
        late_neutral = _recent_vote_stats(
            vote_records_by_color.get(CardColor.NEUTRAL, []),
            latest_timestamp=latest_timestamp,
        )
        late_preferred_weight = float(late_preferred["weight"] or 0.0)
        late_preferred_count = int(late_preferred["count"] or 0)
        late_preferred_best_confidence = float(late_preferred["best_confidence"] or 0.0)
        late_preferred_latest_timestamp = cast(float | None, late_preferred["latest_timestamp"])
        late_neutral_weight = float(late_neutral["weight"] or 0.0)
        late_neutral_count = int(late_neutral["count"] or 0)
        late_neutral_best_confidence = float(late_neutral["best_confidence"] or 0.0)
        late_neutral_latest_timestamp = cast(float | None, late_neutral["latest_timestamp"])

        neutral_total_weight = float(color_weights.get(CardColor.NEUTRAL, 0.0))
        neutral_best_confidence = float(
            best_events.get(CardColor.NEUTRAL).confidence
            if best_events.get(CardColor.NEUTRAL) is not None
            else 0.0
        )
        neutral_latest_timestamp = (
            float(latest_events[CardColor.NEUTRAL].timestamp_sec)
            if CardColor.NEUTRAL in latest_events
            else None
        )

        if (
            best_color is CardColor.NEUTRAL
            and preferred_total_count >= 2
            and preferred_total_weight >= max(0.72, neutral_total_weight * 0.9)
        ):
            selected_color = preferred_card_color
        elif (
            best_color is CardColor.NEUTRAL
            and late_preferred_count >= 2
            and late_preferred_latest_timestamp is not None
            and late_preferred_latest_timestamp >= latest_timestamp - RECENT_PREFERRED_WINDOW_SEC
            and (
                neutral_latest_timestamp is None
                or late_preferred_latest_timestamp > neutral_latest_timestamp
            )
            and late_preferred_best_confidence >= max(0.82, neutral_best_confidence + 0.08)
            and late_preferred_weight >= max(1.5, late_neutral_weight + 0.25)
        ):
            selected_color = preferred_card_color
            late_flip_to_preferred_team = True

    best_event = best_events.get(selected_color)
    latest_selected_event = latest_events.get(selected_color)
    if best_event is None or latest_selected_event is None:
        return None

    selected_weight = float(color_weights[selected_color])
    selected_count = int(color_counts[selected_color])
    visible_support = int(source_counts.get("visible_log", 0))
    if selected_count <= 0:
        return None
    if selected_weight < 0.55 and visible_support == 0 and late_preferred_count < 2:
        return None

    selected_confidence = min(
        0.97,
        max(best_event.confidence, late_preferred_best_confidence)
        + max(0.0, (selected_count - 1) * 0.05),
    )
    rank_score = selected_weight + (selected_count * 0.12)
    if preferred_card_color is not None and selected_color is preferred_card_color:
        rank_score += 4.0
        rank_score += late_preferred_weight * 0.45
        rank_score += late_preferred_count * 0.08
        if late_preferred_latest_timestamp is not None:
            rank_score += 0.35
    elif selected_color is CardColor.BLACK:
        rank_score -= 0.5

    selected_event = latest_selected_event.model_copy(
        update={
            "card_color": selected_color,
            "confidence": selected_confidence,
        }
    )
    timestamps_seen = sorted(
        round(float(record["timestamp_sec"]), 3)
        for records in vote_records_by_color.values()
        for record in records
    )

    return {
        "key": entry.get("key"),
        "word": entry.get("word") or selected_event.word,
        "timestamps_seen": timestamps_seen,
        "selected_color": selected_color.value,
        "selected_weight": round(selected_weight, 4),
        "selected_count": selected_count,
        "selected_confidence": round(selected_confidence, 4),
        "selected_timestamp": round(float(selected_event.timestamp_sec), 3),
        "selected_event": selected_event,
        "rank_score": round(rank_score, 4),
        "first_seen_timestamp_sec": round(first_timestamp, 3),
        "latest_timestamp_sec": round(latest_timestamp, 3),
        "preferred_total_weight": round(preferred_total_weight, 4),
        "preferred_total_count": preferred_total_count,
        "preferred_best_confidence": round(preferred_best_confidence, 4),
        "preferred_latest_timestamp": None if preferred_latest_timestamp is None else round(preferred_latest_timestamp, 3),
        "late_preferred_weight": round(late_preferred_weight, 4),
        "late_preferred_count": late_preferred_count,
        "late_preferred_best_confidence": round(late_preferred_best_confidence, 4),
        "late_preferred_latest_timestamp": None if late_preferred_latest_timestamp is None else round(late_preferred_latest_timestamp, 3),
        "late_neutral_weight": round(late_neutral_weight, 4),
        "late_neutral_count": late_neutral_count,
        "late_neutral_best_confidence": round(late_neutral_best_confidence, 4),
        "late_neutral_latest_timestamp": None if late_neutral_latest_timestamp is None else round(late_neutral_latest_timestamp, 3),
        "late_flip_to_preferred_team": late_flip_to_preferred_team,
        "source_counts": dict(source_counts),
        "color_weights": {
            color.value: round(weight, 4)
            for color, weight in color_weights.items()
        },
        "color_counts": {
            color.value: count
            for color, count in color_counts.items()
        },
        "timestamps_by_color": {
            color.value: [
                round(float(record["timestamp_sec"]), 3)
                for record in vote_records_by_color.get(color, [])
            ]
            for color in vote_records_by_color
        },
        "best_confidences_by_color": {
            color.value: round(best_events[color].confidence, 4)
            for color in best_events
        },
        "latest_timestamps_by_color": {
            color.value: round(latest_events[color].timestamp_sec, 3)
            for color in latest_events
        },
    }


def summarize_final_recovery_vote_state(
    vote_state: dict[tuple[int, int], dict[str, object]],
    *,
    preferred_team_color: TeamColor | None = None,
) -> list[dict[str, object]]:
    candidates = [
        candidate
        for candidate in (
            _build_final_recovery_candidate(entry, preferred_team_color=preferred_team_color)
            for entry in vote_state.values()
        )
        if candidate is not None
    ]
    return sorted(
        candidates,
        key=lambda item: (
            float(item["rank_score"]),
            int(item["late_preferred_count"]),
            float(item["selected_weight"]),
            str(item["word"]),
        ),
        reverse=True,
    )


def finalize_final_recovery_votes(
    vote_state: dict[tuple[int, int], dict[str, object]],
    *,
    target_count: int,
    preferred_team_color: TeamColor | None = None,
) -> list[GuessEvent]:
    if target_count <= 0:
        return []

    preferred_card_color = _preferred_card_color(preferred_team_color)
    candidates = summarize_final_recovery_vote_state(
        vote_state,
        preferred_team_color=preferred_team_color,
    )

    if preferred_card_color is not None:
        preferred_candidates = [
            candidate
            for candidate in candidates
            if candidate["selected_color"] == preferred_card_color.value
        ]
        other_candidates = [
            candidate
            for candidate in candidates
            if candidate["selected_color"] != preferred_card_color.value
        ]
        preferred_candidates.sort(
            key=lambda item: (
                float(item["late_preferred_weight"]),
                int(item["late_preferred_count"]),
                float(item["rank_score"]),
                float(item["selected_weight"]),
                float(item["selected_timestamp"]),
            ),
            reverse=True,
        )
        other_candidates.sort(
            key=lambda item: (
                float(item["rank_score"]),
                float(item["selected_weight"]),
                int(item["selected_count"]),
                float(item["selected_timestamp"]),
            ),
            reverse=True,
        )
        ordered_candidates = preferred_candidates + other_candidates
    else:
        ordered_candidates = sorted(
            candidates,
            key=lambda item: (
                float(item["rank_score"]),
                float(item["selected_weight"]),
                int(item["selected_count"]),
                float(item["selected_timestamp"]),
            ),
            reverse=True,
        )

    selected_events = [
        cast(GuessEvent, candidate["selected_event"])
        for candidate in ordered_candidates[:target_count]
    ]
    return sorted(selected_events, key=lambda event: (event.timestamp_sec, event.sequence_index))
