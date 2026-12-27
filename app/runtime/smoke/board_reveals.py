"""Board-reveal detection helpers for smoke parsing"""

from __future__ import annotations

import numpy as np

from app.core.models import BoardCell, BoardState, CardColor
from app.parsers.banner import _last_clue_event
from app.parsers.gamelog import ClueEvent, GuessEvent
from app.infra.roi_config import ROIConfig, crop_roi
from app.runtime.smoke.board_reveal_stats import (
    capture_board_reveal_baseline,
    cell_color_statistics as _cell_color_statistics,
    detect_hsv,
    detect_revealed_card_color as _detect_revealed_card_color,
    sample_board_cell_surface as _sample_board_cell_surface,
    score_board_reveal_candidate as _score_board_reveal_candidate,
)

PendingRevealState = dict[tuple[int, int], tuple[CardColor, int]]


def _capture_board_reveal_baseline(
    frame: np.ndarray,
    roi_config: ROIConfig,
    board_state: BoardState,
) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    return capture_board_reveal_baseline(frame, roi_config, board_state)


def _sync_board_reveals_from_history(
    *,
    previous_reveals: dict[tuple[int, int], CardColor | None],
    pending_reveals: PendingRevealState,
    board_state: BoardState,
    history: list[ClueEvent | GuessEvent],
) -> tuple[dict[tuple[int, int], CardColor | None], PendingRevealState]:
    word_to_key = {
        cell.word: (cell.row, cell.col)
        for cell in board_state.cells
    }
    synced_reveals = dict(previous_reveals)
    synced_pending = dict(pending_reveals)
    for event in history:
        if not isinstance(event, GuessEvent):
            continue
        key = word_to_key.get(event.word)
        if key is None:
            continue
        synced_reveals[key] = event.card_color
        if event.card_color is not CardColor.NEUTRAL:
            synced_pending.pop(key, None)
    return synced_reveals, synced_pending


def _detect_board_reveal_guess_events(
    frame: np.ndarray,
    *,
    roi_config: ROIConfig,
    board_state: BoardState,
    baseline: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    previous_reveals: dict[tuple[int, int], CardColor | None],
    pending_reveals: PendingRevealState,
    history: list[ClueEvent | GuessEvent],
    timestamp_sec: float,
    allow_board_reveal_scan: bool,
    minimum_confirmations: int = 2,
    minimum_black_confirmations: int = 3,
    minimum_neutral_confirmations: int = 3,
    minimum_neutral_confidence: float = 0.7,
    maximum_new_reveals_per_frame: int = 3,
) -> tuple[list[GuessEvent], dict[tuple[int, int], CardColor | None], PendingRevealState]:
    current_turn = _last_clue_event(history)
    if current_turn is None:
        return [], previous_reveals, {}
    if not allow_board_reveal_scan:
        return [], previous_reveals, {}

    board_frame = crop_roi(frame, roi_config.require("board_region"))
    current_reveals = dict(previous_reveals)
    current_pending = dict(pending_reveals)
    new_events: list[GuessEvent] = []

    for cell in board_state.cells:
        key = (cell.row, cell.col)
        baseline_stats = baseline.get(key)
        if baseline_stats is None:
            continue

        sample = _sample_board_cell_surface(board_frame, cell.box)
        current_color = _detect_revealed_card_color(sample, baseline_stats)
        if current_color is None:
            current_pending.pop(key, None)
            continue
        candidate_confidence = _score_board_reveal_candidate(sample, baseline_stats, current_color)
        previous_color = previous_reveals.get(key)
        if previous_color is not None:
            if previous_color is not CardColor.NEUTRAL or current_color is CardColor.NEUTRAL:
                current_pending.pop(key, None)
                continue

        pending_color, pending_count = current_pending.get(key, (None, 0))
        if pending_color == current_color:
            pending_count += 1
        else:
            pending_count = 1
        current_pending[key] = (current_color, pending_count)
        required_confirmations = minimum_confirmations
        if current_color is CardColor.BLACK:
            required_confirmations = max(required_confirmations, minimum_black_confirmations)
        if current_color is CardColor.NEUTRAL:
            required_confirmations = max(required_confirmations, minimum_neutral_confirmations)
        if pending_count < required_confirmations:
            continue
        if current_color is CardColor.NEUTRAL and candidate_confidence < minimum_neutral_confidence:
            continue

        current_reveals[key] = current_color
        current_pending.pop(key, None)

        new_events.append(
            GuessEvent(
                player_name="unknown",
                word=cell.word,
                card_color=current_color,
                timestamp_sec=timestamp_sec,
                sequence_index=(cell.row * 5) + cell.col,
                confidence=candidate_confidence,
            )
        )

    if len(new_events) > maximum_new_reveals_per_frame:
        return [], previous_reveals, {}

    return new_events, current_reveals, current_pending


def _detect_board_reveal_guess_candidates(
    frame: np.ndarray,
    *,
    roi_config: ROIConfig,
    board_state: BoardState,
    baseline: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    previous_reveals: dict[tuple[int, int], CardColor | None],
    history: list[ClueEvent | GuessEvent],
    timestamp_sec: float,
    unresolved_keys: set[tuple[int, int]] | None = None,
) -> dict[tuple[int, int], GuessEvent]:
    current_turn = _last_clue_event(history)
    if current_turn is None:
        return {}

    board_frame = crop_roi(frame, roi_config.require("board_region"))
    candidates: dict[tuple[int, int], GuessEvent] = {}

    for cell in board_state.cells:
        key = (cell.row, cell.col)
        if unresolved_keys is not None and key not in unresolved_keys:
            continue
        if previous_reveals.get(key) is not None and (unresolved_keys is None or key not in unresolved_keys):
            continue

        baseline_stats = baseline.get(key)
        if baseline_stats is None:
            continue

        sample = _sample_board_cell_surface(board_frame, cell.box)
        current_color = _detect_revealed_card_color(sample, baseline_stats)
        if current_color is None:
            continue

        candidates[key] = GuessEvent(
            player_name="unknown",
            word=cell.word,
            card_color=current_color,
            timestamp_sec=timestamp_sec,
            sequence_index=(cell.row * 5) + cell.col,
            confidence=_score_board_reveal_candidate(sample, baseline_stats, current_color),
        )

    return candidates
