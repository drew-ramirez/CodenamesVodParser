"""Runtime loop for the bounded smoke parser"""

from __future__ import annotations

from collections import defaultdict
from hashlib import blake2s
from pathlib import Path
from typing import Callable, Literal, cast

import numpy as np
from PIL import Image

from app.core.models import BoardCell, CardColor, GameRecord, PlayerRosterEntry, ReviewEntityType, TeamColor, WinReason
from app.infra.roi_config import ROIConfig, crop_roi
from app.infra.vod_source import VodSource
from app.parsers.banner import (
    _build_banner_clue_event,
    _focus_visible_events_on_latest_turn,
    _parse_center_clue_banner,
    _refine_visible_events_from_banner,
)
from app.parsers.board import parse_board_words
from app.parsers.gamelog import ClueEvent, GuessEvent, log_has_changed, parse_game_log
from app.parsers.roster import parse_rosters
from app.reconstruction.game_reconstruction import build_game_record, reconstruct_game
from app.reconstruction.workflows.seeded.shared import _build_seeded_board_state
from app.review.queue import materialize_review_items
from app.runtime.smoke.board_reveals import (
    _capture_board_reveal_baseline,
    _detect_board_reveal_guess_candidates,
    _detect_board_reveal_guess_events,
    _sync_board_reveals_from_history,
)
from app.runtime.smoke.final_recovery_selector import (
    finalize_final_recovery_votes as _shared_finalize_final_recovery_votes,
    record_final_recovery_vote as _shared_record_final_recovery_vote,
)
from app.runtime.smoke.observations import (
    _board_is_usable,
    _board_quality,
    _board_signature,
    _materialize_board_observations,
    _materialize_roster_observations,
    _observe_board_state,
    _observe_roster,
    _roster_is_usable,
    _roster_quality,
    _roster_signature,
)
from app.runtime.smoke.runtime_models import (
    ActiveClueWindow,
    BannerObservation,
    CounterRuntimeState,
    FrameObservations,
    ParseGoal,
    RecentlyClosedClue,
    SmokeChangeEvent,
    SmokeParseResult,
    SmokeRuntimeState,
)
from app.vision.debug.debug_visuals import ROIProbeArtifacts, save_annotated_log_event_snapshot, save_roi_probe
from app.vision.array_utils import normalize_image_array
from app.vision.detection.frame_detectors import (
    CounterObservation,
    has_play_next_game,
    is_setup_screen_text,
    is_winner_banner_text,
    parse_counter_observation,
    parse_game_counter_observations as _parse_game_counter_observations,
    parse_game_counters as _parse_game_counters,
    parse_top_banner_text,
)
from app.vision.ocr.preprocessing import OCRBackend
from app.vision.ocr.cache import FrameScopedOCRCache, OCRRuntimeMetrics, SharedOCRCache

from .clue_window import (
    _active_window_attached_guesses,
    _active_window_has_unresolved_guesses,
    _active_window_recovery_target_count,
    _banner_supports_active_window_strict,
    _classify_frame_phase,
    _close_active_clue_window_from_new_events,
    _clear_stale_pending_clue,
    _observe_clue_candidate,
    _observe_pending_assassin_guess,
    _phase_allows_board_reveal_scan,
    _phase_allows_new_clue_commit,
    _split_visible_clue_and_trailing_events,
    _update_active_clue_window,
    _visible_clue_requires_pending_promotion,
    _visible_clue_matches_banner,
)
from .history_merge import (
    _append_new_visible_events,
    _clue_events_equivalent,
    _find_matching_clue_index_anywhere,
    _is_stale_banner_residue,
    _should_replace_locked_board_state,
)
from .visible_log import (
    _commit_visible_log_events,
    _filter_visible_log_events_for_runtime,
    _should_probe_visible_log_from_state,
)

parse_game_counter_observations = _parse_game_counter_observations
parse_game_counters = _parse_game_counters


def smoke_parse_game_cycle(
    *,
    vod_source: VodSource,
    vod_url: str,
    start_sec: float,
    duration_sec: float,
    fps: float | None = None,
    chunk_duration_sec: float = 120.0,
    idle_fps: float = 1.0,
    active_fps: float = 2.0,
    active_window_sec: float = 12.0,
    roi_config: ROIConfig,
    ocr_backend: OCRBackend,
    vod_id: str = "smoke",
    game_index: int = 0,
    snapshot_dir: str | Path | None = None,
    progress_callback: Callable[[str], None] | None = None,
    checkpoint_callback: Callable[[SmokeParseResult], None] | None = None,
    checkpoint_interval_sec: float = 30.0,
    seeded_roster: list[PlayerRosterEntry] | None = None,
    seeded_board_words: list[str] | None = None,
    seeded_history: list[ClueEvent | GuessEvent] | None = None,
    debug_mode: Literal["full", "lean", "off"] = "full",
    visible_log_mode: Literal["semantic_fast", "full"] = "semantic_fast",
    parse_goal: ParseGoal = "stats",
) -> SmokeParseResult:
    """Parse one real VOD game cycle from a bounded window until a stop condition is met"""

    if chunk_duration_sec <= 0:
        raise ValueError("chunk_duration_sec must be > 0")
    if fps is not None and fps <= 0:
        raise ValueError("fps must be > 0")
    if idle_fps <= 0 or active_fps <= 0:
        raise ValueError("idle_fps and active_fps must be > 0")
    if active_window_sec <= 0:
        raise ValueError("active_window_sec must be > 0")
    if checkpoint_interval_sec <= 0:
        raise ValueError("checkpoint_interval_sec must be > 0")
    if seeded_board_words is not None and len(seeded_board_words) != 25:
        raise ValueError("seeded_board_words must contain exactly 25 entries")
    if debug_mode not in {"full", "lean", "off"}:
        raise ValueError("debug_mode must be one of: full, lean, off")
    if visible_log_mode not in {"semantic_fast", "full"}:
        raise ValueError("visible_log_mode must be one of: semantic_fast, full")
    if parse_goal not in {"stats", "track_record"}:
        raise ValueError("parse_goal must be one of: stats, track_record")

    candidate_roster: list[PlayerRosterEntry] = list(seeded_roster or [])
    candidate_board_state = None
    roster: list[PlayerRosterEntry] | None = list(seeded_roster) if seeded_roster else None
    board_state = None
    roster_observations: dict[tuple[str, str, str], dict[str, tuple[int, int, PlayerRosterEntry]]] = {}
    board_observations: dict[tuple[int, int], dict[str, tuple[int, int, BoardCell]]] = {}
    game_start_sec: float | None = None
    runtime_state = SmokeRuntimeState()
    if seeded_history:
        _prime_runtime_state_from_seeded_history(runtime_state, seeded_history)
    change_events: list[SmokeChangeEvent] = []
    board_reveal_baseline: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] | None = None
    previous_board_reveals: dict[tuple[int, int], CardColor | None] = {}
    pending_board_reveals: dict[tuple[int, int], tuple[CardColor, int]] = {}
    stop_reason: Literal["counter_zero", "assassin", "play_next", "winner_banner", "window_exhausted"] = "window_exhausted"
    stop_sec = start_sec
    active_until_sec = start_sec
    ocr_metrics = OCRRuntimeMetrics()
    shared_ocr_cache = SharedOCRCache(max_entries=2048)
    last_checkpoint_sec: float | None = None
    last_top_banner_frame: np.ndarray | None = None
    last_top_banner_text: str = ""
    last_top_banner_ts: float | None = None
    last_clue_banner_frame: np.ndarray | None = None
    last_clue_banner_text: str | None = None
    last_clue_banner_count: str | None = None
    last_clue_banner_ts: float | None = None
    last_play_next_frame: np.ndarray | None = None
    last_play_next_visible = False
    last_play_next_ts: float | None = None

    snapshots_path: Path | None = None
    first_frame_snapshot_path: str | None = None
    first_preready_snapshot_path: str | None = None
    roi_probe_artifacts = ROIProbeArtifacts(overlay_path=None, crop_paths={})
    start_snapshot_path: str | None = None
    if snapshot_dir is not None and debug_mode != "off":
        snapshots_path = Path(snapshot_dir)
        snapshots_path.mkdir(parents=True, exist_ok=True)

    requested_end_sec = start_sec + duration_sec
    window_start_sec = start_sec
    should_stop = False
    log_roi = roi_config.require("game_log_region")

    while window_start_sec < requested_end_sec and not should_stop:
        window_duration = min(chunk_duration_sec, requested_end_sec - window_start_sec)
        yielded_any_frames = False
        current_fps = fps if fps is not None else (active_fps if window_start_sec < active_until_sec else idle_fps)
        _emit_progress(
            progress_callback,
            f"[chunk] {window_start_sec:.3f}s -> {window_start_sec + window_duration:.3f}s @ {current_fps:.3f}fps",
        )

        for sample in vod_source.iter_window_frames(vod_url, window_start_sec, window_duration, current_fps):
            yielded_any_frames = True
            frame = sample.frame_bgr
            ocr_metrics.frames += 1
            frame_ocr_backend = FrameScopedOCRCache(
                ocr_backend,
                metrics=ocr_metrics,
                frame_token=f"{sample.timestamp_sec:.6f}",
                shared_cache=shared_ocr_cache,
            )
            stop_sec = sample.timestamp_sec
            if parse_goal == "stats" and board_state is None and seeded_board_words is not None:
                board_state = _build_seeded_board_state(frame, roi_config, seeded_board_words)
                candidate_board_state = board_state
                runtime_state.board_locked = True
                runtime_state.board_lock_timestamp = sample.timestamp_sec
                _emit_progress(
                    progress_callback,
                    f"[game] board seeded at {sample.timestamp_sec:.3f}s (quality={_board_quality(board_state)})",
                )
            if seeded_history and sample.timestamp_sec == start_sec:
                _emit_progress(
                    progress_callback,
                    f"[game] history seeded with {len(seeded_history)} event(s)",
                )
            if (
                snapshots_path is not None
                and first_preready_snapshot_path is None
                and (roster is None or (parse_goal == "stats" and board_state is None))
            ):
                first_preready_snapshot_path = str(
                    _save_snapshot(
                        frame,
                        snapshots_path,
                        timestamp_sec=sample.timestamp_sec,
                        label="preready",
                    )
                )
            if snapshots_path is not None and first_frame_snapshot_path is None:
                first_frame_snapshot_path = str(
                    _save_snapshot(
                        frame,
                        snapshots_path,
                        timestamp_sec=sample.timestamp_sec,
                        label="first",
                    )
                )
                if debug_mode == "full":
                    roi_probe_artifacts = save_roi_probe(
                        frame,
                        roi_config,
                        frame_ocr_backend,
                        snapshots_path,
                        timestamp_sec=sample.timestamp_sec,
                    )
            _emit_progress(progress_callback, f"[frame] {sample.timestamp_sec:.3f}s")
            top_banner_frame = crop_roi(frame, roi_config.require("top_banner_region"))
            if last_top_banner_text and _should_reuse_stable_crop_text(
                previous_frame=last_top_banner_frame,
                current_frame=top_banner_frame,
                previous_ts=last_top_banner_ts,
                timestamp_sec=sample.timestamp_sec,
                max_age_sec=8.0,
                minimum_change_ratio=0.015,
            ):
                top_banner_text = last_top_banner_text
            else:
                top_banner_text = parse_top_banner_text(frame, roi_config, frame_ocr_backend)
                last_top_banner_frame = top_banner_frame
                last_top_banner_text = top_banner_text
                last_top_banner_ts = sample.timestamp_sec
            setup_visible = is_setup_screen_text(top_banner_text)
            winner_visible = is_winner_banner_text(top_banner_text)
            if parse_game_counters is not _parse_game_counters:
                left_counter_value, right_counter_value = parse_game_counters(frame, roi_config, frame_ocr_backend)
                left_counter_observation = CounterObservation(
                    value=left_counter_value,
                    confidence=1.0 if left_counter_value is not None else 0.0,
                    raw_text="" if left_counter_value is None else str(left_counter_value),
                    variant_name="patched",
                    score=0.0,
                )
                right_counter_observation = CounterObservation(
                    value=right_counter_value,
                    confidence=1.0 if right_counter_value is not None else 0.0,
                    raw_text="" if right_counter_value is None else str(right_counter_value),
                    variant_name="patched",
                    score=0.0,
                )
            elif parse_game_counter_observations is not _parse_game_counter_observations:
                ocr_metrics.counter_observation_calls += 2
                left_counter_observation, right_counter_observation = parse_game_counter_observations(
                    frame,
                    roi_config,
                    frame_ocr_backend,
                )
            else:
                left_counter_observation = _parse_counter_observation_with_throttle(
                    frame,
                    roi_config=roi_config,
                    counter_state=runtime_state.left_counter_state,
                    ocr_backend=frame_ocr_backend,
                    hint="left_counter",
                    roi_name="left_counter_region",
                    timestamp_sec=sample.timestamp_sec,
                    force_ocr=winner_visible,
                    ocr_metrics=ocr_metrics,
                )
                right_counter_observation = _parse_counter_observation_with_throttle(
                    frame,
                    roi_config=roi_config,
                    counter_state=runtime_state.right_counter_state,
                    ocr_backend=frame_ocr_backend,
                    hint="right_counter",
                    roi_name="right_counter_region",
                    timestamp_sec=sample.timestamp_sec,
                    force_ocr=winner_visible,
                    ocr_metrics=ocr_metrics,
                )
            left_counter = _update_counter_runtime_state(
                runtime_state.left_counter_state,
                left_counter_observation,
                supporting_end_signal=winner_visible,
            )
            right_counter = _update_counter_runtime_state(
                runtime_state.right_counter_state,
                right_counter_observation,
                supporting_end_signal=winner_visible,
            )
            runtime_state.last_left_counter = left_counter
            runtime_state.last_right_counter = right_counter

            should_parse_roster = seeded_roster is None and not (
                parse_goal == "track_record" and roster is not None
            )
            parsed_roster = (
                parse_rosters(frame, roi_config, frame_ocr_backend) if should_parse_roster else []
            )
            if parsed_roster:
                _observe_roster(roster_observations, parsed_roster)
                voted_roster = _materialize_roster_observations(roster_observations)
                if _roster_quality(voted_roster) > _roster_quality(candidate_roster):
                    candidate_roster = voted_roster
                if (
                    roster is not None
                    and _roster_signature(voted_roster) != _roster_signature(roster)
                    and _roster_quality(voted_roster) >= _roster_quality(roster)
                ):
                    roster = voted_roster
                    _emit_progress(
                        progress_callback,
                        f"[game] roster improved at {sample.timestamp_sec:.3f}s (quality={_roster_quality(roster)})",
                    )

            current_board_state = None
            if parse_goal == "stats" and seeded_board_words is None and not setup_visible:
                current_board_state = parse_board_words(frame, roi_config, frame_ocr_backend)
                if current_board_state is not None:
                    _observe_board_state(board_observations, current_board_state)
                    voted_board_state = _materialize_board_observations(board_observations)
                    if _board_quality(voted_board_state) > _board_quality(candidate_board_state):
                        candidate_board_state = voted_board_state
                    if (
                        board_state is not None
                        and _board_signature(voted_board_state) != _board_signature(board_state)
                        and _should_replace_locked_board_state(
                            current_board_state=board_state,
                            candidate_board_state=voted_board_state,
                            board_locked=runtime_state.board_locked,
                        )
                    ):
                        board_state = voted_board_state
                        _emit_progress(
                            progress_callback,
                            f"[game] board improved at {sample.timestamp_sec:.3f}s (quality={_board_quality(board_state)})",
                        )

            if roster is None and not setup_visible:
                locked_roster = (
                    parsed_roster if _roster_quality(parsed_roster) >= _roster_quality(candidate_roster) else candidate_roster
                )
                if _roster_is_usable(locked_roster):
                    roster = list(locked_roster)
                    _emit_progress(
                        progress_callback,
                        f"[game] roster locked at {sample.timestamp_sec:.3f}s (quality={_roster_quality(roster)})",
                    )

            if parse_goal == "stats" and board_state is None and not setup_visible:
                locked_board_state = (
                    current_board_state if _board_quality(current_board_state) >= _board_quality(candidate_board_state) else candidate_board_state
                )
                if _board_is_usable(locked_board_state):
                    board_state = locked_board_state
                    runtime_state.board_locked = True
                    runtime_state.board_lock_timestamp = sample.timestamp_sec
                    _emit_progress(
                        progress_callback,
                        f"[game] board locked at {sample.timestamp_sec:.3f}s (quality={_board_quality(board_state)})",
                    )

            if game_start_sec is None and roster is not None and (parse_goal == "track_record" or board_state is not None):
                game_start_sec = sample.timestamp_sec
                if parse_goal == "stats" and board_reveal_baseline is None:
                    board_reveal_baseline = _capture_board_reveal_baseline(frame, roi_config, board_state)
                    previous_board_reveals = {
                        (cell.row, cell.col): None for cell in board_state.cells
                    }
                    pending_board_reveals = {}
                    runtime_state.visible_log.quiet_log_frame_count = 0
                if snapshots_path is not None and start_snapshot_path is None:
                    start_snapshot_path = str(
                        _save_snapshot(
                            frame,
                            snapshots_path,
                            timestamp_sec=sample.timestamp_sec,
                            label="start",
                        )
                    )
                _emit_progress(
                    progress_callback,
                    f"[game] parser ready at {sample.timestamp_sec:.3f}s",
                )

            if parse_goal == "track_record":
                if runtime_state.left_counter_state.confirmed_zero or runtime_state.right_counter_state.confirmed_zero:
                    stop_reason = "counter_zero"
                    runtime_state.counter_stop_diagnostics.append(
                        _counter_stop_diagnostic(
                            runtime_state,
                            timestamp_sec=sample.timestamp_sec,
                        )
                    )
                    _emit_progress(progress_callback, f"[stop] counter_zero at {sample.timestamp_sec:.3f}s")
                    should_stop = True
                    break
                if winner_visible:
                    stop_reason = "winner_banner"
                    _emit_progress(progress_callback, f"[stop] winner_banner at {sample.timestamp_sec:.3f}s")
                    should_stop = True
                    break
                play_next_frame = crop_roi(frame, roi_config.require("end_banner_region"))
                if _should_reuse_stable_crop_text(
                    previous_frame=last_play_next_frame,
                    current_frame=play_next_frame,
                    previous_ts=last_play_next_ts,
                    timestamp_sec=sample.timestamp_sec,
                    max_age_sec=10.0,
                    minimum_change_ratio=0.02,
                ):
                    play_next_visible = last_play_next_visible
                else:
                    play_next_visible = has_play_next_game(frame, roi_config, frame_ocr_backend)
                    last_play_next_frame = play_next_frame
                    last_play_next_visible = play_next_visible
                    last_play_next_ts = sample.timestamp_sec
                if play_next_visible:
                    stop_reason = "play_next"
                    _emit_progress(progress_callback, f"[stop] play_next at {sample.timestamp_sec:.3f}s")
                    should_stop = True
                    break

                if (
                    checkpoint_callback is not None
                    and (last_checkpoint_sec is None or sample.timestamp_sec - last_checkpoint_sec >= checkpoint_interval_sec)
                ):
                    checkpoint_callback(
                        _build_smoke_parse_result(
                            vod_url=vod_url,
                            start_sec=start_sec,
                            stop_sec=stop_sec,
                            stop_reason=stop_reason,
                            runtime_state=runtime_state,
                            roster=roster,
                            candidate_roster=candidate_roster,
                            board_state=board_state,
                            candidate_board_state=candidate_board_state,
                            change_events=change_events,
                            first_frame_snapshot_path=first_frame_snapshot_path,
                            first_preready_snapshot_path=first_preready_snapshot_path,
                            roi_probe_artifacts=roi_probe_artifacts,
                            start_snapshot_path=start_snapshot_path,
                            ocr_metrics=ocr_metrics,
                            vod_id=vod_id,
                            game_index=game_index,
                            game_start_sec=game_start_sec,
                            seeded_roster=seeded_roster,
                            seeded_board_words=seeded_board_words,
                            seeded_history=seeded_history,
                            parse_goal=parse_goal,
                        )
                    )
                    last_checkpoint_sec = sample.timestamp_sec
                continue

            log_frame = crop_roi(frame, log_roi)
            log_fingerprint = _image_fingerprint(log_frame)
            log_changed = log_has_changed(
                runtime_state.visible_log.previous_log_frame,
                log_frame,
                minimum_change_ratio=0.05,
            )
            runtime_state.visible_log.previous_log_fingerprint = log_fingerprint
            clue_banner_frame = _crop_center_clue_banner(frame, roi_config)
            if _should_reuse_stable_crop_text(
                previous_frame=last_clue_banner_frame,
                current_frame=clue_banner_frame,
                previous_ts=last_clue_banner_ts,
                timestamp_sec=sample.timestamp_sec,
                max_age_sec=4.0,
                minimum_change_ratio=0.012,
            ):
                clue_banner_text = last_clue_banner_text
                clue_banner_count = last_clue_banner_count
            else:
                clue_banner_text, clue_banner_count = _parse_center_clue_banner(
                    frame,
                    roi_config=roi_config,
                    ocr_backend=frame_ocr_backend,
                )
                last_clue_banner_frame = clue_banner_frame
                last_clue_banner_text = clue_banner_text
                last_clue_banner_count = clue_banner_count
                last_clue_banner_ts = sample.timestamp_sec
            banner_observation = BannerObservation(
                timestamp_sec=sample.timestamp_sec,
                top_banner_text=top_banner_text,
                clue_text=clue_banner_text,
                clue_count=clue_banner_count,
            )
            frame_phase = _classify_frame_phase(top_banner_text)
            frame_observations = FrameObservations(
                timestamp_sec=sample.timestamp_sec,
                log_changed=log_changed,
                banner=banner_observation,
                left_counter=runtime_state.last_left_counter,
                right_counter=runtime_state.last_right_counter,
            )

            if roster is None or board_state is None:
                if snapshots_path is not None and first_preready_snapshot_path is None:
                    first_preready_snapshot_path = str(
                        _save_snapshot(
                            frame,
                            snapshots_path,
                            timestamp_sec=sample.timestamp_sec,
                            label="preready",
                        )
                    )
                if log_changed:
                    _emit_progress(
                        progress_callback,
                        f"[log-change] {sample.timestamp_sec:.3f}s before parser ready "
                        f"(roster_q={_roster_quality(roster or candidate_roster)}, "
                        f"board_q={_board_quality(board_state or candidate_board_state)})",
                    )
                runtime_state.visible_log.previous_log_frame = log_frame
                continue

            frame_new_events: list[ClueEvent | GuessEvent] = []
            current_visible_events: list[ClueEvent | GuessEvent] = []
            visible_clue_candidate: ClueEvent | None = None
            if log_changed:
                runtime_state.visible_log.quiet_log_frame_count = 0
            else:
                runtime_state.visible_log.quiet_log_frame_count += 1

            should_parse_visible_log = _should_probe_visible_log_from_state(
                runtime_state,
                log_changed=log_changed,
                banner_observation=banner_observation,
                log_fingerprint=log_fingerprint,
            )
            parse_reason = _visible_log_parse_reason(
                runtime_state,
                should_parse=should_parse_visible_log,
                log_changed=log_changed,
                banner_observation=banner_observation,
                frame_phase=frame_phase,
            )
            if visible_log_mode == "semantic_fast":
                fast_decision = _should_probe_visible_log_semantic_fast(
                    runtime_state,
                    should_parse=should_parse_visible_log,
                    log_changed=log_changed,
                    banner_observation=banner_observation,
                    frame_phase=frame_phase,
                )
                should_parse_visible_log = fast_decision[0]
                parse_reason = fast_decision[1]

            if should_parse_visible_log:
                log_detail_mode: Literal["semantic_fast", "full"] = (
                    "full"
                    if parse_reason in {"pending_clue", "no_active_window", "banner_changed", "spymaster_phase"}
                    else visible_log_mode
                )
                ocr_metrics.visible_log_parses += 1
                ocr_metrics.log_parse_calls += 1
                ocr_metrics.visible_log_parse_reasons[parse_reason] += 1
                if log_changed:
                    _emit_progress(progress_callback, f"[log-change] {sample.timestamp_sec:.3f}s")
                else:
                    _emit_progress(progress_callback, f"[log-reprobe] {sample.timestamp_sec:.3f}s")
                current_visible_events = _parse_game_log_with_detail(
                    frame,
                    roi_config,
                    frame_ocr_backend,
                    roster,
                    board_state,
                    timestamp_sec=sample.timestamp_sec,
                    detail_mode=log_detail_mode,
                )
                current_visible_events = _focus_visible_events_on_latest_turn(
                    current_visible_events,
                    newest_first=False,
                    clue_banner_text=clue_banner_text,
                    clue_banner_count=clue_banner_count,
                )
                current_visible_events = _refine_visible_events_from_banner(
                    current_visible_events,
                    top_banner_text=top_banner_text,
                    roster=roster,
                    clue_banner_text=clue_banner_text,
                    clue_banner_count=clue_banner_count,
                )
                raw_visible_clue_candidate, raw_latest_turn_events = _split_visible_clue_and_trailing_events(
                    current_visible_events
                )
                filtered_visible_events = _filter_visible_log_events_for_runtime(
                    runtime_state,
                    current_visible_events,
                    banner_observation=banner_observation,
                )
                visible_clue_candidate, current_visible_events = _split_visible_clue_and_trailing_events(
                    filtered_visible_events
                )
                if (
                    visible_clue_candidate is None
                    and raw_visible_clue_candidate is not None
                    and _visible_clue_matches_banner(raw_visible_clue_candidate, banner_observation)
                ):
                    visible_clue_candidate = raw_visible_clue_candidate
                    if not current_visible_events and raw_latest_turn_events:
                        current_visible_events = raw_latest_turn_events
                frame_observations.visible_events = current_visible_events
                runtime_state.visible_log.last_parsed_log_fingerprint = log_fingerprint
                runtime_state.visible_log.last_parsed_banner_signature = banner_observation.signature
                runtime_state.visible_log.last_parsed_active_window_signature = (
                    None if runtime_state.active_clue_window is None else runtime_state.active_clue_window.signature
                )
                runtime_state.visible_log.last_parsed_counter_signature = (
                    runtime_state.last_left_counter,
                    runtime_state.last_right_counter,
                )
                runtime_state.visible_log.last_log_parse_ts = sample.timestamp_sec
                if log_changed:
                    runtime_state.visible_log.quiet_log_frame_count = 0
            else:
                ocr_metrics.visible_log_skips += 1

            if board_reveal_baseline is not None:
                previous_board_reveals, pending_board_reveals = _sync_board_reveals_from_history(
                    previous_reveals=previous_board_reveals,
                    pending_reveals=pending_board_reveals,
                    board_state=board_state,
                    history=runtime_state.history,
                )

            banner_clue_event = _build_banner_clue_event(
                clue_text=frame_observations.banner.clue_text,
                clue_count=frame_observations.banner.clue_count,
                top_banner_text=frame_observations.banner.top_banner_text,
                roster=roster,
                history=runtime_state.history,
                left_counter=frame_observations.left_counter,
                right_counter=frame_observations.right_counter,
                timestamp_sec=frame_observations.timestamp_sec,
            )
            current_banner_signature = None if banner_clue_event is None else (
                banner_clue_event.clue_text,
                banner_clue_event.clue_count,
            )
            if banner_clue_event is not None and not _phase_allows_new_clue_commit(frame_phase):
                active_window = runtime_state.active_clue_window
                if (
                    active_window is None
                    and not any(isinstance(event, ClueEvent) for event in runtime_state.history)
                ):
                    pass
                elif (
                    active_window is None
                    or (
                        not _banner_supports_active_window_strict(active_window, banner_observation)
                        and _active_window_has_unresolved_guesses(runtime_state.history, active_window)
                    )
                ):
                    banner_clue_event = None
                    current_banner_signature = None
            promoted_clue_event: ClueEvent | None = None
            if visible_clue_candidate is not None and _visible_clue_requires_pending_promotion(
                runtime_state,
                visible_clue_candidate,
            ):
                promoted_clue_event = _observe_clue_candidate(
                    runtime_state,
                    visible_clue_candidate,
                    source="visible_log",
                    frame_phase=frame_phase,
                    banner_observation=banner_observation,
                    timestamp_sec=sample.timestamp_sec,
                    saw_same_frame_guesses=any(isinstance(event, GuessEvent) for event in current_visible_events),
                )
            elif visible_clue_candidate is None:
                _clear_stale_pending_clue(runtime_state, frame_phase=frame_phase, timestamp_sec=sample.timestamp_sec)

            if banner_clue_event is not None:
                promoted_from_banner = _observe_clue_candidate(
                    runtime_state,
                    banner_clue_event,
                    source="banner",
                    frame_phase=frame_phase,
                    banner_observation=banner_observation,
                    timestamp_sec=sample.timestamp_sec,
                    saw_same_frame_guesses=False,
                )
                if promoted_clue_event is None:
                    promoted_clue_event = promoted_from_banner

            if (
                visible_clue_candidate is not None
                and _visible_clue_requires_pending_promotion(runtime_state, visible_clue_candidate)
                and (
                    promoted_clue_event is None
                    or not _clue_events_equivalent(promoted_clue_event, visible_clue_candidate)
                )
            ):
                current_visible_events = []
                frame_observations.visible_events = []

            if (
                promoted_clue_event is not None
                and _find_matching_clue_index_anywhere(runtime_state.history, promoted_clue_event) is None
                and not _is_stale_banner_residue(runtime_state.history, promoted_clue_event)
            ):
                had_guess_history = any(isinstance(event, GuessEvent) for event in runtime_state.history)
                clue_count_before_append = sum(1 for event in runtime_state.history if isinstance(event, ClueEvent))
                runtime_state.history.append(promoted_clue_event)
                frame_new_events.append(promoted_clue_event)
                _update_active_clue_window(
                    runtime_state,
                    source="banner" if banner_clue_event is not None else "visible_log",
                    events=[promoted_clue_event],
                    timestamp_sec=sample.timestamp_sec,
                )
                if (
                    board_state is not None
                    and board_reveal_baseline is not None
                    and clue_count_before_append == 0
                    and not had_guess_history
                ):
                    board_reveal_baseline = _capture_board_reveal_baseline(frame, roi_config, board_state)
                    previous_board_reveals = {
                        (cell.row, cell.col): None for cell in board_state.cells
                    }
                    pending_board_reveals = {}
            if current_banner_signature is not None:
                runtime_state.banner_signature = current_banner_signature

            new_events = _commit_visible_log_events(
                runtime_state,
                current_visible_events,
                timestamp_sec=sample.timestamp_sec,
            )
            reassigned_visible_events = _reassign_board_events_to_recently_closed_clue(
                runtime_state,
                [event for event in new_events if isinstance(event, GuessEvent)],
                timestamp_sec=sample.timestamp_sec,
            )
            frame_new_events.extend(new_events)
            if new_events:
                _update_active_clue_window(
                    runtime_state,
                    source="visible_log",
                    events=new_events,
                    timestamp_sec=sample.timestamp_sec,
                )

            if board_reveal_baseline is not None:
                relaxed_endgame_reveal_scan = _should_relax_endgame_reveal_scan(
                    runtime_state,
                    frame_phase=frame_phase,
                )
                board_reveal_scan_window = runtime_state.active_clue_window or _resolve_final_recovery_window(
                    runtime_state,
                    timestamp_sec=sample.timestamp_sec,
                )
                new_board_guess_events, previous_board_reveals, pending_board_reveals = _detect_board_reveal_guess_events(
                    frame,
                    roi_config=roi_config,
                    board_state=board_state,
                    baseline=board_reveal_baseline,
                    previous_reveals=previous_board_reveals,
                    pending_reveals=pending_board_reveals,
                    history=runtime_state.history,
                    timestamp_sec=sample.timestamp_sec,
                    allow_board_reveal_scan=(
                        board_reveal_scan_window is not None
                        and (
                            _active_window_has_unresolved_guesses(
                                runtime_state.history,
                                board_reveal_scan_window,
                            )
                            or relaxed_endgame_reveal_scan
                        )
                    ),
                )
                frame_observations.board_guess_events = new_board_guess_events
                reassigned_board_events = _reassign_board_events_to_recently_closed_clue(
                    runtime_state,
                    new_board_guess_events,
                    timestamp_sec=sample.timestamp_sec,
                )
                remaining_board_events = [
                    event for event in new_board_guess_events if event not in reassigned_board_events
                ]
                runtime_state.history, _, appended_board_events = _append_new_visible_events(
                    runtime_state.history,
                    [],
                    remaining_board_events,
                )
                appended_board_events = list(reassigned_board_events) + list(appended_board_events)
                frame_new_events.extend(appended_board_events)

            if frame_new_events:
                snapshot_path = None
                if snapshots_path is not None:
                    snapshot_path = str(
                        save_annotated_log_event_snapshot(
                            frame,
                            roi_config,
                            frame_ocr_backend,
                            snapshots_path,
                            timestamp_sec=sample.timestamp_sec,
                        )
                        if debug_mode == "full"
                        else _save_snapshot(
                            frame,
                            snapshots_path,
                            timestamp_sec=sample.timestamp_sec,
                            label="events",
                        )
                    )
                change_events.append(
                    SmokeChangeEvent(
                        timestamp_sec=sample.timestamp_sec,
                        new_events=[event.model_dump(mode="json") for event in frame_new_events],
                        left_counter=runtime_state.last_left_counter,
                        right_counter=runtime_state.last_right_counter,
                        snapshot_path=snapshot_path,
                    )
                )
                if fps is None:
                    active_until_sec = max(active_until_sec, sample.timestamp_sec + active_window_sec)
                clue_count = sum(1 for event in frame_new_events if isinstance(event, ClueEvent))
                guess_count = sum(1 for event in frame_new_events if isinstance(event, GuessEvent))
                _emit_progress(
                    progress_callback,
                    f"[events] {sample.timestamp_sec:.3f}s emitted {len(frame_new_events)} new event(s) "
                    f"(clues={clue_count}, guesses={guess_count})",
                )
            elif log_changed:
                _emit_progress(
                    progress_callback,
                    f"[log-change] {sample.timestamp_sec:.3f}s no semantic delta",
                )
            _close_active_clue_window_from_new_events(
                runtime_state,
                frame_new_events,
                timestamp_sec=sample.timestamp_sec,
            )
            runtime_state.visible_log.previous_log_frame = log_frame

            confirmed_assassin = _observe_pending_assassin_guess(
                runtime_state,
                evidence_events=[
                    event
                    for event in (
                        list(frame_observations.visible_events)
                        + list(frame_observations.board_guess_events)
                        + [event for event in frame_new_events if isinstance(event, GuessEvent)]
                    )
                    if isinstance(event, GuessEvent)
                ],
                frame_phase=frame_phase,
                winner_visible=winner_visible,
                timestamp_sec=sample.timestamp_sec,
            )
            if confirmed_assassin is not None:
                stop_reason = "assassin"
                _emit_progress(progress_callback, f"[stop] assassin at {sample.timestamp_sec:.3f}s")
                should_stop = True
                break

            if runtime_state.left_counter_state.confirmed_zero or runtime_state.right_counter_state.confirmed_zero:
                final_sweep_events: list[GuessEvent] = []
                if board_reveal_baseline is not None:
                    final_sweep_events, previous_board_reveals, pending_board_reveals = _attempt_final_counter_zero_guess_recovery(
                        frame=frame,
                        vod_source=vod_source,
                        vod_url=vod_url,
                        roi_config=roi_config,
                        ocr_backend=ocr_backend,
                        ocr_metrics=ocr_metrics,
                        roster=roster,
                        board_state=board_state,
                        runtime_state=runtime_state,
                        banner_observation=banner_observation,
                        timestamp_sec=sample.timestamp_sec,
                        board_reveal_baseline=board_reveal_baseline,
                        previous_board_reveals=previous_board_reveals,
                        pending_board_reveals=pending_board_reveals,
                        progress_callback=progress_callback,
                        visible_log_mode=visible_log_mode,
                    )
                if final_sweep_events:
                    snapshot_path = None
                    if snapshots_path is not None:
                        snapshot_path = str(
                            save_annotated_log_event_snapshot(
                                frame,
                                roi_config,
                                frame_ocr_backend,
                                snapshots_path,
                                timestamp_sec=sample.timestamp_sec,
                            )
                            if debug_mode == "full"
                            else _save_snapshot(
                                frame,
                                snapshots_path,
                                timestamp_sec=sample.timestamp_sec,
                                label="final-events",
                            )
                        )
                    change_events.append(
                        SmokeChangeEvent(
                            timestamp_sec=sample.timestamp_sec,
                            new_events=[event.model_dump(mode="json") for event in final_sweep_events],
                            left_counter=runtime_state.last_left_counter,
                            right_counter=runtime_state.last_right_counter,
                            snapshot_path=snapshot_path,
                        )
                    )
                    _emit_progress(
                        progress_callback,
                        f"[events] {sample.timestamp_sec:.3f}s emitted {len(final_sweep_events)} new event(s) "
                        f"(clues=0, guesses={len(final_sweep_events)})",
                    )
                    _close_active_clue_window_from_new_events(
                        runtime_state,
                        final_sweep_events,
                        timestamp_sec=sample.timestamp_sec,
                    )
                stop_reason = "counter_zero"
                runtime_state.counter_stop_diagnostics.append(
                    _counter_stop_diagnostic(
                        runtime_state,
                        timestamp_sec=sample.timestamp_sec,
                    )
                )
                _emit_progress(progress_callback, f"[stop] counter_zero at {sample.timestamp_sec:.3f}s")
                should_stop = True
                break
            if winner_visible:
                stop_reason = "winner_banner"
                _emit_progress(progress_callback, f"[stop] winner_banner at {sample.timestamp_sec:.3f}s")
                should_stop = True
                break
            play_next_frame = crop_roi(frame, roi_config.require("end_banner_region"))
            if _should_reuse_stable_crop_text(
                previous_frame=last_play_next_frame,
                current_frame=play_next_frame,
                previous_ts=last_play_next_ts,
                timestamp_sec=sample.timestamp_sec,
                max_age_sec=10.0,
                minimum_change_ratio=0.02,
            ):
                play_next_visible = last_play_next_visible
            else:
                play_next_visible = has_play_next_game(frame, roi_config, frame_ocr_backend)
                last_play_next_frame = play_next_frame
                last_play_next_visible = play_next_visible
                last_play_next_ts = sample.timestamp_sec
            if play_next_visible:
                stop_reason = "play_next"
                _emit_progress(progress_callback, f"[stop] play_next at {sample.timestamp_sec:.3f}s")
                should_stop = True
                break

            if (
                checkpoint_callback is not None
                and (last_checkpoint_sec is None or sample.timestamp_sec - last_checkpoint_sec >= checkpoint_interval_sec)
            ):
                checkpoint_callback(
                    _build_smoke_parse_result(
                        vod_url=vod_url,
                        start_sec=start_sec,
                        stop_sec=stop_sec,
                        stop_reason=stop_reason,
                        runtime_state=runtime_state,
                        roster=roster,
                        candidate_roster=candidate_roster,
                        board_state=board_state,
                        candidate_board_state=candidate_board_state,
                        change_events=change_events,
                        first_frame_snapshot_path=first_frame_snapshot_path,
                        first_preready_snapshot_path=first_preready_snapshot_path,
                        roi_probe_artifacts=roi_probe_artifacts,
                        start_snapshot_path=start_snapshot_path,
                        ocr_metrics=ocr_metrics,
                        vod_id=vod_id,
                        game_index=game_index,
                        game_start_sec=game_start_sec,
                        seeded_roster=seeded_roster,
                        seeded_board_words=seeded_board_words,
                        seeded_history=seeded_history,
                        parse_goal=parse_goal,
                    )
                )
                last_checkpoint_sec = sample.timestamp_sec

        if not yielded_any_frames:
            _emit_progress(progress_callback, f"[chunk] no frames yielded at {window_start_sec:.3f}s")
            break
        window_start_sec += window_duration

    return _build_smoke_parse_result(
        vod_url=vod_url,
        start_sec=start_sec,
        stop_sec=stop_sec,
        stop_reason=stop_reason,
        runtime_state=runtime_state,
        roster=roster,
        candidate_roster=candidate_roster,
        board_state=board_state,
        candidate_board_state=candidate_board_state,
        change_events=change_events,
        first_frame_snapshot_path=first_frame_snapshot_path,
        first_preready_snapshot_path=first_preready_snapshot_path,
        roi_probe_artifacts=roi_probe_artifacts,
        start_snapshot_path=start_snapshot_path,
        ocr_metrics=ocr_metrics,
        vod_id=vod_id,
        game_index=game_index,
        game_start_sec=game_start_sec,
        seeded_roster=seeded_roster,
        seeded_board_words=seeded_board_words,
        seeded_history=seeded_history,
        parse_goal=parse_goal,
    )


def _build_smoke_parse_result(
    *,
    vod_url: str,
    start_sec: float,
    stop_sec: float,
    stop_reason: Literal["counter_zero", "assassin", "play_next", "winner_banner", "window_exhausted"],
    runtime_state: SmokeRuntimeState,
    roster: list[PlayerRosterEntry] | None,
    candidate_roster: list[PlayerRosterEntry],
    board_state,
    candidate_board_state,
    change_events: list[SmokeChangeEvent],
    first_frame_snapshot_path: str | None,
    first_preready_snapshot_path: str | None,
    roi_probe_artifacts: ROIProbeArtifacts,
    start_snapshot_path: str | None,
    ocr_metrics: OCRRuntimeMetrics,
    vod_id: str,
    game_index: int,
    game_start_sec: float | None,
    seeded_roster: list[PlayerRosterEntry] | None,
    seeded_board_words: list[str] | None,
    seeded_history: list[ClueEvent | GuessEvent] | None,
    parse_goal: ParseGoal,
) -> SmokeParseResult:
    game_record = None
    review_items: list[dict[str, object]] = []
    if parse_goal == "track_record":
        game_record, review_items = _build_track_record_game_record(
            vod_id=vod_id,
            game_index=game_index,
            start_sec=game_start_sec or start_sec,
            end_sec=stop_sec,
            players=roster or candidate_roster,
            runtime_state=runtime_state,
            stop_reason=stop_reason,
        )
    elif roster is not None and board_state is not None:
        _repair_recently_closed_guess_order(runtime_state.history)
        reconstruction = reconstruct_game(
            runtime_state.history,
            roster,
            left_counter=runtime_state.last_left_counter,
            right_counter=runtime_state.last_right_counter,
            preserve_input_order=True,
        )
        game_record = build_game_record(
            vod_id=vod_id,
            game_index=game_index,
            start_sec=game_start_sec or start_sec,
            end_sec=stop_sec,
            players=roster,
            reconstruction=reconstruction,
        )
        review_items = [
            {
                "entity_type": item.entity_type.value,
                "entity_id": item.entity_id,
                "reason": item.reason,
                "timestamp_sec": item.timestamp_sec,
                "snapshot_path": item.snapshot_path,
                "confidence": item.confidence,
            }
            for item in materialize_review_items(reconstruction.review_flags)
        ]

    return SmokeParseResult(
        vod_url=vod_url,
        requested_start_sec=start_sec,
        stop_sec=stop_sec,
        stop_reason=stop_reason,
        game_record=game_record,
        review_items=review_items,
        roster=roster or candidate_roster,
        board_words=[] if parse_goal == "track_record" or (board_state or candidate_board_state) is None else (board_state or candidate_board_state).words,
        change_events=change_events,
        clue_candidate_diagnostics=runtime_state.clue_candidate_diagnostics,
        counter_stop_diagnostics=runtime_state.counter_stop_diagnostics,
        first_frame_snapshot_path=first_frame_snapshot_path,
        first_preready_snapshot_path=first_preready_snapshot_path,
        roi_probe_overlay_path=roi_probe_artifacts.overlay_path,
        roi_probe_crop_paths=roi_probe_artifacts.crop_paths,
        start_snapshot_path=start_snapshot_path,
        runtime_metrics=ocr_metrics.as_dict(),
        validation_inputs={
            "parse_goal": parse_goal,
            "uses_seeded_roster": seeded_roster is not None,
            "uses_seeded_board_words": seeded_board_words is not None,
            "uses_seeded_history": seeded_history is not None,
        },
    )


def _build_track_record_game_record(
    *,
    vod_id: str,
    game_index: int,
    start_sec: float,
    end_sec: float,
    players: list[PlayerRosterEntry],
    runtime_state: SmokeRuntimeState,
    stop_reason: Literal["counter_zero", "assassin", "play_next", "winner_banner", "window_exhausted"],
) -> tuple[GameRecord, list[dict[str, object]]]:
    winner_team: TeamColor | None = None
    win_reason: WinReason | None = None
    parse_confidence = 0.25
    review_items: list[dict[str, object]] = []

    left_zero = runtime_state.left_counter_state.confirmed_zero
    right_zero = runtime_state.right_counter_state.confirmed_zero
    if left_zero and not right_zero:
        winner_team = TeamColor.BLUE
        win_reason = WinReason.COUNTER_ZERO
        parse_confidence = 0.98
    elif right_zero and not left_zero:
        winner_team = TeamColor.RED
        win_reason = WinReason.COUNTER_ZERO
        parse_confidence = 0.98
    elif left_zero and right_zero:
        parse_confidence = 0.4
    elif stop_reason == "winner_banner":
        parse_confidence = 0.55

    if not players:
        review_items.append(
            _track_record_review_item(
                reason="Roster could not be determined in track_record parse",
                confidence=0.0,
                timestamp_sec=start_sec,
            )
        )
        parse_confidence = min(parse_confidence, 0.25)

    if winner_team is None or win_reason is None:
        review_items.append(
            _track_record_review_item(
                reason="Winner could not be determined in track_record parse",
                confidence=parse_confidence,
                timestamp_sec=end_sec,
            )
        )

    return (
        GameRecord(
            vod_id=vod_id,
            game_index=game_index,
            start_sec=start_sec,
            end_sec=end_sec,
            winner_team=winner_team,
            win_reason=win_reason,
            parse_confidence=parse_confidence,
            players=list(players),
            turns=[],
        ),
        review_items,
    )


def _track_record_review_item(
    *,
    reason: str,
    confidence: float,
    timestamp_sec: float | None,
) -> dict[str, object]:
    return {
        "entity_type": ReviewEntityType.GAME.value,
        "entity_id": "game:track_record",
        "reason": reason,
        "timestamp_sec": timestamp_sec,
        "snapshot_path": None,
        "confidence": confidence,
    }


def _emit_progress(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)


def _parse_game_log_with_detail(
    frame: np.ndarray,
    roi_config: ROIConfig,
    ocr_backend,
    roster: list[PlayerRosterEntry],
    board_state: list[BoardCell],
    *,
    timestamp_sec: float,
    detail_mode: Literal["full", "semantic_fast"],
) -> list[ClueEvent | GuessEvent]:
    try:
        return parse_game_log(
            frame,
            roi_config,
            ocr_backend,
            roster,
            board_state,
            timestamp_sec=timestamp_sec,
            detail_mode=detail_mode,
        )
    except TypeError as exc:
        message = str(exc)
        if "detail_mode" not in message or "unexpected keyword" not in message:
            raise
        return parse_game_log(
            frame,
            roi_config,
            ocr_backend,
            roster,
            board_state,
            timestamp_sec=timestamp_sec,
        )


def _should_probe_visible_log_semantic_fast(
    runtime_state: SmokeRuntimeState,
    *,
    should_parse: bool,
    log_changed: bool,
    banner_observation: BannerObservation,
    frame_phase: str,
) -> tuple[bool, str]:
    active_window = runtime_state.active_clue_window
    active_unresolved = active_window is not None and _active_window_has_unresolved_guesses(
        runtime_state.history,
        active_window,
    )
    if not should_parse and not active_unresolved:
        return False, "skipped"
    if runtime_state.pending_clue is not None:
        return True, "pending_clue"
    if active_window is None:
        return True, "no_active_window"
    if banner_observation.clue_text and not _banner_signatures_match_active_window(active_window, banner_observation):
        return True, "banner_changed"
    if frame_phase == "spymaster_entering_clue":
        return True, "spymaster_phase"
    if active_unresolved:
        last_parse_ts = runtime_state.visible_log.last_log_parse_ts
        seconds_since_parse = (
            None if last_parse_ts is None else banner_observation.timestamp_sec - last_parse_ts
        )
        previous_visible = runtime_state.visible_log.previous_visible_events
        attached_guesses = _active_window_attached_guesses(runtime_state.history, active_window)
        if len(previous_visible) <= 1 and not attached_guesses:
            if seconds_since_parse is None or seconds_since_parse >= 6.0:
                return True, "first_guess_watch"
            return False, "semantic_fast_first_guess_cadence"
        if len(previous_visible) <= 1:
            return True, "first_guess_watch"
        if seconds_since_parse is None or seconds_since_parse >= 18.0:
            return True, "low_frequency_fallback"
        return False, "semantic_fast_board_primary"
    if log_changed:
        last_parse_ts = runtime_state.visible_log.last_log_parse_ts
        if last_parse_ts is not None and banner_observation.timestamp_sec - last_parse_ts < 8.0:
            return False, "semantic_fast_recent_stable"
    return True, "base"


def _visible_log_parse_reason(
    runtime_state: SmokeRuntimeState,
    *,
    should_parse: bool,
    log_changed: bool,
    banner_observation: BannerObservation,
    frame_phase: str,
) -> str:
    if not should_parse:
        return "skipped"
    if runtime_state.pending_clue is not None:
        return "pending_clue"
    active_window = runtime_state.active_clue_window
    if active_window is None:
        return "no_active_window"
    if not _banner_signatures_match_active_window(active_window, banner_observation):
        return "banner_changed"
    if frame_phase == "spymaster_entering_clue":
        return "spymaster_phase"
    if log_changed:
        return "log_changed"
    return "scheduled_reprobe"


def _banner_signatures_match_active_window(
    active_window: ActiveClueWindow,
    banner_observation: BannerObservation,
) -> bool:
    if not banner_observation.clue_text:
        return True
    return _visible_clue_matches_banner(
        ClueEvent(
            team_color=active_window.team_color or TeamColor.BLUE,
            spymaster_name="unknown",
            clue_text=active_window.clue_text,
            clue_count=str(active_window.clue_count or ""),
            timestamp_sec=banner_observation.timestamp_sec,
            sequence_index=0,
            confidence=1.0,
        ),
        banner_observation,
    )


def _prime_runtime_state_from_seeded_history(
    runtime_state: SmokeRuntimeState,
    seeded_history: list[ClueEvent | GuessEvent],
) -> None:
    for event in sorted(seeded_history, key=lambda item: (item.timestamp_sec, item.sequence_index)):
        runtime_state.history.append(event)
        if isinstance(event, ClueEvent):
            _update_active_clue_window(
                runtime_state,
                source="seed",
                events=[event],
                timestamp_sec=event.timestamp_sec,
            )
            continue
        _close_active_clue_window_from_new_events(
            runtime_state,
            [event],
            timestamp_sec=event.timestamp_sec,
        )


def _reassign_board_events_to_recently_closed_clue(
    runtime_state: SmokeRuntimeState,
    events: list[GuessEvent],
    *,
    timestamp_sec: float,
) -> list[GuessEvent]:
    recently_closed = runtime_state.recently_closed_clue
    active_window = runtime_state.active_clue_window
    if recently_closed is None or active_window is None or recently_closed.team_color is None:
        return []
    if timestamp_sec - active_window.first_seen_ts > 45.0:
        return []
    if not _recently_closed_clue_needs_guess(runtime_state.history, recently_closed):
        return []

    reassigned: list[GuessEvent] = []
    for event in events:
        if event.card_color.value != recently_closed.team_color.value:
            continue
        if _insert_guess_before_active_clue(
            runtime_state.history,
            event,
            active_window,
            recently_closed=recently_closed,
        ):
            reassigned.append(event)
            if not _recently_closed_clue_needs_guess(runtime_state.history, recently_closed):
                break
    return reassigned


def _recently_closed_clue_needs_guess(
    history: list[ClueEvent | GuessEvent],
    recently_closed: RecentlyClosedClue,
) -> bool:
    clue_index = _find_recently_closed_clue_index(history, recently_closed)
    if clue_index is None:
        return False
    next_clue_index = next(
        (index for index, event in enumerate(history[clue_index + 1 :], start=clue_index + 1) if isinstance(event, ClueEvent)),
        len(history),
    )
    same_team_guesses = [
        event
        for event in history[clue_index + 1 : next_clue_index]
        if isinstance(event, GuessEvent)
        and recently_closed.team_color is not None
        and event.card_color.value == recently_closed.team_color.value
    ]
    clue_count = str(recently_closed.clue_count or "")
    if clue_count.isdigit():
        return len(same_team_guesses) < int(clue_count)
    return not same_team_guesses


def _find_recently_closed_clue_index(
    history: list[ClueEvent | GuessEvent],
    recently_closed: RecentlyClosedClue,
) -> int | None:
    for index in range(len(history) - 1, -1, -1):
        event = history[index]
        if not isinstance(event, ClueEvent):
            continue
        if event.clue_text == recently_closed.clue_text and event.clue_count == recently_closed.clue_count:
            return index
    return None


def _insert_guess_before_active_clue(
    history: list[ClueEvent | GuessEvent],
    guess: GuessEvent,
    active_window: ActiveClueWindow,
    *,
    recently_closed: RecentlyClosedClue | None = None,
) -> bool:
    active_index = next(
        (
            index
            for index, event in enumerate(history)
            if isinstance(event, ClueEvent)
            and event.clue_text == active_window.clue_text
            and event.clue_count == active_window.clue_count
        ),
        None,
    )
    if active_index is None:
        return False
    existing_index = next(
        (
            index
            for index, event in enumerate(history)
            if isinstance(event, GuessEvent) and event.word == guess.word
        ),
        None,
    )
    if existing_index is not None:
        existing = history[existing_index]
        if not isinstance(existing, GuessEvent):
            return False
        if existing_index < active_index:
            if not _existing_guess_belongs_to_recently_closed_clue(
                history,
                existing_index=existing_index,
                active_index=active_index,
                recently_closed=recently_closed,
            ):
                return False
            if existing.card_color is CardColor.NEUTRAL and guess.card_color is not CardColor.NEUTRAL:
                history[existing_index] = guess.model_copy(
                    update={
                        "timestamp_sec": existing.timestamp_sec,
                        "sequence_index": existing.sequence_index,
                    }
                )
            return True
        existing = history.pop(existing_index)
        if existing_index < active_index:
            active_index -= 1
        history.insert(active_index, existing)
        return True
    history.insert(active_index, guess)
    return True


def _existing_guess_belongs_to_recently_closed_clue(
    history: list[ClueEvent | GuessEvent],
    *,
    existing_index: int,
    active_index: int,
    recently_closed: RecentlyClosedClue | None,
) -> bool:
    if recently_closed is None:
        return False
    closed_index = _find_recently_closed_clue_index(history, recently_closed)
    if closed_index is None or not (closed_index < existing_index < active_index):
        return False
    return True


def _repair_recently_closed_guess_order(history: list[ClueEvent | GuessEvent]) -> None:
    index = 0
    while index < len(history):
        first = history[index]
        if not isinstance(first, ClueEvent):
            index += 1
            continue
        next_clue_index = next(
            (candidate for candidate in range(index + 1, len(history)) if isinstance(history[candidate], ClueEvent)),
            None,
        )
        if next_clue_index is None:
            index += 1
            continue
        if _clue_has_guess_before_index(history, index, next_clue_index):
            index += 1
            continue
        clue_count = str(first.clue_count or "")
        if clue_count.isdigit() and int(clue_count) <= 0:
            index += 1
            continue

        moved = False
        search_limit = min(len(history), next_clue_index + 8)
        next_clue = history[next_clue_index]
        for guess_index in range(next_clue_index + 1, search_limit):
            event = history[guess_index]
            if isinstance(event, ClueEvent):
                assert isinstance(next_clue, ClueEvent)
                if event.clue_text == next_clue.clue_text and event.clue_count == next_clue.clue_count:
                    continue
                break
            if not isinstance(event, GuessEvent):
                continue
            if event.timestamp_sec - first.timestamp_sec > 90.0:
                continue
            if event.card_color.value != first.team_color.value:
                continue
            guess = history.pop(guess_index)
            history.insert(next_clue_index, guess)
            moved = True
            break
        if not moved:
            index += 1


def _clue_has_guess_before_index(
    history: list[ClueEvent | GuessEvent],
    clue_index: int,
    end_index: int,
) -> bool:
    return any(isinstance(event, GuessEvent) for event in history[clue_index + 1 : end_index])


def _should_reuse_stable_crop_text(
    *,
    previous_frame: np.ndarray | None,
    current_frame: np.ndarray,
    previous_ts: float | None,
    timestamp_sec: float,
    max_age_sec: float,
    minimum_change_ratio: float,
) -> bool:
    if previous_frame is None or previous_ts is None:
        return False
    if timestamp_sec - previous_ts > max_age_sec:
        return False
    return not log_has_changed(
        previous_frame,
        current_frame,
        minimum_change_ratio=minimum_change_ratio,
    )


def _crop_center_clue_banner(frame: np.ndarray, roi_config: ROIConfig) -> np.ndarray:
    region = roi_config.optional("clue_banner_region")
    if region is not None:
        return crop_roi(frame, region)
    height, width = frame.shape[:2]
    top = int(height * 0.86)
    bottom = int(height * 0.95)
    left = int(width * 0.31)
    right = int(width * 0.81)
    return frame[top:bottom, left:right].copy()

    active_window = runtime_state.active_clue_window
    if active_window is None:
        return
    if _active_window_has_unresolved_guesses(runtime_state.history, active_window):
        return

    runtime_state.recently_closed_clue = RecentlyClosedClue(
        clue_text=active_window.clue_text,
        clue_count=active_window.clue_count,
        team_color=active_window.team_color,
        closed_at_ts=active_window.last_seen_ts,
        confidence=active_window.confidence,
        sources=set(active_window.sources),
    )
    runtime_state.active_clue_window = None


def _should_relax_endgame_reveal_scan(
    runtime_state: SmokeRuntimeState,
    *,
    frame_phase: str,
) -> bool:
    if frame_phase not in {"operatives_guessing", "guess_confirm"}:
        return False
    if not _active_window_has_unresolved_guesses(runtime_state.history, runtime_state.active_clue_window):
        return False
    counter_values = [
        value
        for value in (runtime_state.last_left_counter, runtime_state.last_right_counter)
        if value is not None
    ]
    if any(value <= 2 for value in counter_values):
        return True
    return runtime_state.left_counter_state.zero_streak > 0 or runtime_state.right_counter_state.zero_streak > 0


def _attempt_final_counter_zero_guess_recovery(
    *,
    frame: np.ndarray,
    vod_source: VodSource,
    vod_url: str,
    roi_config: ROIConfig,
    ocr_backend: OCRBackend,
    roster: list[PlayerRosterEntry],
    board_state,
    runtime_state: SmokeRuntimeState,
    banner_observation: BannerObservation,
    timestamp_sec: float,
    board_reveal_baseline: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
    previous_board_reveals: dict[tuple[int, int], CardColor | None],
    pending_board_reveals: dict[tuple[int, int], tuple[CardColor, int]],
    progress_callback: Callable[[str], None] | None = None,
    ocr_metrics: OCRRuntimeMetrics | None = None,
    visible_log_mode: Literal["semantic_fast", "full"] = "semantic_fast",
) -> tuple[list[GuessEvent], dict[tuple[int, int], CardColor | None], dict[tuple[int, int], tuple[CardColor, int]]]:
    recovery_window = _resolve_final_recovery_window(runtime_state, timestamp_sec=timestamp_sec)
    if not _active_window_has_unresolved_guesses(runtime_state.history, recovery_window):
        return [], previous_board_reveals, pending_board_reveals

    _emit_progress(progress_callback, f"[final-sweep] counter_zero recovery at {timestamp_sec:.3f}s")
    active_window = recovery_window
    if active_window is None:
        return [], previous_board_reveals, pending_board_reveals

    word_to_key = {cell.word: (cell.row, cell.col) for cell in board_state.cells}
    attached_guesses = _active_window_attached_guesses(runtime_state.history, active_window)
    neutral_attached_words = {
        guess.word
        for guess in attached_guesses
        if guess.card_color is CardColor.NEUTRAL
    }
    unresolved_keys = {
        key
        for word, key in word_to_key.items()
        if previous_board_reveals.get(key) is None or word in neutral_attached_words
    }
    if not unresolved_keys:
        return [], previous_board_reveals, pending_board_reveals

    scan_start_sec = max(0.0, timestamp_sec - 10.0)
    scan_duration_sec = max(0.001, (timestamp_sec - scan_start_sec) + 0.001)
    scan_frames = [
        (sample.timestamp_sec, sample.frame_bgr)
        for sample in vod_source.iter_window_frames(vod_url, scan_start_sec, scan_duration_sec, 2.0)
    ]
    if not scan_frames or abs(scan_frames[-1][0] - timestamp_sec) > 1e-6:
        scan_frames.append((timestamp_sec, frame))

    vote_state: dict[tuple[int, int], dict[str, object]] = {}
    final_shared_ocr_cache = SharedOCRCache(max_entries=256)
    for scan_timestamp_sec, scan_frame in scan_frames:
        if ocr_metrics is not None:
            ocr_metrics.frames += 1
        scan_ocr_backend = FrameScopedOCRCache(
            ocr_backend,
            metrics=ocr_metrics,
            frame_token=f"final:{scan_timestamp_sec:.6f}",
            shared_cache=final_shared_ocr_cache,
        )
        scan_top_banner_text = parse_top_banner_text(scan_frame, roi_config, scan_ocr_backend)
        scan_clue_banner_text, scan_clue_banner_count = _parse_center_clue_banner(
            scan_frame,
            roi_config=roi_config,
            ocr_backend=scan_ocr_backend,
        )
        scan_banner_observation = BannerObservation(
            timestamp_sec=scan_timestamp_sec,
            top_banner_text=scan_top_banner_text,
            clue_text=scan_clue_banner_text,
            clue_count=scan_clue_banner_count,
        )

        if ocr_metrics is not None:
            ocr_metrics.log_parse_calls += 1
        visible_events = _parse_game_log_with_detail(
            scan_frame,
            roi_config,
            scan_ocr_backend,
            roster,
            board_state,
            timestamp_sec=scan_timestamp_sec,
            detail_mode=visible_log_mode,
        )
        visible_events = _focus_visible_events_on_latest_turn(
            visible_events,
            newest_first=False,
            clue_banner_text=scan_clue_banner_text,
            clue_banner_count=scan_clue_banner_count,
        )
        visible_events = _refine_visible_events_from_banner(
            visible_events,
            top_banner_text=scan_top_banner_text,
            roster=roster,
            clue_banner_text=scan_clue_banner_text,
            clue_banner_count=scan_clue_banner_count,
        )
        visible_events = _filter_visible_log_events_for_runtime(
            runtime_state,
            visible_events,
            banner_observation=scan_banner_observation,
        )
        _, visible_events = _split_visible_clue_and_trailing_events(visible_events)
        for event in visible_events:
            if not isinstance(event, GuessEvent):
                continue
            key = word_to_key.get(event.word)
            if key is None or key not in unresolved_keys:
                continue
            _record_final_recovery_vote(vote_state, key=key, event=event, source="visible_log")

        board_candidates = _detect_board_reveal_guess_candidates(
            scan_frame,
            roi_config=roi_config,
            board_state=board_state,
            baseline=board_reveal_baseline,
            previous_reveals=previous_board_reveals,
            history=runtime_state.history,
            timestamp_sec=scan_timestamp_sec,
            unresolved_keys=unresolved_keys,
        )
        for key, event in board_candidates.items():
            _record_final_recovery_vote(vote_state, key=key, event=event, source="board")

    target_count = _active_window_recovery_target_count(runtime_state.history, active_window)
    final_guess_events = _finalize_final_recovery_votes(
        vote_state,
        target_count=target_count,
        preferred_team_color=active_window.team_color,
    )
    if not final_guess_events:
        return [], previous_board_reveals, pending_board_reveals

    runtime_state.history, _, _ = _append_new_visible_events(
        runtime_state.history,
        [],
        final_guess_events,
    )
    return final_guess_events, previous_board_reveals, pending_board_reveals


def _resolve_final_recovery_window(
    runtime_state: SmokeRuntimeState,
    *,
    timestamp_sec: float,
) -> ActiveClueWindow | None:
    if runtime_state.active_clue_window is not None:
        return runtime_state.active_clue_window

    recently_closed = runtime_state.recently_closed_clue
    if recently_closed is None or recently_closed.team_color is None:
        return None
    if timestamp_sec - recently_closed.closed_at_ts > 45.0:
        return None

    return ActiveClueWindow(
        clue_text=recently_closed.clue_text,
        clue_count=recently_closed.clue_count,
        team_color=recently_closed.team_color,
        first_seen_ts=recently_closed.closed_at_ts,
        last_seen_ts=recently_closed.closed_at_ts,
        confidence=recently_closed.confidence,
        sources=set(recently_closed.sources),
    )


def _record_final_recovery_vote(
    vote_state: dict[tuple[int, int], dict[str, object]],
    *,
    key: tuple[int, int],
    event: GuessEvent,
    source: str,
) -> None:
    _shared_record_final_recovery_vote(vote_state, key=key, event=event, source=source)


def _finalize_final_recovery_votes(
    vote_state: dict[tuple[int, int], dict[str, object]],
    *,
    target_count: int,
    preferred_team_color: TeamColor | None = None,
) -> list[GuessEvent]:
    return _shared_finalize_final_recovery_votes(
        vote_state,
        target_count=target_count,
        preferred_team_color=preferred_team_color,
    )


def _save_snapshot(
    frame: np.ndarray,
    output_dir: Path,
    *,
    timestamp_sec: float,
    label: str = "frame",
) -> Path:
    filename = f"smoke-{label}-{timestamp_sec:010.3f}.png"
    output_path = output_dir / filename
    Image.fromarray(_bgr_to_rgb(frame)).save(output_path)
    return output_path


def _bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    normalized = normalize_image_array(frame)
    if normalized.ndim == 3 and normalized.shape[2] == 3:
        return np.ascontiguousarray(normalized[:, :, ::-1])
    return normalized


def _image_fingerprint(image: np.ndarray) -> str:
    hasher = blake2s(digest_size=16)
    hasher.update(str(image.shape).encode("ascii"))
    hasher.update(str(image.dtype).encode("ascii"))
    hasher.update(np.ascontiguousarray(image).view(np.uint8))
    return hasher.hexdigest()


def _parse_counter_observation_with_throttle(
    frame: np.ndarray,
    *,
    roi_config: ROIConfig,
    counter_state: CounterRuntimeState,
    ocr_backend: OCRBackend,
    hint: str,
    roi_name: str,
    timestamp_sec: float,
    force_ocr: bool,
    ocr_metrics: OCRRuntimeMetrics,
) -> CounterObservation:
    counter_frame = crop_roi(frame, roi_config.require(roi_name))
    crop_fingerprint = _image_fingerprint(counter_frame)
    last_observation = counter_state.last_observation
    can_reuse = (
        not force_ocr
        and counter_state.stable_value is not None
        and counter_state.stable_value > 2
        and counter_state.zero_streak == 0
        and counter_state.stable_frame_count >= 2
        and last_observation is not None
        and last_observation.value not in {None, 0}
        and (
            counter_state.last_ocr_ts is not None
            and timestamp_sec - counter_state.last_ocr_ts < 14.0
        )
    )
    if can_reuse:
        return last_observation

    ocr_metrics.counter_observation_calls += 1
    observation = parse_counter_observation(counter_frame, ocr_backend, hint=hint)
    counter_state.last_crop_fingerprint = crop_fingerprint
    counter_state.last_ocr_ts = timestamp_sec
    return observation


def _update_counter_runtime_state(
    counter_state: CounterRuntimeState,
    observation,
    *,
    supporting_end_signal: bool,
) -> int | None:
    counter_state.last_observation = observation
    value = observation.value
    if value is None:
        counter_state.stable_frame_count = 0
        counter_state.confirmed_zero = False
        return counter_state.stable_value

    previous_stable_value = counter_state.stable_value
    if value == 0:
        counter_state.stable_frame_count = 0
        raw_text = (observation.raw_text or "").strip()
        contradictory_nonzero_text = any(character in "123456789" for character in raw_text)
        if contradictory_nonzero_text and not supporting_end_signal:
            counter_state.zero_streak = 0
            counter_state.confirmed_zero = False
            return previous_stable_value
        counter_state.zero_streak += 1
        strong_zero = (
            raw_text == "0"
            and observation.confidence >= 0.985
            and (observation.variant_name or "") in {"raw", "grayscale_upscale"}
        )
        required_streak = 3 if (observation.variant_name or "") not in {"raw", "grayscale_upscale"} else 2
        zero_confirmed = supporting_end_signal or (raw_text == "0" and counter_state.zero_streak >= required_streak) or (
            strong_zero and (previous_stable_value in {0, 1})
        )
        counter_state.confirmed_zero = zero_confirmed
        if zero_confirmed:
            counter_state.stable_value = 0
            return 0
        return previous_stable_value

    counter_state.zero_streak = 0
    counter_state.confirmed_zero = False
    counter_state.stable_frame_count = counter_state.stable_frame_count + 1 if value == previous_stable_value else 1
    counter_state.stable_value = value
    return value


def _counter_stop_diagnostic(
    runtime_state: SmokeRuntimeState,
    *,
    timestamp_sec: float,
) -> dict[str, object]:
    return {
        "timestamp_sec": timestamp_sec,
        "left": _counter_state_diagnostic(runtime_state.left_counter_state),
        "right": _counter_state_diagnostic(runtime_state.right_counter_state),
    }


def _counter_state_diagnostic(counter_state: CounterRuntimeState) -> dict[str, object]:
    observation = counter_state.last_observation
    return {
        "value": None if observation is None else observation.value,
        "raw_text": None if observation is None else observation.raw_text,
        "confidence": None if observation is None else observation.confidence,
        "variant_name": None if observation is None else observation.variant_name,
        "stable_value": counter_state.stable_value,
        "stable_frame_count": counter_state.stable_frame_count,
        "last_ocr_ts": counter_state.last_ocr_ts,
        "zero_streak": counter_state.zero_streak,
        "confirmed_zero": counter_state.confirmed_zero,
    }
