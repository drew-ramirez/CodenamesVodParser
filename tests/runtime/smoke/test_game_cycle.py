from __future__ import annotations

from pathlib import Path

from app.parsers.gamelog import ClueEvent, GuessEvent
from app.runtime.smoke.cycle.clue_window import (
    _active_window_has_unresolved_guesses,
    _close_active_clue_window_from_new_events,
    _observe_clue_candidate,
    _observe_pending_assassin_guess,
    _update_active_clue_window,
)
from app.runtime.smoke.cycle.runner import (
    _attempt_final_counter_zero_guess_recovery,
    _finalize_final_recovery_votes,
    _record_final_recovery_vote,
    _repair_recently_closed_guess_order,
    _reassign_board_events_to_recently_closed_clue,
    _update_counter_runtime_state,
)
from app.runtime.smoke.cycle.history_merge import _should_replace_locked_board_state
from app.runtime.smoke.cycle.visible_log import (
    _commit_visible_log_events,
    _filter_visible_log_events_for_runtime,
    _should_probe_visible_log_from_state,
)
from app.runtime.smoke.runtime_models import ActiveClueWindow, BannerObservation, CounterRuntimeState, RecentlyClosedClue, SmokeRuntimeState
from tests.support.smoke import (
    FakeVodSource,
    SequencedOCRBackend,
    make_board_responses,
    make_frame,
    make_roi_config,
)
from app.cli.smoke import smoke_parse_game_cycle
from app.core.models import BoardCell, BoardState, CardColor, ImageBoundingBox, OCRDetection, PlayerRole, PlayerRosterEntry, TeamColor
from app.infra.vod_source import FrameSample
from app.vision.detection.frame_detectors import CounterObservation


def _make_runtime_backend() -> SequencedOCRBackend:
    return SequencedOCRBackend(
        {
            "blue:operative:in_game": [
                OCRDetection(text="Drew", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=70, bottom=40))
            ],
            "blue:spymaster:in_game": [
                OCRDetection(text="ty", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=40, bottom=40))
            ],
            "red:operative:in_game": [
                OCRDetection(text="near", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=60, bottom=40))
            ],
            "red:spymaster:in_game": [
                OCRDetection(text="shadowsn", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=90, bottom=40))
            ],
            **make_board_responses("RAIL"),
        }
    )


def _make_in_game_frames() -> list[FrameSample]:
    frames = [
        FrameSample(timestamp_sec=0.0, frame_bgr=make_frame(60), frame_index_in_window=0),
        FrameSample(timestamp_sec=1.0, frame_bgr=make_frame(80), frame_index_in_window=1),
        FrameSample(timestamp_sec=2.0, frame_bgr=make_frame(80), frame_index_in_window=2),
    ]
    for frame in frames:
        frame.frame_bgr[60:492, 180:780] = 120
    return frames


def _make_seeded_roster() -> list[PlayerRosterEntry]:
    return [
        PlayerRosterEntry(
            player_name="drew",
            display_name="Drew",
            team_color=TeamColor.BLUE,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="ty",
            display_name="ty",
            team_color=TeamColor.BLUE,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="near",
            display_name="near",
            team_color=TeamColor.RED,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="shadowsn",
            display_name="shadowsn",
            team_color=TeamColor.RED,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
    ]


def _counter_observation(value: int | None) -> CounterObservation:
    return CounterObservation(
        value=value,
        confidence=0.99 if value == 0 else 0.95,
        raw_text="" if value is None else str(value),
        variant_name="raw",
        score=4.0,
    )


def test_smoke_parse_game_cycle_stops_on_winner_banner_and_emits_log_changes() -> None:
    frame_a = make_frame(10)
    frame_b = make_frame(80)
    frame_c = make_frame(80)
    frame_d = make_frame(150)
    for frame in (frame_a, frame_b, frame_c, frame_d):
        frame[60:492, 180:780] = 120
    vod_source = FakeVodSource(
        [
            FrameSample(timestamp_sec=10.0, frame_bgr=frame_a, frame_index_in_window=0),
            FrameSample(timestamp_sec=11.0, frame_bgr=frame_b, frame_index_in_window=1),
            FrameSample(timestamp_sec=12.0, frame_bgr=frame_c, frame_index_in_window=2),
            FrameSample(timestamp_sec=13.0, frame_bgr=frame_d, frame_index_in_window=3),
        ]
    )

    backend = SequencedOCRBackend(
        {
            "blue:operative:in_game": [
                OCRDetection(text="Drew", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=70, bottom=40))
            ],
            "blue:spymaster:in_game": [
                OCRDetection(text="ty", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=40, bottom=40))
            ],
            "red:operative:in_game": [
                OCRDetection(text="near", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=60, bottom=40))
            ],
            "red:spymaster:in_game": [
                OCRDetection(text="shadowsn", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=90, bottom=40))
            ],
            **make_board_responses("ANTARCTICA"),
            "game_log": [
                [
                    OCRDetection(text="ty", confidence=0.98, box=ImageBoundingBox(left=8, top=16, right=30, bottom=34)),
                    OCRDetection(text="THROW", confidence=0.99, box=ImageBoundingBox(left=50, top=14, right=110, bottom=36)),
                    OCRDetection(text="2", confidence=0.97, box=ImageBoundingBox(left=142, top=14, right=156, bottom=36)),
                ],
                [
                    OCRDetection(text="ty", confidence=0.98, box=ImageBoundingBox(left=8, top=16, right=30, bottom=34)),
                    OCRDetection(text="THROW", confidence=0.99, box=ImageBoundingBox(left=50, top=14, right=110, bottom=36)),
                    OCRDetection(text="2", confidence=0.97, box=ImageBoundingBox(left=142, top=14, right=156, bottom=36)),
                ],
                [
                    OCRDetection(text="ty", confidence=0.98, box=ImageBoundingBox(left=8, top=16, right=30, bottom=34)),
                    OCRDetection(text="THROW", confidence=0.99, box=ImageBoundingBox(left=50, top=14, right=110, bottom=36)),
                    OCRDetection(text="2", confidence=0.97, box=ImageBoundingBox(left=142, top=14, right=156, bottom=36)),
                    OCRDetection(text="Drew", confidence=0.92, box=ImageBoundingBox(left=8, top=68, right=40, bottom=86)),
                    OCRDetection(text="ANTARCTICA", confidence=0.91, box=ImageBoundingBox(left=50, top=66, right=130, bottom=88)),
                ],
                [
                    OCRDetection(text="ty", confidence=0.98, box=ImageBoundingBox(left=8, top=16, right=30, bottom=34)),
                    OCRDetection(text="THROW", confidence=0.99, box=ImageBoundingBox(left=50, top=14, right=110, bottom=36)),
                    OCRDetection(text="2", confidence=0.97, box=ImageBoundingBox(left=142, top=14, right=156, bottom=36)),
                    OCRDetection(text="Drew", confidence=0.92, box=ImageBoundingBox(left=8, top=68, right=40, bottom=86)),
                    OCRDetection(text="ANTARCTICA", confidence=0.91, box=ImageBoundingBox(left=50, top=66, right=130, bottom=88)),
                ],
                [
                    OCRDetection(text="ty", confidence=0.98, box=ImageBoundingBox(left=8, top=16, right=30, bottom=34)),
                    OCRDetection(text="THROW", confidence=0.99, box=ImageBoundingBox(left=50, top=14, right=110, bottom=36)),
                    OCRDetection(text="2", confidence=0.97, box=ImageBoundingBox(left=142, top=14, right=156, bottom=36)),
                    OCRDetection(text="Drew", confidence=0.92, box=ImageBoundingBox(left=8, top=68, right=40, bottom=86)),
                    OCRDetection(text="ANTARCTICA", confidence=0.91, box=ImageBoundingBox(left=50, top=66, right=130, bottom=88)),
                ],
            ],
            "left_counter": [
                [OCRDetection(text="8", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
                [OCRDetection(text="8", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
                [OCRDetection(text="8", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
            ],
            "right_counter": [
                [OCRDetection(text="9", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
                [OCRDetection(text="9", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
                [OCRDetection(text="9", confidence=0.95, box=ImageBoundingBox(left=1, top=1, right=10, bottom=10))],
            ],
            "top_banner": [
                [],
                [],
                [],
                [OCRDetection(text="YOUR TEAM WINS!", confidence=0.98, box=ImageBoundingBox(left=1, top=1, right=90, bottom=12))],
            ],
            "end_banner": [[], [], [], []],
        }
    )

    progress_messages: list[str] = []
    checkpoints = []
    snapshot_dir = Path("build/test-temp/smoke-semantic-events")
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="https://www.twitch.tv/videos/2745360291",
        start_sec=10.0,
        duration_sec=30.0,
        chunk_duration_sec=2.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        snapshot_dir=snapshot_dir,
        progress_callback=progress_messages.append,
        checkpoint_callback=checkpoints.append,
        checkpoint_interval_sec=1.0,
        visible_log_mode="full",
    )

    assert result.stop_reason in {"winner_banner", "assassin"}
    assert result.stop_sec in {11.0, 13.0}
    assert result.game_record is not None
    assert len(result.change_events) == 2
    assert result.change_events[0].new_events[0]["event_type"] == "clue"
    assert result.change_events[1].new_events[0]["event_type"] == "guess"
    assert result.first_frame_snapshot_path is not None
    assert Path(result.first_frame_snapshot_path).exists()
    assert result.start_snapshot_path is not None
    assert Path(result.start_snapshot_path).exists()
    assert result.roi_probe_overlay_path is not None
    assert Path(result.roi_probe_overlay_path).exists()
    assert result.roi_probe_crop_paths
    assert all(Path(path).exists() for path in result.roi_probe_crop_paths.values())
    assert all(event.snapshot_path is not None for event in result.change_events)
    assert all(Path(event.snapshot_path).exists() for event in result.change_events if event.snapshot_path is not None)
    assert vod_source.yielded >= 2
    assert vod_source.calls
    assert any(message.startswith("[chunk]") for message in progress_messages)
    assert any(message.startswith("[frame] 10.000s") for message in progress_messages)
    assert any(message.startswith("[log-change]") for message in progress_messages)
    assert any(message.startswith("[events]") for message in progress_messages)
    assert any(message.startswith("[stop]") for message in progress_messages)
    assert checkpoints
    assert checkpoints[-1].runtime_metrics["frames"] >= 1
    assert checkpoints[-1].change_events


def test_smoke_parse_game_cycle_emits_persistent_banner_clue_once(monkeypatch) -> None:
    frame_a = make_frame(60)
    frame_b = make_frame(60)
    frame_c = make_frame(60)
    for frame in (frame_a, frame_b, frame_c):
        frame[60:492, 180:780] = 120
    vod_source = FakeVodSource(
        [
            FrameSample(timestamp_sec=10.0, frame_bgr=frame_a, frame_index_in_window=0),
            FrameSample(timestamp_sec=11.0, frame_bgr=frame_b, frame_index_in_window=1),
            FrameSample(timestamp_sec=12.0, frame_bgr=frame_c, frame_index_in_window=2),
        ]
    )

    backend = SequencedOCRBackend(
        {
            "blue:operative:in_game": [
                OCRDetection(text="Drew", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=70, bottom=40))
            ],
            "blue:spymaster:in_game": [
                OCRDetection(text="ty", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=40, bottom=40))
            ],
            "red:operative:in_game": [
                OCRDetection(text="near", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=60, bottom=40))
            ],
            "red:spymaster:in_game": [
                OCRDetection(text="shadowsn", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=90, bottom=40))
            ],
            **make_board_responses("ANTARCTICA"),
        }
    )

    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda frame, roi_config, ocr_backend: "WAIT FOR YOUR TURN, Drew ARE GUESSING",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counters",
        lambda frame, roi_config, ocr_backend: (8, 9),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda frame, *, roi_config, ocr_backend: ("ANIMAL", "2"),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_log",
        lambda frame, roi_config, ocr_backend, roster, board_state, timestamp_sec: [],
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="https://www.twitch.tv/videos/2745360291",
        start_sec=10.0,
        duration_sec=5.0,
        chunk_duration_sec=5.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
    )

    assert result.stop_reason == "window_exhausted"
    assert len(result.change_events) == 1
    assert len(result.change_events[0].new_events) == 1
    assert result.change_events[0].new_events[0]["event_type"] == "clue"
    assert result.change_events[0].new_events[0]["clue_text"] == "ANIMAL"


def test_should_probe_visible_log_from_state_skips_stable_quiet_banner_slice() -> None:
    state = SmokeRuntimeState()
    stable_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="ANIMAL",
        clue_count="2",
        timestamp_sec=100.0,
        sequence_index=0,
        confidence=0.9,
    )
    stable_guess = GuessEvent(
        player_name="Drew",
        word="DRAGON",
        card_color=CardColor.BLUE,
        timestamp_sec=101.0,
        sequence_index=1,
        confidence=0.84,
    )
    state.visible_log.previous_visible_events = [stable_clue, stable_guess]
    state.visible_log.quiet_log_frame_count = 6
    state.active_clue_window = ActiveClueWindow(
        clue_text="ANIMAL",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=100.0,
        last_seen_ts=106.0,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=106.0,
        top_banner_text="WAIT FOR YOUR TURN, Drew ARE GUESSING",
        clue_text="ANIMAL",
        clue_count="2",
    )

    assert not _should_probe_visible_log_from_state(
        state,
        log_changed=False,
        banner_observation=banner,
    )


def test_should_probe_visible_log_from_state_reprobes_when_banner_signature_changes() -> None:
    state = SmokeRuntimeState()
    state.visible_log.last_parsed_log_fingerprint = "same-log"
    state.visible_log.last_parsed_banner_signature = ("ANIMAL", "2")
    state.visible_log.last_parsed_active_window_signature = ("ANIMAL", "2")
    state.visible_log.last_parsed_counter_signature = (8, 9)
    state.visible_log.quiet_log_frame_count = 0
    state.active_clue_window = ActiveClueWindow(
        clue_text="ANIMAL",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=100.0,
        last_seen_ts=106.0,
        sources={"banner", "visible_log"},
    )
    state.last_left_counter = 8
    state.last_right_counter = 9

    assert _should_probe_visible_log_from_state(
        state,
        log_changed=False,
        banner_observation=BannerObservation(
            timestamp_sec=108.0,
            top_banner_text="WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
            clue_text="OCEAN",
            clue_count="1",
        ),
        log_fingerprint="same-log",
    )


def test_should_probe_visible_log_from_state_throttles_noisy_changed_frames() -> None:
    state = SmokeRuntimeState()
    state.visible_log.last_log_parse_ts = 100.0
    state.visible_log.last_parsed_banner_signature = ("OCEAN", "3")

    assert not _should_probe_visible_log_from_state(
        state,
        log_changed=True,
        banner_observation=BannerObservation(
            timestamp_sec=102.0,
            top_banner_text="TAP ON CARDS YOU THINK MATCH THE CLUE",
            clue_text="OCEAN",
            clue_count="3",
        ),
        log_fingerprint="changed-noise",
    )


def test_filter_visible_log_events_for_runtime_drops_conflicting_unconfirmed_slice() -> None:
    state = SmokeRuntimeState()
    state.active_clue_window = ActiveClueWindow(
        clue_text="ANIMAL",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=100.0,
        last_seen_ts=104.0,
        sources={"banner"},
    )
    banner = BannerObservation(
        timestamp_sec=104.0,
        top_banner_text="WAIT FOR YOUR TURN, Drew ARE GUESSING",
        clue_text="ANIMAL",
        clue_count="2",
    )
    conflicting_slice = [
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="OE",
            clue_count="2",
            timestamp_sec=104.0,
            sequence_index=0,
            confidence=0.08,
        )
    ]

    assert _filter_visible_log_events_for_runtime(
        state,
        conflicting_slice,
        banner_observation=banner,
    ) == []


def test_same_team_low_confidence_fragment_does_not_replace_active_clue() -> None:
    state = SmokeRuntimeState()
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=68.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=68.0,
        top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
        clue_text="WOMEN",
        clue_count="3",
    )
    fragment = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="MEN",
        clue_count="4",
        timestamp_sec=68.0,
        sequence_index=0,
        confidence=0.26467961968735987,
    )

    assert _filter_visible_log_events_for_runtime(
        state,
        [fragment],
        banner_observation=banner,
    ) == []
    assert state.active_clue_window.clue_text == "WOMEN"
    assert state.active_clue_window.clue_count == "3"


def test_fragment_candidate_becomes_review_only_not_committed_turn() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="WOMEN",
                clue_count="3",
                timestamp_sec=62.0,
                sequence_index=0,
                confidence=0.97,
            )
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=68.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=68.0,
        top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
        clue_text="WOMEN",
        clue_count="3",
    )
    fragment = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="MEN",
        clue_count="4",
        timestamp_sec=68.0,
        sequence_index=0,
        confidence=0.26467961968735987,
    )

    filtered = _filter_visible_log_events_for_runtime(
        state,
        [fragment],
        banner_observation=banner,
    )
    committed = _commit_visible_log_events(state, filtered, timestamp_sec=68.0)

    assert committed == []
    assert len([event for event in state.history if isinstance(event, ClueEvent)]) == 1
    assert state.history[0].clue_text == "WOMEN"
    assert state.history[0].clue_count == "3"


def test_later_guesses_attach_to_original_active_clue_after_fragment_suppression() -> None:
    clue_event = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="WOMEN",
        clue_count="3",
        timestamp_sec=62.0,
        sequence_index=0,
        confidence=0.97,
    )
    state = SmokeRuntimeState(history=[clue_event])
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=68.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=83.0,
        top_banner_text="WAIT FOR YOUR TURN, near ARE GUESSING",
        clue_text="WOMEN",
        clue_count="3",
    )
    fragment = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="MEN",
        clue_count="4",
        timestamp_sec=68.0,
        sequence_index=0,
        confidence=0.26467961968735987,
    )
    guess = GuessEvent(
        player_name="unknown",
        word="GOLDILOCK",
        card_color=CardColor.RED,
        timestamp_sec=83.0,
        sequence_index=14,
        confidence=0.88,
    )

    filtered = _filter_visible_log_events_for_runtime(
        state,
        [fragment, guess],
        banner_observation=banner,
    )
    committed = _commit_visible_log_events(state, filtered, timestamp_sec=83.0)
    _update_active_clue_window(state, source="visible_log", events=filtered, timestamp_sec=83.0)

    assert filtered == [guess]
    assert committed == [guess]
    assert len([event for event in state.history if isinstance(event, ClueEvent)]) == 1
    assert state.history[0].clue_text == "WOMEN"
    assert state.active_clue_window is not None
    assert state.active_clue_window.clue_text == "WOMEN"
    assert state.active_clue_window.clue_count == "3"


def test_banner_supported_active_clue_beats_conflicting_visible_log_candidate() -> None:
    state = SmokeRuntimeState()
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=68.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=68.0,
        top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
        clue_text="WOMEN",
        clue_count="3",
    )
    conflicting_visible = [
        ClueEvent(
            team_color=TeamColor.RED,
            spymaster_name="Cherry",
            clue_text="MEN",
            clue_count="4",
            timestamp_sec=68.0,
            sequence_index=0,
            confidence=0.26467961968735987,
        )
    ]

    assert _filter_visible_log_events_for_runtime(
        state,
        conflicting_visible,
        banner_observation=banner,
    ) == []


def test_no_new_clue_commit_during_guessing_phase() -> None:
    state = SmokeRuntimeState()
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=115.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=120.5,
        top_banner_text="TAP ON CARDS YOU THINK MATCH THE CLUE",
        clue_text="WOMEN",
        clue_count="3",
    )
    stale_candidate = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="CHERRY",
        clue_count="1",
        timestamp_sec=120.5,
        sequence_index=0,
        confidence=0.74,
    )

    assert _filter_visible_log_events_for_runtime(
        state,
        [stale_candidate],
        banner_observation=banner,
    ) == []


def test_stale_log_and_header_text_do_not_create_clues() -> None:
    state = SmokeRuntimeState()
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=120.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=124.5,
        top_banner_text="WAIT FOR LUKE TO GIVE YOU A CLUE",
        clue_text=None,
        clue_count=None,
    )
    contaminated_candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="luke",
        clue_text="JLEIILERGAMELOGWOMENESDTE",
        clue_count="3",
        timestamp_sec=124.5,
        sequence_index=0,
        confidence=0.72,
    )

    assert _filter_visible_log_events_for_runtime(
        state,
        [contaminated_candidate],
        banner_observation=banner,
    ) == []


def test_same_team_same_text_same_count_merges_despite_spymaster_drift() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text="IRELAND",
                clue_count="2",
                timestamp_sec=239.0,
                sequence_index=0,
                confidence=0.92,
            )
        ]
    )
    ireland_repeat = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="Iy",
        clue_text="IRELAND",
        clue_count="2",
        timestamp_sec=243.5,
        sequence_index=0,
        confidence=0.81,
    )

    committed = _commit_visible_log_events(state, [ireland_repeat], timestamp_sec=243.5)

    assert committed == []
    clue_history = [event for event in state.history if isinstance(event, ClueEvent)]
    assert len(clue_history) == 1
    assert clue_history[0].clue_text == "IRELAND"
    assert clue_history[0].clue_count == "2"


def test_counter_zero_does_not_stop_on_single_bad_read(monkeypatch) -> None:
    frames = [
        FrameSample(timestamp_sec=0.0, frame_bgr=make_frame(60), frame_index_in_window=0),
        FrameSample(timestamp_sec=1.0, frame_bgr=make_frame(60), frame_index_in_window=1),
        FrameSample(timestamp_sec=2.0, frame_bgr=make_frame(60), frame_index_in_window=2),
    ]
    for frame in frames:
        frame.frame_bgr[60:492, 180:780] = 120
    vod_source = FakeVodSource(frames)
    backend = SequencedOCRBackend(
        {
            "blue:operative:in_game": [
                OCRDetection(text="Drew", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=70, bottom=40))
            ],
            "blue:spymaster:in_game": [
                OCRDetection(text="ty", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=40, bottom=40))
            ],
            "red:operative:in_game": [
                OCRDetection(text="near", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=60, bottom=40))
            ],
            "red:spymaster:in_game": [
                OCRDetection(text="shadowsn", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=90, bottom=40))
            ],
            **make_board_responses("ANTARCTICA"),
        }
    )

    observations = iter(
        [
            (
                CounterObservation(value=8, confidence=0.95, raw_text="8", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.95, raw_text="0", variant_name="adaptive_threshold", score=3.9),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=8, confidence=0.95, raw_text="8", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
        ]
    )

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_counter_observations", lambda *args, **kwargs: next(observations))
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_top_banner_text", lambda *args, **kwargs: "")
    monkeypatch.setattr("app.runtime.smoke.cycle.runner._parse_center_clue_banner", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_log", lambda *args, **kwargs: [])
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
    )

    assert result.stop_reason == "window_exhausted"
    assert result.stop_sec == 2.0
    assert result.game_record is not None


def test_contradictory_raw_text_2_does_not_confirm_zero() -> None:
    counter_state = CounterRuntimeState(stable_value=2)

    first = _update_counter_runtime_state(
        counter_state,
        CounterObservation(value=0, confidence=0.99, raw_text="2", variant_name="bright_text_mask", score=4.0),
        supporting_end_signal=False,
    )
    second = _update_counter_runtime_state(
        counter_state,
        CounterObservation(value=0, confidence=0.99, raw_text="2", variant_name="bright_text_mask", score=4.0),
        supporting_end_signal=False,
    )

    assert first == 2
    assert second == 2
    assert counter_state.stable_value == 2
    assert counter_state.zero_streak == 0
    assert counter_state.confirmed_zero is False


def test_real_zero_raw_text_0_still_confirms_after_required_streak() -> None:
    counter_state = CounterRuntimeState(stable_value=2)

    first = _update_counter_runtime_state(
        counter_state,
        CounterObservation(value=0, confidence=0.97, raw_text="0", variant_name="bright_text_mask", score=4.0),
        supporting_end_signal=False,
    )
    second = _update_counter_runtime_state(
        counter_state,
        CounterObservation(value=0, confidence=0.97, raw_text="0", variant_name="bright_text_mask", score=4.0),
        supporting_end_signal=False,
    )
    third = _update_counter_runtime_state(
        counter_state,
        CounterObservation(value=0, confidence=0.97, raw_text="0", variant_name="bright_text_mask", score=4.0),
        supporting_end_signal=False,
    )

    assert first == 2
    assert second == 2
    assert third == 0
    assert counter_state.stable_value == 0
    assert counter_state.zero_streak == 3
    assert counter_state.confirmed_zero is True


def test_first_frame_strong_zero_needs_repeat_without_prior_counter() -> None:
    counter_state = CounterRuntimeState()

    first = _update_counter_runtime_state(
        counter_state,
        CounterObservation(
            value=0,
            confidence=0.999,
            raw_text="0",
            variant_name="grayscale_upscale",
            score=4.0,
        ),
        supporting_end_signal=False,
    )
    second = _update_counter_runtime_state(
        counter_state,
        CounterObservation(
            value=0,
            confidence=0.999,
            raw_text="0",
            variant_name="grayscale_upscale",
            score=4.0,
        ),
        supporting_end_signal=False,
    )

    assert first is None
    assert second == 0
    assert counter_state.zero_streak == 2
    assert counter_state.confirmed_zero is True


def test_banner_candidate_requires_repeat_before_promotion_after_first_turn() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="WOMEN",
                clue_count="3",
                timestamp_sec=62.0,
                sequence_index=0,
                confidence=0.97,
            ),
            GuessEvent(
                player_name="near",
                word="PURSE",
                card_color=CardColor.RED,
                timestamp_sec=65.0,
                sequence_index=1,
                confidence=0.84,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=65.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=120.0,
        top_banner_text="WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
        clue_text="ANIMAL",
        clue_count="2",
    )
    candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="ANIMAL",
        clue_count="2",
        timestamp_sec=120.0,
        sequence_index=0,
        confidence=0.97,
    )

    first = _observe_clue_candidate(
        state,
        candidate,
        source="banner",
        frame_phase="spymaster_entering_clue",
        banner_observation=banner,
        timestamp_sec=120.0,
        saw_same_frame_guesses=False,
    )
    second = _observe_clue_candidate(
        state,
        candidate.model_copy(update={"timestamp_sec": 121.0}),
        source="banner",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=121.0,
            top_banner_text=banner.top_banner_text,
            clue_text=banner.clue_text,
            clue_count=banner.clue_count,
        ),
        timestamp_sec=121.0,
        saw_same_frame_guesses=False,
    )

    assert first is None
    assert second is not None
    assert second.clue_text == "ANIMAL"
    assert second.clue_count == "2"


def test_cross_team_contaminated_candidate_does_not_open_new_turn() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="WOMEN",
                clue_count="3",
                timestamp_sec=62.0,
                sequence_index=0,
                confidence=0.97,
            ),
            GuessEvent(
                player_name="near",
                word="PURSE",
                card_color=CardColor.RED,
                timestamp_sec=70.0,
                sequence_index=1,
                confidence=0.84,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=118.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    banner = BannerObservation(
        timestamp_sec=120.0,
        top_banner_text="WAIT FOR LUKE TO GIVE YOU A CLUE",
        clue_text=None,
        clue_count=None,
    )
    candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="WIWOMEN",
        clue_count="3",
        timestamp_sec=120.0,
        sequence_index=0,
        confidence=0.88,
    )

    promoted = _observe_clue_candidate(
        state,
        candidate,
        source="visible_log",
        frame_phase="between_turns",
        banner_observation=banner,
        timestamp_sec=120.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is None
    assert state.pending_clue is not None
    assert "cross_team_overlap" in state.pending_clue.contamination_flags


def test_first_clean_visible_log_clue_promotes_on_single_strong_frame() -> None:
    state = SmokeRuntimeState()
    candidate = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="Cherry",
        clue_text="WOMEN",
        clue_count="3",
        timestamp_sec=62.0,
        sequence_index=0,
        confidence=0.92,
    )

    promoted = _observe_clue_candidate(
        state,
        candidate,
        source="visible_log",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=62.0,
            top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
            clue_text=None,
            clue_count=None,
        ),
        timestamp_sec=62.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is not None
    assert promoted.clue_text == "WOMEN"


def test_later_clean_visible_log_clue_promotes_on_single_strong_frame_after_old_turn_ages_out() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="WOMEN",
                clue_count="3",
                timestamp_sec=72.0,
                sequence_index=0,
                confidence=0.97,
            )
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=72.0,
        last_seen_ts=120.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="IRELAND",
        clue_count="2",
        timestamp_sec=239.0,
        sequence_index=0,
        confidence=0.92,
    )

    promoted = _observe_clue_candidate(
        state,
        candidate,
        source="visible_log",
        frame_phase="between_turns",
        banner_observation=BannerObservation(
            timestamp_sec=239.0,
            top_banner_text="WAIT FOR YOUR TURN",
            clue_text=None,
            clue_count=None,
        ),
        timestamp_sec=239.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is not None
    assert promoted.clue_text == "IRELAND"
    assert promoted.clue_count == "2"


def test_low_confidence_visible_log_clue_with_same_frame_guesses_stays_uncommitted() -> None:
    state = SmokeRuntimeState()
    candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="unknown",
        clue_text="ANLUONTRE",
        clue_count="4",
        timestamp_sec=268.5,
        sequence_index=0,
        confidence=0.12,
    )
    banner = BannerObservation(
        timestamp_sec=268.5,
        top_banner_text="WAIT FOR YOUR TURN, near ARE GUESSING",
        clue_text=None,
        clue_count=None,
    )

    first = _observe_clue_candidate(
        state,
        candidate,
        source="visible_log",
        frame_phase="between_turns",
        banner_observation=banner,
        timestamp_sec=268.5,
        saw_same_frame_guesses=True,
    )
    second = _observe_clue_candidate(
        state,
        candidate.model_copy(update={"timestamp_sec": 269.0}),
        source="visible_log",
        frame_phase="between_turns",
        banner_observation=BannerObservation(
            timestamp_sec=269.0,
            top_banner_text=banner.top_banner_text,
            clue_text=None,
            clue_count=None,
        ),
        timestamp_sec=269.0,
        saw_same_frame_guesses=True,
    )

    assert first is None
    assert second is None
    assert state.pending_clue is not None


def test_rejected_clue_candidate_records_diagnostic() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="WOMEN",
                clue_count="3",
                timestamp_sec=62.0,
                sequence_index=0,
                confidence=0.97,
            )
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="WOMEN",
        clue_count="3",
        team_color=TeamColor.RED,
        first_seen_ts=62.0,
        last_seen_ts=120.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    candidate = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="luke",
        clue_text="IRELAND",
        clue_count="2",
        timestamp_sec=124.0,
        sequence_index=0,
        confidence=0.93,
    )

    promoted = _observe_clue_candidate(
        state,
        candidate,
        source="visible_log",
        frame_phase="operatives_guessing",
        banner_observation=BannerObservation(
            timestamp_sec=124.0,
            top_banner_text="TAP ON CARDS YOU THINK MATCH THE CLUE",
            clue_text="IRELAND",
            clue_count="2",
        ),
        timestamp_sec=124.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is None
    assert state.clue_candidate_diagnostics
    diagnostic = state.clue_candidate_diagnostics[-1]
    assert diagnostic["clue_text"] == "IRELAND"
    assert diagnostic["open_new_turn_rejected"] is True
    assert diagnostic["promotion_rejected"] is False
    assert diagnostic["active_clue_signature"] == ["WOMEN", "3"]
    assert diagnostic["strict_signature_frames"] == 1


def test_repeated_confirmed_successor_clue_replaces_stale_active_window() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="MATERIAL",
                clue_count="6",
                timestamp_sec=100.0,
                sequence_index=0,
                confidence=0.97,
            ),
            GuessEvent(
                player_name="unknown",
                word="SUIT",
                card_color=CardColor.NEUTRAL,
                timestamp_sec=118.0,
                sequence_index=1,
                confidence=0.9,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="MATERIAL",
        clue_count="6",
        team_color=TeamColor.RED,
        first_seen_ts=100.0,
        last_seen_ts=128.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )

    promoted = None
    for timestamp_sec in (130.0, 132.0, 134.0):
        candidate = ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="OCEAN",
            clue_count="3",
            timestamp_sec=timestamp_sec,
            sequence_index=0,
            confidence=0.94,
        )
        promoted = _observe_clue_candidate(
            state,
            candidate,
            source="visible_log",
            frame_phase="guess_confirm",
            banner_observation=BannerObservation(
                timestamp_sec=timestamp_sec,
                top_banner_text="TAP TO CONFIRM",
                clue_text="OCEAN",
                clue_count="3",
            ),
            timestamp_sec=timestamp_sec,
            saw_same_frame_guesses=False,
        )

    assert promoted is not None
    assert promoted.clue_text == "OCEAN"
    assert promoted.clue_count == "3"
    assert promoted.team_color is TeamColor.BLUE


def test_black_guess_becomes_pending_not_stop_on_first_frame() -> None:
    state = SmokeRuntimeState()
    guess = GuessEvent(
        player_name="unknown",
        word="LEPRECHAUN",
        card_color=CardColor.BLACK,
        timestamp_sec=276.0,
        sequence_index=0,
        confidence=0.2,
    )

    first = _observe_pending_assassin_guess(
        state,
        evidence_events=[guess],
        frame_phase="guess_confirm",
        winner_visible=False,
        timestamp_sec=276.0,
    )
    second = _observe_pending_assassin_guess(
        state,
        evidence_events=[guess.model_copy(update={"timestamp_sec": 276.5})],
        frame_phase="guess_confirm",
        winner_visible=False,
        timestamp_sec=276.5,
    )

    assert first is None
    assert second is None
    assert state.pending_assassin_guess is not None
    assert state.pending_assassin_guess.event.word == "LEPRECHAUN"


def test_black_guess_confirms_after_repeated_high_confidence_evidence() -> None:
    state = SmokeRuntimeState()
    guess = GuessEvent(
        player_name="unknown",
        word="ASSASSIN",
        card_color=CardColor.BLACK,
        timestamp_sec=276.0,
        sequence_index=0,
        confidence=0.72,
    )

    first = _observe_pending_assassin_guess(
        state,
        evidence_events=[guess],
        frame_phase="guess_confirm",
        winner_visible=False,
        timestamp_sec=276.0,
    )
    second = _observe_pending_assassin_guess(
        state,
        evidence_events=[guess.model_copy(update={"timestamp_sec": 276.5})],
        frame_phase="guess_confirm",
        winner_visible=False,
        timestamp_sec=276.5,
    )

    assert first is None
    assert second is not None
    assert second.word == "ASSASSIN"


def test_smoke_parse_game_cycle_records_counter_zero_diagnostic(monkeypatch) -> None:
    frames = [
        FrameSample(timestamp_sec=0.0, frame_bgr=make_frame(60), frame_index_in_window=0),
        FrameSample(timestamp_sec=1.0, frame_bgr=make_frame(60), frame_index_in_window=1),
        FrameSample(timestamp_sec=2.0, frame_bgr=make_frame(60), frame_index_in_window=2),
    ]
    for frame in frames:
        frame.frame_bgr[60:492, 180:780] = 120
    vod_source = FakeVodSource(frames)
    backend = SequencedOCRBackend(
        {
            "blue:operative:in_game": [
                OCRDetection(text="Drew", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=70, bottom=40))
            ],
            "blue:spymaster:in_game": [
                OCRDetection(text="ty", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=40, bottom=40))
            ],
            "red:operative:in_game": [
                OCRDetection(text="near", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=60, bottom=40))
            ],
            "red:spymaster:in_game": [
                OCRDetection(text="shadowsn", confidence=0.95, box=ImageBoundingBox(left=20, top=20, right=90, bottom=40))
            ],
            **make_board_responses("ANTARCTICA"),
        }
    )

    observations = iter(
        [
            (
                CounterObservation(value=1, confidence=0.95, raw_text="1", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
        ]
    )

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_counter_observations", lambda *args, **kwargs: next(observations))
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda *args, **kwargs: "",
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner._parse_center_clue_banner", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_log", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.has_play_next_game",
        lambda *args, **kwargs: False,
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
    )

    assert result.stop_reason == "counter_zero"
    assert result.counter_stop_diagnostics
    diagnostic = result.counter_stop_diagnostics[-1]
    assert diagnostic["timestamp_sec"] == 1.0
    assert diagnostic["left"]["raw_text"] == "0"
    assert diagnostic["left"]["confirmed_zero"] is True
    assert diagnostic["left"]["zero_streak"] >= 1


def test_track_record_builds_seeded_roster_record_without_board_or_semantic_parsers(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()

    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_board_words",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("board parser should not run")),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_log",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("visible log parser should not run")),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("center clue parser should not run")),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_events",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("board reveal detector should not run")),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._attempt_final_counter_zero_guess_recovery",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("final recovery should not run")),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_top_banner_text", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counter_observations",
        lambda *args, **kwargs: (_counter_observation(0), _counter_observation(9)),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        seeded_roster=_make_seeded_roster(),
        parse_goal="track_record",
    )

    assert result.stop_reason == "counter_zero"
    assert result.game_record is not None
    assert [player.display_name for player in result.game_record.players] == [
        "Drew",
        "ty",
        "near",
        "shadowsn",
    ]
    assert result.game_record.turns == []
    assert result.game_record.winner_team is TeamColor.BLUE
    assert result.game_record.win_reason.value == "counter_zero"
    assert result.game_record.parse_confidence == 0.98
    assert result.board_words == []
    assert result.runtime_metrics["visible_log_parses"] == 0
    assert result.validation_inputs["parse_goal"] == "track_record"


def test_track_record_stops_live_roster_ocr_after_roster_lock(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()
    parse_roster_calls = 0

    def fake_parse_rosters(*args, **kwargs):
        nonlocal parse_roster_calls
        parse_roster_calls += 1
        return _make_seeded_roster()

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_rosters", fake_parse_rosters)
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda *args, **kwargs: "",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counter_observations",
        lambda *args, **kwargs: (_counter_observation(8), _counter_observation(9)),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.has_play_next_game",
        lambda *args, **kwargs: False,
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        parse_goal="track_record",
    )

    assert result.stop_reason == "window_exhausted"
    assert result.game_record is not None
    assert [player.display_name for player in result.game_record.players] == [
        "Drew",
        "ty",
        "near",
        "shadowsn",
    ]
    assert parse_roster_calls == 1


def test_track_record_right_counter_zero_returns_red_winner(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_top_banner_text", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counter_observations",
        lambda *args, **kwargs: (_counter_observation(8), _counter_observation(0)),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        seeded_roster=_make_seeded_roster(),
        parse_goal="track_record",
    )

    assert result.stop_reason == "counter_zero"
    assert result.game_record is not None
    assert result.game_record.winner_team is TeamColor.RED
    assert result.game_record.win_reason.value == "counter_zero"
    assert result.game_record.turns == []


def test_track_record_unresolved_winner_emits_review_flag(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_top_banner_text", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counter_observations",
        lambda *args, **kwargs: (_counter_observation(8), _counter_observation(9)),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        seeded_roster=_make_seeded_roster(),
        parse_goal="track_record",
    )

    assert result.stop_reason == "window_exhausted"
    assert result.game_record is not None
    assert result.game_record.winner_team is None
    assert result.game_record.turns == []
    assert result.review_items
    assert result.review_items[0]["reason"] == "Winner could not be determined in track_record parse"


def test_final_counter_zero_recovery_aggregates_reveal_votes_across_frames() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    _record_final_recovery_vote(
        vote_state,
        key=(1, 0),
        event=GuessEvent(
            player_name="unknown",
            word="RAIL",
            card_color=CardColor.BLUE,
            timestamp_sec=735.0,
            sequence_index=5,
            confidence=0.82,
        ),
        source="board",
    )
    _record_final_recovery_vote(
        vote_state,
        key=(1, 1),
        event=GuessEvent(
            player_name="unknown",
            word="THORN",
            card_color=CardColor.BLUE,
            timestamp_sec=737.0,
            sequence_index=6,
            confidence=0.8,
        ),
        source="board",
    )
    _record_final_recovery_vote(
        vote_state,
        key=(1, 1),
        event=GuessEvent(
            player_name="unknown",
            word="THORN",
            card_color=CardColor.BLUE,
            timestamp_sec=738.0,
            sequence_index=6,
            confidence=0.84,
        ),
        source="visible_log",
    )

    finalized = _finalize_final_recovery_votes(vote_state, target_count=2)

    assert [event.word for event in finalized] == ["RAIL", "THORN"]
    assert all(event.card_color is CardColor.BLUE for event in finalized)


def test_final_recovery_prefers_repeated_blue_over_single_neutral_for_same_word() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    _record_final_recovery_vote(
        vote_state,
        key=(1, 0),
        event=GuessEvent(
            player_name="unknown",
            word="RAIL",
            card_color=CardColor.NEUTRAL,
            timestamp_sec=734.0,
            sequence_index=5,
            confidence=0.62,
        ),
        source="board",
    )
    _record_final_recovery_vote(
        vote_state,
        key=(1, 0),
        event=GuessEvent(
            player_name="unknown",
            word="RAIL",
            card_color=CardColor.BLUE,
            timestamp_sec=735.0,
            sequence_index=5,
            confidence=0.78,
        ),
        source="board",
    )
    _record_final_recovery_vote(
        vote_state,
        key=(1, 0),
        event=GuessEvent(
            player_name="unknown",
            word="RAIL",
            card_color=CardColor.BLUE,
            timestamp_sec=736.0,
            sequence_index=5,
            confidence=0.81,
        ),
        source="visible_log",
    )

    finalized = _finalize_final_recovery_votes(
        vote_state,
        target_count=1,
        preferred_team_color=TeamColor.BLUE,
    )

    assert len(finalized) == 1
    assert finalized[0].word == "RAIL"
    assert finalized[0].card_color is CardColor.BLUE


def test_final_recovery_prefers_late_strong_blue_near_stop_over_older_neutral() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    for timestamp_sec in (741.0, 748.0, 756.0, 766.0):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.NEUTRAL,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.66,
            ),
            source="board",
        )

    _record_final_recovery_vote(
        vote_state,
        key=(1, 1),
        event=GuessEvent(
            player_name="unknown",
            word="THORN",
            card_color=CardColor.BLUE,
            timestamp_sec=767.0,
            sequence_index=6,
            confidence=0.917,
        ),
        source="board",
    )
    _record_final_recovery_vote(
        vote_state,
        key=(1, 1),
        event=GuessEvent(
            player_name="unknown",
            word="THORN",
            card_color=CardColor.BLUE,
            timestamp_sec=767.5,
            sequence_index=6,
            confidence=0.892,
        ),
        source="board",
    )

    finalized = _finalize_final_recovery_votes(
        vote_state,
        target_count=1,
        preferred_team_color=TeamColor.BLUE,
    )

    assert len(finalized) == 1
    assert finalized[0].word == "THORN"
    assert finalized[0].card_color is CardColor.BLUE


def test_final_recovery_flips_thorn_like_word_from_long_neutral_run_to_late_blue() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    for timestamp_sec in range(741, 767):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.NEUTRAL,
                timestamp_sec=float(timestamp_sec),
                sequence_index=6,
                confidence=0.6556,
            ),
            source="board",
        )

    for timestamp_sec in (767.0, 768.0):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.9034,
            ),
            source="board",
        )

    finalized = _finalize_final_recovery_votes(
        vote_state,
        target_count=1,
        preferred_team_color=TeamColor.BLUE,
    )

    assert len(finalized) == 1
    assert finalized[0].word == "THORN"
    assert finalized[0].card_color is CardColor.BLUE


def test_final_recovery_does_not_flip_without_recent_team_evidence() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    for timestamp_sec in (741.0, 742.0, 743.0, 744.0, 745.0):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.91,
            ),
            source="board",
        )

    for timestamp_sec in (760.0, 761.0, 762.0, 763.0, 764.0, 765.0, 766.0, 767.0, 768.0, 769.0, 770.0, 771.0):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.NEUTRAL,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.66,
            ),
            source="board",
        )

    finalized = _finalize_final_recovery_votes(
        vote_state,
        target_count=1,
        preferred_team_color=TeamColor.BLUE,
    )

    assert len(finalized) == 1
    assert finalized[0].word == "THORN"
    assert finalized[0].card_color is CardColor.NEUTRAL


def test_final_recovery_prefers_active_team_color_over_enemy_reveals() -> None:
    vote_state: dict[tuple[int, int], dict[str, object]] = {}

    for timestamp_sec in (767.0, 767.5):
        _record_final_recovery_vote(
            vote_state,
            key=(1, 0),
            event=GuessEvent(
                player_name="unknown",
                word="RAIL",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=5,
                confidence=0.89,
            ),
            source="board",
        )
        _record_final_recovery_vote(
            vote_state,
            key=(1, 1),
            event=GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.9,
            ),
            source="board",
        )
        _record_final_recovery_vote(
            vote_state,
            key=(1, 2),
            event=GuessEvent(
                player_name="unknown",
                word="BRAIN",
                card_color=CardColor.RED,
                timestamp_sec=timestamp_sec,
                sequence_index=7,
                confidence=0.96,
            ),
            source="board",
        )

    finalized = _finalize_final_recovery_votes(
        vote_state,
        target_count=2,
        preferred_team_color=TeamColor.BLUE,
    )

    assert [(event.word, event.card_color) for event in finalized] == [
        ("RAIL", CardColor.BLUE),
        ("THORN", CardColor.BLUE),
    ]


def test_final_recovery_runs_before_counter_zero_stop(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    candidate_calls: list[float] = []
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda frame, roi_config, ocr_backend: "WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda frame, *, roi_config, ocr_backend: ("PENETRATE", "2"),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_log",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._attempt_final_counter_zero_guess_recovery",
        _attempt_final_counter_zero_guess_recovery,
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_candidates",
        lambda frame, **kwargs: candidate_calls.append(kwargs["timestamp_sec"]) or {},
    )

    board_state = BoardState(
        cells=[
            BoardCell(
                row=0,
                col=0,
                word="RAIL",
                confidence=1.0,
                box=ImageBoundingBox(left=0, top=0, right=10, bottom=10),
            )
        ]
    )
    runtime_state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="ty",
                clue_text="PENETRATE",
                clue_count="2",
                timestamp_sec=0.0,
                sequence_index=0,
                confidence=0.99,
            )
        ],
        active_clue_window=ActiveClueWindow(
            clue_text="PENETRATE",
            clue_count="2",
            team_color=TeamColor.BLUE,
            first_seen_ts=0.0,
            last_seen_ts=1.0,
            confidence=0.99,
            sources={"test"},
            emitted=True,
        ),
    )
    frame = _make_in_game_frames()[1].frame_bgr

    _attempt_final_counter_zero_guess_recovery(
        frame=frame,
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        roi_config=make_roi_config(),
        ocr_backend=_make_runtime_backend(),
        roster=[],
        board_state=board_state,
        runtime_state=runtime_state,
        banner_observation=BannerObservation(
            timestamp_sec=1.0,
            top_banner_text="WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
            clue_text="PENETRATE",
            clue_count="2",
        ),
        timestamp_sec=1.0,
        board_reveal_baseline={(0, 0): (frame[0:1, 0:1].reshape(-1, 3).mean(axis=0), frame[0:1, 0:1].reshape(-1, 3).mean(axis=0))},
        previous_board_reveals={(0, 0): None},
        pending_board_reveals={},
    )

    assert 1.0 in candidate_calls


def test_final_recovery_recovers_two_missing_guesses_before_stop(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()

    observations = iter(
        [
            (
                CounterObservation(value=1, confidence=0.95, raw_text="1", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
        ]
    )

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_counter_observations", lambda *args, **kwargs: next(observations))
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda frame, roi_config, ocr_backend: "WAIT FOR YOUR TURN, ty IS GIVING A CLUE" if frame.mean() < 70 else "TAP TO CONFIRM YOUR CHOICE",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda frame, *, roi_config, ocr_backend: ("PENETRATE", "2") if frame.mean() < 70 else (None, None),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_log",
        lambda frame, roi_config, ocr_backend, roster, board_state, timestamp_sec: [
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="ty",
                clue_text="PENETRATE",
                clue_count="2",
                timestamp_sec=timestamp_sec,
                sequence_index=0,
                confidence=0.99,
            )
        ]
        if frame.mean() < 70
        else [],
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    def fake_detect_board_reveal_guess_candidates(frame, **kwargs):
        timestamp_sec = kwargs["timestamp_sec"]
        if timestamp_sec == 0.0:
            return {
                (1, 0): GuessEvent(
                    player_name="unknown",
                    word="RAIL",
                    card_color=CardColor.NEUTRAL,
                    timestamp_sec=timestamp_sec,
                    sequence_index=5,
                    confidence=0.62,
                )
            }
        if timestamp_sec == 1.0:
            return {
                (1, 0): GuessEvent(
                    player_name="unknown",
                    word="RAIL",
                    card_color=CardColor.BLUE,
                    timestamp_sec=timestamp_sec,
                    sequence_index=5,
                    confidence=0.82,
                ),
                (1, 1): GuessEvent(
                    player_name="unknown",
                    word="THORN",
                    card_color=CardColor.BLUE,
                    timestamp_sec=timestamp_sec,
                    sequence_index=6,
                    confidence=0.84,
                ),
            }
        return {}

    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_candidates",
        fake_detect_board_reveal_guess_candidates,
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_events",
        lambda *args, **kwargs: ([], {}, {}),
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
    )

    assert result.stop_reason == "counter_zero"
    assert result.game_record is not None
    assert result.game_record.winner_team is TeamColor.BLUE
    assert len(result.game_record.turns) == 1
    assert result.game_record.turns[0].clue_text == "PENETRATE"
    assert [(guess.word, guess.card_color) for guess in result.game_record.turns[0].guesses] == [
        ("RAIL", CardColor.BLUE),
        ("THORN", CardColor.BLUE),
    ]


def test_no_false_final_guesses_when_recovery_finds_nothing(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()

    observations = iter(
        [
            (
                CounterObservation(value=1, confidence=0.95, raw_text="1", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
        ]
    )
    parse_calls: list[float] = []

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_counter_observations", lambda *args, **kwargs: next(observations))
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda frame, roi_config, ocr_backend: "WAIT FOR YOUR TURN, ty IS GIVING A CLUE" if frame.mean() < 70 else "TAP TO CONFIRM YOUR CHOICE",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda frame, *, roi_config, ocr_backend: ("PENETRATE", "2") if frame.mean() < 70 else (None, None),
    )

    def fake_parse_game_log(frame, roi_config, ocr_backend, roster, board_state, timestamp_sec):
        del frame, roi_config, ocr_backend, roster, board_state
        parse_calls.append(timestamp_sec)
        if timestamp_sec == 0.0:
            return [
                ClueEvent(
                    team_color=TeamColor.BLUE,
                    spymaster_name="ty",
                    clue_text="PENETRATE",
                    clue_count="2",
                    timestamp_sec=timestamp_sec,
                    sequence_index=0,
                    confidence=0.99,
                )
            ]
        return []

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_log", fake_parse_game_log)
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_events",
        lambda *args, **kwargs: ([], {}, {}),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_candidates",
        lambda frame, **kwargs: {},
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
    )

    assert result.stop_reason == "counter_zero"
    assert 1.0 in parse_calls
    assert result.game_record is not None
    assert len(result.game_record.turns) == 1
    assert result.game_record.turns[0].guesses == []


def test_seeded_inputs_bypass_live_roster_and_board_parsing(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()
    seeded_roster = [
        PlayerRosterEntry(
            player_name="drew",
            display_name="Drew",
            team_color=TeamColor.BLUE,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="ty",
            display_name="ty",
            team_color=TeamColor.BLUE,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="near",
            display_name="near",
            team_color=TeamColor.RED,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="shadowsn",
            display_name="shadowsn",
            team_color=TeamColor.RED,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
    ]
    seeded_board_words = [f"WORD{index}" for index in range(25)]

    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_rosters",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("parse_rosters should not run for seeded input")),
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_board_words",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("parse_board_words should not run for seeded input")),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_log", lambda *args, **kwargs: [])
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_top_banner_text", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_game_counter_observations",
        lambda *args, **kwargs: (
            CounterObservation(value=None, confidence=0.0, raw_text=None, variant_name=None, score=0.0),
            CounterObservation(value=None, confidence=0.0, raw_text=None, variant_name=None, score=0.0),
        ),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        seeded_roster=seeded_roster,
        seeded_board_words=seeded_board_words,
    )

    assert result.stop_reason == "window_exhausted"
    assert [entry.display_name for entry in result.roster] == [entry.display_name for entry in seeded_roster]
    assert result.board_words == seeded_board_words
    assert result.game_record is not None


def test_seeded_history_keeps_active_clue_for_short_endgame_window(monkeypatch) -> None:
    vod_source = FakeVodSource(_make_in_game_frames())
    backend = _make_runtime_backend()
    seeded_roster = [
        PlayerRosterEntry(
            player_name="drew",
            display_name="Drew",
            team_color=TeamColor.BLUE,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="ty",
            display_name="ty",
            team_color=TeamColor.BLUE,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="near",
            display_name="near",
            team_color=TeamColor.RED,
            role=PlayerRole.OPERATIVE,
            avatar_hash=None,
        ),
        PlayerRosterEntry(
            player_name="shadowsn",
            display_name="shadowsn",
            team_color=TeamColor.RED,
            role=PlayerRole.SPYMASTER,
            avatar_hash=None,
        ),
    ]
    seeded_history = [
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="PENETRATE",
            clue_count="2",
            timestamp_sec=0.0,
            sequence_index=0,
            confidence=0.99,
        )
    ]

    observations = iter(
        [
            (
                CounterObservation(value=1, confidence=0.95, raw_text="1", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
            (
                CounterObservation(value=0, confidence=0.99, raw_text="0", variant_name="raw", score=4.0),
                CounterObservation(value=9, confidence=0.95, raw_text="9", variant_name="raw", score=4.0),
            ),
        ]
    )

    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_rosters", lambda *args, **kwargs: [])
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_board_words", lambda *args, **kwargs: None)
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_counter_observations", lambda *args, **kwargs: next(observations))
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner.parse_top_banner_text",
        lambda frame, roi_config, ocr_backend: "TAP TO CONFIRM YOUR CHOICE",
    )
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._parse_center_clue_banner",
        lambda *args, **kwargs: (None, None),
    )
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.parse_game_log", lambda *args, **kwargs: [])
    monkeypatch.setattr("app.runtime.smoke.cycle.runner.has_play_next_game", lambda *args, **kwargs: False)
    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_events",
        lambda *args, **kwargs: ([], {}, {}),
    )

    def fake_detect_board_reveal_guess_candidates(frame, *, timestamp_sec, **kwargs):
        del frame, kwargs
        if timestamp_sec < 1.0:
            return {}
        return {
            (1, 0): GuessEvent(
                player_name="unknown",
                word="RAIL",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=5,
                confidence=0.82,
            ),
            (1, 1): GuessEvent(
                player_name="unknown",
                word="THORN",
                card_color=CardColor.BLUE,
                timestamp_sec=timestamp_sec,
                sequence_index=6,
                confidence=0.84,
            ),
        }

    monkeypatch.setattr(
        "app.runtime.smoke.cycle.runner._detect_board_reveal_guess_candidates",
        fake_detect_board_reveal_guess_candidates,
    )

    result = smoke_parse_game_cycle(
        vod_source=vod_source,
        vod_url="debug_snapshots/clips/game3-full.ts",
        start_sec=0.0,
        duration_sec=3.0,
        chunk_duration_sec=3.0,
        roi_config=make_roi_config(),
        ocr_backend=backend,
        vod_id="2745360291",
        seeded_roster=seeded_roster,
        seeded_board_words=[f"WORD{index}" for index in range(25)],
        seeded_history=seeded_history,
    )

    assert result.stop_reason == "counter_zero"
    assert result.game_record is not None
    assert len(result.game_record.turns) == 1
    assert result.game_record.turns[0].clue_text == "PENETRATE"
    assert [(guess.word, guess.card_color) for guess in result.game_record.turns[0].guesses] == [
        ("RAIL", CardColor.BLUE),
        ("THORN", CardColor.BLUE),
    ]


def test_codeof_residue_family_never_promotes_without_banner_support() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text="IRELAND",
                clue_count="2",
                timestamp_sec=238.0,
                sequence_index=0,
                confidence=0.99,
            ),
            GuessEvent(
                player_name="unknown",
                word="CODE",
                card_color=CardColor.BLUE,
                timestamp_sec=394.0,
                sequence_index=1,
                confidence=0.82,
            ),
            GuessEvent(
                player_name="unknown",
                word="SIGN",
                card_color=CardColor.BLUE,
                timestamp_sec=396.0,
                sequence_index=2,
                confidence=0.81,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="IRELAND",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=238.0,
        last_seen_ts=396.0,
        confidence=0.99,
        sources={"visible_log"},
    )

    for clue_text, clue_count, timestamp_sec in [
        ("IGNCODEOF", "1", 398.0),
        ("IGNICODEOF", "1", 400.0),
        ("IONECODEOF", "4", 402.0),
        ("IGNCODEIOF", "4", 404.0),
    ]:
        promoted = _observe_clue_candidate(
            state,
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text=clue_text,
                clue_count=clue_count,
                timestamp_sec=timestamp_sec,
                sequence_index=0,
                confidence=0.93,
            ),
            source="visible_log",
            frame_phase="spymaster_entering_clue",
            banner_observation=BannerObservation(
                timestamp_sec=timestamp_sec,
                top_banner_text="WAIT FOR YOUR TURN, luke IS GIVING A CLUE",
                clue_text=None,
                clue_count=None,
            ),
            timestamp_sec=timestamp_sec,
            saw_same_frame_guesses=False,
        )
        assert promoted is None

    assert state.clue_candidate_diagnostics
    assert all(
        "guess_residue" in diagnostic["contamination_flags"]
        for diagnostic in state.clue_candidate_diagnostics
    )


def test_banner_supported_bath_replaces_stale_false_active_clue_during_guess_confirm() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text="IGNICODEOF",
                clue_count="1",
                timestamp_sec=490.0,
                sequence_index=0,
                confidence=0.73,
            )
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="IGNICODEOF",
        clue_count="1",
        team_color=TeamColor.BLUE,
        first_seen_ts=490.0,
        last_seen_ts=490.0,
        confidence=0.73,
        sources={"visible_log"},
    )

    first = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="luke",
            clue_text="BATH",
            clue_count="2",
            timestamp_sec=494.0,
            sequence_index=0,
            confidence=0.92,
        ),
        source="visible_log",
        frame_phase="guess_confirm",
        banner_observation=BannerObservation(
            timestamp_sec=494.0,
            top_banner_text="TAP TO CONFIRM YOUR CHOICE",
            clue_text="BATH",
            clue_count="2",
        ),
        timestamp_sec=494.0,
        saw_same_frame_guesses=False,
    )
    second = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="luke",
            clue_text="BATH",
            clue_count="2",
            timestamp_sec=496.0,
            sequence_index=0,
            confidence=0.93,
        ),
        source="visible_log",
        frame_phase="guess_confirm",
        banner_observation=BannerObservation(
            timestamp_sec=496.0,
            top_banner_text="TAP TO CONFIRM YOUR CHOICE",
            clue_text="BATH",
            clue_count="2",
        ),
        timestamp_sec=496.0,
        saw_same_frame_guesses=False,
    )

    assert first is None
    assert second is not None
    assert second.clue_text == "BATH"
    assert second.clue_count == "2"


def test_resolved_active_clue_allows_banner_visible_new_clue_during_guess_confirm() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="RIVER",
        clue_count="2",
        timestamp_sec=100.0,
        sequence_index=0,
        confidence=0.95,
    )
    state = SmokeRuntimeState(
        history=[
            old_clue,
            GuessEvent(
                player_name="Drew",
                word="WATER",
                card_color=CardColor.BLUE,
                timestamp_sec=110.0,
                sequence_index=1,
                confidence=0.9,
            ),
            GuessEvent(
                player_name="Drew",
                word="FISH",
                card_color=CardColor.BLUE,
                timestamp_sec=115.0,
                sequence_index=2,
                confidence=0.9,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="RIVER",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=100.0,
        last_seen_ts=115.0,
        confidence=0.95,
        sources={"banner", "visible_log"},
    )

    promoted = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="OCEAN",
            clue_count="1",
            timestamp_sec=120.0,
            sequence_index=3,
            confidence=0.94,
        ),
        source="visible_log",
        frame_phase="guess_confirm",
        banner_observation=BannerObservation(
            timestamp_sec=120.0,
            top_banner_text="TAP TO CONFIRM YOUR CHOICE",
            clue_text="OCEAN",
            clue_count="1",
        ),
        timestamp_sec=120.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is not None
    assert promoted.clue_text == "OCEAN"
    assert promoted.clue_count == "1"


def test_active_window_allows_one_extra_correct_guess_for_numeric_clue() -> None:
    active_window = ActiveClueWindow(
        clue_text="BLUSH",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=816.0,
        last_seen_ts=844.0,
        confidence=0.97,
        sources={"banner", "visible_log"},
    )
    history = [
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="rush",
            clue_text="BLUSH",
            clue_count="2",
            timestamp_sec=816.0,
            sequence_index=0,
            confidence=0.97,
        ),
        GuessEvent(
            player_name="unknown",
            word="PEACH",
            card_color=CardColor.BLUE,
            timestamp_sec=840.0,
            sequence_index=1,
            confidence=0.88,
        ),
        GuessEvent(
            player_name="unknown",
            word="POWDER",
            card_color=CardColor.BLUE,
            timestamp_sec=844.0,
            sequence_index=2,
            confidence=0.88,
        ),
    ]

    assert _active_window_has_unresolved_guesses(history, active_window)

    history.append(
        GuessEvent(
            player_name="unknown",
            word="SAIL",
            card_color=CardColor.BLUE,
            timestamp_sec=920.0,
            sequence_index=3,
            confidence=0.88,
        )
    )

    assert not _active_window_has_unresolved_guesses(history, active_window)


def test_new_clue_and_guess_visible_slice_attaches_guess_to_new_clue() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="RIVER",
        clue_count="2",
        timestamp_sec=100.0,
        sequence_index=0,
        confidence=0.95,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="ty",
        clue_text="OCEAN",
        clue_count="1",
        timestamp_sec=120.0,
        sequence_index=3,
        confidence=0.94,
    )
    guess = GuessEvent(
        player_name="Drew",
        word="WHALE",
        card_color=CardColor.BLUE,
        timestamp_sec=121.0,
        sequence_index=4,
        confidence=0.88,
    )
    state = SmokeRuntimeState(
        history=[
            old_clue,
            GuessEvent(
                player_name="Drew",
                word="WATER",
                card_color=CardColor.BLUE,
                timestamp_sec=110.0,
                sequence_index=1,
                confidence=0.9,
            ),
            GuessEvent(
                player_name="Drew",
                word="FISH",
                card_color=CardColor.BLUE,
                timestamp_sec=115.0,
                sequence_index=2,
                confidence=0.9,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="RIVER",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=100.0,
        last_seen_ts=115.0,
        confidence=0.95,
        sources={"banner", "visible_log"},
    )
    promoted = _observe_clue_candidate(
        state,
        new_clue,
        source="visible_log",
        frame_phase="guess_confirm",
        banner_observation=BannerObservation(
            timestamp_sec=120.0,
            top_banner_text="TAP TO CONFIRM YOUR CHOICE",
            clue_text="OCEAN",
            clue_count="1",
        ),
        timestamp_sec=120.0,
        saw_same_frame_guesses=True,
    )
    assert promoted is not None
    state.history.append(promoted)
    _update_active_clue_window(state, source="visible_log", events=[promoted], timestamp_sec=120.0)

    new_events = _commit_visible_log_events(state, [new_clue, guess], timestamp_sec=121.0)
    _update_active_clue_window(state, source="visible_log", events=new_events, timestamp_sec=121.0)

    clue_indexes = [index for index, event in enumerate(state.history) if isinstance(event, ClueEvent)]
    assert len(clue_indexes) == 2
    assert state.history[clue_indexes[-1]].clue_text == "OCEAN"
    assert state.history[-1] == guess
    assert state.active_clue_window is not None
    assert state.active_clue_window.clue_text == "OCEAN"


def test_neutral_or_enemy_guess_closes_active_clue_window() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text="IRELAND",
                clue_count="2",
                timestamp_sec=238.0,
                sequence_index=0,
                confidence=0.99,
            )
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="IRELAND",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=238.0,
        last_seen_ts=288.0,
        confidence=0.99,
        sources={"banner", "visible_log"},
    )

    _close_active_clue_window_from_new_events(
        state,
        [
            GuessEvent(
                player_name="unknown",
                word="PIT",
                card_color=CardColor.BLACK,
                timestamp_sec=288.0,
                sequence_index=1,
                confidence=0.88,
            )
        ],
        timestamp_sec=288.0,
    )

    assert state.active_clue_window is None
    assert state.recently_closed_clue is not None
    assert state.recently_closed_clue.clue_text == "IRELAND"
    assert state.recently_closed_clue.clue_count == "2"


def test_board_reveal_can_satisfy_recently_closed_clue_before_new_active_clue() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="arker",
        clue_text="TEETH",
        clue_count="1",
        timestamp_sec=516.0,
        sequence_index=0,
        confidence=0.72,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="rush",
        clue_text="UNDERWATER",
        clue_count="3",
        timestamp_sec=546.0,
        sequence_index=1,
        confidence=0.99,
    )
    guess = GuessEvent(
        player_name="unknown",
        word="DENTIST",
        card_color=CardColor.RED,
        timestamp_sec=568.0,
        sequence_index=2,
        confidence=0.88,
    )
    state = SmokeRuntimeState(history=[old_clue, new_clue])
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="TEETH",
        clue_count="1",
        team_color=TeamColor.RED,
        closed_at_ts=546.0,
        confidence=0.72,
        sources={"banner"},
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="UNDERWATER",
        clue_count="3",
        team_color=TeamColor.BLUE,
        first_seen_ts=546.0,
        last_seen_ts=546.0,
        confidence=0.99,
        sources={"banner", "visible_log"},
    )

    reassigned = _reassign_board_events_to_recently_closed_clue(
        state,
        [guess],
        timestamp_sec=568.0,
    )

    assert reassigned == [guess]
    assert state.history == [old_clue, guess, new_clue]


def test_recently_closed_reassignment_counts_same_team_guesses_only() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="arker",
        clue_text="LANDMARKS",
        clue_count="1",
        timestamp_sec=990.0,
        sequence_index=0,
        confidence=0.95,
    )
    stale_neutral = GuessEvent(
        player_name="unknown",
        word="CZECH",
        card_color=CardColor.NEUTRAL,
        timestamp_sec=1020.0,
        sequence_index=1,
        confidence=0.7,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="rush",
        clue_text="THROW",
        clue_count="2",
        timestamp_sec=1048.0,
        sequence_index=2,
        confidence=0.99,
    )
    late_team_reveal = GuessEvent(
        player_name="unknown",
        word="TELESCOPE",
        card_color=CardColor.RED,
        timestamp_sec=1060.0,
        sequence_index=3,
        confidence=0.92,
    )
    state = SmokeRuntimeState(history=[old_clue, stale_neutral, new_clue])
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="LANDMARKS",
        clue_count="1",
        team_color=TeamColor.RED,
        closed_at_ts=1048.0,
        confidence=0.95,
        sources={"banner"},
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="THROW",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=1048.0,
        last_seen_ts=1048.0,
        confidence=0.99,
        sources={"banner", "visible_log"},
    )

    reassigned = _reassign_board_events_to_recently_closed_clue(
        state,
        [late_team_reveal],
        timestamp_sec=1060.0,
    )

    assert reassigned == [late_team_reveal]
    assert state.history == [old_clue, stale_neutral, late_team_reveal, new_clue]


def test_recently_closed_reassignment_upgrades_same_word_neutral_before_active_clue() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="rush",
        clue_text="THROW",
        clue_count="1",
        timestamp_sec=1088.0,
        sequence_index=0,
        confidence=0.97,
    )
    neutral_spike = GuessEvent(
        player_name="unknown",
        word="SPIKE",
        card_color=CardColor.NEUTRAL,
        timestamp_sec=1110.0,
        sequence_index=1,
        confidence=0.7,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="arker",
        clue_text="MOONWALK",
        clue_count="2",
        timestamp_sec=1134.0,
        sequence_index=2,
        confidence=0.99,
    )
    late_blue_spike = GuessEvent(
        player_name="unknown",
        word="SPIKE",
        card_color=CardColor.BLUE,
        timestamp_sec=1140.0,
        sequence_index=3,
        confidence=0.92,
    )
    state = SmokeRuntimeState(history=[old_clue, neutral_spike, new_clue])
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="THROW",
        clue_count="1",
        team_color=TeamColor.BLUE,
        closed_at_ts=1134.0,
        confidence=0.97,
        sources={"banner"},
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="MOONWALK",
        clue_count="2",
        team_color=TeamColor.RED,
        first_seen_ts=1134.0,
        last_seen_ts=1134.0,
        confidence=0.99,
        sources={"banner", "visible_log"},
    )

    reassigned = _reassign_board_events_to_recently_closed_clue(
        state,
        [late_blue_spike],
        timestamp_sec=1140.0,
    )

    assert reassigned == [late_blue_spike]
    assert len(state.history) == 3
    assert state.history[0] == old_clue
    assert isinstance(state.history[1], GuessEvent)
    assert state.history[1].word == "SPIKE"
    assert state.history[1].card_color is CardColor.BLUE
    assert state.history[1].timestamp_sec == neutral_spike.timestamp_sec
    assert state.history[2] == new_clue


def test_repair_recently_closed_guess_order_moves_early_own_color_guess_before_next_clue() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="arker",
        clue_text="TEETH",
        clue_count="1",
        timestamp_sec=516.0,
        sequence_index=0,
        confidence=0.72,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="rush",
        clue_text="UNDERWATER",
        clue_count="3",
        timestamp_sec=546.0,
        sequence_index=1,
        confidence=0.99,
    )
    guess = GuessEvent(
        player_name="unknown",
        word="DENTIST",
        card_color=CardColor.RED,
        timestamp_sec=568.0,
        sequence_index=2,
        confidence=0.88,
    )
    history = [old_clue, new_clue, guess]

    _repair_recently_closed_guess_order(history)

    assert history == [old_clue, guess, new_clue]


def test_repair_recently_closed_guess_order_skips_duplicate_new_clue_rows() -> None:
    old_clue = ClueEvent(
        team_color=TeamColor.RED,
        spymaster_name="arker",
        clue_text="TEETH",
        clue_count="1",
        timestamp_sec=516.0,
        sequence_index=0,
        confidence=0.72,
    )
    new_clue = ClueEvent(
        team_color=TeamColor.BLUE,
        spymaster_name="rush",
        clue_text="UNDERWATER",
        clue_count="3",
        timestamp_sec=546.0,
        sequence_index=1,
        confidence=0.99,
    )
    duplicate_new_clue = new_clue.model_copy(update={"timestamp_sec": 568.0, "sequence_index": 2})
    guess = GuessEvent(
        player_name="unknown",
        word="DENTIST",
        card_color=CardColor.RED,
        timestamp_sec=568.0,
        sequence_index=3,
        confidence=0.88,
    )
    history = [old_clue, new_clue, duplicate_new_clue, guess]

    _repair_recently_closed_guess_order(history)

    assert history == [old_clue, guess, new_clue, duplicate_new_clue]


def test_repeated_banner_supported_language_replaces_closed_ireland_turn() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.BLUE,
                spymaster_name="luke",
                clue_text="IRELAND",
                clue_count="2",
                timestamp_sec=238.0,
                sequence_index=0,
                confidence=0.99,
            ),
            GuessEvent(
                player_name="unknown",
                word="PIT",
                card_color=CardColor.BLACK,
                timestamp_sec=288.0,
                sequence_index=1,
                confidence=0.88,
            ),
        ]
    )
    state.active_clue_window = ActiveClueWindow(
        clue_text="IRELAND",
        clue_count="2",
        team_color=TeamColor.BLUE,
        first_seen_ts=238.0,
        last_seen_ts=288.0,
        confidence=0.99,
        sources={"banner", "visible_log"},
    )
    _close_active_clue_window_from_new_events(
        state,
        [state.history[-1]],
        timestamp_sec=288.0,
    )

    first = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.RED,
            spymaster_name="Cherry",
            clue_text="LANGUAGE",
            clue_count="2",
            timestamp_sec=320.0,
            sequence_index=0,
            confidence=0.93,
        ),
        source="visible_log",
        frame_phase="guess_confirm",
        banner_observation=BannerObservation(
            timestamp_sec=320.0,
            top_banner_text="TAP TO CONFIRM YOUR CHOICE",
            clue_text="LANGUAGE",
            clue_count="2",
        ),
        timestamp_sec=320.0,
        saw_same_frame_guesses=False,
    )
    assert state.active_clue_window is None
    assert first is not None
    assert first.clue_text == "LANGUAGE"
    assert first.clue_count == "2"


def test_closed_clue_same_text_weaker_count_does_not_reopen() -> None:
    state = SmokeRuntimeState()
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="LANGUAGE",
        clue_count="2",
        team_color=TeamColor.RED,
        closed_at_ts=331.0,
        confidence=0.79,
        sources={"banner", "visible_log"},
    )

    promoted = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="LANGUAGE",
            clue_count="1",
            timestamp_sec=339.0,
            sequence_index=0,
            confidence=0.63,
        ),
        source="visible_log",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=339.0,
            top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
            clue_text=None,
            clue_count=None,
        ),
        timestamp_sec=339.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is None
    assert state.clue_candidate_diagnostics
    diagnostic = state.clue_candidate_diagnostics[-1]
    assert diagnostic["clue_text"] == "LANGUAGE"
    assert diagnostic["clue_count"] == "1"
    assert diagnostic["open_new_turn_rejected"] is True


def test_recently_closed_clue_residue_is_suppressed_but_new_banner_supported_different_clue_can_open() -> None:
    state = SmokeRuntimeState(
        history=[
            ClueEvent(
                team_color=TeamColor.RED,
                spymaster_name="Cherry",
                clue_text="LANGUAGE",
                clue_count="2",
                timestamp_sec=320.0,
                sequence_index=0,
                confidence=0.79,
            )
        ]
    )
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="LANGUAGE",
        clue_count="2",
        team_color=TeamColor.RED,
        closed_at_ts=331.0,
        confidence=0.79,
        sources={"banner", "visible_log"},
    )

    residue = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.RED,
            spymaster_name="Cherry",
            clue_text="LANGUAGE",
            clue_count="1",
            timestamp_sec=339.0,
            sequence_index=0,
            confidence=0.63,
        ),
        source="visible_log",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=339.0,
            top_banner_text="WAIT FOR YOUR TURN, Cherry IS GIVING A CLUE",
            clue_text=None,
            clue_count=None,
        ),
        timestamp_sec=339.0,
        saw_same_frame_guesses=False,
    )
    first_banner = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="BATH",
            clue_count="2",
            timestamp_sec=345.0,
            sequence_index=0,
            confidence=0.93,
        ),
        source="banner",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=345.0,
            top_banner_text="WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
            clue_text="BATH",
            clue_count="2",
        ),
        timestamp_sec=345.0,
        saw_same_frame_guesses=False,
    )
    next_clue = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="ty",
            clue_text="BATH",
            clue_count="2",
            timestamp_sec=346.0,
            sequence_index=0,
            confidence=0.94,
        ),
        source="banner",
        frame_phase="spymaster_entering_clue",
        banner_observation=BannerObservation(
            timestamp_sec=346.0,
            top_banner_text="WAIT FOR YOUR TURN, ty IS GIVING A CLUE",
            clue_text="BATH",
            clue_count="2",
        ),
        timestamp_sec=346.0,
        saw_same_frame_guesses=False,
    )

    assert residue is None
    assert first_banner is None
    assert next_clue is not None
    assert next_clue.clue_text == "BATH"
    assert next_clue.clue_count == "2"


def test_recently_closed_exact_same_text_cross_team_drift_stays_suppressed_through_cooldown() -> None:
    state = SmokeRuntimeState()
    state.recently_closed_clue = RecentlyClosedClue(
        clue_text="LANGUAGE",
        clue_count="2",
        team_color=TeamColor.RED,
        closed_at_ts=331.0,
        confidence=0.79,
        sources={"banner", "visible_log"},
    )

    promoted = _observe_clue_candidate(
        state,
        ClueEvent(
            team_color=TeamColor.BLUE,
            spymaster_name="luke",
            clue_text="LANGUAGE",
            clue_count="2",
            timestamp_sec=362.0,
            sequence_index=0,
            confidence=0.78,
        ),
        source="visible_log",
        frame_phase="operatives_guessing",
        banner_observation=BannerObservation(
            timestamp_sec=362.0,
            top_banner_text="WAIT FOR YOUR TURN, luke IS GIVING A CLUE",
            clue_text="LANGUAGE",
            clue_count="2",
        ),
        timestamp_sec=362.0,
        saw_same_frame_guesses=False,
    )

    assert promoted is None
    assert state.clue_candidate_diagnostics
    diagnostic = state.clue_candidate_diagnostics[-1]
    assert diagnostic["clue_text"] == "LANGUAGE"
    assert diagnostic["clue_count"] == "2"
    assert diagnostic["open_new_turn_rejected"] is True


def test_locked_board_does_not_replace_on_small_or_equal_quality_change() -> None:
    current_board = BoardState(
        cells=[
            BoardCell(
                row=0,
                col=0,
                word="EUROPE",
                confidence=0.95,
                box=ImageBoundingBox(left=0, top=0, right=10, bottom=10),
            )
        ]
    )
    candidate_board = BoardState(
        cells=[
            BoardCell(
                row=0,
                col=0,
                word="DEW",
                confidence=0.96,
                box=ImageBoundingBox(left=0, top=0, right=10, bottom=10),
            )
        ]
    )

    assert not _should_replace_locked_board_state(
        current_board_state=current_board,
        candidate_board_state=candidate_board,
        board_locked=True,
    )
