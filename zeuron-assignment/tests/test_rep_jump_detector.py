from __future__ import annotations

import math

import pytest

from biomechanics.kinematics import GRAVITY_MPS2
from biomechanics.rep_jump_detector import (
    DetectorState,
    DetectorThresholds,
    RepJumpDetector,
)


def _prime_standing(detector: RepJumpDetector, *, hip_height: float = 0.48) -> None:
    for i in range(5):
        detector.update(
            timestamp_ms=i * 33,
            vertical_velocity=0.0,
            hip_height=hip_height,
            knee_flexion_deg=5.0,
        )


class TestRepJumpDetector:
    def test_invalid_threshold_configuration_raises(self) -> None:
        with pytest.raises(ValueError, match="hysteresis"):
            RepJumpDetector(
                DetectorThresholds(squat_enter_flexion_deg=50.0, squat_exit_flexion_deg=55.0)
            )
        with pytest.raises(ValueError, match="min_airtime_ms"):
            RepJumpDetector(DetectorThresholds(min_airtime_ms=500, max_airtime_ms=400))

    def test_bug_012_oscillation_around_threshold_causes_zero_reps(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d)
        angles = [54.0, 56.0, 54.0, 56.0, 55.0, 57.0, 54.0, 56.0]
        events = []
        for idx, ang in enumerate(angles, start=5):
            events.extend(
                d.update(
                    timestamp_ms=idx * 33,
                    vertical_velocity=0.0,
                    hip_height=0.44,
                    knee_flexion_deg=ang,
                )
            )
        assert d.squat_count == 0
        assert events == []

    def test_shallow_or_brief_bend_rejected(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d)
        # Reaches 58° (< min_squat_peak_flexion_deg 60°) then exits
        for idx, ang in enumerate([58.0, 58.0, 58.0, 20.0], start=5):
            d.update(
                timestamp_ms=idx * 150,
                vertical_velocity=0.0,
                hip_height=0.45,
                knee_flexion_deg=ang,
            )
        assert d.squat_count == 0

        # Deep enough (90°) but too brief (100 ms < min_squat_duration_ms 350 ms)
        d.update(timestamp_ms=2000, vertical_velocity=0.0, hip_height=0.40, knee_flexion_deg=90.0)
        d.update(timestamp_ms=2100, vertical_velocity=0.0, hip_height=0.48, knee_flexion_deg=10.0)
        assert d.squat_count == 0

    def test_valid_squat_with_brisk_standup_counts_squat_only(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        seq = [
            (200, -0.3, 0.45, 58.0, 55.0),
            (400, -0.4, 0.36, 95.0, 92.0),
            (600, 0.0, 0.35, 102.0, 96.0),
            # Brisk stand-up velocity (+0.85 > takeoff_velocity) BUT hip stays below baseline!
            (800, 0.85, 0.44, 42.0, 40.0),
            (950, 0.30, 0.48, 12.0, 10.0),
        ]
        all_events = []
        for ts, vel, hip, knee, hip_flex in seq:
            all_events.extend(
                d.update(
                    timestamp_ms=ts,
                    vertical_velocity=vel,
                    hip_height=hip,
                    knee_flexion_deg=knee,
                    hip_flexion_deg=hip_flex,
                )
            )
        assert d.squat_count == 1
        assert d.jump_count == 0
        squat_evs = [e for e in all_events if e.event_type == "squat_rep"]
        assert len(squat_evs) == 1
        assert squat_evs[0].metadata["depth_class"] == "parallel_squat"
        assert squat_evs[0].metadata["max_flexion_deg"] == pytest.approx(102.0)
        assert squat_evs[0].metadata["min_knee_deg"] == pytest.approx(78.0)

    def test_bug_013_countermovement_jump_counts_one_jump_zero_squats(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        # Countermovement dip -> explosive pushoff above baseline -> flight -> landing
        seq = [
            (300, -0.4, 0.42, 65.0),  # enters SQUATTING during countermovement dip
            (450, 0.95, 0.54, 15.0),  # push-off above baseline cancels squat -> AIRBORNE
            (650, 0.0, 0.62, 55.0),   # mid-air tuck must NOT count as squat
            (850, -0.9, 0.49, 25.0),  # landing after 400 ms airtime
        ]
        events = []
        for ts, vel, hip, knee in seq:
            events.extend(
                d.update(
                    timestamp_ms=ts,
                    vertical_velocity=vel,
                    hip_height=hip,
                    knee_flexion_deg=knee,
                )
            )
        assert d.squat_count == 0
        assert d.jump_count == 1
        expected_h = 0.125 * GRAVITY_MPS2 * 0.4**2
        assert d.last_flight_time_ms == pytest.approx(400.0)
        assert d.last_jump_height_m == pytest.approx(expected_h, rel=1e-9)
        landing = [e for e in events if e.event_type == "landing"]
        assert len(landing) == 1
        takeoff = [e for e in events if e.event_type == "takeoff"]
        assert takeoff[0].metadata["from_countermovement"] == 1

    def test_bug_014_below_min_airtime_does_not_pollute_last_landing(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        d.update(timestamp_ms=200, vertical_velocity=1.0, hip_height=0.55, knee_flexion_deg=10.0)
        assert d.state is DetectorState.AIRBORNE
        events = d.update(
            timestamp_ms=260, vertical_velocity=-0.9, hip_height=0.48, knee_flexion_deg=10.0
        )
        assert d.jump_count == 0
        assert d.last_landing_time_ms == 0
        assert d.last_flight_time_ms == 0.0
        assert events[0].event_type == "jump_aborted"
        assert events[0].metadata["reason"] == "below_min_airtime"

    def test_landing_cooldown_blocks_bounce_double_count(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        d.update(timestamp_ms=200, vertical_velocity=1.0, hip_height=0.55, knee_flexion_deg=10.0)
        d.update(timestamp_ms=500, vertical_velocity=-0.9, hip_height=0.48, knee_flexion_deg=10.0)
        assert d.state is DetectorState.LANDING_COOLDOWN
        # Bounce within 250 ms cooldown must NOT trigger second takeoff.
        d.update(timestamp_ms=600, vertical_velocity=1.2, hip_height=0.56, knee_flexion_deg=10.0)
        assert d.state is DetectorState.LANDING_COOLDOWN
        d.update(timestamp_ms=760, vertical_velocity=0.0, hip_height=0.48, knee_flexion_deg=10.0)
        assert d.state is DetectorState.STANDING

    def test_bug_014_max_airtime_timeout_recovers_from_stuck_airborne(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        d.update(timestamp_ms=200, vertical_velocity=1.0, hip_height=0.55, knee_flexion_deg=10.0)
        assert d.in_air is True
        events = d.update(
            timestamp_ms=2000, vertical_velocity=0.0, hip_height=0.55, knee_flexion_deg=10.0
        )
        assert d.state is DetectorState.STANDING
        assert d.jump_count == 0
        assert events[0].event_type == "jump_aborted"
        assert events[0].metadata["reason"] == "max_airtime_exceeded"

    def test_mid_jump_tracking_loss_and_recovery(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        d.update(timestamp_ms=200, vertical_velocity=1.0, hip_height=0.55, knee_flexion_deg=10.0)
        lost_ev = d.on_tracking_lost(266)
        assert d.state is DetectorState.TRACKING_LOST
        assert lost_ev[0].event_type == "tracking_lost"
        # Repeated tracking loss should not spam events.
        assert d.on_tracking_lost(300) == []
        rec_ev = d.update(
            timestamp_ms=400, vertical_velocity=0.0, hip_height=0.48, knee_flexion_deg=5.0
        )
        assert d.state is DetectorState.STANDING
        assert rec_ev[0].event_type == "tracking_recovered"

    def test_duplicate_and_backward_timestamps_ignored(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        assert (
            d.update(
                timestamp_ms=132,
                vertical_velocity=1.5,
                hip_height=0.60,
                knee_flexion_deg=5.0,
            )
            == []
        )
        assert (
            d.update(
                timestamp_ms=100,
                vertical_velocity=1.5,
                hip_height=0.60,
                knee_flexion_deg=5.0,
            )
            == []
        )
        assert d.state is DetectorState.STANDING

    def test_reset_restores_initial_state(self) -> None:
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        d.update(timestamp_ms=200, vertical_velocity=1.0, hip_height=0.55, knee_flexion_deg=10.0)
        d.update(timestamp_ms=550, vertical_velocity=-0.9, hip_height=0.48, knee_flexion_deg=10.0)
        assert d.jump_count == 1
        d.reset()
        assert d.state is DetectorState.STANDING
        assert d.jump_count == 0
        assert d.squat_count == 0
        assert d.last_flight_time_ms == 0.0
        assert d.last_jump_height_m == 0.0
        assert d.baseline_hip_height is None
        assert math.isfinite(d.last_jump_height_m)

    def test_full_squat_and_repeated_squats(self) -> None:
        """Proves deep squat classification and exact counting across 3 consecutive reps."""
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        ts = 200
        events = []
        for rep in range(3):
            for hip, knee, hip_flex in [
                (0.45, 58.0, 52.0),
                (0.35, 95.0, 90.0),
                (0.30, 128.0, 118.0),
                (0.38, 80.0, 75.0),
                (0.48, 15.0, 12.0),
            ]:
                events.extend(
                    d.update(
                        timestamp_ms=ts,
                        vertical_velocity=0.0,
                        hip_height=hip,
                        knee_flexion_deg=knee,
                        hip_flexion_deg=hip_flex,
                    )
                )
                ts += 150
        assert d.squat_count == 3
        squats = [e for e in events if e.event_type == "squat_rep"]
        assert len(squats) == 3
        assert all(s.metadata["depth_class"] == "deep_squat" for s in squats)

    def test_direct_valid_jump_without_countermovement(self) -> None:
        """Proves a direct vertical jump emits exact takeoff/landing flight time and jump height."""
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        ev1 = d.update(timestamp_ms=200, vertical_velocity=1.1, hip_height=0.55, knee_flexion_deg=8.0)
        ev2 = d.update(timestamp_ms=650, vertical_velocity=-0.9, hip_height=0.48, knee_flexion_deg=12.0)
        assert ev1[0].event_type == "takeoff"
        assert ev1[0].metadata["from_countermovement"] == 0
        assert ev2[0].event_type == "landing"
        assert d.jump_count == 1
        assert d.last_flight_time_ms == pytest.approx(450.0)
        assert d.last_jump_height_m == pytest.approx(0.125 * GRAVITY_MPS2 * 0.45**2, rel=1e-9)

    def test_false_takeoff_rejected_when_knees_bent_or_no_hip_rise(self) -> None:
        """Proves high velocity alone cannot trigger takeoff if knees stay flexed or hip stays at baseline."""
        d = RepJumpDetector()
        _prime_standing(d, hip_height=0.48)
        # Case 1: high upward velocity, straight knees, NO hip rise above baseline.
        d.update(timestamp_ms=200, vertical_velocity=1.5, hip_height=0.49, knee_flexion_deg=10.0)
        assert d.state is DetectorState.STANDING
        # Case 2: high upward velocity, hip above baseline, BUT knees deeply flexed (>45°).
        d.update(timestamp_ms=233, vertical_velocity=1.5, hip_height=0.56, knee_flexion_deg=70.0)
        assert d.state is not DetectorState.AIRBORNE
        assert d.jump_count == 0

