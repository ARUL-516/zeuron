from __future__ import annotations

import math

import pytest

from biomechanics.models import PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.smoothing import MedianFilter, OneEuroFilter
from tests.conftest import build_squat_sequence, make_articulated_frame


class TestFaultInjection:
    def test_five_frame_ankle_occlusion_preserves_tracking_and_valid_leg(self) -> None:
        """Proves a 5-frame single-ankle occlusion gates the bad knee without poisoning the valid leg."""
        pm = PipelineManager()
        trace = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(5)
        ] + build_squat_sequence(start_ms=165, start_frame=5, peak_flexion_deg=95.0)

        for i in range(15, 20):
            trace[i].landmarks[27].visibility = 0.05  # left_ankle occluded for 5 frames

        outputs = [pm.process_frame(f) for f in trace]
        for i in range(15, 20):
            out = outputs[i]
            assert out.tracking_valid is True
            assert math.isnan(out.angles.left_knee)
            assert math.isfinite(out.angles.right_knee)
            assert math.isfinite(out.metrics.smoothed_knee_flexion_deg)
        assert outputs[-1].squat_count == 1
        assert outputs[-1].jump_count == 0

    def test_single_frame_landmark_spike_does_not_trigger_false_rep_or_jump(self) -> None:
        """Proves a 1-frame extreme outlier spike cannot create a false squat or jump event."""
        pm = PipelineManager(
            knee_smoother_factory=lambda: MedianFilter(window_size=3),
            hip_smoother_factory=lambda: MedianFilter(window_size=3),
        )
        frames = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(25)
        ]
        # Inject extreme 1-frame spike on frame 12 (deep squat + jump teleport).
        frames[12] = make_articulated_frame(
            timestamp_ms=12 * 33, frame_id=12, knee_flexion_deg=130.0, hip_rise_norm=0.35
        )
        outputs = [pm.process_frame(f) for f in frames]
        assert outputs[-1].squat_count == 0
        assert outputs[-1].jump_count == 0
        assert all(math.isfinite(o.metrics.smoothed_knee_flexion_deg) for o in outputs)

    def test_single_frame_spike_with_default_one_euro_recovers_cleanly(self) -> None:
        """Proves default OneEuroFilter pipeline absorbs a 1-frame spike with zero false events."""
        pm = PipelineManager()
        frames = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(30)
        ]
        frames[12] = make_articulated_frame(
            timestamp_ms=12 * 33, frame_id=12, knee_flexion_deg=110.0, hip_rise_norm=0.25
        )
        outputs = [pm.process_frame(f) for f in frames]
        assert outputs[-1].squat_count == 0
        assert outputs[-1].jump_count == 0
        assert outputs[-1].metrics.smoothed_knee_flexion_deg < 10.0

    def test_ten_fps_frame_drop_simulation_still_counts_squat(self) -> None:
        """Proves timestamp-aware smoothing and FSM still detect a valid squat at 10 FPS (dt=100 ms)."""
        pm = PipelineManager()
        frames = [
            make_articulated_frame(timestamp_ms=i * 100, frame_id=i, knee_flexion_deg=5.0)
            for i in range(3)
        ] + build_squat_sequence(
            start_ms=300, start_frame=3, dt_ms=100, peak_flexion_deg=100.0, num_frames=16
        )
        outputs = [pm.process_frame(f) for f in frames]
        assert all(math.isfinite(o.metrics.vertical_velocity) for o in outputs)
        assert all(math.isfinite(o.metrics.knee_angular_velocity) for o in outputs)
        assert outputs[-1].squat_count == 1
        assert outputs[-1].jump_count == 0

    def test_duplicate_timestamps_never_crash_or_mutate_state(self) -> None:
        """Proves duplicate timestamps fail safely without ZeroDivisionError or state corruption."""
        pm = PipelineManager()
        out0 = pm.process_frame(make_articulated_frame(timestamp_ms=100, frame_id=0))
        dup = pm.process_frame(
            make_articulated_frame(timestamp_ms=100, frame_id=1, knee_flexion_deg=90.0)
        )
        assert out0.tracking_valid is True
        assert dup.tracking_valid is False
        assert dup.events == []
        assert len(pm.get_recent_frames()) == 1

    def test_missing_pose_burst_emits_tracking_lost_then_recovered(self) -> None:
        """Proves empty pose frames emit one tracking_lost event and recover cleanly when pose returns."""
        pm = PipelineManager()
        pm.process_frame(make_articulated_frame(timestamp_ms=0, frame_id=0))
        pm.process_frame(make_articulated_frame(timestamp_ms=33, frame_id=1))
        events = []
        for i in range(2, 7):
            events.extend(
                pm.process_frame(PoseFrame(timestamp_ms=i * 33, frame_id=i, landmarks=[])).events
            )
        rec = pm.process_frame(make_articulated_frame(timestamp_ms=300, frame_id=7))
        events.extend(rec.events)
        assert [e.event_type for e in events] == ["tracking_lost", "tracking_recovered"]
        assert rec.tracking_valid is True
        assert rec.metrics.vertical_velocity == 0.0

    @pytest.mark.parametrize(("vis", "pres"), [(0.15, 0.99), (0.99, 0.15), (0.20, 0.20)])
    def test_low_landmark_confidence_gates_out_unreliable_frames(
        self, vis: float, pres: float
    ) -> None:
        """Proves frames below visibility or presence gates are rejected rather than corrupting state."""
        pm = PipelineManager()
        pm.process_frame(make_articulated_frame(timestamp_ms=0, frame_id=0))
        bad = pm.process_frame(
            make_articulated_frame(
                timestamp_ms=33, frame_id=1, knee_flexion_deg=110.0, visibility=vis, presence=pres
            )
        )
        assert bad.tracking_valid is False
        assert math.isnan(bad.angles.left_knee)
        assert bad.squat_count == 0
        assert bad.jump_count == 0

    def test_sudden_coordinate_discontinuity_does_not_produce_nan_or_false_jump(self) -> None:
        """Proves a sudden horizontal+vertical pose teleport yields finite outputs and no bogus count."""
        pm = PipelineManager(
            hip_smoother_factory=lambda: OneEuroFilter(min_cutoff=1.5, beta=2.0),
        )
        frames = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(10)
        ] + [
            # Instantaneous teleport in x and y, then settles briefly.
            make_articulated_frame(
                timestamp_ms=(10 + i) * 33,
                frame_id=10 + i,
                knee_flexion_deg=5.0,
                hip_rise_norm=0.08,
                hip_x_shift=0.18,
            )
            for i in range(3)
        ] + [
            make_articulated_frame(
                timestamp_ms=(13 + i) * 33,
                frame_id=13 + i,
                knee_flexion_deg=5.0,
                hip_rise_norm=0.0,
                hip_x_shift=0.18,
            )
            for i in range(10)
        ]
        outputs = [pm.process_frame(f) for f in frames]
        assert all(math.isfinite(o.metrics.vertical_velocity) for o in outputs)
        assert outputs[-1].jump_count == 0
        assert outputs[-1].squat_count == 0
