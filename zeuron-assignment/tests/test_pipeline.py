from __future__ import annotations

import math

import pytest

from biomechanics.models import Landmark, PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.smoothing import MovingAverageFilter
from tests.helpers.sample_frames import make_pose_frame


def _with_world_landmarks(frame: PoseFrame) -> PoseFrame:
    # Build upright 3D world landmarks (meters, hip-centered) for right-angle / straight checks.
    world = [Landmark(0.0, 0.0, 0.0, visibility=0.99, presence=0.99) for _ in range(33)]
    world[11] = Landmark(-0.20, -0.50, 0.0)
    world[12] = Landmark(0.20, -0.50, 0.0)
    world[23] = Landmark(-0.10, 0.00, 0.0)
    world[24] = Landmark(0.10, 0.00, 0.0)
    world[25] = Landmark(-0.10, 0.42, 0.0)
    world[26] = Landmark(0.10, 0.42, 0.0)
    world[27] = Landmark(-0.10, 0.84, 0.0)
    world[28] = Landmark(0.10, 0.84, 0.0)
    frame.world_landmarks = world
    return frame


class TestPipelineManager:
    def test_bug_015_bounded_ring_buffer_and_immutable_snapshot(self) -> None:
        pm = PipelineManager(max_history=25)
        for i in range(80):
            pm.process_frame(make_pose_frame(timestamp_ms=i * 33, frame_id=i))
        recent = pm.get_recent_frames()
        assert len(recent) == 25
        assert recent[0].frame_id == 55
        assert recent[-1].frame_id == 79
        recent.clear()
        assert len(pm.get_recent_frames()) == 25

    def test_invalid_max_history_and_coord_mode_raise(self) -> None:
        with pytest.raises(ValueError, match="max_history"):
            PipelineManager(max_history=0)
        with pytest.raises(ValueError, match="coord_mode"):
            PipelineManager(coord_mode="invalid")  # type: ignore[arg-type]

    def test_bug_016_duplicate_and_backward_timestamps_do_not_crash_or_corrupt(self) -> None:
        pm = PipelineManager()
        pm.process_frame(make_pose_frame(timestamp_ms=100, frame_id=0, hip_y=0.52))
        dup = pm.process_frame(make_pose_frame(timestamp_ms=100, frame_id=1, hip_y=0.40))
        back = pm.process_frame(make_pose_frame(timestamp_ms=50, frame_id=2, hip_y=0.30))
        assert dup.tracking_valid is False
        assert back.tracking_valid is False
        assert dup.events == []
        assert back.events == []
        # Next valid forward frame computes cleanly without stale corruption.
        nxt = pm.process_frame(make_pose_frame(timestamp_ms=133, frame_id=3, hip_y=0.52))
        assert nxt.tracking_valid is True
        assert math.isfinite(nxt.metrics.vertical_velocity)

    def test_fault_injection_empty_frame_burst_and_recovery(self) -> None:
        pm = PipelineManager()
        pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0))
        pm.process_frame(make_pose_frame(timestamp_ms=33, frame_id=1))
        for i in range(2, 6):
            out = pm.process_frame(PoseFrame(timestamp_ms=i * 33, frame_id=i, landmarks=[]))
            assert out.tracking_valid is False
            assert math.isnan(out.angles.left_knee)
        rec = pm.process_frame(make_pose_frame(timestamp_ms=200, frame_id=6))
        assert rec.tracking_valid is True
        assert math.isfinite(rec.metrics.smoothed_knee_angle)
        assert rec.metrics.vertical_velocity == 0.0  # cleared derivative reference on recovery
        assert any(e.event_type == "tracking_recovered" for e in rec.events)

    def test_fault_injection_5_frame_single_ankle_occlusion(self) -> None:
        pm = PipelineManager()
        pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0))
        for i in range(1, 6):
            f = make_pose_frame(timestamp_ms=i * 33, frame_id=i)
            f.landmarks[27].visibility = 0.05  # left ankle occluded
            out = pm.process_frame(f)
            assert out.tracking_valid is True
            assert math.isnan(out.angles.left_knee)
            assert math.isfinite(out.angles.right_knee)
            assert math.isfinite(out.metrics.smoothed_knee_angle)
            assert math.isfinite(out.metrics.smoothed_knee_flexion_deg)

    def test_fault_injection_10fps_frame_drop(self) -> None:
        pm = PipelineManager()
        pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0, hip_y=0.52))
        out = pm.process_frame(make_pose_frame(timestamp_ms=100, frame_id=1, hip_y=0.50))
        assert out.tracking_valid is True
        assert math.isfinite(out.metrics.vertical_velocity)
        assert out.metrics.vertical_velocity > 0.0  # moved up in image y-down coords

    def test_world_3d_mode_preferred_over_pixel_2d_in_auto(self) -> None:
        pm = PipelineManager(coord_mode="auto")
        out_2d = pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0))
        assert out_2d.coord_mode == "pixel_2d"
        out_3d = pm.process_frame(_with_world_landmarks(make_pose_frame(timestamp_ms=33, frame_id=1)))
        assert out_3d.coord_mode == "world_3d"
        assert out_3d.angles.left_knee == pytest.approx(180.0, abs=1e-6)
        assert out_3d.flexion_angles is not None
        assert out_3d.flexion_angles.left_knee == pytest.approx(0.0, abs=1e-6)

    def test_pluggable_smoother_factory_injection(self) -> None:
        pm = PipelineManager(
            knee_smoother_factory=lambda: MovingAverageFilter(window_size=3),
            hip_smoother_factory=lambda: MovingAverageFilter(window_size=3),
            velocity_smoother_factory=lambda: MovingAverageFilter(window_size=3),
        )
        assert isinstance(pm.knee_filter, MovingAverageFilter)
        out = pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0))
        assert out.process_time_ms >= 0.0

    def test_reset_clears_buffer_filters_and_counters(self) -> None:
        pm = PipelineManager()
        for i in range(5):
            pm.process_frame(make_pose_frame(timestamp_ms=i * 33, frame_id=i))
        assert len(pm.get_recent_frames()) == 5
        pm.reset()
        assert pm.get_recent_frames() == []
        assert pm.previous_frame is None
        out = pm.process_frame(make_pose_frame(timestamp_ms=0, frame_id=0))
        assert out.tracking_valid is True
        assert out.frame_id == 0
