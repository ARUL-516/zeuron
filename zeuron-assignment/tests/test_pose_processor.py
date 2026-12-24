from __future__ import annotations

import math

import pytest

from biomechanics.models import Landmark, PoseFrame
from biomechanics.pose_processor import (
    average_confidence,
    get_hip_center,
    is_landmark_valid,
    map_landmarks_to_joints,
    preprocess_frame,
)
from tests.helpers.sample_frames import make_pose_frame


class TestPoseProcessor:
    def test_bug_008_empty_and_short_frames_do_not_crash(self) -> None:
        empty = preprocess_frame(PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[]))
        assert empty.tracking_valid is False
        assert empty.confidence == 0.0
        assert empty.lower_body_confidence == 0.0
        assert math.isnan(empty.hip_center.y)

        short = map_landmarks_to_joints([Landmark(0.5, 0.5)] * 10)
        assert "nose" in short
        assert "left_hip" not in short

    def test_bug_009_foot_landmarks_and_world_landmarks_passthrough(self) -> None:
        frame = make_pose_frame()
        frame.world_landmarks = [Landmark(0.0, float(i) * 0.01, 0.0) for i in range(33)]
        processed = preprocess_frame(frame)
        assert processed.tracking_valid is True
        assert processed.has_valid_world_landmarks is True
        for name in ("left_heel", "right_heel", "left_foot_index", "right_foot_index"):
            assert name in processed.joints
            assert name in processed.world_joints

    def test_single_ankle_occlusion_vs_both_occluded(self) -> None:
        frame = make_pose_frame()
        frame.landmarks[27].visibility = 0.05
        one_lost = preprocess_frame(frame)
        assert one_lost.joint_validity["left_ankle"] is False
        assert one_lost.joint_validity["right_ankle"] is True
        assert one_lost.tracking_valid is True
        assert one_lost.lower_body_confidence < one_lost.confidence

        frame.landmarks[28].visibility = 0.05
        both_lost = preprocess_frame(frame)
        assert both_lost.tracking_valid is False

    def test_presence_gating_and_confidence(self) -> None:
        lm = Landmark(0.5, 0.5, 0.0, visibility=0.95, presence=0.10)
        assert is_landmark_valid(lm) is False
        assert average_confidence({"j": lm}) == pytest.approx(0.10, abs=1e-9)

    def test_single_valid_hip_and_nan_hip_fallback(self) -> None:
        joints = {
            "left_hip": Landmark(0.40, math.nan, 0.0, visibility=0.95),
            "right_hip": Landmark(0.60, 0.55, 0.0, visibility=0.95),
        }
        center = get_hip_center(joints, joint_validity={"left_hip": False, "right_hip": True})
        assert center.x == pytest.approx(0.60, abs=1e-9)
        assert center.y == pytest.approx(0.55, abs=1e-9)

        both_bad = get_hip_center(joints, joint_validity={"left_hip": False, "right_hip": False})
        assert math.isnan(both_bad.y)
