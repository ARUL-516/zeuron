from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

from adapters.mediapipe_video_runner import mediapipe_result_to_pose_frame
from biomechanics.angle_calculator import compute_angle_2d
from biomechanics.models import Landmark
from biomechanics.pipeline import PipelineManager
from tests.helpers.sample_frames import make_pose_frame


class SmokeTests(unittest.TestCase):
    def test_compute_angle_2d_right_angle(self) -> None:
        angle = compute_angle_2d(
            Landmark(x=0.0, y=0.0),
            Landmark(x=1.0, y=0.0),
            Landmark(x=1.0, y=1.0),
        )
        self.assertEqual(round(angle), 90)

    def test_pipeline_produces_output_on_clean_frame(self) -> None:
        pipeline = PipelineManager()
        out = pipeline.process_frame(make_pose_frame(timestamp_ms=100, frame_id=1))
        self.assertEqual(out.frame_id, 1)
        self.assertTrue(math.isfinite(out.angles.left_knee))
        self.assertIsInstance(out.metrics.vertical_velocity, float)

    def test_mediapipe_result_adapter_maps_landmarks(self) -> None:
        fake_landmarks = [
            SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.98)
            for _ in range(33)
        ]
        fake_result = SimpleNamespace(
            pose_landmarks=[fake_landmarks],
            pose_world_landmarks=[fake_landmarks],
        )
        frame = mediapipe_result_to_pose_frame(
            fake_result,
            timestamp_ms=200,
            frame_id=2,
            image_width=1280,
            image_height=720,
        )
        self.assertEqual(len(frame.landmarks), 33)
        self.assertEqual(len(frame.world_landmarks), 33)
        self.assertEqual(frame.timestamp_ms, 200)


if __name__ == "__main__":
    unittest.main()
