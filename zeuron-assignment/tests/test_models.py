from __future__ import annotations

import pytest

from biomechanics.models import Landmark, PoseFrame


class TestModels:
    def test_landmark_from_dict_missing_vs_explicit_null(self) -> None:
        # BUG-018: missing keys default to 1.0 (vis/pres), explicit null fails closed to 0.0.
        lm_missing = Landmark.from_dict({"x": 0.5, "y": 0.25})
        assert lm_missing.z == 0.0
        assert lm_missing.visibility == 1.0
        assert lm_missing.presence == 1.0

        lm_null = Landmark.from_dict(
            {"x": 0.5, "y": 0.25, "z": None, "visibility": None, "presence": None}
        )
        assert lm_null.z == 0.0
        assert lm_null.visibility == 0.0
        assert lm_null.presence == 0.0

    @pytest.mark.parametrize(("w", "h"), [(0, 720), (1280, 0), (-10, 720), (1280, -1)])
    def test_pose_frame_from_dict_rejects_non_positive_dims(self, w: int, h: int) -> None:
        with pytest.raises(ValueError, match="positive"):
            PoseFrame.from_dict(
                {
                    "timestamp_ms": 0,
                    "frame_id": 0,
                    "image_width": w,
                    "image_height": h,
                    "landmarks": [],
                }
            )
