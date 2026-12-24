from __future__ import annotations

import math

import pytest

from biomechanics.angle_calculator import (
    NORMAL_ROM_DEG,
    classify_squat_depth,
    compute_angle_2d,
    compute_angle_3d,
    compute_joint_angles,
    distance_2d,
    estimate_leg_extension,
    flexion_to_included_deg,
    included_to_flexion_deg,
    normalize_angle_degrees,
    to_flexion_angles,
)
from biomechanics.models import Landmark
from biomechanics.pose_processor import map_landmarks_to_joints
from tests.helpers.sample_frames import make_pose_frame


class TestNormalizeAndClinicalMapping:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [(0.0, 0.0), (90.0, 90.0), (360.0, 0.0), (725.0, 5.0), (-400.0, 320.0), (-1.0, 359.0)],
    )
    def test_bug_007_normalize_modulo_wrap(self, raw: float, expected: float) -> None:
        assert normalize_angle_degrees(raw) == pytest.approx(expected, abs=1e-9)

    def test_normalize_non_finite(self) -> None:
        assert math.isnan(normalize_angle_degrees(math.nan))
        assert math.isnan(normalize_angle_degrees(math.inf))

    @pytest.mark.parametrize(
        ("included", "flexion"),
        [
            (180.0, 0.0),    # standing straight
            (140.0, 40.0),   # quarter squat lower bound
            (120.0, 60.0),   # quarter squat upper bound
            (90.0, 90.0),    # half / parallel squat
            (60.0, 120.0),   # deep squat lower bound
            (30.0, 150.0),   # deep squat upper bound
        ],
    )
    def test_bug_006_included_and_flexion_round_trip(
        self, included: float, flexion: float
    ) -> None:
        assert included_to_flexion_deg(included) == pytest.approx(flexion, abs=1e-9)
        assert flexion_to_included_deg(flexion) == pytest.approx(included, abs=1e-9)

    def test_normal_rom_reference_values(self) -> None:
        assert NORMAL_ROM_DEG["knee_flexion"] == (0.0, 135.0)
        assert NORMAL_ROM_DEG["hip_flexion"] == (0.0, 120.0)
        assert NORMAL_ROM_DEG["elbow_flexion"] == (0.0, 150.0)

    @pytest.mark.parametrize(
        ("knee_flex", "hip_flex", "expected"),
        [
            (10.0, 5.0, "standing"),
            (50.0, 50.0, "quarter_squat"),
            (65.0, 65.0, "partial_squat"),
            (80.0, 80.0, "half_squat"),
            (100.0, 95.0, "parallel_squat"),
            (100.0, 75.0, "half_squat"),
            (130.0, 120.0, "deep_squat"),
            (math.nan, None, "unknown"),
        ],
    )
    def test_classify_squat_depth_matches_reference_chart(
        self, knee_flex: float, hip_flex: float | None, expected: str
    ) -> None:
        assert classify_squat_depth(knee_flex, hip_flex) == expected


class TestAngleGeometry:
    def test_bug_004_degenerate_tiny_and_non_finite_do_not_crash(self) -> None:
        # Zero-length vector
        assert math.isnan(
            compute_angle_2d(Landmark(0.5, 0.5), Landmark(0.5, 0.5), Landmark(0.6, 0.6))
        )
        # Repro where unclamped dot/(mag1*mag2) exceeded -1.0
        assert math.isnan(
            compute_angle_2d(Landmark(0.0, 0.0), Landmark(1e-16, 1e-16), Landmark(2e-16, 2e-16))
        )
        # Non-finite coordinates
        assert math.isnan(
            compute_angle_2d(Landmark(math.nan, 0.0), Landmark(0.0, 0.0), Landmark(1.0, 0.0))
        )
        assert math.isnan(
            compute_angle_2d(Landmark(0.0, math.inf), Landmark(0.0, 0.0), Landmark(1.0, 0.0))
        )

    def test_collinear_across_scales(self) -> None:
        for s in (1e-6, 0.1, 0.3, 1.0, 100.0, 1e6):
            angle = compute_angle_2d(Landmark(0.0, 0.0), Landmark(s, s), Landmark(2 * s, 2 * s))
            assert angle == pytest.approx(180.0, abs=1e-4)

    @pytest.mark.parametrize(("width", "height"), [(1280, 720), (1080, 1920), (640, 480)])
    def test_bug_005_aspect_ratio_corrected_2d(self, width: int, height: int) -> None:
        # True 90° pixel angle previously evaluated to 121.28° on 1280x720.
        p_b = Landmark(0.5, 0.5)
        p_a = Landmark(0.5 + 100.0 / width, 0.5 + 100.0 / height)
        p_c = Landmark(0.5 + 100.0 / width, 0.5 - 100.0 / height)
        assert compute_angle_2d(p_a, p_b, p_c, image_width=width, image_height=height) == pytest.approx(
            90.0, abs=1e-6
        )

    def test_3d_tilted_plane_and_guards(self) -> None:
        assert compute_angle_3d(
            Landmark(1.0, 0.0, 1.0), Landmark(0.0, 0.0, 0.0), Landmark(0.0, 1.0, 0.0)
        ) == pytest.approx(90.0, abs=1e-6)
        assert math.isnan(
            compute_angle_3d(
                Landmark(0.0, 0.0, 0.0), Landmark(0.0, 0.0, 0.0), Landmark(1.0, 0.0, 0.0)
            )
        )
        assert math.isnan(
            compute_angle_3d(
                Landmark(0.0, 0.0, math.nan), Landmark(0.0, 0.0, 0.0), Landmark(1.0, 0.0, 0.0)
            )
        )

    def test_to_flexion_angles_and_validity_gating(self) -> None:
        frame = make_pose_frame()
        joints = map_landmarks_to_joints(frame.landmarks)
        validity = {name: True for name in joints}
        validity["left_ankle"] = False

        inc = compute_joint_angles(
            joints, image_width=1280, image_height=720, joint_validity=validity
        )
        flex = to_flexion_angles(inc)
        assert math.isnan(inc.left_knee) and math.isnan(flex.left_knee)
        assert inc.right_knee == pytest.approx(180.0, abs=1e-6)
        assert flex.right_knee == pytest.approx(0.0, abs=1e-6)

    def test_distance_and_torso_normalized_leg_extension(self) -> None:
        assert distance_2d(
            Landmark(0.0, 0.0), Landmark(0.5, 0.0), image_width=1280, image_height=720
        ) == pytest.approx(640.0, abs=1e-6)

        near = make_pose_frame(shoulder_y=0.20, hip_y=0.50, ankle_y=0.90)
        far = make_pose_frame(shoulder_y=0.35, hip_y=0.50, ankle_y=0.70)
        ext_near = estimate_leg_extension(
            map_landmarks_to_joints(near.landmarks), image_width=1280, image_height=720
        )
        ext_far = estimate_leg_extension(
            map_landmarks_to_joints(far.landmarks), image_width=1280, image_height=720
        )
        assert ext_near == pytest.approx(ext_far, rel=1e-2)

    @pytest.mark.parametrize("flex_deg", [0.0, 45.0, 90.0, 120.0])
    def test_2d_vs_3d_angle_agreement_on_articulated_knee(self, flex_deg: float) -> None:
        """Proves aspect-scaled 2D planar flexion and 3D world flexion match the true target angle."""
        from tests.conftest import make_articulated_frame

        frame = make_articulated_frame(
            timestamp_ms=0, frame_id=0, knee_flexion_deg=flex_deg, include_world=True
        )
        joints_2d = map_landmarks_to_joints(frame.landmarks)
        joints_3d = map_landmarks_to_joints(frame.world_landmarks)

        ang_2d = compute_joint_angles(
            joints_2d, image_width=1280, image_height=720, as_flexion=True
        )
        ang_3d = compute_joint_angles(joints_3d, use_3d=True, as_flexion=True)

        assert ang_2d.left_knee == pytest.approx(flex_deg, abs=1e-4)
        assert ang_3d.left_knee == pytest.approx(flex_deg, abs=1e-4)
        assert ang_2d.left_knee == pytest.approx(ang_3d.left_knee, abs=1e-4)

    def test_2d_vs_3d_diverges_on_out_of_plane_limb(self) -> None:
        """Proves 2D projection drops depth whereas 3D angle preserves true out-of-plane 90° bend."""
        # A right angle bending purely along z appears collinear (0°/180°) in xy projection.
        hip = Landmark(0.0, 0.0, 0.0)
        knee = Landmark(0.0, 0.5, 0.0)
        ankle = Landmark(0.0, 0.5, 0.5)
        assert compute_angle_3d(hip, knee, ankle) == pytest.approx(90.0, abs=1e-6)
        assert math.isnan(compute_angle_2d(hip, knee, ankle))  # projected knee->ankle has zero length

