"""Pose landmark mapping, validation, coordinate documentation, and gating.

Coordinate systems produced by MediaPipe Pose Landmarker:
1. Normalized image landmarks (``PoseFrame.landmarks``):
   - ``x`` in ``[0, 1]`` left -> right; ``y`` in ``[0, 1]`` top -> bottom (**+y down**).
   - ``z`` scaled roughly like ``x`` relative to hip midpoint.
   - Appropriate for **image-relative visualization** and **global vertical jump
     displacement** (using upward-positive ``1.0 - hip_y``).
2. 3D world landmarks (``PoseFrame.world_landmarks``):
   - Real-world coordinates in **meters**, origin pinned at the **hip midpoint**.
   - Isotropic (no image aspect-ratio distortion) and better suited for
     **3D joint geometry / ROM angles**.
   - **Cannot** measure global vertical jump height because the hip origin moves
     with the subject (hip ``y`` stays near ``0.0``).

Monocular pose estimation limitations:
- Depth (``z``) is inferred from a single 2D view and suffers from scale/depth
  ambiguity, foreshortening at oblique angles, and perspective distortion near
  frame edges.
- Occluded limbs may be hallucinated with low ``visibility`` / ``presence``.
- Loose clothing, motion blur, and multi-person backgrounds introduce jitter or
  identity swaps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from biomechanics.models import Landmark, PoseFrame

# MediaPipe 33-point BlazePose indices
MEDIAPIPE_JOINT_MAP: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_heel": 29,
    "right_heel": 30,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

CORE_LOWER_BODY_JOINTS: tuple[str, ...] = (
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

DEFAULT_MIN_VISIBILITY = 0.5
DEFAULT_MIN_PRESENCE = 0.5
MIN_CORE_LANDMARK_COUNT = 29


@dataclass(slots=True)
class ProcessedFrame:
    timestamp_ms: int
    frame_id: int
    confidence: float
    joints: dict[str, Landmark]
    hip_center: Landmark
    world_joints: dict[str, Landmark] = field(default_factory=dict)
    joint_validity: dict[str, bool] = field(default_factory=dict)
    world_joint_validity: dict[str, bool] = field(default_factory=dict)
    lower_body_confidence: float = 0.0
    tracking_valid: bool = False
    has_valid_world_landmarks: bool = False
    image_width: int = 1280
    image_height: int = 720


def _is_finite_xyz(lm: Landmark) -> bool:
    return math.isfinite(lm.x) and math.isfinite(lm.y) and math.isfinite(lm.z)


def is_landmark_valid(
    landmark: Landmark,
    *,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    min_presence: float = DEFAULT_MIN_PRESENCE,
) -> bool:
    """Return True iff landmark coordinates are finite and meet confidence gates."""
    return (
        _is_finite_xyz(landmark)
        and math.isfinite(landmark.visibility)
        and math.isfinite(landmark.presence)
        and landmark.visibility >= min_visibility
        and landmark.presence >= min_presence
    )


def map_landmarks_to_joints(landmarks: list[Landmark]) -> dict[str, Landmark]:
    """Map available BlazePose indices without raising on empty/short frames."""
    count = len(landmarks)
    return {
        name: landmarks[idx]
        for name, idx in MEDIAPIPE_JOINT_MAP.items()
        if 0 <= idx < count
    }


def average_confidence(
    joints: dict[str, Landmark],
    *,
    joint_names: tuple[str, ...] | None = None,
) -> float:
    """Average ``min(visibility, presence)`` clamped to ``[0, 1]``."""
    selected = (
        [joints[name] for name in joint_names if name in joints]
        if joint_names is not None
        else list(joints.values())
    )
    if not selected:
        return 0.0
    total = 0.0
    for joint in selected:
        if not (math.isfinite(joint.visibility) and math.isfinite(joint.presence)):
            continue
        vis = max(0.0, min(1.0, joint.visibility))
        pres = max(0.0, min(1.0, joint.presence))
        total += min(vis, pres)
    return total / len(selected)


def get_hip_center(
    joints: dict[str, Landmark],
    *,
    joint_validity: dict[str, bool] | None = None,
) -> Landmark:
    """Compute hip midpoint from valid, finite hip landmark(s)."""
    left_hip = joints.get("left_hip")
    right_hip = joints.get("right_hip")

    left_ok = (
        left_hip is not None
        and _is_finite_xyz(left_hip)
        and (joint_validity is None or joint_validity.get("left_hip", False))
    )
    right_ok = (
        right_hip is not None
        and _is_finite_xyz(right_hip)
        and (joint_validity is None or joint_validity.get("right_hip", False))
    )

    if left_ok and right_ok:
        assert left_hip is not None and right_hip is not None
        return Landmark(
            x=(left_hip.x + right_hip.x) / 2.0,
            y=(left_hip.y + right_hip.y) / 2.0,
            z=(left_hip.z + right_hip.z) / 2.0,
            visibility=(left_hip.visibility + right_hip.visibility) / 2.0,
            presence=(left_hip.presence + right_hip.presence) / 2.0,
        )
    if left_ok:
        assert left_hip is not None
        return Landmark(
            x=left_hip.x,
            y=left_hip.y,
            z=left_hip.z,
            visibility=left_hip.visibility,
            presence=left_hip.presence,
        )
    if right_ok:
        assert right_hip is not None
        return Landmark(
            x=right_hip.x,
            y=right_hip.y,
            z=right_hip.z,
            visibility=right_hip.visibility,
            presence=right_hip.presence,
        )
    return Landmark(
        x=math.nan,
        y=math.nan,
        z=math.nan,
        visibility=0.0,
        presence=0.0,
    )


def _has_valid_leg(validity: dict[str, bool]) -> bool:
    left_ok = (
        validity.get("left_hip", False)
        and validity.get("left_knee", False)
        and validity.get("left_ankle", False)
    )
    right_ok = (
        validity.get("right_hip", False)
        and validity.get("right_knee", False)
        and validity.get("right_ankle", False)
    )
    return left_ok or right_ok


def preprocess_frame(
    frame: PoseFrame,
    *,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
    min_presence: float = DEFAULT_MIN_PRESENCE,
) -> ProcessedFrame:
    """Validate, map, and visibility-gate a ``PoseFrame``."""
    joints = map_landmarks_to_joints(frame.landmarks)
    world_joints = (
        map_landmarks_to_joints(frame.world_landmarks)
        if frame.world_landmarks
        else {}
    )

    joint_validity = {
        name: is_landmark_valid(
            lm,
            min_visibility=min_visibility,
            min_presence=min_presence,
        )
        for name, lm in joints.items()
    }
    world_joint_validity = {
        name: (
            _is_finite_xyz(lm)
            and joint_validity.get(name, True)
            and is_landmark_valid(
                lm,
                min_visibility=min_visibility,
                min_presence=min_presence,
            )
        )
        for name, lm in world_joints.items()
    }

    hip_center = get_hip_center(joints, joint_validity=joint_validity)
    tracking_valid = (
        len(frame.landmarks) >= MIN_CORE_LANDMARK_COUNT
        and _is_finite_xyz(hip_center)
        and _has_valid_leg(joint_validity)
    )
    has_valid_world = (
        len(frame.world_landmarks) >= MIN_CORE_LANDMARK_COUNT
        and _has_valid_leg(world_joint_validity)
    )

    return ProcessedFrame(
        timestamp_ms=frame.timestamp_ms,
        frame_id=frame.frame_id,
        confidence=average_confidence(joints),
        joints=joints,
        hip_center=hip_center,
        world_joints=world_joints,
        joint_validity=joint_validity,
        world_joint_validity=world_joint_validity,
        lower_body_confidence=average_confidence(
            joints, joint_names=CORE_LOWER_BODY_JOINTS
        ),
        tracking_valid=tracking_valid,
        has_valid_world_landmarks=has_valid_world,
        image_width=frame.image_width,
        image_height=frame.image_height,
    )
