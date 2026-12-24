"""2D/3D joint angle estimation and clinical goniometry conversions.

Angle conventions (kept strictly separate so they are never confused):
1. **Interior included angle** (returned by ``compute_angle_2d`` and
   ``compute_angle_3d``): geometric angle ∠ABC in ``[0°, 180°]``.
   - Straight limb (standing full extension): **180°**
   - Right-angle bend: **90°**
   - Deeply folded limb: approaches **0°**
2. **Clinical anatomical flexion angle** (returned by
   ``included_to_flexion_deg``, ``to_flexion_angles``, and
   ``compute_joint_angles(..., as_flexion=True)``):
   - ``flexion_deg = clamp(180.0 - included_deg, 0.0, 180.0)``
   - Standing full extension (anatomical neutral): **0°**
   - Quarter squat (knee / hip): **40–60°**
   - Half squat (knee / hip): **70–90°**
   - Parallel squat: knee **90–110°**, hip **90–100°**
   - Deep / full squat: knee **120–150°**, hip **110–130°**
   - Normal ROM references (``docs/goniometer_range.jpeg``):
     knee flexion **0–135°**, hip flexion **0–120°**, elbow flexion **0–150°**.
"""

from __future__ import annotations

import math

from biomechanics.models import JointAngles, Landmark

_EPS = 1e-9

NORMAL_ROM_DEG: dict[str, tuple[float, float]] = {
    "knee_flexion": (0.0, 135.0),
    "hip_flexion": (0.0, 120.0),
    "elbow_flexion": (0.0, 150.0),
}


def distance_2d(
    a: Landmark,
    b: Landmark,
    *,
    image_width: int = 1,
    image_height: int = 1,
) -> float:
    """Compute Euclidean 2D distance scaled by frame dimensions (pixels)."""
    if (
        image_width <= 0
        or image_height <= 0
        or not (
            math.isfinite(a.x)
            and math.isfinite(a.y)
            and math.isfinite(b.x)
            and math.isfinite(b.y)
        )
    ):
        return math.nan
    dx = (a.x - b.x) * image_width
    dy = (a.y - b.y) * image_height
    return math.hypot(dx, dy)


def distance_3d(a: Landmark, b: Landmark) -> float:
    """Compute Euclidean 3D distance (meters for ``world_landmarks``)."""
    if not (
        math.isfinite(a.x)
        and math.isfinite(a.y)
        and math.isfinite(a.z)
        and math.isfinite(b.x)
        and math.isfinite(b.y)
        and math.isfinite(b.z)
    ):
        return math.nan
    return math.hypot(a.x - b.x, a.y - b.y, a.z - b.z)


def dot_2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * bx + ay * by


def dot_3d(
    ax: float, ay: float, az: float, bx: float, by: float, bz: float
) -> float:
    return ax * bx + ay * by + az * bz


def magnitude_2d(x: float, y: float) -> float:
    return math.hypot(x, y)


def magnitude_3d(x: float, y: float, z: float) -> float:
    return math.hypot(x, y, z)


def normalize_angle_degrees(angle: float) -> float:
    """Wrap any finite angle in degrees into ``[0.0, 360.0)``."""
    if not math.isfinite(angle):
        return math.nan
    wrapped = angle % 360.0
    return 0.0 if wrapped == 360.0 else wrapped


def included_to_flexion_deg(included_angle_deg: float) -> float:
    """Convert raw interior included angle (180° straight) to flexion (0° straight)."""
    if not math.isfinite(included_angle_deg):
        return math.nan
    return max(0.0, min(180.0, 180.0 - included_angle_deg))


def flexion_to_included_deg(flexion_deg: float) -> float:
    """Convert clinical flexion angle (0° straight) to included angle (180° straight)."""
    if not math.isfinite(flexion_deg):
        return math.nan
    return max(0.0, min(180.0, 180.0 - flexion_deg))


def to_flexion_angles(included_angles: JointAngles) -> JointAngles:
    """Convert a ``JointAngles`` struct of included angles to clinical flexion angles."""
    return JointAngles(
        left_knee=included_to_flexion_deg(included_angles.left_knee),
        right_knee=included_to_flexion_deg(included_angles.right_knee),
        left_elbow=included_to_flexion_deg(included_angles.left_elbow),
        right_elbow=included_to_flexion_deg(included_angles.right_elbow),
        left_hip=included_to_flexion_deg(included_angles.left_hip),
        right_hip=included_to_flexion_deg(included_angles.right_hip),
    )


def classify_squat_depth(
    knee_flexion_deg: float,
    hip_flexion_deg: float | None = None,
) -> str:
    """Classify squat depth from clinical flexion degrees (physiotherapy reference).

    Reference bands (hip / knee flexion):
      - standing:        < 40° knee flexion
      - quarter_squat:   40–60° knee (40–60° hip)
      - partial_squat:   60–70° knee (transition band)
      - half_squat:      70–90° knee (70–90° hip)
      - parallel_squat:  90–110° knee (90–100° hip)
      - deep_squat:      >= 110° knee (deep/full band ~120–150° knee, 110–130° hip)
    """
    if not math.isfinite(knee_flexion_deg):
        return "unknown"
    if hip_flexion_deg is not None and not math.isfinite(hip_flexion_deg):
        hip_flexion_deg = None

    if knee_flexion_deg < 40.0:
        return "standing"
    if knee_flexion_deg < 60.0:
        return "quarter_squat"
    if knee_flexion_deg < 70.0:
        return "partial_squat"
    if knee_flexion_deg < 90.0:
        return "half_squat"
    if knee_flexion_deg < 110.0:
        if hip_flexion_deg is not None and hip_flexion_deg < 80.0:
            return "half_squat"
        return "parallel_squat"
    return "deep_squat"


def compute_angle_2d(
    point_a: Landmark,
    point_b: Landmark,
    point_c: Landmark,
    *,
    image_width: int = 1,
    image_height: int = 1,
) -> float:
    """Compute 2D interior included angle ABC in degrees ``[0, 180]``.

    Pass actual ``image_width`` and ``image_height`` for MediaPipe normalized
    ``[0, 1]`` landmarks to eliminate aspect-ratio distortion. Returns
    ``math.nan`` for degenerate, non-finite, or invalid-dimension inputs.
    """
    if image_width <= 0 or image_height <= 0:
        return math.nan
    if not (
        math.isfinite(point_a.x)
        and math.isfinite(point_a.y)
        and math.isfinite(point_b.x)
        and math.isfinite(point_b.y)
        and math.isfinite(point_c.x)
        and math.isfinite(point_c.y)
    ):
        return math.nan

    ab_x = (point_a.x - point_b.x) * image_width
    ab_y = (point_a.y - point_b.y) * image_height
    cb_x = (point_c.x - point_b.x) * image_width
    cb_y = (point_c.y - point_b.y) * image_height

    mag_ab = magnitude_2d(ab_x, ab_y)
    mag_cb = magnitude_2d(cb_x, cb_y)
    if mag_ab <= _EPS or mag_cb <= _EPS:
        return math.nan

    cosine = dot_2d(ab_x, ab_y, cb_x, cb_y) / (mag_ab * mag_cb)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def compute_angle_3d(
    point_a: Landmark,
    point_b: Landmark,
    point_c: Landmark,
) -> float:
    """Compute 3D interior included angle ABC in degrees ``[0, 180]``.

    Preferred for MediaPipe ``world_landmarks`` (isotropic meters).
    Returns ``math.nan`` for degenerate or non-finite inputs.
    """
    if not (
        math.isfinite(point_a.x)
        and math.isfinite(point_a.y)
        and math.isfinite(point_a.z)
        and math.isfinite(point_b.x)
        and math.isfinite(point_b.y)
        and math.isfinite(point_b.z)
        and math.isfinite(point_c.x)
        and math.isfinite(point_c.y)
        and math.isfinite(point_c.z)
    ):
        return math.nan

    ab_x = point_a.x - point_b.x
    ab_y = point_a.y - point_b.y
    ab_z = point_a.z - point_b.z
    cb_x = point_c.x - point_b.x
    cb_y = point_c.y - point_b.y
    cb_z = point_c.z - point_b.z

    mag_ab = magnitude_3d(ab_x, ab_y, ab_z)
    mag_cb = magnitude_3d(cb_x, cb_y, cb_z)
    if mag_ab <= _EPS or mag_cb <= _EPS:
        return math.nan

    cosine = dot_3d(ab_x, ab_y, ab_z, cb_x, cb_y, cb_z) / (mag_ab * mag_cb)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _triplet_angle(
    joints: dict[str, Landmark],
    name_a: str,
    name_b: str,
    name_c: str,
    *,
    use_3d: bool,
    image_width: int,
    image_height: int,
    joint_validity: dict[str, bool] | None,
    as_flexion: bool,
) -> float:
    if name_a not in joints or name_b not in joints or name_c not in joints:
        return math.nan
    if joint_validity is not None and not (
        joint_validity.get(name_a, False)
        and joint_validity.get(name_b, False)
        and joint_validity.get(name_c, False)
    ):
        return math.nan

    if use_3d:
        angle = compute_angle_3d(joints[name_a], joints[name_b], joints[name_c])
    else:
        angle = compute_angle_2d(
            joints[name_a],
            joints[name_b],
            joints[name_c],
            image_width=image_width,
            image_height=image_height,
        )
    return included_to_flexion_deg(angle) if as_flexion else angle


def compute_joint_angles(
    joints: dict[str, Landmark],
    *,
    use_3d: bool = False,
    image_width: int = 1,
    image_height: int = 1,
    joint_validity: dict[str, bool] | None = None,
    as_flexion: bool = False,
) -> JointAngles:
    """Compute knee, elbow, and hip joint angles with optional validity gating.

    Returns interior included angles (180° = straight limb) by default, or
    clinical anatomical flexion angles (0° = straight limb) when
    ``as_flexion=True``.
    """
    return JointAngles(
        left_knee=_triplet_angle(
            joints,
            "left_hip",
            "left_knee",
            "left_ankle",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
        right_knee=_triplet_angle(
            joints,
            "right_hip",
            "right_knee",
            "right_ankle",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
        left_elbow=_triplet_angle(
            joints,
            "left_shoulder",
            "left_elbow",
            "left_wrist",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
        right_elbow=_triplet_angle(
            joints,
            "right_shoulder",
            "right_elbow",
            "right_wrist",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
        left_hip=_triplet_angle(
            joints,
            "left_shoulder",
            "left_hip",
            "left_knee",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
        right_hip=_triplet_angle(
            joints,
            "right_shoulder",
            "right_hip",
            "right_knee",
            use_3d=use_3d,
            image_width=image_width,
            image_height=image_height,
            joint_validity=joint_validity,
            as_flexion=as_flexion,
        ),
    )


def _pair_distance(
    joints: dict[str, Landmark],
    name_a: str,
    name_b: str,
    *,
    use_3d: bool,
    image_width: int,
    image_height: int,
    joint_validity: dict[str, bool] | None,
) -> float:
    if name_a not in joints or name_b not in joints:
        return math.nan
    if joint_validity is not None and not (
        joint_validity.get(name_a, False) and joint_validity.get(name_b, False)
    ):
        return math.nan
    if use_3d:
        return distance_3d(joints[name_a], joints[name_b])
    return distance_2d(
        joints[name_a],
        joints[name_b],
        image_width=image_width,
        image_height=image_height,
    )


def _estimate_torso_length(
    joints: dict[str, Landmark],
    *,
    use_3d: bool,
    image_width: int,
    image_height: int,
    joint_validity: dict[str, bool] | None,
) -> float:
    left_len = _pair_distance(
        joints,
        "left_shoulder",
        "left_hip",
        use_3d=use_3d,
        image_width=image_width,
        image_height=image_height,
        joint_validity=joint_validity,
    )
    right_len = _pair_distance(
        joints,
        "right_shoulder",
        "right_hip",
        use_3d=use_3d,
        image_width=image_width,
        image_height=image_height,
        joint_validity=joint_validity,
    )
    valid = [d for d in (left_len, right_len) if math.isfinite(d) and d > _EPS]
    if not valid:
        return math.nan
    return sum(valid) / len(valid)


def estimate_leg_extension(
    joints: dict[str, Landmark],
    *,
    use_3d: bool = False,
    image_width: int = 1,
    image_height: int = 1,
    normalize_by_torso: bool = True,
    joint_validity: dict[str, bool] | None = None,
) -> float:
    """Estimate mean hip-to-ankle leg extension using valid side(s).

    When ``normalize_by_torso=True``, returns a dimensionless leg/torso ratio
    that is invariant to camera distance. Otherwise returns meters (3D) or
    pixels (2D).
    """
    left = _pair_distance(
        joints,
        "left_hip",
        "left_ankle",
        use_3d=use_3d,
        image_width=image_width,
        image_height=image_height,
        joint_validity=joint_validity,
    )
    right = _pair_distance(
        joints,
        "right_hip",
        "right_ankle",
        use_3d=use_3d,
        image_width=image_width,
        image_height=image_height,
        joint_validity=joint_validity,
    )
    valid_legs = [d for d in (left, right) if math.isfinite(d)]
    if not valid_legs:
        return math.nan

    mean_leg = sum(valid_legs) / len(valid_legs)
    if not normalize_by_torso:
        return mean_leg

    torso = _estimate_torso_length(
        joints,
        use_3d=use_3d,
        image_width=image_width,
        image_height=image_height,
        joint_validity=joint_validity,
    )
    if not math.isfinite(torso) or torso <= _EPS:
        return math.nan
    return mean_leg / torso
