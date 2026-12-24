from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any


def _optional_float(data: dict[str, Any], key: str, default: float) -> float:
    """Parse an optional numeric JSON field.

    A missing key yields ``default``. An explicit JSON ``null`` yields ``0.0``
    so unknown visibility/presence fails closed under confidence gating.
    """
    if key not in data:
        return default
    raw = data[key]
    if raw is None:
        return 0.0
    return float(raw)


@dataclass(slots=True)
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Landmark":
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            z=_optional_float(data, "z", 0.0),
            visibility=_optional_float(data, "visibility", 1.0),
            presence=_optional_float(data, "presence", 1.0),
        )


@dataclass(slots=True)
class PoseFrame:
    timestamp_ms: int
    frame_id: int
    landmarks: list[Landmark]
    world_landmarks: list[Landmark] = field(default_factory=list)
    image_width: int = 1280
    image_height: int = 720

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PoseFrame":
        image_width = int(data.get("image_width", 1280))
        image_height = int(data.get("image_height", 720))
        if image_width <= 0 or image_height <= 0:
            raise ValueError(
                f"image dimensions must be positive, got {image_width}x{image_height}"
            )
        return cls(
            timestamp_ms=int(data["timestamp_ms"]),
            frame_id=int(data["frame_id"]),
            landmarks=[Landmark.from_dict(lm) for lm in data.get("landmarks", [])],
            world_landmarks=[
                Landmark.from_dict(lm) for lm in data.get("world_landmarks", [])
            ],
            image_width=image_width,
            image_height=image_height,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class JointAngles:
    """Six tracked joint angles in degrees.

    Depending on context, instances represent either raw interior included
    angles (180° = straight limb) or clinical anatomical flexion angles
    (0° = straight limb). See ``PipelineOutput.angles`` vs.
    ``PipelineOutput.flexion_angles`` so the two conventions are never mixed.
    """

    left_knee: float
    right_knee: float
    left_elbow: float
    right_elbow: float
    left_hip: float
    right_hip: float


@dataclass(slots=True)
class BiomechEvent:
    event_type: str
    timestamp_ms: int
    metadata: dict[str, float | int | str] = field(default_factory=dict)


@dataclass(slots=True)
class FrameMetrics:
    leg_extension: float
    vertical_velocity: float
    knee_angular_velocity: float
    smoothed_knee_angle: float
    last_flight_time_ms: float
    last_jump_height_m: float
    smoothed_knee_flexion_deg: float = math.nan
    hip_height: float = math.nan


@dataclass(slots=True)
class PipelineOutput:
    timestamp_ms: int
    frame_id: int
    confidence: float
    angles: JointAngles
    metrics: FrameMetrics
    events: list[BiomechEvent]
    in_air: bool
    squat_count: int
    jump_count: int
    flexion_angles: JointAngles | None = None
    tracking_valid: bool = True
    coord_mode: str = "pixel_2d"
    angle_convention: str = "included_deg"
    detector_state: str = "standing"
    process_time_ms: float = 0.0
