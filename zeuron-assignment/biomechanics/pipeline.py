"""Real-time, bounded-memory streaming biomechanics pipeline."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from typing import Literal

from biomechanics.angle_calculator import (
    compute_joint_angles,
    estimate_leg_extension,
    flexion_to_included_deg,
    to_flexion_angles,
)
from biomechanics.kinematics import (
    compute_angular_velocity,
    compute_vertical_velocity,
    is_valid_forward_dt,
)
from biomechanics.models import (
    BiomechEvent,
    FrameMetrics,
    JointAngles,
    PipelineOutput,
    PoseFrame,
)
from biomechanics.pose_processor import (
    DEFAULT_MIN_PRESENCE,
    DEFAULT_MIN_VISIBILITY,
    ProcessedFrame,
    preprocess_frame,
)
from biomechanics.rep_jump_detector import DetectorProtocol, RepJumpDetector
from biomechanics.smoothing import OneEuroFilter, Smoother

CoordMode = Literal["auto", "world_3d", "pixel_2d"]

_EMPTY_ANGLES = JointAngles(
    left_knee=math.nan,
    right_knee=math.nan,
    left_elbow=math.nan,
    right_elbow=math.nan,
    left_hip=math.nan,
    right_hip=math.nan,
)


def _aggregate_bilateral(left: float, right: float) -> float:
    """Average valid sides, falling back to the single valid side on occlusion."""
    left_ok = math.isfinite(left)
    right_ok = math.isfinite(right)
    if left_ok and right_ok:
        return 0.5 * (left + right)
    if left_ok:
        return left
    if right_ok:
        return right
    return math.nan


def _default_angle_smoother() -> Smoother:
    return OneEuroFilter(min_cutoff=1.2, beta=0.05, d_cutoff=1.0)


def _default_hip_smoother() -> Smoother:
    return OneEuroFilter(min_cutoff=1.5, beta=2.0, d_cutoff=1.0)


def _default_velocity_smoother() -> Smoother:
    return OneEuroFilter(min_cutoff=2.0, beta=0.5, d_cutoff=1.0)


class PipelineManager:
    """Streams ``PoseFrame`` instances into smoothed biomechanics outputs.

    Key guarantees:
    - Bounded ``O(1)`` history via ``collections.deque(maxlen=max_history)``.
    - Strict forward-timestamp handling (duplicate/backward frames never corrupt
      filter or detector state).
    - Position smoothing *before* velocity differentiation to suppress derivative
      noise amplification.
    - ``world_landmarks`` preferred for 3D joint angles when valid (``coord_mode="auto"``),
      while upward-positive normalized image ``hip_height`` drives jump detection
      (because ``world_landmarks`` are hip-centered).
    - Pluggable ``Smoother`` factories and ``DetectorProtocol`` implementation.
    """

    def __init__(
        self,
        *,
        smoothing_window: int = 5,
        knee_smoother_factory: Callable[[], Smoother] | None = None,
        hip_smoother_factory: Callable[[], Smoother] | None = None,
        velocity_smoother_factory: Callable[[], Smoother] | None = None,
        detector: DetectorProtocol | None = None,
        coord_mode: CoordMode = "auto",
        max_history: int = 300,
        min_visibility: float = DEFAULT_MIN_VISIBILITY,
        min_presence: float = DEFAULT_MIN_PRESENCE,
    ) -> None:
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        if coord_mode not in ("auto", "world_3d", "pixel_2d"):
            raise ValueError(f"unsupported coord_mode: {coord_mode!r}")

        self.smoothing_window = smoothing_window
        self.coord_mode: CoordMode = coord_mode
        self.max_history = max_history
        self.min_visibility = min_visibility
        self.min_presence = min_presence

        self.detector: DetectorProtocol = detector if detector is not None else RepJumpDetector()
        self.knee_filter: Smoother = (
            knee_smoother_factory() if knee_smoother_factory is not None else _default_angle_smoother()
        )
        self.hip_filter: Smoother = (
            hip_smoother_factory() if hip_smoother_factory is not None else _default_hip_smoother()
        )
        self.velocity_filter: Smoother = (
            velocity_smoother_factory()
            if velocity_smoother_factory is not None
            else _default_velocity_smoother()
        )

        self.frame_buffer: deque[PipelineOutput] = deque(maxlen=max_history)
        self.previous_frame: ProcessedFrame | None = None
        self.previous_knee_flexion: float | None = None
        self.previous_hip_height: float | None = None
        self._last_timestamp_ms: int | None = None
        self._last_valid_timestamp_ms: int | None = None
        self._last_output: PipelineOutput | None = None

    def reset(self) -> None:
        """Reset filters, detector, ring buffer, and temporal state for a new session."""
        self.detector.reset()
        self.knee_filter.reset()
        self.hip_filter.reset()
        self.velocity_filter.reset()
        self.frame_buffer.clear()
        self.previous_frame = None
        self.previous_knee_flexion = None
        self.previous_hip_height = None
        self._last_timestamp_ms = None
        self._last_valid_timestamp_ms = None
        self._last_output = None

    def _build_invalid_output(
        self,
        *,
        timestamp_ms: int,
        frame_id: int,
        confidence: float,
        events: list[BiomechEvent],
        elapsed_ms: float,
        used_mode: str,
    ) -> PipelineOutput:
        output = PipelineOutput(
            timestamp_ms=timestamp_ms,
            frame_id=frame_id,
            confidence=confidence,
            angles=_EMPTY_ANGLES,
            flexion_angles=_EMPTY_ANGLES,
            metrics=FrameMetrics(
                leg_extension=math.nan,
                vertical_velocity=0.0,
                knee_angular_velocity=0.0,
                smoothed_knee_angle=math.nan,
                smoothed_knee_flexion_deg=math.nan,
                hip_height=math.nan,
                last_flight_time_ms=self.detector.last_flight_time_ms,
                last_jump_height_m=self.detector.last_jump_height_m,
            ),
            events=events,
            in_air=self.detector.in_air,
            squat_count=self.detector.squat_count,
            jump_count=self.detector.jump_count,
            tracking_valid=False,
            coord_mode=used_mode,
            angle_convention="included_deg",
            detector_state=self.detector.state.value,
            process_time_ms=elapsed_ms,
        )
        return output

    def process_frame(self, frame: PoseFrame) -> PipelineOutput:
        """Process one streaming ``PoseFrame`` and append output to the ring buffer."""
        t0 = time.perf_counter_ns()

        # Reject duplicate or backward timestamps without mutating pipeline state.
        if (
            self._last_timestamp_ms is not None
            and frame.timestamp_ms <= self._last_timestamp_ms
        ):
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            if self._last_output is not None:
                return PipelineOutput(
                    timestamp_ms=frame.timestamp_ms,
                    frame_id=frame.frame_id,
                    confidence=self._last_output.confidence,
                    angles=self._last_output.angles,
                    flexion_angles=self._last_output.flexion_angles,
                    metrics=self._last_output.metrics,
                    events=[],
                    in_air=self.detector.in_air,
                    squat_count=self.detector.squat_count,
                    jump_count=self.detector.jump_count,
                    tracking_valid=False,
                    coord_mode=self._last_output.coord_mode,
                    angle_convention=self._last_output.angle_convention,
                    detector_state=self.detector.state.value,
                    process_time_ms=elapsed_ms,
                )

        processed = preprocess_frame(
            frame,
            min_visibility=self.min_visibility,
            min_presence=self.min_presence,
        )
        self._last_timestamp_ms = processed.timestamp_ms

        use_3d = processed.has_valid_world_landmarks and self.coord_mode in (
            "auto",
            "world_3d",
        )
        used_mode = "world_3d" if use_3d else "pixel_2d"

        if not processed.tracking_valid:
            events = self.detector.on_tracking_lost(processed.timestamp_ms)
            # Clear derivative references so recovery frame does not spike velocity.
            self.previous_frame = None
            self.previous_knee_flexion = None
            self.previous_hip_height = None
            self._last_valid_timestamp_ms = None
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            output = self._build_invalid_output(
                timestamp_ms=processed.timestamp_ms,
                frame_id=processed.frame_id,
                confidence=processed.confidence,
                events=events,
                elapsed_ms=elapsed_ms,
                used_mode=used_mode,
            )
            self.frame_buffer.append(output)
            self._last_output = output
            return output

        if use_3d:
            angle_joints = processed.world_joints
            angle_validity = processed.world_joint_validity
        else:
            angle_joints = processed.joints
            angle_validity = processed.joint_validity

        included_angles = compute_joint_angles(
            angle_joints,
            use_3d=use_3d,
            image_width=processed.image_width,
            image_height=processed.image_height,
            joint_validity=angle_validity,
            as_flexion=False,
        )
        flexion_angles = to_flexion_angles(included_angles)
        leg_extension = estimate_leg_extension(
            angle_joints,
            use_3d=use_3d,
            image_width=processed.image_width,
            image_height=processed.image_height,
            normalize_by_torso=True,
            joint_validity=angle_validity,
        )

        raw_knee_flexion = _aggregate_bilateral(
            flexion_angles.left_knee, flexion_angles.right_knee
        )
        raw_hip_flexion = _aggregate_bilateral(
            flexion_angles.left_hip, flexion_angles.right_hip
        )
        if not math.isfinite(raw_knee_flexion):
            events = self.detector.on_tracking_lost(processed.timestamp_ms)
            self.previous_frame = None
            self.previous_knee_flexion = None
            self.previous_hip_height = None
            self._last_valid_timestamp_ms = None
            elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            output = self._build_invalid_output(
                timestamp_ms=processed.timestamp_ms,
                frame_id=processed.frame_id,
                confidence=processed.confidence,
                events=events,
                elapsed_ms=elapsed_ms,
                used_mode=used_mode,
            )
            self.frame_buffer.append(output)
            self._last_output = output
            return output

        # Smooth positions BEFORE differentiating to prevent noise amplification.
        smoothed_knee_flexion = self.knee_filter.update(
            raw_knee_flexion, processed.timestamp_ms
        )
        smoothed_knee_included = flexion_to_included_deg(smoothed_knee_flexion)

        # Upward-positive normalized image hip height (world_landmarks are hip-centered).
        raw_hip_height = 1.0 - processed.hip_center.y
        smoothed_hip_height = self.hip_filter.update(
            raw_hip_height, processed.timestamp_ms
        )

        raw_velocity = 0.0
        knee_ang_vel = 0.0
        if (
            self._last_valid_timestamp_ms is not None
            and self.previous_hip_height is not None
            and self.previous_knee_flexion is not None
        ):
            delta_ms = float(processed.timestamp_ms - self._last_valid_timestamp_ms)
            if is_valid_forward_dt(delta_ms):
                raw_velocity = compute_vertical_velocity(
                    smoothed_hip_height,
                    self.previous_hip_height,
                    delta_ms,
                    y_down=False,
                )
                knee_ang_vel = compute_angular_velocity(
                    smoothed_knee_flexion,
                    self.previous_knee_flexion,
                    delta_ms,
                )

        smoothed_velocity = self.velocity_filter.update(
            raw_velocity, processed.timestamp_ms
        )
        events = self.detector.update(
            timestamp_ms=processed.timestamp_ms,
            vertical_velocity=smoothed_velocity,
            hip_height=smoothed_hip_height,
            knee_flexion_deg=smoothed_knee_flexion,
            hip_flexion_deg=raw_hip_flexion if math.isfinite(raw_hip_flexion) else None,
        )

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        output = PipelineOutput(
            timestamp_ms=processed.timestamp_ms,
            frame_id=processed.frame_id,
            confidence=processed.confidence,
            angles=included_angles,
            flexion_angles=flexion_angles,
            metrics=FrameMetrics(
                leg_extension=leg_extension,
                vertical_velocity=smoothed_velocity,
                knee_angular_velocity=knee_ang_vel,
                smoothed_knee_angle=smoothed_knee_included,
                smoothed_knee_flexion_deg=smoothed_knee_flexion,
                hip_height=smoothed_hip_height,
                last_flight_time_ms=self.detector.last_flight_time_ms,
                last_jump_height_m=self.detector.last_jump_height_m,
            ),
            events=events,
            in_air=self.detector.in_air,
            squat_count=self.detector.squat_count,
            jump_count=self.detector.jump_count,
            tracking_valid=True,
            coord_mode=used_mode,
            angle_convention="included_deg",
            detector_state=self.detector.state.value,
            process_time_ms=elapsed_ms,
        )

        self.previous_frame = processed
        self.previous_knee_flexion = smoothed_knee_flexion
        self.previous_hip_height = smoothed_hip_height
        self._last_valid_timestamp_ms = processed.timestamp_ms
        self.frame_buffer.append(output)
        self._last_output = output
        return output

    def get_recent_frames(self) -> list[PipelineOutput]:
        """Return a snapshot copy of the bounded history ring buffer."""
        return list(self.frame_buffer)
