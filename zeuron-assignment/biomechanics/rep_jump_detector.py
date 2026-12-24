"""Stateful squat-rep and vertical-jump detector using an explicit FSM.

All angle inputs use **clinical anatomical flexion degrees** (``0°`` = straight
leg / standing neutral; matches ``docs/goniometer_range.jpeg`` and the
physiotherapy squat-depth reference table).

All vertical inputs (``hip_height``, ``vertical_velocity``) use an
**upward-positive** convention with velocity in ``coordinate_units / s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from biomechanics.angle_calculator import classify_squat_depth, flexion_to_included_deg
from biomechanics.kinematics import estimate_jump_height_m
from biomechanics.models import BiomechEvent


class DetectorState(str, Enum):
    STANDING = "standing"
    SQUATTING = "squatting"
    AIRBORNE = "airborne"
    LANDING_COOLDOWN = "landing_cooldown"
    TRACKING_LOST = "tracking_lost"


@runtime_checkable
class DetectorProtocol(Protocol):
    """Protocol implemented by streaming rep/jump detectors."""

    state: DetectorState
    squat_count: int
    jump_count: int
    last_flight_time_ms: float
    last_jump_height_m: float

    @property
    def in_air(self) -> bool:
        ...

    def update(
        self,
        *,
        timestamp_ms: int,
        vertical_velocity: float,
        hip_height: float,
        knee_flexion_deg: float,
        hip_flexion_deg: float | None = None,
    ) -> list[BiomechEvent]:
        ...

    def on_tracking_lost(self, timestamp_ms: int) -> list[BiomechEvent]:
        ...

    def reset(self) -> None:
        ...


@dataclass(frozen=True)
class DetectorThresholds:
    """Calibrated hysteresis, debounce, and safety thresholds.

    - Squat thresholds are in **clinical flexion degrees** (0° = straight).
    - Jump velocity thresholds are in **upward-positive units/s** (default
      normalized image-height units/s).
    """

    # Squat hysteresis & debounce
    squat_enter_flexion_deg: float = 55.0
    squat_exit_flexion_deg: float = 35.0
    min_squat_peak_flexion_deg: float = 60.0
    min_squat_duration_ms: int = 350
    max_squat_duration_ms: int = 10_000

    # Jump takeoff / landing / cooldown
    takeoff_velocity: float = 0.65
    landing_velocity: float = -0.45
    min_takeoff_hip_rise: float = 0.03
    takeoff_max_knee_flexion_deg: float = 45.0
    min_airtime_ms: int = 120
    max_airtime_ms: int = 1_200
    min_jump_height_m: float = 0.01
    landing_cooldown_ms: int = 250

    # Standing hip baseline adaptation
    baseline_velocity_max: float = 0.20
    baseline_max_knee_flexion_deg: float = 30.0
    baseline_alpha: float = 0.05


class RepJumpDetector:
    """Mutually-exclusive FSM tracking squat reps and vertical jump analytics."""

    def __init__(self, thresholds: DetectorThresholds | None = None) -> None:
        self.thresholds = thresholds or DetectorThresholds()
        if self.thresholds.squat_exit_flexion_deg >= self.thresholds.squat_enter_flexion_deg:
            raise ValueError(
                "squat_exit_flexion_deg must be < squat_enter_flexion_deg for hysteresis"
            )
        if self.thresholds.min_airtime_ms >= self.thresholds.max_airtime_ms:
            raise ValueError("min_airtime_ms must be < max_airtime_ms")
        self.reset()

    def reset(self) -> None:
        """Reset all state, counters, timers, and baseline estimates."""
        self.state: DetectorState = DetectorState.STANDING
        self.takeoff_time_ms: int = 0
        self.last_landing_time_ms: int = 0
        self.last_flight_time_ms: float = 0.0
        self.last_jump_height_m: float = 0.0

        self.squat_start_ms: int = 0
        self.max_squat_flexion_deg: float = 0.0
        self.max_squat_hip_flexion_deg: float | None = None

        self.squat_count: int = 0
        self.jump_count: int = 0

        self._cooldown_until_ms: int = 0
        self._baseline_hip_height: float | None = None
        self._last_timestamp_ms: int | None = None

    @property
    def in_air(self) -> bool:
        return self.state is DetectorState.AIRBORNE

    @property
    def in_squat(self) -> bool:
        return self.state is DetectorState.SQUATTING

    @property
    def baseline_hip_height(self) -> float | None:
        return self._baseline_hip_height

    def _clear_pending_motions(self) -> None:
        self.takeoff_time_ms = 0
        self.squat_start_ms = 0
        self.max_squat_flexion_deg = 0.0
        self.max_squat_hip_flexion_deg = None

    def _is_takeoff(
        self,
        vertical_velocity: float,
        hip_height: float,
        knee_flexion_deg: float,
    ) -> bool:
        if self._baseline_hip_height is None:
            return False
        t = self.thresholds
        return (
            vertical_velocity >= t.takeoff_velocity
            and knee_flexion_deg <= t.takeoff_max_knee_flexion_deg
            and (hip_height - self._baseline_hip_height) >= t.min_takeoff_hip_rise
        )

    def _update_baseline(
        self,
        vertical_velocity: float,
        hip_height: float,
        knee_flexion_deg: float,
    ) -> None:
        t = self.thresholds
        if self._baseline_hip_height is None:
            if knee_flexion_deg <= t.baseline_max_knee_flexion_deg:
                self._baseline_hip_height = hip_height
            return
        if (
            abs(vertical_velocity) <= t.baseline_velocity_max
            and knee_flexion_deg <= t.baseline_max_knee_flexion_deg
        ):
            alpha = t.baseline_alpha
            self._baseline_hip_height = (
                alpha * hip_height + (1.0 - alpha) * self._baseline_hip_height
            )

    def on_tracking_lost(self, timestamp_ms: int) -> list[BiomechEvent]:
        """Abort any in-progress motion safely when pose tracking drops."""
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            return []
        self._last_timestamp_ms = timestamp_ms
        if self.state is DetectorState.TRACKING_LOST:
            return []

        previous_state = self.state.value
        self._clear_pending_motions()
        self.state = DetectorState.TRACKING_LOST
        return [
            BiomechEvent(
                event_type="tracking_lost",
                timestamp_ms=timestamp_ms,
                metadata={"previous_state": previous_state},
            )
        ]

    def update(
        self,
        *,
        timestamp_ms: int,
        vertical_velocity: float,
        hip_height: float,
        knee_flexion_deg: float,
        hip_flexion_deg: float | None = None,
    ) -> list[BiomechEvent]:
        """Advance the state machine by one strictly monotonic valid frame."""
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            return []

        if not (
            math.isfinite(vertical_velocity)
            and math.isfinite(hip_height)
            and math.isfinite(knee_flexion_deg)
        ):
            return self.on_tracking_lost(timestamp_ms)

        self._last_timestamp_ms = timestamp_ms
        events: list[BiomechEvent] = []
        t = self.thresholds

        if self.state is DetectorState.TRACKING_LOST:
            self.state = DetectorState.STANDING
            events.append(
                BiomechEvent(event_type="tracking_recovered", timestamp_ms=timestamp_ms)
            )
            self._update_baseline(vertical_velocity, hip_height, knee_flexion_deg)
            return events

        if self.state is DetectorState.STANDING:
            self._update_baseline(vertical_velocity, hip_height, knee_flexion_deg)
            if self._is_takeoff(vertical_velocity, hip_height, knee_flexion_deg):
                self.state = DetectorState.AIRBORNE
                self.takeoff_time_ms = timestamp_ms
                events.append(
                    BiomechEvent(
                        event_type="takeoff",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "hip_height": hip_height,
                            "vertical_velocity": vertical_velocity,
                            "from_countermovement": 0,
                        },
                    )
                )
            elif knee_flexion_deg >= t.squat_enter_flexion_deg:
                self.state = DetectorState.SQUATTING
                self.squat_start_ms = timestamp_ms
                self.max_squat_flexion_deg = knee_flexion_deg
                self.max_squat_hip_flexion_deg = (
                    hip_flexion_deg
                    if hip_flexion_deg is not None and math.isfinite(hip_flexion_deg)
                    else None
                )

        elif self.state is DetectorState.SQUATTING:
            if knee_flexion_deg > self.max_squat_flexion_deg:
                self.max_squat_flexion_deg = knee_flexion_deg
                if hip_flexion_deg is not None and math.isfinite(hip_flexion_deg):
                    self.max_squat_hip_flexion_deg = hip_flexion_deg

            duration_ms = timestamp_ms - self.squat_start_ms
            if duration_ms > t.max_squat_duration_ms:
                self._clear_pending_motions()
                self.state = DetectorState.STANDING
                events.append(
                    BiomechEvent(
                        event_type="squat_aborted",
                        timestamp_ms=timestamp_ms,
                        metadata={"reason": "timeout", "duration_ms": duration_ms},
                    )
                )
            # Check countermovement jump push-off BEFORE squat exit so a dip into
            # an explosive jump counts as 1 jump and 0 squats.
            elif self._is_takeoff(vertical_velocity, hip_height, knee_flexion_deg):
                self._clear_pending_motions()
                self.state = DetectorState.AIRBORNE
                self.takeoff_time_ms = timestamp_ms
                events.append(
                    BiomechEvent(
                        event_type="takeoff",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "hip_height": hip_height,
                            "vertical_velocity": vertical_velocity,
                            "from_countermovement": 1,
                        },
                    )
                )
            elif knee_flexion_deg <= t.squat_exit_flexion_deg:
                peak_flexion = self.max_squat_flexion_deg
                peak_hip = self.max_squat_hip_flexion_deg
                self._clear_pending_motions()
                self.state = DetectorState.STANDING
                if (
                    duration_ms >= t.min_squat_duration_ms
                    and peak_flexion >= t.min_squat_peak_flexion_deg
                ):
                    self.squat_count += 1
                    events.append(
                        BiomechEvent(
                            event_type="squat_rep",
                            timestamp_ms=timestamp_ms,
                            metadata={
                                "duration_ms": duration_ms,
                                "max_flexion_deg": peak_flexion,
                                "min_knee_deg": flexion_to_included_deg(peak_flexion),
                                "depth_class": classify_squat_depth(
                                    peak_flexion, peak_hip
                                ),
                            },
                        )
                    )

        elif self.state is DetectorState.AIRBORNE:
            airtime_ms = timestamp_ms - self.takeoff_time_ms
            if airtime_ms > t.max_airtime_ms:
                self._clear_pending_motions()
                self.state = DetectorState.STANDING
                events.append(
                    BiomechEvent(
                        event_type="jump_aborted",
                        timestamp_ms=timestamp_ms,
                        metadata={
                            "reason": "max_airtime_exceeded",
                            "airtime_ms": airtime_ms,
                        },
                    )
                )
            else:
                baseline_touchdown = (
                    self._baseline_hip_height is not None
                    and airtime_ms >= t.min_airtime_ms
                    and hip_height <= self._baseline_hip_height
                    and vertical_velocity < 0.0
                )
                if vertical_velocity <= t.landing_velocity or baseline_touchdown:
                    takeoff_ts = self.takeoff_time_ms
                    self._clear_pending_motions()
                    self._cooldown_until_ms = timestamp_ms + t.landing_cooldown_ms
                    self.state = DetectorState.LANDING_COOLDOWN

                    if airtime_ms < t.min_airtime_ms:
                        events.append(
                            BiomechEvent(
                                event_type="jump_aborted",
                                timestamp_ms=timestamp_ms,
                                metadata={
                                    "reason": "below_min_airtime",
                                    "airtime_ms": airtime_ms,
                                },
                            )
                        )
                    else:
                        jump_height_m = estimate_jump_height_m(float(airtime_ms))
                        if jump_height_m >= t.min_jump_height_m:
                            self.jump_count += 1
                            self.last_landing_time_ms = timestamp_ms
                            self.last_flight_time_ms = float(airtime_ms)
                            self.last_jump_height_m = jump_height_m
                            events.append(
                                BiomechEvent(
                                    event_type="landing",
                                    timestamp_ms=timestamp_ms,
                                    metadata={
                                        "takeoff_time_ms": takeoff_ts,
                                        "airtime_ms": airtime_ms,
                                        "jump_height_m": jump_height_m,
                                        "hip_height": hip_height,
                                    },
                                )
                            )

        elif self.state is DetectorState.LANDING_COOLDOWN:
            if timestamp_ms >= self._cooldown_until_ms:
                self.state = DetectorState.STANDING

        return events
