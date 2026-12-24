"""Timestamp-aware kinematic derivatives and ballistic jump height.

Unit & sign conventions:
- All time deltas are explicitly converted from milliseconds to seconds.
- Vertical velocity is expressed in ``coordinate_units / s`` with **positive
  upward**. For MediaPipe normalized image coordinates where ``+y`` points
  downward, ``y_down=True`` (the default) negates ``Δy``.
- Angular velocity is expressed in ``degrees / s``.
- Jump height uses the ballistic flight-time equation ``h = (g * t_s^2) / 8``
  in **meters**.
"""

from __future__ import annotations

import math

GRAVITY_MPS2 = 9.81
MIN_DELTA_MS = 1e-3  # 1 microsecond guard against division blow-up


def ms_to_seconds(duration_ms: float) -> float:
    """Convert milliseconds to seconds, returning ``math.nan`` if non-finite."""
    if not math.isfinite(duration_ms):
        return math.nan
    return duration_ms / 1000.0


def is_valid_forward_dt(
    delta_ms: float,
    *,
    min_delta_ms: float = MIN_DELTA_MS,
    max_delta_ms: float = 2000.0,
) -> bool:
    """Return True if ``delta_ms`` is finite, strictly forward, and within bounds."""
    return math.isfinite(delta_ms) and min_delta_ms <= delta_ms <= max_delta_ms


def compute_vertical_velocity(
    current_y: float,
    previous_y: float,
    delta_ms: float,
    *,
    y_down: bool = True,
    scale: float = 1.0,
    min_delta_ms: float = MIN_DELTA_MS,
) -> float:
    """Compute vertical velocity in ``units / s`` (+ upward).

    Returns ``0.0`` when inputs are non-finite, ``scale <= 0``, or
    ``delta_ms < min_delta_ms`` (covers zero, duplicate, negative, and
    near-zero timestamps that would otherwise cause numerical blow-up).
    """
    if (
        not math.isfinite(current_y)
        or not math.isfinite(previous_y)
        or not math.isfinite(delta_ms)
        or not math.isfinite(scale)
        or scale <= 0.0
        or delta_ms < min_delta_ms
    ):
        return 0.0
    delta_s = ms_to_seconds(delta_ms)
    delta_y = (previous_y - current_y) if y_down else (current_y - previous_y)
    return (delta_y * scale) / delta_s


def compute_angular_velocity(
    current_angle_deg: float,
    previous_angle_deg: float,
    delta_ms: float,
    *,
    min_delta_ms: float = MIN_DELTA_MS,
) -> float:
    """Compute angular velocity in ``deg / s``.

    Returns ``0.0`` when inputs are non-finite or ``delta_ms < min_delta_ms``.
    """
    if (
        not math.isfinite(current_angle_deg)
        or not math.isfinite(previous_angle_deg)
        or not math.isfinite(delta_ms)
        or delta_ms < min_delta_ms
    ):
        return 0.0
    delta_s = ms_to_seconds(delta_ms)
    return (current_angle_deg - previous_angle_deg) / delta_s


def estimate_jump_height_m(flight_time_ms: float) -> float:
    """Estimate vertical jump height in meters from flight time: ``h = g*t_s^2 / 8``.

    Returns ``0.0`` for non-finite or non-positive ``flight_time_ms``.
    """
    if not math.isfinite(flight_time_ms) or flight_time_ms <= 0.0:
        return 0.0
    flight_time_s = ms_to_seconds(flight_time_ms)
    return 0.125 * GRAVITY_MPS2 * (flight_time_s * flight_time_s)
