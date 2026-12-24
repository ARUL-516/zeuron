"""Streaming, O(1)-memory, NaN-safe signal smoothing filters.

Includes:
- ``Smoother`` protocol for pluggable filters.
- ``MovingAverageFilter`` (fixed baseline: deque + running sum, NaN-safe).
- ``TimestampEMAFilter`` (timestamp-aware exponential moving average).
- ``OneEuroFilter`` (Casiez et al., CHI 2012 adaptive low-pass filter: strong
  jitter suppression at rest with low lag during fast squats/jumps).
- ``MedianFilter`` (optional spike rejection prefilter).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Protocol, runtime_checkable


@runtime_checkable
class Smoother(Protocol):
    """Protocol implemented by all streaming scalar filters."""

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        ...

    def reset(self) -> None:
        ...


def _smoothing_factor(dt_s: float, cutoff_hz: float) -> float:
    """Compute exact continuous-time exponential smoothing factor alpha in (0, 1]."""
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


class MovingAverageFilter:
    """Bounded O(1) sliding-window average filter (baseline for comparison).

    Note: Uniform moving average is not timestamp-aware and introduces
    ``(window_size - 1) / 2`` samples of phase lag. Prefer ``OneEuroFilter``
    for interactive real-time feedback.
    """

    def __init__(self, window_size: int = 5) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._samples: deque[float] = deque(maxlen=window_size)
        self._running_sum: float = 0.0
        self._last_output: float = math.nan
        self._updates_since_resum: int = 0

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        del timestamp_ms
        if not math.isfinite(value):
            return self._last_output

        if len(self._samples) == self.window_size:
            self._running_sum -= self._samples[0]
        self._samples.append(value)
        self._running_sum += value
        self._updates_since_resum += 1

        # Periodically recompute to prevent floating-point cancellation drift.
        if self._updates_since_resum >= 10_000:
            self._running_sum = math.fsum(self._samples)
            self._updates_since_resum = 0

        self._last_output = self._running_sum / len(self._samples)
        return self._last_output

    def reset(self) -> None:
        self._samples.clear()
        self._running_sum = 0.0
        self._last_output = math.nan
        self._updates_since_resum = 0


class TimestampEMAFilter:
    """Timestamp-aware first-order low-pass filter with fixed cutoff (Hz)."""

    def __init__(
        self,
        cutoff_hz: float = 2.0,
        *,
        max_gap_ms: int = 1000,
    ) -> None:
        if not math.isfinite(cutoff_hz) or cutoff_hz <= 0.0:
            raise ValueError(f"cutoff_hz must be finite and > 0, got {cutoff_hz}")
        if max_gap_ms <= 0:
            raise ValueError(f"max_gap_ms must be > 0, got {max_gap_ms}")
        self.cutoff_hz = cutoff_hz
        self.max_gap_ms = max_gap_ms
        self._last_value: float = math.nan
        self._last_timestamp_ms: int | None = None

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        if not math.isfinite(value):
            return self._last_value

        if timestamp_ms is None:
            if not math.isfinite(self._last_value):
                self._last_value = value
            return self._last_value

        if self._last_timestamp_ms is None or not math.isfinite(self._last_value):
            self._last_value = value
            self._last_timestamp_ms = timestamp_ms
            return value

        dt_ms = timestamp_ms - self._last_timestamp_ms
        if dt_ms <= 0:
            # Duplicate or backward timestamp: keep state clean.
            return self._last_value

        if dt_ms > self.max_gap_ms:
            self._last_value = value
            self._last_timestamp_ms = timestamp_ms
            return value

        alpha = _smoothing_factor(dt_ms / 1000.0, self.cutoff_hz)
        filtered = alpha * value + (1.0 - alpha) * self._last_value
        self._last_value = filtered
        self._last_timestamp_ms = timestamp_ms
        return filtered

    def reset(self) -> None:
        self._last_value = math.nan
        self._last_timestamp_ms = None


class OneEuroFilter:
    """Adaptive timestamp-aware One-Euro Filter (Casiez et al., CHI 2012).

    At low speed (standing still), cutoff approaches ``min_cutoff`` Hz to
    suppress MediaPipe jitter. During rapid motion (fast squats/jumps),
    cutoff rises proportionally to ``beta * |dx/dt|`` to minimize phase lag
    and peak attenuation.
    """

    def __init__(
        self,
        *,
        min_cutoff: float = 1.2,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        max_gap_ms: int = 1000,
    ) -> None:
        if not math.isfinite(min_cutoff) or min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be finite and > 0, got {min_cutoff}")
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be finite and >= 0, got {beta}")
        if not math.isfinite(d_cutoff) or d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be finite and > 0, got {d_cutoff}")
        if max_gap_ms <= 0:
            raise ValueError(f"max_gap_ms must be > 0, got {max_gap_ms}")

        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.max_gap_ms = max_gap_ms

        self._last_value: float = math.nan
        self._last_dx: float = 0.0
        self._last_timestamp_ms: int | None = None

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        if not math.isfinite(value):
            return self._last_value

        if timestamp_ms is None:
            if not math.isfinite(self._last_value):
                self._last_value = value
            return self._last_value

        if self._last_timestamp_ms is None or not math.isfinite(self._last_value):
            self._last_value = value
            self._last_dx = 0.0
            self._last_timestamp_ms = timestamp_ms
            return value

        dt_ms = timestamp_ms - self._last_timestamp_ms
        if dt_ms <= 0:
            # Duplicate or backward timestamp: do not poison state.
            return self._last_value

        if dt_ms > self.max_gap_ms:
            # Long tracking gap: restart smoothly from current sample.
            self._last_value = value
            self._last_dx = 0.0
            self._last_timestamp_ms = timestamp_ms
            return value

        dt_s = dt_ms / 1000.0
        raw_dx = (value - self._last_value) / dt_s
        alpha_d = _smoothing_factor(dt_s, self.d_cutoff)
        dx_hat = alpha_d * raw_dx + (1.0 - alpha_d) * self._last_dx

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = _smoothing_factor(dt_s, cutoff)
        filtered = alpha * value + (1.0 - alpha) * self._last_value

        self._last_value = filtered
        self._last_dx = dx_hat
        self._last_timestamp_ms = timestamp_ms
        return filtered

    def reset(self) -> None:
        self._last_value = math.nan
        self._last_dx = 0.0
        self._last_timestamp_ms = None


class MedianFilter:
    """Bounded O(1)-memory median prefilter for single-frame outlier spikes."""

    def __init__(self, window_size: int = 3) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.window_size = window_size
        self._samples: deque[float] = deque(maxlen=window_size)
        self._last_output: float = math.nan

    def update(self, value: float, timestamp_ms: int | None = None) -> float:
        del timestamp_ms
        if not math.isfinite(value):
            return self._last_output
        self._samples.append(value)
        ordered = sorted(self._samples)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 1:
            self._last_output = ordered[mid]
        else:
            self._last_output = 0.5 * (ordered[mid - 1] + ordered[mid])
        return self._last_output

    def reset(self) -> None:
        self._samples.clear()
        self._last_output = math.nan
