from __future__ import annotations

import math
from collections import deque

import pytest

from biomechanics.smoothing import (
    MedianFilter,
    MovingAverageFilter,
    OneEuroFilter,
    Smoother,
    TimestampEMAFilter,
)


class TestMovingAverageFilter:
    def test_protocol_conformance(self) -> None:
        assert isinstance(MovingAverageFilter(3), Smoother)
        assert isinstance(TimestampEMAFilter(2.0), Smoother)
        assert isinstance(OneEuroFilter(), Smoother)
        assert isinstance(MedianFilter(3), Smoother)

    def test_bug_010_rejects_invalid_window_size(self) -> None:
        with pytest.raises(ValueError, match="window_size"):
            MovingAverageFilter(window_size=0)
        with pytest.raises(ValueError, match="window_size"):
            MovingAverageFilter(window_size=-3)

    def test_bug_010_nan_and_inf_do_not_poison_output(self) -> None:
        filt = MovingAverageFilter(window_size=3)
        assert filt.update(100.0, 0) == pytest.approx(100.0)
        assert filt.update(math.nan, 33) == pytest.approx(100.0)
        assert filt.update(math.inf, 66) == pytest.approx(100.0)
        assert filt.update(100.0, 99) == pytest.approx(100.0)

    def test_bounded_memory_and_reset(self) -> None:
        filt = MovingAverageFilter(window_size=5)
        for i in range(500):
            filt.update(float(i), i * 33)
        assert len(filt._samples) == 5
        filt.reset()
        assert math.isnan(filt.update(math.nan, 0))


class TestOneEuroFilter:
    def test_parameter_validation(self) -> None:
        with pytest.raises(ValueError, match="min_cutoff"):
            OneEuroFilter(min_cutoff=0.0)
        with pytest.raises(ValueError, match="beta"):
            OneEuroFilter(beta=-0.1)
        with pytest.raises(ValueError, match="d_cutoff"):
            OneEuroFilter(d_cutoff=0.0)
        with pytest.raises(ValueError, match="max_gap_ms"):
            OneEuroFilter(max_gap_ms=0)

    def test_constant_signal_is_invariant(self) -> None:
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.05)
        outputs = [filt.update(42.0, i * 33) for i in range(30)]
        assert all(val == pytest.approx(42.0, abs=1e-9) for val in outputs)

    def test_jitter_suppression_at_rest(self) -> None:
        raw = [90.0 + (4.0 if i % 2 == 0 else -4.0) for i in range(120)]
        filt = OneEuroFilter(min_cutoff=0.8, beta=0.02)
        smoothed = [filt.update(v, i * 33) for i, v in enumerate(raw)]
        raw_amp = max(raw[30:]) - min(raw[30:])
        smooth_amp = max(smoothed[30:]) - min(smoothed[30:])
        assert smooth_amp < 0.35 * raw_amp

    def test_adaptive_responsiveness_beats_fixed_ema_on_fast_step(self) -> None:
        # Both start steady at 0 deg, then step quickly to 100 deg at 30 FPS.
        euro = OneEuroFilter(min_cutoff=1.0, beta=0.08)
        ema = TimestampEMAFilter(cutoff_hz=1.0)
        for i in range(20):
            euro.update(0.0, i * 33)
            ema.update(0.0, i * 33)
        # 5 frames (~165 ms) after step: OneEuro adapts cutoff up and lags less.
        e_val = 0.0
        m_val = 0.0
        for i in range(20, 25):
            e_val = euro.update(100.0, i * 33)
            m_val = ema.update(100.0, i * 33)
        assert e_val > m_val

    def test_timestamp_awareness_under_variable_dt(self) -> None:
        # Over the same total elapsed time (200 ms), 15 FPS and 60 FPS converge similarly.
        f_slow = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        f_fast = OneEuroFilter(min_cutoff=1.0, beta=0.0)
        f_slow.update(0.0, 0)
        f_fast.update(0.0, 0)
        out_slow = 0.0
        for ts in (67, 133, 200):
            out_slow = f_slow.update(100.0, ts)
        out_fast = 0.0
        for ts in range(16, 201, 16):
            out_fast = f_fast.update(100.0, ts)
        out_fast = f_fast.update(100.0, 200)
        assert abs(out_slow - out_fast) < 12.0

    def test_nan_duplicate_backward_and_large_gap_recovery(self) -> None:
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.05, max_gap_ms=500)
        assert filt.update(50.0, 100) == pytest.approx(50.0)
        assert filt.update(math.nan, 133) == pytest.approx(50.0)
        assert filt.update(math.inf, 166) == pytest.approx(50.0)
        # Duplicate and backward timestamps must not alter state.
        assert filt.update(999.0, 100) == pytest.approx(50.0)
        assert filt.update(999.0, 50) == pytest.approx(50.0)
        # Long gap resets cleanly to the new sample with zero stale lag.
        assert filt.update(120.0, 1000) == pytest.approx(120.0)

    def test_reset_restores_initial_state(self) -> None:
        filt = OneEuroFilter()
        filt.update(50.0, 0)
        filt.update(60.0, 33)
        filt.reset()
        assert math.isnan(filt.update(math.nan, 66))
        assert filt.update(10.0, 100) == pytest.approx(10.0)

    def test_noisy_static_std_reduction_and_fast_peak_preservation(self) -> None:
        """Proves OneEuro cuts static jitter std while preserving peak ROM better than MovingAverage."""
        import random
        import statistics

        rng = random.Random(42)
        static_raw = [10.0 + rng.gauss(0.0, 2.5) for _ in range(200)]
        euro_s = OneEuroFilter(min_cutoff=0.8, beta=0.05)
        static_filt = [euro_s.update(v, i * 33) for i, v in enumerate(static_raw)]
        assert statistics.pstdev(static_filt[30:]) < 0.5 * statistics.pstdev(static_raw[30:])

        # Fast cosine squat reaching 120° peak over 36 frames (~1.2 s)
        raw_fast = [
            120.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / 35.0)) for i in range(36)
        ]
        euro_f = OneEuroFilter(min_cutoff=1.2, beta=0.08)
        ma_f = MovingAverageFilter(window_size=7)
        peak_euro = max(euro_f.update(v, i * 33) for i, v in enumerate(raw_fast))
        peak_ma = max(ma_f.update(v, i * 33) for i, v in enumerate(raw_fast))
        assert peak_euro > peak_ma
        assert peak_euro > 110.0

    def test_missing_samples_burst_and_bounded_state(self) -> None:
        """Proves NaN + dropped-timestamp bursts recover cleanly and state size stays O(1)."""
        filt = OneEuroFilter(min_cutoff=1.0, beta=0.05, max_gap_ms=500)
        filt.update(45.0, 0)
        filt.update(46.0, 33)
        # 4 missing NaN frames
        for ts in (66, 99, 132, 165):
            assert filt.update(math.nan, ts) == pytest.approx(filt.update(math.nan, ts))
        # Resumes after 800 ms gap (> max_gap_ms) without dragging stale 45° value.
        assert filt.update(90.0, 800) == pytest.approx(90.0)
        # Constant memory: fixed scalar attributes only (no growing lists).
        for i in range(500):
            filt.update(90.0 + (i % 3), 833 + i * 33)
        assert not any(isinstance(v, (list, dict, deque)) for v in vars(filt).values())


class TestMedianFilter:
    def test_rejects_single_frame_outlier_spike(self) -> None:
        filt = MedianFilter(window_size=3)
        outputs = [filt.update(v, i * 33) for i, v in enumerate([10.0, 10.0, 200.0, 10.0, 10.0])]
        assert all(v == pytest.approx(10.0) for v in outputs)

    def test_ignores_nan(self) -> None:
        filt = MedianFilter(window_size=3)
        assert filt.update(20.0, 0) == pytest.approx(20.0)
        assert filt.update(math.nan, 33) == pytest.approx(20.0)
