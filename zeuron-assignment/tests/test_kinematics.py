from __future__ import annotations

import math

import pytest

from biomechanics.kinematics import (
    GRAVITY_MPS2,
    compute_angular_velocity,
    compute_vertical_velocity,
    estimate_jump_height_m,
    is_valid_forward_dt,
    ms_to_seconds,
)


class TestTimeConversionAndValidation:
    def test_ms_to_seconds(self) -> None:
        assert ms_to_seconds(1000.0) == pytest.approx(1.0)
        assert ms_to_seconds(250.0) == pytest.approx(0.25)
        assert math.isnan(ms_to_seconds(math.nan))

    @pytest.mark.parametrize(
        ("dt", "expected"),
        [
            (33.3, True),
            (16.6, True),
            (100.0, True),
            (0.0, False),
            (-10.0, False),
            (1e-6, False),
            (5000.0, False),
            (math.nan, False),
            (math.inf, False),
        ],
    )
    def test_is_valid_forward_dt(self, dt: float, expected: bool) -> None:
        assert is_valid_forward_dt(dt) is expected


class TestJumpHeight:
    @pytest.mark.parametrize(
        ("flight_time_ms", "expected_m"),
        [
            (400.0, 0.125 * GRAVITY_MPS2 * 0.4**2),
            (500.0, 0.125 * GRAVITY_MPS2 * 0.5**2),
            (600.0, 0.125 * GRAVITY_MPS2 * 0.6**2),
        ],
    )
    def test_bug_001_converts_ms_to_seconds(
        self, flight_time_ms: float, expected_m: float
    ) -> None:
        # BUG-001 regression: 400 ms must be ~0.1962 m, never 196,200 m.
        assert estimate_jump_height_m(flight_time_ms) == pytest.approx(expected_m, rel=1e-9)

    @pytest.mark.parametrize("bad", [0.0, -50.0, math.nan, math.inf, -math.inf])
    def test_invalid_flight_time_returns_zero(self, bad: float) -> None:
        assert estimate_jump_height_m(bad) == 0.0


class TestVerticalVelocity:
    def test_bug_002_upward_positive_and_units_per_second(self) -> None:
        # Rising from y=0.50 to y=0.40 in 100 ms in image +y-down frame -> +1.0 unit/s.
        assert compute_vertical_velocity(0.40, 0.50, 100.0) == pytest.approx(1.0, rel=1e-9)
        assert compute_vertical_velocity(0.60, 0.50, 200.0) == pytest.approx(-0.5, rel=1e-9)

    def test_cartesian_y_up_mode(self) -> None:
        assert compute_vertical_velocity(0.60, 0.50, 100.0, y_down=False) == pytest.approx(
            1.0, rel=1e-9
        )

    def test_scale_factor(self) -> None:
        assert compute_vertical_velocity(0.40, 0.50, 100.0, scale=2.0) == pytest.approx(
            2.0, rel=1e-9
        )
        assert compute_vertical_velocity(0.40, 0.50, 100.0, scale=0.0) == 0.0

    @pytest.mark.parametrize("bad_dt", [0.0, -16.0, 1e-6, math.nan, math.inf])
    def test_guards_invalid_and_tiny_dt(self, bad_dt: float) -> None:
        assert compute_vertical_velocity(0.4, 0.5, bad_dt) == 0.0

    @pytest.mark.parametrize("bad_y", [math.nan, math.inf, -math.inf])
    def test_guards_non_finite_positions(self, bad_y: float) -> None:
        assert compute_vertical_velocity(bad_y, 0.5, 33.0) == 0.0
        assert compute_vertical_velocity(0.5, bad_y, 33.0) == 0.0


class TestAngularVelocity:
    def test_bug_003_returns_deg_per_second(self) -> None:
        assert compute_angular_velocity(90.0, 0.0, 1000.0) == pytest.approx(90.0, rel=1e-9)
        assert compute_angular_velocity(30.0, 90.0, 500.0) == pytest.approx(-120.0, rel=1e-9)

    @pytest.mark.parametrize("bad_dt", [0.0, -33.0, 1e-6, math.nan, math.inf])
    def test_guards_invalid_and_tiny_dt(self, bad_dt: float) -> None:
        assert compute_angular_velocity(90.0, 0.0, bad_dt) == 0.0

    @pytest.mark.parametrize("bad_ang", [math.nan, math.inf, -math.inf])
    def test_guards_non_finite_angles(self, bad_ang: float) -> None:
        assert compute_angular_velocity(bad_ang, 0.0, 33.0) == 0.0
        assert compute_angular_velocity(90.0, bad_ang, 33.0) == 0.0
