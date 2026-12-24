from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from adapters.mediapipe_video_runner import save_frames_jsonl
from benchmarks.run_benchmark import (
    build_report,
    build_synthetic_experiment,
    count_messy_window_false_events,
    estimate_peak_rom_attenuation_deg,
    estimate_phase_lag_ms,
    evaluate_jump_detection,
    evaluate_squat_detection,
    match_timestamps_greedy,
    percentile,
    run_benchmark,
    run_fault_injection_suite,
)
from biomechanics.kinematics import estimate_jump_height_m
from biomechanics.models import BiomechEvent


class TestBenchmarkMetrics:
    def test_percentile_interpolation(self) -> None:
        assert percentile([], 95) == 0.0
        assert percentile([2.0], 95) == pytest.approx(2.0)
        assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50) == pytest.approx(3.0)
        assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 75) == pytest.approx(4.0)

    def test_phase_lag_and_peak_attenuation(self) -> None:
        n = 60
        ts = [i * 33 for i in range(n)]
        raw = [50.0 + 40.0 * math.sin(2.0 * math.pi * i / 30.0) for i in range(n)]
        # Delay filtered signal by exactly 3 samples (99 ms) with 5° peak attenuation.
        lagged = [50.0] * 3 + [0.875 * (v - 50.0) + 50.0 for v in raw[:-3]]
        lag_ms = estimate_phase_lag_ms(raw, lagged, ts)
        assert lag_ms == pytest.approx(99.0, abs=1.0)
        att = estimate_peak_rom_attenuation_deg(raw, lagged)
        assert att == pytest.approx(5.0, abs=0.2)

    def test_greedy_timestamp_matching_is_one_to_one(self) -> None:
        matched, unm_p, unm_g = match_timestamps_greedy([1000, 1015, 2500], [1010, 2000], tolerance_ms=100)
        assert matched == [(1, 0)]  # 1015 (err=5ms) is closer than 1000 (err=10ms) to 1010
        assert unm_p == [0, 2]
        assert unm_g == [1]

    def test_squat_detection_precision_recall_count_error(self) -> None:
        gt = [
            {"rep": 1, "start_ms": 1000, "bottom_ms": 1600, "end_ms": 2200},
            {"rep": 2, "start_ms": 3000, "bottom_ms": 3600, "end_ms": 4200},
        ]
        events = [
            BiomechEvent("squat_rep", 2250),  # TP rep 1
            BiomechEvent("squat_rep", 2300),  # FP duplicate on rep 1
            BiomechEvent("squat_rep", 7000),  # FP stray outside any window
        ]
        res = evaluate_squat_detection(events, gt, tolerance_ms=500)
        assert (res["tp"], res["fp"], res["fn"]) == (1, 2, 1)
        assert res["precision"] == pytest.approx(1 / 3, abs=1e-3)
        assert res["recall"] == pytest.approx(0.5, abs=1e-3)
        assert res["count_error"] == 1

    def test_jump_detection_flight_time_and_height_errors(self) -> None:
        gt = [
            {"jump": 1, "takeoff_ms": 5000, "landing_ms": 5400},
            {"jump": 2, "takeoff_ms": 7000, "landing_ms": 7450, "jump_height_m": 0.25},
        ]
        events = [
            BiomechEvent("takeoff", 5020),
            BiomechEvent(
                "landing",
                5410,
                metadata={"airtime_ms": 390.0, "jump_height_m": estimate_jump_height_m(390.0)},
            ),
            BiomechEvent("takeoff", 7000),
            BiomechEvent(
                "landing",
                7460,
                metadata={"airtime_ms": 460.0, "jump_height_m": 0.26},
            ),
        ]
        res = evaluate_jump_detection(events, gt, tolerance_ms=250)
        assert (res["tp"], res["fp"], res["fn"]) == (2, 0, 0)
        assert res["precision"] == pytest.approx(1.0)
        assert res["recall"] == pytest.approx(1.0)
        assert res["flight_time_mae_ms"] == pytest.approx(10.0)
        assert res["jump_height_mae_m"] is not None
        assert res["jump_height_mae_m"] > 0.0

    def test_messy_window_false_events(self) -> None:
        windows = [{"type": "occlusion", "start_ms": 1000, "end_ms": 2000}]
        events = [
            BiomechEvent("tracking_lost", 1200),  # diagnostic event, NOT a counted false rep
            BiomechEvent("squat_rep", 1500),
            BiomechEvent("landing", 2500),
        ]
        assert count_messy_window_false_events(events, windows) == 1

    def test_fault_injection_suite_all_pass(self) -> None:
        suite = run_fault_injection_suite()
        assert len(suite) == 4
        assert all(entry["passed"] is True for entry in suite.values())

    def test_reproducible_jsonl_trace_and_json_report_roundtrip(self, tmp_path: Path) -> None:
        frames, gt = build_synthetic_experiment(seed=7)
        trace_path = tmp_path / "trace.jsonl"
        gt_path = tmp_path / "gt.json"
        out_path = tmp_path / "report.json"

        save_frames_jsonl(iter(frames), trace_path)
        gt_path.write_text(json.dumps(gt), encoding="utf-8")

        report = run_benchmark(
            trace_path,
            gt_path,
            mode="trace",
            filter_mode="compare",
            include_faults=True,
            json_out=out_path,
        )
        assert out_path.exists()
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert saved["source_type"] == "recorded_mediapipe_trace"
        assert saved["tolerances"] == {"squat_tol_ms": 500, "jump_tol_ms": 250}
        assert [e["filter"] for e in saved["evaluations"]] == ["one_euro", "moving_average"]
        assert saved["evaluations"][0]["performance"]["mediapipe_inference_latency_ms"] is None

        # Re-running same trace & GT yields identical detection & signal metrics.
        report2 = build_report(mode="trace", trace_path=trace_path, ground_truth_path=gt_path)
        for k in ("squat_count", "jump_count", "squat_detection", "jump_detection", "signal_quality"):
            assert report["evaluations"][0][k] == report2["evaluations"][0][k]
