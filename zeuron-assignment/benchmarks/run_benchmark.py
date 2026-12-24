"""Reproducible biomechanics streaming evaluation & benchmark framework.

Supports:
- Real MediaPipe JSONL traces (``--mode trace`` or ``--mode auto`` when present)
- Ground-truth JSON annotations (``--ground-truth``) with documented timestamp
  tolerances and 1-to-1 greedy event matching
- Controlled synthetic articulated sequences with seeded jitter
  (``--mode synthetic``; explicitly labeled non-real-world!)
- Deterministic fault-injection experiments (``--mode fault`` or
  ``--fault-injection``)
- Filter comparison (``one_euro`` vs. ``moving_average`` baseline)
- Post-landmark latency percentiles (``p50``, ``p95``, ``p99``, ``max``) and
  throughput, strictly separated from MediaPipe inference latency
- Machine-readable JSON report (``--json-out``) + readable terminal summary
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from adapters.mediapipe_video_runner import load_frames_jsonl
from biomechanics.kinematics import compute_vertical_velocity, estimate_jump_height_m
from biomechanics.models import BiomechEvent, Landmark, PipelineOutput, PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.smoothing import MovingAverageFilter, OneEuroFilter, Smoother

REPORT_SCHEMA_VERSION = "1.0.0"
DEFAULT_SQUAT_TOL_MS = 500
DEFAULT_JUMP_TOL_MS = 250


def percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile over a pre-sorted non-empty list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = max(0.0, min(1.0, pct / 100.0)) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _safe_pstdev(values: list[float]) -> float | None:
    finite = [v for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return None
    return statistics.pstdev(finite)


def _jitter_reduction_pct(raw_std: float | None, filt_std: float | None) -> float | None:
    if raw_std is None or filt_std is None or raw_std <= 0.0:
        return None
    return (1.0 - (filt_std / raw_std)) * 100.0


def _median_dt_ms(timestamps_ms: list[int]) -> float:
    diffs = [
        float(timestamps_ms[i] - timestamps_ms[i - 1])
        for i in range(1, len(timestamps_ms))
        if timestamps_ms[i] > timestamps_ms[i - 1]
    ]
    return statistics.median(diffs) if diffs else 33.333


def estimate_phase_lag_ms(
    raw_series: list[float],
    filtered_series: list[float],
    timestamps_ms: list[int],
    *,
    max_lag_frames: int = 12,
) -> float | None:
    """Estimate lag (ms) of ``filtered_series`` behind ``raw_series`` via cross-correlation.

    Positive lag means ``filtered_series`` trails ``raw_series``.
    """
    pairs = [
        (r, f)
        for r, f in zip(raw_series, filtered_series)
        if math.isfinite(r) and math.isfinite(f)
    ]
    if len(pairs) < max_lag_frames * 2 + 4:
        return None

    r_vals = [p[0] for p in pairs]
    f_vals = [p[1] for p in pairs]
    r_mean = statistics.fmean(r_vals)
    f_mean = statistics.fmean(f_vals)
    r_c = [v - r_mean for v in r_vals]
    f_c = [v - f_mean for v in f_vals]
    if sum(v * v for v in r_c) <= 1e-9 or sum(v * v for v in f_c) <= 1e-9:
        return 0.0

    best_lag = 0
    best_corr = -math.inf
    n = len(r_c)
    for lag in range(0, max_lag_frames + 1):
        num = 0.0
        den_r = 0.0
        den_f = 0.0
        for i in range(n - lag):
            rv = r_c[i]
            fv = f_c[i + lag]
            num += rv * fv
            den_r += rv * rv
            den_f += fv * fv
        denom = math.sqrt(den_r * den_f)
        corr = (num / denom) if denom > 1e-12 else -math.inf
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    return best_lag * _median_dt_ms(timestamps_ms)


def estimate_peak_rom_attenuation_deg(
    raw_series: list[float],
    filtered_series: list[float],
) -> float | None:
    """Compute peak ROM compression in degrees: ``max(raw) - max(filtered)``."""
    raw_f = [v for v in raw_series if math.isfinite(v)]
    filt_f = [v for v in filtered_series if math.isfinite(v)]
    if not raw_f or not filt_f:
        return None
    return max(raw_f) - max(filt_f)


def _pr_metrics(tp: int, fp: int, fn: int, gt_count: int, pred_count: int) -> dict[str, Any]:
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if gt_count == 0 else 0.0)
    recall = (tp / gt_count) if gt_count > 0 else (1.0 if pred_count == 0 else 0.0)
    return {
        "gt_count": gt_count,
        "pred_count": pred_count,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "count_error": pred_count - gt_count,
        "abs_count_error": abs(pred_count - gt_count),
    }


def match_timestamps_greedy(
    pred_timestamps_ms: list[int],
    gt_timestamps_ms: list[int],
    *,
    tolerance_ms: int,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """One-to-one greedy closest matching within ``±tolerance_ms``.

    Returns ``(matched_index_pairs, unmatched_pred_indices, unmatched_gt_indices)``
    where each pair is ``(pred_idx, gt_idx)``.
    """
    candidates: list[tuple[int, int, int]] = []
    for p_idx, p_ts in enumerate(pred_timestamps_ms):
        for g_idx, g_ts in enumerate(gt_timestamps_ms):
            err = abs(p_ts - g_ts)
            if err <= tolerance_ms:
                candidates.append((err, p_idx, g_idx))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    matched: list[tuple[int, int]] = []
    for _, p_idx, g_idx in candidates:
        if p_idx in used_pred or g_idx in used_gt:
            continue
        used_pred.add(p_idx)
        used_gt.add(g_idx)
        matched.append((p_idx, g_idx))

    unmatched_pred = [i for i in range(len(pred_timestamps_ms)) if i not in used_pred]
    unmatched_gt = [i for i in range(len(gt_timestamps_ms)) if i not in used_gt]
    return matched, unmatched_pred, unmatched_gt


def evaluate_squat_detection(
    events: list[BiomechEvent],
    gt_squats: list[dict[str, Any]],
    *,
    tolerance_ms: int = DEFAULT_SQUAT_TOL_MS,
) -> dict[str, Any]:
    """Match predicted ``squat_rep`` events against GT ``[start_ms, end_ms + tol]``."""
    pred_ts = [e.timestamp_ms for e in events if e.event_type == "squat_rep"]
    candidates: list[tuple[int, int, int]] = []
    for p_idx, p_ts in enumerate(pred_ts):
        for g_idx, gt in enumerate(gt_squats):
            start_ms = int(gt["start_ms"])
            end_ms = int(gt["end_ms"])
            if start_ms <= p_ts <= end_ms + tolerance_ms:
                candidates.append((abs(p_ts - end_ms), p_idx, g_idx))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for _, p_idx, g_idx in candidates:
        if p_idx in used_pred or g_idx in used_gt:
            continue
        used_pred.add(p_idx)
        used_gt.add(g_idx)

    tp = len(used_pred)
    fp = len(pred_ts) - tp
    fn = len(gt_squats) - len(used_gt)
    metrics = _pr_metrics(tp, fp, fn, len(gt_squats), len(pred_ts))
    metrics["matching_rule"] = f"start_ms <= pred_ts <= end_ms + {tolerance_ms}ms (1-to-1 closest to end_ms)"
    return metrics


def evaluate_jump_detection(
    events: list[BiomechEvent],
    gt_jumps: list[dict[str, Any]],
    *,
    tolerance_ms: int = DEFAULT_JUMP_TOL_MS,
) -> dict[str, Any]:
    """Evaluate jump takeoff, landing, flight-time error, and jump-height error."""
    pred_takeoffs = [e for e in events if e.event_type == "takeoff"]
    pred_landings = [e for e in events if e.event_type == "landing"]

    gt_takeoff_ts = [int(j["takeoff_ms"]) for j in gt_jumps]
    gt_landing_ts = [int(j["landing_ms"]) for j in gt_jumps]

    to_matched, to_unm_p, to_unm_g = match_timestamps_greedy(
        [e.timestamp_ms for e in pred_takeoffs], gt_takeoff_ts, tolerance_ms=tolerance_ms
    )
    la_matched, la_unm_p, la_unm_g = match_timestamps_greedy(
        [e.timestamp_ms for e in pred_landings], gt_landing_ts, tolerance_ms=tolerance_ms
    )

    flight_abs_errors: list[float] = []
    flight_bias_errors: list[float] = []
    height_abs_errors: list[float] = []
    height_bias_errors: list[float] = []
    height_ref_kind: str | None = None

    for p_idx, g_idx in la_matched:
        pred_ev = pred_landings[p_idx]
        gt = gt_jumps[g_idx]
        gt_flight_ms = float(gt["landing_ms"] - gt["takeoff_ms"])
        pred_flight_ms = float(pred_ev.metadata.get("airtime_ms", 0.0))
        flight_diff = pred_flight_ms - gt_flight_ms
        flight_abs_errors.append(abs(flight_diff))
        flight_bias_errors.append(flight_diff)

        pred_h = float(pred_ev.metadata.get("jump_height_m", 0.0))
        if "jump_height_m" in gt and gt["jump_height_m"] is not None:
            ref_h = float(gt["jump_height_m"])
            height_ref_kind = "annotated_jump_height_m"
        else:
            ref_h = estimate_jump_height_m(gt_flight_ms)
            height_ref_kind = height_ref_kind or "ballistic_from_gt_flight_time"
        h_diff = pred_h - ref_h
        height_abs_errors.append(abs(h_diff))
        height_bias_errors.append(h_diff)

    metrics = _pr_metrics(
        len(la_matched), len(la_unm_p), len(la_unm_g), len(gt_jumps), len(pred_landings)
    )
    metrics["takeoff_matching"] = _pr_metrics(
        len(to_matched), len(to_unm_p), len(to_unm_g), len(gt_jumps), len(pred_takeoffs)
    )
    metrics["landing_matching"] = _pr_metrics(
        len(la_matched), len(la_unm_p), len(la_unm_g), len(gt_jumps), len(pred_landings)
    )
    metrics["flight_time_mae_ms"] = (
        round(statistics.fmean(flight_abs_errors), 3) if flight_abs_errors else None
    )
    metrics["flight_time_bias_ms"] = (
        round(statistics.fmean(flight_bias_errors), 3) if flight_bias_errors else None
    )
    metrics["jump_height_mae_m"] = (
        round(statistics.fmean(height_abs_errors), 4) if height_abs_errors else None
    )
    metrics["jump_height_bias_m"] = (
        round(statistics.fmean(height_bias_errors), 4) if height_bias_errors else None
    )
    metrics["jump_height_reference"] = height_ref_kind
    metrics["matching_rule"] = f"|pred_ts - gt_ts| <= {tolerance_ms}ms (1-to-1 greedy closest)"
    return metrics


def count_messy_window_false_events(
    events: list[BiomechEvent],
    messy_windows: list[dict[str, Any]],
) -> int:
    """Count counted rep/jump events emitted inside annotated messy windows."""
    counted_types = {"squat_rep", "takeoff", "landing"}
    false_events = 0
    for ev in events:
        if ev.event_type not in counted_types:
            continue
        for win in messy_windows:
            if int(win["start_ms"]) <= ev.timestamp_ms <= int(win["end_ms"]):
                false_events += 1
                break
    return false_events


def _extract_raw_series(frames: list[PoseFrame]) -> tuple[list[float], list[float], list[int]]:
    """Compute raw unfiltered bilateral knee flexion and raw hip velocity."""
    from biomechanics.angle_calculator import compute_joint_angles, to_flexion_angles
    from biomechanics.pose_processor import preprocess_frame

    raw_knee_flex: list[float] = []
    raw_hip_vel: list[float] = []
    timestamps: list[int] = []
    prev_hip_y: float | None = None
    prev_ts: int | None = None

    for frame in frames:
        timestamps.append(frame.timestamp_ms)
        proc = preprocess_frame(frame)
        if not proc.tracking_valid:
            raw_knee_flex.append(math.nan)
            raw_hip_vel.append(math.nan)
            prev_hip_y = None
            prev_ts = None
            continue

        use_3d = proc.has_valid_world_landmarks
        inc = compute_joint_angles(
            proc.world_joints if use_3d else proc.joints,
            use_3d=use_3d,
            image_width=proc.image_width,
            image_height=proc.image_height,
            joint_validity=proc.world_joint_validity if use_3d else proc.joint_validity,
        )
        flex = to_flexion_angles(inc)
        valid_knees = [v for v in (flex.left_knee, flex.right_knee) if math.isfinite(v)]
        raw_knee_flex.append(sum(valid_knees) / len(valid_knees) if valid_knees else math.nan)

        if prev_hip_y is not None and prev_ts is not None and frame.timestamp_ms > prev_ts:
            vel = compute_vertical_velocity(
                proc.hip_center.y, prev_hip_y, float(frame.timestamp_ms - prev_ts), y_down=True
            )
            raw_hip_vel.append(vel)
        else:
            raw_hip_vel.append(0.0)
        prev_hip_y = proc.hip_center.y
        prev_ts = frame.timestamp_ms

    return raw_knee_flex, raw_hip_vel, timestamps


def _make_articulated_frame(
    *,
    timestamp_ms: int,
    frame_id: int,
    knee_flexion_deg: float = 0.0,
    hip_rise_norm: float = 0.0,
    noise_std_norm: float = 0.0,
    rng: random.Random | None = None,
    image_width: int = 1280,
    image_height: int = 720,
    visibility: float = 0.99,
) -> PoseFrame:
    half_rad = math.radians(knee_flexion_deg) * 0.5
    seg_px = 0.20 * image_height
    dx_n = (seg_px * math.sin(half_rad)) / image_width
    dy_n = (seg_px * math.cos(half_rad)) / image_height

    ankle_y = 0.90 - hip_rise_norm
    knee_y = ankle_y - dy_n
    hip_y = knee_y - dy_n
    shoulder_y = hip_y - 0.25

    def _n(val: float) -> float:
        if rng is None or noise_std_norm <= 0.0:
            return val
        return val + rng.gauss(0.0, noise_std_norm)

    lms = [Landmark(0.5, 0.5, 0.0, visibility, visibility) for _ in range(33)]
    lms[0] = Landmark(_n(0.50), _n(max(0.02, shoulder_y - 0.12)), 0.0, visibility, visibility)
    lms[11] = Landmark(_n(0.45), _n(shoulder_y), 0.0, visibility, visibility)
    lms[12] = Landmark(_n(0.55), _n(shoulder_y), 0.0, visibility, visibility)
    lms[13] = Landmark(_n(0.43), _n(shoulder_y + 0.12), 0.0, visibility, visibility)
    lms[14] = Landmark(_n(0.57), _n(shoulder_y + 0.12), 0.0, visibility, visibility)
    lms[15] = Landmark(_n(0.42), _n(shoulder_y + 0.24), 0.0, visibility, visibility)
    lms[16] = Landmark(_n(0.58), _n(shoulder_y + 0.24), 0.0, visibility, visibility)
    lms[23] = Landmark(_n(0.46), _n(hip_y), 0.0, visibility, visibility)
    lms[24] = Landmark(_n(0.54), _n(hip_y), 0.0, visibility, visibility)
    lms[25] = Landmark(_n(0.46 + dx_n), _n(knee_y), 0.0, visibility, visibility)
    lms[26] = Landmark(_n(0.54 + dx_n), _n(knee_y), 0.0, visibility, visibility)
    lms[27] = Landmark(_n(0.46), _n(ankle_y), 0.0, visibility, visibility)
    lms[28] = Landmark(_n(0.54), _n(ankle_y), 0.0, visibility, visibility)
    lms[29] = Landmark(_n(0.45), _n(ankle_y + 0.02), 0.0, visibility, visibility)
    lms[30] = Landmark(_n(0.53), _n(ankle_y + 0.02), 0.0, visibility, visibility)
    lms[31] = Landmark(_n(0.49), _n(ankle_y + 0.02), 0.0, visibility, visibility)
    lms[32] = Landmark(_n(0.57), _n(ankle_y + 0.02), 0.0, visibility, visibility)
    return PoseFrame(
        timestamp_ms=timestamp_ms,
        frame_id=frame_id,
        landmarks=lms,
        image_width=image_width,
        image_height=image_height,
    )


def build_synthetic_experiment(
    *,
    fps: int = 30,
    seed: int = 42,
    noise_std_norm: float = 0.004,
) -> tuple[list[PoseFrame], dict[str, Any]]:
    """Build a controlled synthetic session with exact ground-truth windows.

    NOTE: For controlled unit/regression experiments ONLY — never cite as
    real-world MediaPipe validation.
    """
    rng = random.Random(seed)
    dt_ms = round(1000 / fps)
    frames: list[PoseFrame] = []
    ts = 0
    fid = 0

    def _add(flex: float, rise: float = 0.0) -> None:
        nonlocal ts, fid
        frames.append(
            _make_articulated_frame(
                timestamp_ms=ts,
                frame_id=fid,
                knee_flexion_deg=flex,
                hip_rise_norm=rise,
                noise_std_norm=noise_std_norm,
                rng=rng,
            )
        )
        ts += dt_ms
        fid += 1

    # 1. Standing window (~2.0 s)
    stand_start = ts
    for _ in range(fps * 2):
        _add(5.0)
    stand_end = ts - dt_ms

    # 2. Three controlled squats (half, parallel, deep)
    gt_squats: list[dict[str, Any]] = []
    for rep_idx, peak in enumerate((85.0, 100.0, 120.0), start=1):
        sq_start = ts
        n_sq = int(round(1.5 * fps))
        bottom_ts = sq_start
        for i in range(n_sq):
            phase = i / max(1, n_sq - 1)
            flex = 5.0 + (peak - 5.0) * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase))
            if i == n_sq // 2:
                bottom_ts = ts
            _add(flex)
        gt_squats.append(
            {
                "rep": rep_idx,
                "start_ms": sq_start,
                "bottom_ms": bottom_ts,
                "end_ms": ts - dt_ms,
                "approx_min_knee_deg": round(180.0 - peak, 1),
            }
        )
        for _ in range(int(round(0.5 * fps))):
            _add(5.0)

    # 3. Two countermovement jumps (~462 ms ballistic flight)
    gt_jumps: list[dict[str, Any]] = []
    for j_idx in range(1, 3):
        for i in range(10):
            _add(62.0 * math.sin(math.pi * (i / 9.0)))
        takeoff_ts = ts
        flight_frames = 15
        for i in range(1, flight_frames + 1):
            u = i / flight_frames
            rise = 0.22 * 4.0 * u * (1.0 - u)
            _add(8.0, rise=rise)
        landing_ts = ts - dt_ms
        gt_jumps.append(
            {
                "jump": j_idx,
                "takeoff_ms": takeoff_ts,
                "landing_ms": landing_ts,
            }
        )
        for _ in range(int(round(0.7 * fps))):
            _add(5.0)

    ground_truth = {
        "video_note": "synthetic_controlled (NOT real MediaPipe data)",
        "fps": fps,
        "seed": seed,
        "standing_window_ms": [stand_start, stand_end],
        "squats": gt_squats,
        "jumps": gt_jumps,
        "messy_windows": [],
    }
    return frames, ground_truth


def _build_smoother_factories(
    filter_name: str,
) -> tuple[Callable[[], Smoother], Callable[[], Smoother], Callable[[], Smoother]]:
    if filter_name == "moving_average":
        return (
            lambda: MovingAverageFilter(window_size=5),
            lambda: MovingAverageFilter(window_size=5),
            lambda: MovingAverageFilter(window_size=5),
        )
    if filter_name == "one_euro":
        return (
            lambda: OneEuroFilter(min_cutoff=1.2, beta=0.05, d_cutoff=1.0),
            lambda: OneEuroFilter(min_cutoff=1.5, beta=2.0, d_cutoff=1.0),
            lambda: OneEuroFilter(min_cutoff=2.0, beta=0.5, d_cutoff=1.0),
        )
    raise ValueError(f"Unsupported filter profile: {filter_name!r}")


def evaluate_pipeline_run(
    frames: list[PoseFrame],
    *,
    filter_name: str,
    ground_truth: dict[str, Any] | None = None,
    warmup_frames: int = 30,
    squat_tol_ms: int = DEFAULT_SQUAT_TOL_MS,
    jump_tol_ms: int = DEFAULT_JUMP_TOL_MS,
) -> dict[str, Any]:
    """Run one reproducible filter evaluation on ``frames``."""
    knee_f, hip_f, vel_f = _build_smoother_factories(filter_name)

    # Warmup pass excluded from latency timing.
    if warmup_frames > 0 and frames:
        warmup_pm = PipelineManager(
            knee_smoother_factory=knee_f,
            hip_smoother_factory=hip_f,
            velocity_smoother_factory=vel_f,
        )
        for frame in frames[:warmup_frames]:
            warmup_pm.process_frame(frame)

    pm = PipelineManager(
        knee_smoother_factory=knee_f,
        hip_smoother_factory=hip_f,
        velocity_smoother_factory=vel_f,
    )
    latencies_ms: list[float] = []
    outputs: list[PipelineOutput] = []

    t_start = time.perf_counter_ns()
    for frame in frames:
        t0 = time.perf_counter_ns()
        out = pm.process_frame(frame)
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        outputs.append(out)
    total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0

    sorted_lat = sorted(latencies_ms)
    events = [ev for out in outputs for ev in out.events]
    raw_knee_flex, raw_hip_vel, timestamps = _extract_raw_series(frames)
    filt_knee_flex = [o.metrics.smoothed_knee_flexion_deg for o in outputs]
    filt_hip_vel = [o.metrics.vertical_velocity for o in outputs]

    standing_win = ground_truth.get("standing_window_ms") if ground_truth else None
    raw_stand_knee_std: float | None = None
    filt_stand_knee_std: float | None = None
    raw_stand_vel_std: float | None = None
    filt_stand_vel_std: float | None = None
    if standing_win and len(standing_win) == 2:
        ws, we = int(standing_win[0]), int(standing_win[1])
        idxs = [i for i, ts in enumerate(timestamps) if ws <= ts <= we]
        raw_stand_knee_std = _safe_pstdev([raw_knee_flex[i] for i in idxs])
        filt_stand_knee_std = _safe_pstdev([filt_knee_flex[i] for i in idxs])
        raw_stand_vel_std = _safe_pstdev([raw_hip_vel[i] for i in idxs])
        filt_stand_vel_std = _safe_pstdev([filt_hip_vel[i] for i in idxs])

    signal_quality = {
        "standing_window_ms": standing_win,
        "raw_standing_knee_std_deg": round(raw_stand_knee_std, 4) if raw_stand_knee_std is not None else None,
        "filtered_standing_knee_std_deg": round(filt_stand_knee_std, 4) if filt_stand_knee_std is not None else None,
        "knee_jitter_reduction_pct": (
            round(r, 2)
            if (r := _jitter_reduction_pct(raw_stand_knee_std, filt_stand_knee_std)) is not None
            else None
        ),
        "raw_standing_hip_vel_std": round(raw_stand_vel_std, 4) if raw_stand_vel_std is not None else None,
        "filtered_standing_hip_vel_std": round(filt_stand_vel_std, 4) if filt_stand_vel_std is not None else None,
        "hip_vel_jitter_reduction_pct": (
            round(r, 2)
            if (r := _jitter_reduction_pct(raw_stand_vel_std, filt_stand_vel_std)) is not None
            else None
        ),
        "estimated_phase_lag_ms": (
            round(lag, 2)
            if (lag := estimate_phase_lag_ms(raw_knee_flex, filt_knee_flex, timestamps)) is not None
            else None
        ),
        "peak_rom_attenuation_deg": (
            round(att, 3)
            if (att := estimate_peak_rom_attenuation_deg(raw_knee_flex, filt_knee_flex)) is not None
            else None
        ),
    }

    performance = {
        "num_frames": len(outputs),
        "warmup_frames_excluded": min(warmup_frames, len(frames)),
        "post_landmark_latency_ms": {
            "p50": round(percentile(sorted_lat, 50), 4),
            "p95": round(percentile(sorted_lat, 95), 4),
            "p99": round(percentile(sorted_lat, 99), 4),
            "max": round(sorted_lat[-1], 4) if sorted_lat else 0.0,
            "mean": round(statistics.fmean(sorted_lat), 4) if sorted_lat else 0.0,
            "total": round(total_ms, 3),
        },
        "throughput_fps": round((len(outputs) / (total_ms / 1000.0)), 1) if total_ms > 0 else 0.0,
        "mediapipe_inference_latency_ms": None,
        "mediapipe_inference_note": "Not measured during JSONL/synthetic replay; benchmark separately on video.",
    }

    last = outputs[-1] if outputs else None
    result: dict[str, Any] = {
        "filter": filter_name,
        "squat_count": last.squat_count if last else 0,
        "jump_count": last.jump_count if last else 0,
        "signal_quality": signal_quality,
        "performance": performance,
        "squat_detection": None,
        "jump_detection": None,
        "messy_window_false_events": None,
    }

    if ground_truth is not None:
        result["squat_detection"] = evaluate_squat_detection(
            events, ground_truth.get("squats", []), tolerance_ms=squat_tol_ms
        )
        result["jump_detection"] = evaluate_jump_detection(
            events, ground_truth.get("jumps", []), tolerance_ms=jump_tol_ms
        )
        result["messy_window_false_events"] = count_messy_window_false_events(
            events, ground_truth.get("messy_windows", [])
        )
    return result


def _make_squat_frames(
    *, dt_ms: int = 33, num_squat_frames: int = 45, peak_flexion_deg: float = 95.0
) -> list[PoseFrame]:
    frames = [
        _make_articulated_frame(timestamp_ms=i * dt_ms, frame_id=i, knee_flexion_deg=5.0)
        for i in range(5)
    ]
    start_ts = 5 * dt_ms
    for i in range(num_squat_frames):
        phase = i / max(1, num_squat_frames - 1)
        flex = 5.0 + (peak_flexion_deg - 5.0) * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase))
        frames.append(
            _make_articulated_frame(
                timestamp_ms=start_ts + i * dt_ms,
                frame_id=5 + i,
                knee_flexion_deg=flex,
            )
        )
    return frames


def run_fault_injection_suite() -> dict[str, Any]:
    """Run deterministic fault-tolerance experiments on controlled synthetic frames."""
    # 1. Missing landmarks burst + recovery
    pm_miss = PipelineManager()
    miss_frames = [
        _make_articulated_frame(timestamp_ms=0, frame_id=0, knee_flexion_deg=5.0),
        _make_articulated_frame(timestamp_ms=33, frame_id=1, knee_flexion_deg=5.0),
    ] + [
        PoseFrame(timestamp_ms=i * 33, frame_id=i, landmarks=[]) for i in range(2, 7)
    ] + [
        _make_articulated_frame(timestamp_ms=264, frame_id=7, knee_flexion_deg=5.0)
    ]
    miss_outs = [pm_miss.process_frame(f) for f in miss_frames]
    miss_evs = [e.event_type for o in miss_outs for e in o.events]
    missing_ok = (
        miss_evs == ["tracking_lost", "tracking_recovered"]
        and miss_outs[-1].tracking_valid
        and miss_outs[-1].metrics.vertical_velocity == 0.0
    )

    # 2. 5-frame single-ankle occlusion mid-squat
    pm_occ = PipelineManager()
    occ_frames = _make_squat_frames()
    for i in range(15, 20):
        occ_frames[i].landmarks[27].visibility = 0.05
    occ_outs = [pm_occ.process_frame(f) for f in occ_frames]
    nan_count = sum(1 for o in occ_outs if not math.isfinite(o.metrics.smoothed_knee_flexion_deg))
    occ_ok = nan_count == 0 and occ_outs[-1].squat_count == 1

    # 3. 10 FPS frame drop across squat
    pm_drop = PipelineManager()
    drop_frames = _make_squat_frames(dt_ms=100, num_squat_frames=16)
    drop_outs = [pm_drop.process_frame(f) for f in drop_frames]
    drop_ok = (
        all(math.isfinite(o.metrics.vertical_velocity) for o in drop_outs)
        and drop_outs[-1].squat_count == 1
    )

    # 4. Single-frame extreme outlier spike while standing
    pm_spike = PipelineManager()
    spike_frames = [
        _make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
        for i in range(25)
    ]
    spike_frames[12] = _make_articulated_frame(
        timestamp_ms=12 * 33, frame_id=12, knee_flexion_deg=110.0, hip_rise_norm=0.30
    )
    spike_outs = [pm_spike.process_frame(f) for f in spike_frames]
    spike_ok = spike_outs[-1].squat_count == 0 and spike_outs[-1].jump_count == 0

    return {
        "missing_landmarks": {
            "passed": missing_ok,
            "events": miss_evs,
            "recovery_velocity": miss_outs[-1].metrics.vertical_velocity,
        },
        "ankle_occlusion_5f": {
            "passed": occ_ok,
            "non_finite_smoothed_frames": nan_count,
            "squat_count": occ_outs[-1].squat_count,
        },
        "frame_drops_10fps": {
            "passed": drop_ok,
            "squat_count": drop_outs[-1].squat_count,
        },
        "outlier_spike_1f": {
            "passed": spike_ok,
            "false_squats": spike_outs[-1].squat_count,
            "false_jumps": spike_outs[-1].jump_count,
        },
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(f"=== Zeuron Biomechanics Benchmark (schema {report['schema_version']}) ===")
    print(f"Source type   : {report['source_type']}")
    print(f"Source label  : {report['source_label']}")
    if report["source_type"] == "synthetic_controlled":
        print("NOTE          : Synthetic controlled data is NOT real-world MediaPipe proof.")
    print(
        f"Tolerances    : squat=+{report['tolerances']['squat_tol_ms']}ms, "
        f"jump=±{report['tolerances']['jump_tol_ms']}ms"
    )

    for res in report.get("evaluations", []):
        print(f"\n--- Filter: {res['filter']} ---")
        perf = res["performance"]
        lat = perf["post_landmark_latency_ms"]
        print(
            f"Frames={perf['num_frames']} (warmup={perf['warmup_frames_excluded']}) | "
            f"p50={lat['p50']:.4f}ms p95={lat['p95']:.4f}ms p99={lat['p99']:.4f}ms "
            f"max={lat['max']:.4f}ms | {perf['throughput_fps']:.1f} fps"
        )
        print(f"MediaPipe inf : {perf['mediapipe_inference_note']}")
        sq = res["signal_quality"]
        print(
            f"Signal        : standing_knee_std raw={sq['raw_standing_knee_std_deg']} "
            f"filt={sq['filtered_standing_knee_std_deg']} (red={sq['knee_jitter_reduction_pct']}%) | "
            f"lag={sq['estimated_phase_lag_ms']}ms | peak_atten={sq['peak_rom_attenuation_deg']}°"
        )
        if res["squat_detection"] is not None:
            sd = res["squat_detection"]
            print(
                f"Squats        : TP={sd['tp']} FP={sd['fp']} FN={sd['fn']} "
                f"P={sd['precision']:.3f} R={sd['recall']:.3f} count_err={sd['count_error']}"
            )
        else:
            print(f"Squats        : count={res['squat_count']} (no ground truth)")
        if res["jump_detection"] is not None:
            jd = res["jump_detection"]
            print(
                f"Jumps         : TP={jd['tp']} FP={jd['fp']} FN={jd['fn']} "
                f"P={jd['precision']:.3f} R={jd['recall']:.3f} count_err={jd['count_error']} | "
                f"flight_mae={jd['flight_time_mae_ms']}ms height_mae={jd['jump_height_mae_m']}m"
            )
        else:
            print(f"Jumps         : count={res['jump_count']} (no ground truth)")

    if report.get("fault_injection") is not None:
        print("\n--- Fault-Injection Suite (controlled synthetic) ---")
        for name, data in report["fault_injection"].items():
            status = "PASS" if data["passed"] else "FAIL"
            print(f"  {name:<20}: {status}  {data}")


def build_report(
    *,
    mode: str = "auto",
    trace_path: Path | None = Path("data/recorded_session.jsonl"),
    ground_truth_path: Path | None = Path("data/ground_truth.json"),
    filter_mode: str = "compare",
    warmup_frames: int = 30,
    squat_tol_ms: int = DEFAULT_SQUAT_TOL_MS,
    jump_tol_ms: int = DEFAULT_JUMP_TOL_MS,
    seed: int = 42,
    include_faults: bool = False,
) -> dict[str, Any]:
    """Execute requested benchmark mode and return a reproducible report dict."""
    if mode not in ("auto", "trace", "synthetic", "fault"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    filters = ["one_euro", "moving_average"] if filter_mode == "compare" else [filter_mode]
    ground_truth: dict[str, Any] | None = None
    frames: list[PoseFrame] = []
    source_type = ""
    source_label = ""

    if mode == "fault":
        source_type = "fault_injection_synthetic"
        source_label = "controlled_fault_injection_suite"
        include_faults = True
    elif mode == "trace" or (mode == "auto" and trace_path and trace_path.exists()):
        if not trace_path or not trace_path.exists():
            raise FileNotFoundError(f"Recorded trace not found: {trace_path}")
        frames = load_frames_jsonl(trace_path)
        source_type = "recorded_mediapipe_trace"
        source_label = str(trace_path)
        if ground_truth_path and ground_truth_path.exists():
            ground_truth = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    else:
        frames, ground_truth = build_synthetic_experiment(seed=seed)
        source_type = "synthetic_controlled"
        source_label = f"synthetic_controlled(fps=30,seed={seed},noise=0.004)"

    evaluations = [
        evaluate_pipeline_run(
            frames,
            filter_name=fname,
            ground_truth=ground_truth,
            warmup_frames=warmup_frames,
            squat_tol_ms=squat_tol_ms,
            jump_tol_ms=jump_tol_ms,
        )
        for fname in filters
    ] if frames else []

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "source_type": source_type,
        "source_label": source_label,
        "ground_truth_path": (
            str(ground_truth_path)
            if source_type == "recorded_mediapipe_trace" and ground_truth is not None
            else None
        ),
        "tolerances": {
            "squat_tol_ms": squat_tol_ms,
            "jump_tol_ms": jump_tol_ms,
        },
        "evaluations": evaluations,
        "fault_injection": run_fault_injection_suite() if include_faults else None,
    }
    return report


def run_benchmark(
    trace_path: Path | None = None,
    ground_truth_path: Path | None = Path("data/ground_truth.json"),
    *,
    mode: str = "auto",
    filter_mode: str = "compare",
    warmup_frames: int = 30,
    squat_tol_ms: int = DEFAULT_SQUAT_TOL_MS,
    jump_tol_ms: int = DEFAULT_JUMP_TOL_MS,
    seed: int = 42,
    include_faults: bool = False,
    json_out: Path | None = None,
) -> dict[str, Any]:
    report = build_report(
        mode=mode,
        trace_path=trace_path,
        ground_truth_path=ground_truth_path,
        filter_mode=filter_mode,
        warmup_frames=warmup_frames,
        squat_tol_ms=squat_tol_ms,
        jump_tol_ms=jump_tol_ms,
        seed=seed,
        include_faults=include_faults,
    )
    _print_summary(report)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {json_out}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run biomechanics evaluation benchmark.")
    parser.add_argument(
        "--mode",
        choices=("auto", "trace", "synthetic", "fault"),
        default="auto",
        help="Evaluation mode (auto uses --trace if it exists, else synthetic).",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=Path("data/recorded_session.jsonl"),
        help="Path to recorded MediaPipe JSONL trace.",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/ground_truth.json"),
        help="Path to ground-truth JSON annotations.",
    )
    parser.add_argument(
        "--filter",
        dest="filter_mode",
        choices=("one_euro", "moving_average", "compare"),
        default="compare",
        help="Filter profile to evaluate (default: compare both).",
    )
    parser.add_argument("--warmup", type=int, default=30, help="Warmup frames excluded from timing.")
    parser.add_argument("--squat-tol-ms", type=int, default=DEFAULT_SQUAT_TOL_MS)
    parser.add_argument("--jump-tol-ms", type=int, default=DEFAULT_JUMP_TOL_MS)
    parser.add_argument("--seed", type=int, default=42, help="Seed for synthetic mode.")
    parser.add_argument(
        "--fault-injection",
        action="store_true",
        help="Also run controlled fault-injection experiments.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save machine-readable JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    run_benchmark(
        args.trace,
        args.ground_truth,
        mode=args.mode,
        filter_mode=args.filter_mode,
        warmup_frames=args.warmup,
        squat_tol_ms=args.squat_tol_ms,
        jump_tol_ms=args.jump_tol_ms,
        seed=args.seed,
        include_faults=args.fault_injection,
        json_out=args.json_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
