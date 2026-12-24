# INTERVIEW_PREPARATION.md — 30 Technical Q&A

Grounded strictly in the actual Zeuron Streaming CV Biomechanics implementation.

---

## A. Architecture, Coordinate Systems & Goniometry (Q1–Q7)

**Q1. Why does MediaPipe output both `pose_landmarks` and `pose_world_landmarks`, and which do you use for what?**
`pose_landmarks` are normalized image coordinates (`x, y ∈ [0, 1]`, `+y` down, `z` roughly `x`-scale relative to hip midpoint). `pose_world_landmarks` are metric 3D coordinates centered at the **hip midpoint (`0,0,0`)**. I use **`world_landmarks` for 4D joint angles** (isotropic, perspective-tolerant, no 16:9 distortion) and **normalized `landmarks` for global vertical jump displacement** (`hip_height = 1.0 - hip_center.y`), because `world_landmarks` pin the hip at the origin so vertical jump motion cancels out.

**Q2. What happens if you compute 2D joint angles directly on normalized `[0, 1]` coordinates in a 16:9 video?**
`x` spans `1280 px` while `y` spans `720 px`, stretching horizontal components by `16/9 = 1.78×`. I reproduced and verified that a true `90°` pixel-space angle evaluates to **`121.28°`** (`+31.28°` error!). Scaling `(a.x - b.x) * image_width` and `(a.y - b.y) * image_height` fixes it exactly to `90.0°` across any aspect ratio (`16:9`, `9:16`, `4:3`).

**Q3. How do interior included angles differ from clinical anatomical flexion angles?**
Geometric angle $\angle ABC = \arccos(\hat{u} \cdot \hat{v})$ gives **`180°` for a straight limb** and decreases as the joint bends. Clinical goniometry (e.g., `docs/goniometer_range.jpeg` and the squat-depth table) defines **anatomical neutral (straight limb) as `0°`**, increasing with flexion (`flexion = clamp(180° - included, 0°, 180°)`). In the starter repo, `squat_flexion_deg = 120.0` was misleadingly named because it actually compared *included* angle `< 120°` (`= 60°` flexion). My code keeps `angles` (included) and `flexion_angles` (clinical) strictly separate and runs `RepJumpDetector` in explicit clinical flexion degrees.

**Q4. Why didn't the starter smoke test catch the goniometry convention mismatch?**
Because `test_smoke.py` only tested a **`90°` right angle**, which is the unique fixed point where $\theta = 180^\circ - \theta$.

**Q5. How are `compute_angle_2d` and `compute_angle_3d` protected against numerical crashes?**
1. Check `math.isfinite` on all coordinates (and positive `image_width`/`image_height` in 2D).
2. Compute magnitudes via `math.hypot` (avoids overflow/underflow).
3. Reject degenerate vectors with `mag <= 1e-9` returning `math.nan` (prevents `ZeroDivisionError`).
4. Clamp `cosine = max(-1.0, min(1.0, dot / (mag_ab * mag_cb)))` before `math.acos` (reproduced `ValueError: math domain error` at `s = 1e-16` where unclamped cosine hit `-1.0000000000000002`).

**Q6. What are the fundamental limitations of monocular pose estimation for clinical ROM?**
Depth (`z`) ambiguity from a single viewpoint, foreshortening at oblique camera angles, perspective distortion near frame edges, hallucinated occluded joints, loose clothing shifting landmarks off bony axes, and non-observable axial rotations (shoulder/hip internal/external rotation, wrist flexion/deviation, rearfoot inversion/eversion).

**Q7. Why did you keep `leg_extension` torso-normalized in 2D?**
Raw Euclidean distance from hip to ankle changes whenever the user steps closer to or farther from the camera. Dividing hip-to-ankle length by torso length (shoulder-to-hip) produces a dimensionless ratio invariant to camera distance (note: forward trunk lean can foreshorten 2D torso length, which is why I do **not** divide `hip_height` by instantaneous torso length during squats).

---

## B. Kinematics & Unit Conversions (Q8–Q11)

**Q8. What were the exact unit errors in the starter `kinematics.py`?**
- `estimate_jump_height_m` computed $0.125 \cdot 9.81 \cdot t_{\text{ms}}^2$ instead of converting to seconds: **`400 ms` returned `196,200.0 m`** instead of **`0.1962 m`** (`1,000,000×` error).
- `compute_vertical_velocity` and `compute_angular_velocity` divided by `delta_ms` instead of `delta_ms / 1000.0` (`1,000×` error, `units/ms` and `deg/ms` instead of `/s`).

**Q9. What vertical velocity sign convention did you choose and why?**
**Upward-positive** in `coordinate_units / s`. Because MediaPipe normalized image coordinates have `+y` pointing **downward**, `compute_vertical_velocity(..., y_down=True)` computes `(previous_y - current_y) / delta_s`. In `PipelineManager`, I convert `hip_height = 1.0 - hip_center.y` so both `hip_height` and `vertical_velocity` are upward-positive.

**Q10. How do you handle `dt == 0`, negative `dt`, and ultra-tiny `dt`?**
`kinematics.py` guards `delta_ms < MIN_DELTA_MS` (`1e-3 ms`) and non-finite inputs, returning `0.0` instead of crashing (`ZeroDivisionError`) or exploding velocity. At the pipeline layer, `PipelineManager` checks `timestamp_ms <= _last_timestamp_ms` and rejects duplicate/backward frames **without** mutating filter, derivative, or detector state.

**Q11. Why does ballistic flight-time height have error even in clean 30 FPS video?**
From $h = \frac{1}{8} g t_s^2$, differentiating gives $\Delta h = \frac{1}{4} g t_s \Delta t_s$. At `t = 0.45 s` and 1 frame error (`33 ms`), height shifts by **`~3.6 cm`**! On my controlled synthetic benchmark, velocity-threshold lag produced `flight_mae = 99.0 ms` → `height_mae = 0.1002 m`.

---

## C. Signal Processing (Q12–Q17)

**Q12. Why did you choose the One-Euro Filter over a Moving Average or Kalman filter?**
- **Moving average:** frame-rate dependent, high phase lag `(N-1)/2` frames (`66.0 ms` at `N=5, 30 FPS`), attenuates fast peaks (`3.067°` vs. `0.861°`).
- **One-Euro Filter (Casiez et al., CHI 2012):** timestamp-aware, `O(1)` memory/compute, only 3 intuitive parameters (`min_cutoff`, `beta`, `d_cutoff`). Low cutoff at rest kills jitter; high speed raises cutoff linearly with `beta * |dx/dt|` for low lag during fast reps.
- **Kalman:** requires a tuned process/measurement noise covariance model; unnecessary complexity for scalar joint-angle smoothing without IMU fusion.

**Q13. Explain the One-Euro equations and why `beta` differs between knee angles and hip height.**
$\tau = \frac{1}{2\pi f_c}$, $\alpha = \frac{1}{1 + \tau/\Delta t_s}$, and $f_c = f_{c,\min} + \beta |\hat{\dot{x}}|$. Because $|\hat{\dot{x}}|$ has the units of the signal, knee angles (`~50–300 deg/s`) use `beta = 0.05`, while normalized hip height (`~0.5–1.5 units/s`, `~100×` smaller scale) uses `beta = 2.0`.

**Q14. Why smooth positions *before* differentiating for velocity?**
Differentiation multiplies high-frequency noise amplitude by $2\pi f$ (or $1/\Delta t$). Smoothing raw `hip_center.y` *before* dividing by `delta_s` suppresses jitter spikes at the source rather than trying to average giant spikes afterward.

**Q15. How do your filters prevent `NaN` poisoning?**
Every filter (`OneEuroFilter`, `TimestampEMAFilter`, `MovingAverageFilter`, `MedianFilter`) checks `math.isfinite(value)` first. Non-finite samples return the last valid output without entering the buffer or corrupting `_last_dx`/`_running_sum`.

**Q16. What happens after a long dropout (e.g., user walks out of frame for 2 seconds)?**
When `dt_ms > max_gap_ms` (`1000 ms`), `OneEuroFilter` resets `_last_dx = 0.0` and snaps cleanly to the new valid sample so the filter doesn't drag stale values across the gap.

**Q17. What measured jitter-vs-lag tradeoff did you observe?**
On the exact same seeded noisy sequence (`seed=42, noise=0.004`):
- `OneEuroFilter`: standing knee std `2.487° → 1.1728°` (`-52.84%`), lag **`0.0 ms`**, peak attenuation **`0.861°`**.
- `MovingAverageFilter(5)`: `2.487° → 1.0931°` (`-56.05%`), lag **`66.0 ms`**, peak attenuation **`3.067°`**.

---

## D. Detector FSM & Tracking-Loss Recovery (Q18–Q22)

**Q18. Why use hysteresis in `RepJumpDetector`?**
With a single `120°` threshold, `1°` jitter (`121→119→120→119→120`) emitted **3 fake squat reps** in 6 frames. Using a **`20°` hysteresis band** (`enter >= 55°`, `exit <= 35°` clinical flexion) plus `min_squat_peak_flexion_deg = 60°` and `min_squat_duration_ms = 350 ms` eliminates oscillation double-counting completely.

**Q19. How do you distinguish a countermovement jump from a squat?**
During a countermovement dip, knees flex (`>= 55°`) entering `SQUATTING`. When the user pushes off explosively, we check the **takeoff guard BEFORE squat exit**: `vertical_velocity >= 0.65 u/s` **AND** `knee_flexion <= 45°` **AND** `hip_height - baseline >= 0.03`. If all three hold, `SQUATTING` transitions to `AIRBORNE` and **cancels** the pending squat (`0` squats, `1` jump). On a normal squat stand-up, `hip_height` stays at/below baseline, so it completes as `1` squat, `0` jumps.

**Q20. How do you prevent stuck states after tracking loss or missed landings?**
- `max_airtime_ms = 1200 ms` aborts stuck `AIRBORNE` (`jump_aborted`).
- `max_squat_duration_ms = 10_000 ms` aborts stuck `SQUATTING` (`squat_aborted`).
- `landing_cooldown_ms = 250 ms` prevents landing rebound from triggering a second jump.
- Rejected hops (`< min_airtime_ms = 120 ms`) do **not** overwrite `last_landing_time_ms`/`last_jump_height_m`.

**Q21. How does tracking-loss recovery work end-to-end?**
If `landmarks` is empty or both legs/hips fail confidence (`vis >= 0.5, pres >= 0.5`), `PipelineManager` clears derivative references (`previous_frame`, `previous_hip_height`, `previous_knee_flexion`, `_last_valid_timestamp_ms`) and calls `detector.on_tracking_lost()`. Pending motion timers are cleared without bogus events. On the next valid frame, velocity starts cleanly at `0.0` and the FSM emits `tracking_recovered` while preserving cumulative counts.

**Q22. How does single-ankle occlusion behave vs. double-ankle occlusion?**
Single-ankle occlusion (`left_ankle vis = 0.05`) invalidates only `left_knee` (`NaN`); `PipelineManager._aggregate_bilateral` falls back to the valid `right_knee`, keeping `tracking_valid = True` and counting squats accurately. Both ankles occluded sets `tracking_valid = False` and triggers `TRACKING_LOST`.

---

## E. Streaming Architecture, Benchmarking & Tradeoffs (Q23–Q30)

**Q23. How do you guarantee bounded memory for 30-minute physiotherapy sessions?**
`PipelineManager.frame_buffer` uses `collections.deque(maxlen=max_history)` (`O(1)` append, evicts oldest frame automatically), `get_recent_frames()` returns a copy, and `OneEuroFilter` keeps scalar state only. Verified across 3,000 frames using `tracemalloc` (`< 512 KiB` total delta).

**Q24. How are squats and jumps matched against `ground_truth.json`?**
- **Squats:** 1-to-1 greedy closest-to-`end_ms` matching inside `start_ms <= pred_ts <= end_ms + squat_tol_ms` (`500 ms` default).
- **Jumps:** 1-to-1 greedy closest matching within `±jump_tol_ms` (`250 ms` default) for both takeoff and landing. Prevents one duplicate event from claiming two GT events or inflating recall.

**Q25. How are phase lag and peak ROM attenuation calculated?**
Phase lag uses normalized discrete cross-correlation between centered raw and filtered knee-flexion signals over `[0, max_lag_frames]`, multiplied by `median_dt_ms`. Peak ROM attenuation is `max(raw_finite) - max(filtered_finite)`.

**Q26. Why separate MediaPipe inference latency from post-landmark latency?**
Because `benchmarks/run_benchmark.py` replays pre-extracted JSONL or synthetic traces. Reporting post-landmark `p99` (`0.16–0.30 ms`) as total FPS would be misleading; on CPU, MediaPipe Pose Landmarker inference dominates end-to-end frame time.

**Q27. Is the optional C++17 port (`cpp_core/`) worth doing right now?**
No. Python post-landmark `p99` (`0.16–0.30 ms`) is already **`6–12×` below** the `2.0 ms` budget and `55–100×` below the `16.67 ms` 60 FPS frame budget. Real-video validation and jump-timing accuracy have far higher ROI than optimizing sub-millisecond Python math.

**Q28. What key tradeoffs did you make?**
- Kept `PipelineOutput.angles` as included angles (`180°` straight) for compatibility while adding `flexion_angles` (`0°` straight) to avoid ambiguity.
- Used `world_landmarks` for ROM and image `landmarks` for jump height (hybrid coordinate design).
- Deferred `MedianFilter` from the default path to avoid adding 1-frame median lag on clean traces.
- Kept `backend/` lightweight in-memory sessions rather than adding a database dependency.

**Q29. What real bugs did your own final review catch?**
1. `backend/service.py` captured exit-frame `left_hip` instead of peak hip flexion for `SquatRepDTO.max_hip_flexion_deg`.
2. `backend/service.py` `rom_series` uses `list` + `del lst[0]` instead of `deque`, and calls `preprocess_frame` redundantly.
3. Missing real recorded MediaPipe trace (`data/recorded_session.jsonl`) + `ground_truth.json`.
4. Velocity-based jump detection produces `99 ms` flight-time MAE on synthetic data.

**Q30. What would you improve with more development time?**
1. Record and tune against diverse multi-subject 60 FPS real videos (occlusions, loose clothing, oblique angles).
2. Add foot/heel floor-contact detection (`landmarks[29–32]`) to cut jump flight-time MAE from `~99 ms` toward `< 33 ms`.
3. Add persistent multi-person tracking ID instead of hardcoded `pose_landmarks[0]`.
4. Validate against clinician goniometer + optical mocap/force-plate ground truth before making any clinical accuracy claims.
5. Code-split the Recharts bundle in `frontend/` and fix the `backend/service.py` peak-hip/redundant-preprocess issues.
