# DESIGN_AND_EVAL.md — Zeuron Streaming CV Biomechanics Engine

> **Evidence Policy:** Every metric, test count, and equation below comes from the actual implemented repository and executed commands. **No real recorded video (`data/recorded_session.jsonl`) or `data/ground_truth.json` exists in this workspace yet**, so real-trace windows are explicitly marked **PENDING** rather than fabricated. Measured results, controlled synthetic results, and theoretical expectations are separated throughout.

---

## 1. System Overview

This submission fixes, hardens, tests, and benchmarks the Zeuron streaming CV biomechanics engine (100% local execution, zero external/cloud APIs):
- **Core engine ([biomechanics/](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics)):** Python 3.10+ stdlib only, bounded `O(1)` streaming memory, timestamp-aware adaptive filtering, explicit 5-state rep/jump FSM, and clinical goniometry convention separation.
- **Local video adapter ([adapters/mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py)):** Local `VIDEO`-mode MediaPipe Pose Landmarker runner (BGR→RGB, 33 normalized + 33 world landmarks, strictly monotonic timestamps, reproducible sorted-key JSONL output).
- **Evaluation harness ([benchmarks/run_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/run_benchmark.py)):** Ground-truth P/R/count error, flight-time & height MAE, jitter reduction, cross-correlation phase lag, peak ROM attenuation, fault-injection suite, and `p50/p95/p99/max` latency separated from MediaPipe inference.
- **Full-stack inspection UI ([backend/](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/backend), [frontend/](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/frontend)):** Zeuron Motion Lab (FastAPI + React/TypeScript/Vite/Tailwind/Recharts) calling the real Python engine.

---

## 2. Original Architecture

The starter pipeline streamed `PoseFrame` → `preprocess_frame` (no bounds check, no visibility gating, dropped `world_landmarks`) → `compute_joint_angles` (unscaled 2D normalized `[0, 1]`) → `MovingAverageFilter` (ignored `timestamp_ms`, `O(n)` `pop(0)`, `NaN`-poisoned) → raw differentiation by `delta_ms` (`1000×` error) → uncoupled boolean `RepJumpDetector` (`if`/`if`, no hysteresis/cooldown/timeout/`reset()`, `ms²` jump height) → unbounded `list[PipelineOutput]` buffer.

---

## 3. Identified Defects & Root Causes (Summary)

Full 22-entry register with reproductions is in [BUG_REGISTER.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/BUG_REGISTER.md) and [AUDIT_REPORT.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/AUDIT_REPORT.md). Highest-impact root causes:
1. **Unit errors (`BUG-001`–`BUG-003`):** `estimate_jump_height_m` squared `flight_time_ms` (`400 ms → 196,200.0 m` instead of `0.1962 m`, `10⁶×` error); velocities divided by `delta_ms` instead of `delta_ms / 1000.0` (`1000×` error).
2. **Numerical crashes (`BUG-004`, `BUG-008`, `BUG-010`, `BUG-016`):** Unclamped `acos` (`cosine = -1.0000000000000002` at `s = 1e-16`), zero-vector `ZeroDivisionError`, empty-landmark `IndexError`, `dt == 0` `ZeroDivisionError`, `window_size == 0` `ZeroDivisionError`, `NaN` filter poisoning.
3. **Coordinate & goniometry defects (`BUG-005`, `BUG-006`):** Normalized `[0, 1]` 2D angle distortion turned a true `90°` pixel angle on `1280×720` into **`121.28°`** (`+31.28°` error). Included angle (`180°` = straight) was conflated with clinical flexion (`0°` = straight).
4. **State-machine defects (`BUG-011`–`BUG-014`):** Threshold scale mismatch (`-0.12` units/ms = 120 frame-heights/s), 1° knee jitter produced 3 fake squat reps, uncoupled `in_air`/`in_squat` confused countermovement jumps and squat stand-ups, no airtime timeout/cooldown/`reset()`.
5. **Streaming & tooling defects (`BUG-015`, `BUG-017`–`BUG-021`):** Unbounded `frame_buffer` list, raw differentiation before smoothing, unimplemented `extract_frames_from_video`, static synthetic benchmark fallback with no `ground_truth.json` matching.

---

## 4. Fixes with Source File & Function References

| Defect(s) | File & Function(s) | Fix Implemented |
| --- | --- | --- |
| `BUG-001`–`003` | [kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py) (`ms_to_seconds`, `is_valid_forward_dt`, `compute_vertical_velocity`, `compute_angular_velocity`, `estimate_jump_height_m`) | Explicit `ms → s`, upward-positive sign (`y_down=True` default), `MIN_DELTA_MS = 1e-3` guard, non-finite & non-positive guards. |
| `BUG-004`–`007` | [angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py) (`compute_angle_2d`, `compute_angle_3d`, `normalize_angle_degrees`, `included_to_flexion_deg`, `flexion_to_included_deg`, `to_flexion_angles`, `classify_squat_depth`, `estimate_leg_extension`) | `math.isfinite` + `math.hypot` + `EPS = 1e-9` returning `NaN`, cosine clamp `[-1, 1]`, `(image_width, image_height)` scaling, 3D support, modulo `% 360.0`, torso-normalized leg extension, explicit clinical flexion & squat-depth helpers. |
| `BUG-008`–`009` | [pose_processor.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pose_processor.py) (`is_landmark_valid`, `map_landmarks_to_joints`, `average_confidence`, `get_hip_center`, `preprocess_frame`) | Bounds-checked mapping (adds feet `29–32`), visibility+presence gating (`0.5`), `lower_body_confidence`, `world_joints` & `world_joint_validity` passthrough, single-hip fallback, `tracking_valid` & `has_valid_world_landmarks`. |
| `BUG-010` | [smoothing.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/smoothing.py) (`Smoother`, `MovingAverageFilter`, `TimestampEMAFilter`, `OneEuroFilter`, `MedianFilter`) | Protocol interface, `deque` + running sum with drift recompute, adaptive timestamp-aware `OneEuroFilter`, `NaN`/duplicate/backward `dt` guards, `max_gap_ms` clean restart, `reset()`. |
| `BUG-011`–`014` | [rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py) (`DetectorState`, `DetectorProtocol`, `DetectorThresholds`, `RepJumpDetector`) | Mutually-exclusive 5-state FSM, `20°` squat hysteresis, min peak/duration debounce, hip-rise + knee-extension takeoff guard, `min_airtime_ms`/`max_airtime_ms`, `landing_cooldown_ms`, `on_tracking_lost()`, `reset()`. |
| `BUG-015`–`017` | [pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py) (`PipelineManager`) | `deque(maxlen=max_history)`, snapshot copy in `get_recent_frames()`, pluggable smoother/detector DI, smooth-before-differentiate, valid-leg fallback, strict forward `dt` handling, `reset()`, `perf_counter_ns` timing. |
| `BUG-018` | [models.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/models.py) (`_optional_float`, `Landmark.from_dict`, `PoseFrame.from_dict`) | JSON `null` fails closed to `0.0`, positive image dimension validation, added `flexion_angles`, `tracking_valid`, `coord_mode`, `detector_state`, `process_time_ms`. |
| `BUG-019`–`020` | [mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py) (`validate_video_and_model_paths`, `extract_frames_from_video`, `mediapipe_result_to_pose_frame`) | Local `VIDEO`-mode runner, BGR→RGB, 33 norm + 33 world landmarks, monotonic timestamps, empty/corrupt read validation, `finally` cleanup, sorted-key JSONL export. |
| `BUG-021` | [run_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/run_benchmark.py) | Ground-truth 1-to-1 matching, P/R/count error, flight/height MAE, standing jitter, phase lag, peak attenuation, fault-injection suite, JSON export. |

*Deferred (optional):* `BUG-022` in `cpp_core/` (`g++ 11.4.0` smoke test passed; `cmake` not installed; Python already meets `< 2.0 ms p99`).

---

## 5. Coordinate System Decisions

- **Normalized image landmarks (`landmarks`):** `x, y ∈ [0, 1]`, `+x` right, **`+y` down**. Used for **image-relative visualization** and **global vertical hip displacement** via upward-positive `hip_height = 1.0 - hip_center.y`.
- **3D world landmarks (`world_landmarks`):** Real-world meters, **origin pinned at the hip midpoint**. Used for **3D joint geometry (ROM)** when valid because axes are isotropic (no aspect-ratio distortion) and perspective-tolerant. **Cannot** measure vertical jump height because hip `y` stays near `0.0`.
- **Monocular limitations:** Single-camera depth (`z`) ambiguity, oblique-angle foreshortening, edge perspective distortion, occlusion hallucination, and non-observable axial rotations (shoulder/hip internal/external rotation, wrist deviation).

---

## 6. 2D versus 3D Landmark Usage

`PipelineManager(coord_mode="auto")` prefers `compute_angle_3d` on `world_joints` whenever `has_valid_world_landmarks` is `True` (valid leg chain with finite 3D coordinates). Otherwise it falls back cleanly to `compute_angle_2d` scaled by `(image_width, image_height)`, eliminating 16:9 / 9:16 pixel aspect-ratio error (verified: `90.0°` remains `90.0°` across `1280×720`, `1080×1920`, and `640×480`).

---

## 7. Joint-Angle Mathematics

For joint vertex $B$ with segments $\vec{u} = A - B$ and $\vec{v} = C - B$ (scaled by $(W, H)$ in 2D, raw meters in 3D):

$$\theta_{\text{included}} = \arccos\!\left(\operatorname{clamp}\!\left(\frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \, \|\vec{v}\|_2},\; -1,\; 1\right)\right) \cdot \frac{180}{\pi} \in [0^\circ, 180^\circ]$$

Returns `math.nan` if any coordinate is non-finite or $\min(\|\vec{u}\|_2, \|\vec{v}\|_2) \le 10^{-9}$. Clinical anatomical flexion is computed explicitly via:

$$\theta_{\text{flexion}} = \operatorname{clamp}(180^\circ - \theta_{\text{included}},\; 0^\circ,\; 180^\circ)$$

- Standing straight knee: `180°` included = **`0°` clinical flexion**
- Quarter squat: `40–60°` flexion | Half squat: `70–90°` | Parallel squat: `90–110°` knee (`90–100°` hip) | Deep squat: `120–150°` knee (`110–130°` hip)
- Reference normal ROM (`docs/goniometer_range.jpeg`): knee `0–135°`, hip `0–120°`, elbow `0–150°`.

---

## 8. Velocity and Jump-Height Equations

With $\Delta t_s = \Delta t_{\text{ms}} / 1000$ (guarded by $\Delta t_{\text{ms}} \ge 10^{-3}\text{ ms}$):

$$v_y = \frac{y_{\text{prev}} - y_{\text{curr}}}{\Delta t_s} \;\;(\text{image } +y \text{ down, so } v_y > 0 \text{ upward}), \qquad \omega = \frac{\theta_{\text{curr}} - \theta_{\text{prev}}}{\Delta t_s} \;\;(\text{deg/s})$$

Ballistic flight-time jump height ($g = 9.81\text{ m/s}^2$, $t_s = t_{\text{flight,ms}} / 1000$):

$$h = \frac{1}{8}\,g\,t_s^2 \quad \text{(e.g. } 400\text{ ms} \Rightarrow 0.1962\text{ m)}$$

---

## 9. Signal-Processing Choice & Parameter Justification

Default smoother is the timestamp-aware **One-Euro Filter** (Casiez et al., CHI 2012):

$$\alpha(f_c, \Delta t_s) = \frac{1}{1 + \frac{1}{2\pi f_c \Delta t_s}}, \qquad f_c = f_{c,\min} + \beta \, |\hat{\dot{x}}|$$

**Scale-matched defaults in [pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py):**
- **Knee flexion (deg, range ~0–150°):** `min_cutoff=1.2 Hz`, `beta=0.05`, `d_cutoff=1.0 Hz`
- **Normalized hip height (`[0, 1]`):** `min_cutoff=1.5 Hz`, `beta=2.0`, `d_cutoff=1.0 Hz` (larger `beta` compensates for `~100×` smaller coordinate scale)
- **Vertical velocity (`u/s`):** `min_cutoff=2.0 Hz`, `beta=0.5`, `d_cutoff=1.0 Hz`

Positions are smoothed **before** differentiation to suppress high-frequency derivative amplification. Non-finite samples and duplicate/backward timestamps leave state unchanged; gaps `> 1000 ms` restart cleanly.

---

## 10. Detector State-Machine Explanation

`RepJumpDetector` replaces two independent booleans with 5 mutually-exclusive `DetectorState` values:
- **Squat hysteresis & debounce:** enter `SQUATTING` at `knee_flexion ≥ 55°`, exit to `STANDING` at `≤ 35°` (`20°` gap eliminates threshold chatter); emit `squat_rep` only if `peak ≥ 60°` and `duration ≥ 350 ms`. Timeout aborts at `10,000 ms`.
- **Countermovement jump separation:** takeoff requires **all three**: `vertical_velocity ≥ 0.65 u/s`, `knee_flexion ≤ 45°`, and `hip_height − baseline_hip_height ≥ 0.03`. Checked *before* squat exit so a countermovement dip pushing off explosively cancels the pending squat (`0` squats, `1` jump), while a normal squat stand-up stays at/below baseline (`1` squat, `0` jumps).
- **Flight, landing & cooldown:** `min_airtime_ms = 120 ms` (rejected hops do not overwrite `last_landing_time_ms`), `max_airtime_ms = 1200 ms` (aborts stuck `AIRBORNE`), `landing_cooldown_ms = 250 ms` (prevents bounce double-counting).
- **Tracking loss:** `on_tracking_lost()` clears pending timers without bogus events; next valid frame emits `tracking_recovered` and keeps cumulative counts.

---

## 11. Memory & Streaming Design

- `PipelineManager.frame_buffer` uses `collections.deque(maxlen=max_history)` (`O(1)` append, bounded memory; default `300`).
- `get_recent_frames()` returns a shallow copy so callers cannot mutate internal state.
- `OneEuroFilter` and `TimestampEMAFilter` hold scalar state only (`O(1)` memory); `MovingAverageFilter` and `MedianFilter` use `deque(maxlen=window_size)`.
- Verified over **3,000 streaming frames** with `tracemalloc` (`< 512 KiB` total delta).

---

## 12. UML Class / Component Diagram

```mermaid
classDiagram
    class PoseFrame {
        +int timestamp_ms
        +int frame_id
        +list~Landmark~ landmarks
        +list~Landmark~ world_landmarks
        +int image_width
        +int image_height
    }
    class ProcessedFrame {
        +dict~str, Landmark~ joints
        +dict~str, Landmark~ world_joints
        +dict~str, bool~ joint_validity
        +Landmark hip_center
        +bool tracking_valid
        +bool has_valid_world_landmarks
    }
    class Smoother {
        <<protocol>>
        +update(value, timestamp_ms) float
        +reset() void
    }
    class OneEuroFilter {
        +float min_cutoff
        +float beta
        +float d_cutoff
        +update(value, timestamp_ms) float
        +reset() void
    }
    class MovingAverageFilter {
        +int window_size
        +update(value, timestamp_ms) float
        +reset() void
    }
    class TimestampEMAFilter {
        +float cutoff_hz
        +update(value, timestamp_ms) float
        +reset() void
    }
    class MedianFilter {
        +int window_size
        +update(value, timestamp_ms) float
        +reset() void
    }
    class DetectorProtocol {
        <<protocol>>
        +DetectorState state
        +int squat_count
        +int jump_count
        +update(...) list~BiomechEvent~
        +on_tracking_lost(timestamp_ms) list~BiomechEvent~
        +reset() void
    }
    class RepJumpDetector {
        +DetectorThresholds thresholds
        +update(...) list~BiomechEvent~
        +on_tracking_lost(timestamp_ms) list~BiomechEvent~
        +reset() void
    }
    class PipelineManager {
        +Smoother knee_filter
        +Smoother hip_filter
        +Smoother velocity_filter
        +DetectorProtocol detector
        +deque~PipelineOutput~ frame_buffer
        +process_frame(frame) PipelineOutput
        +get_recent_frames() list~PipelineOutput~
        +reset() void
    }

    Smoother <|.. OneEuroFilter
    Smoother <|.. MovingAverageFilter
    Smoother <|.. TimestampEMAFilter
    Smoother <|.. MedianFilter
    DetectorProtocol <|.. RepJumpDetector
    PipelineManager --> PoseFrame : consumes
    PipelineManager --> ProcessedFrame : preprocess_frame
    PipelineManager o-- Smoother : knee/hip/velocity
    PipelineManager o-- DetectorProtocol : FSM
```

---

## 13. `RepJumpDetector` State-Machine Diagram

```mermaid
stateDiagram-v2
    [*] --> STANDING
    STANDING --> SQUATTING : knee_flex >= 55°
    STANDING --> AIRBORNE : vel >= 0.65 & knee_flex <= 45° & hip_rise >= 0.03
    SQUATTING --> AIRBORNE : countermovement takeoff (cancels squat)
    SQUATTING --> STANDING : knee_flex <= 35° (emit squat_rep if peak>=60° & dur>=350ms)
    SQUATTING --> STANDING : duration > 10s (squat_aborted)
    AIRBORNE --> LANDING_COOLDOWN : vel <= -0.45 or baseline touchdown (emit landing if 120ms<=air<=1200ms)
    AIRBORNE --> STANDING : airtime > 1200ms (jump_aborted)
    LANDING_COOLDOWN --> STANDING : ts >= cooldown_until_ms (+250ms)
    STANDING --> TRACKING_LOST : invalid frame / NaN
    SQUATTING --> TRACKING_LOST : invalid frame / NaN
    AIRBORNE --> TRACKING_LOST : invalid frame / NaN
    LANDING_COOLDOWN --> TRACKING_LOST : invalid frame / NaN
    TRACKING_LOST --> STANDING : next valid frame (tracking_recovered)
```

---

## 14. Automated Testing Strategy

Executed command: `pytest -q --tb=short` → **`159 passed, 0 failed, 0 skipped in 3.85s`**.
No mathematical logic is mocked (only external `cv2`/`mediapipe` I/O boundaries in `test_adapter.py`). Suites cover:
- **Geometry:** [test_angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_angle_calculator.py) (straight/flexed/right-angle/collinear/zero-vec/`NaN`/`Inf`/aspect scaling/2D vs 3D)
- **Filtering:** [test_smoothing.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_smoothing.py) (constant, Gaussian noise, step response, peak ROM preservation, variable `dt`, `NaN` recovery, `reset()`, `O(1)` memory)
- **Kinematics & Models:** [test_kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_kinematics.py), [test_models.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_models.py), [test_pose_processor.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_pose_processor.py)
- **Detector FSM:** [test_rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_rep_jump_detector.py)
- **Fault Injection & Integration:** [test_fault_injection.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_fault_injection.py), [test_integration.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_integration.py) (3,000-frame `tracemalloc`, session isolation)
- **Adapter, Benchmark & API:** [test_adapter.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_adapter.py), [test_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_benchmark.py), [test_api.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_api.py), [test_smoke.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_smoke.py)

---

## 15. Fault-Injection Results *(Controlled Synthetic)*

Executed via `python3 -m benchmarks.run_benchmark --mode synthetic --fault-injection`:

| Scenario | Result | Observed Evidence |
| --- | --- | --- |
| `missing_landmarks` (5 empty frames) | **PASS** | Events: `['tracking_lost', 'tracking_recovered']`; recovery velocity `0.0` |
| `ankle_occlusion_5f` (`vis=0.05` mid-squat) | **PASS** | `non_finite_smoothed_frames=0`, `squat_count=1` |
| `frame_drops_10fps` (`dt=100 ms` squat) | **PASS** | Finite velocities throughout, `squat_count=1` |
| `outlier_spike_1f` (`+110°` knee, `+0.30` rise) | **PASS** | `false_squats=0`, `false_jumps=0` |

---

## 16. Real Recorded Trace Analysis

> **STATUS: PENDING — No real video / `data/recorded_session.jsonl` / `data/ground_truth.json` present in this workspace.**
> No frame IDs or MediaPipe outputs have been fabricated.

Once you record a 15–25 s clip and install `mediapipe` + `opencv-python` + a local `.task` model:
```bash
python3 -m adapters.mediapipe_video_runner \
  --video /path/to/your_recording.mp4 \
  --model models/pose_landmarker_lite.task \
  --out data/recorded_session.jsonl

python3 -m benchmarks.run_benchmark \
  --mode trace \
  --trace data/recorded_session.jsonl \
  --ground-truth data/ground_truth.json \
  --fault-injection \
  --json-out benchmarks/recorded_report.json
```

Populate 2–3 real windows below from your JSONL trace + report:

| Window | `frame_id` / `timestamp_ms` | Raw Knee / Hip | Filtered Output | Events / Notes |
| --- | --- | --- | --- | --- |
| Standing jitter segment | *PENDING* | *PENDING* | *PENDING* | *PENDING* |
| Countermovement jump | *PENDING* | *PENDING* | *PENDING* | *PENDING* |
| Occluded / messy segment | *PENDING* | *PENDING* | *PENDING* | *PENDING* |

---

## 17. Benchmark Results

### A. Measured Baseline *(Unmodified Starter Repo, Flat Synthetic Fallback, 300 frames)*
`p50 = 0.0301 ms`, `p95 = 0.0412 ms`, `p99 = 0.0714 ms`, `Knee std = 0.0000°`, `Squats = 0`, `Jumps = 0`.

### B. Controlled Synthetic Comparison *(Updated Engine, `seed=42`, `noise=0.004`, 332 frames, warmup 30 — NOT real MediaPipe data)*

| Filter | `p50 / p95 / p99 / max` (ms) | Throughput | Standing Knee Std (raw → filt) | Phase Lag | Peak Atten. | Squats (TP/FP/FN) | Jumps (TP/FP/FN, flight MAE, height MAE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `one_euro` | `0.1514 / 0.2248 / 0.2974 / 0.4260` | `6150.5 fps` | `2.487° → 1.1728°` (`-52.84%`) | **`0.0 ms`** | **`0.861°`** | `3/0/0` (`P=1.0, R=1.0`) | `2/0/0`, `99.0 ms`, `0.1002 m` |
| `moving_average` | `0.1317 / 0.1641 / 0.2290 / 0.3171` | `7472.4 fps` | `2.487° → 1.0931°` (`-56.05%`) | `66.0 ms` | `3.067°` | `3/0/0` (`P=1.0, R=1.0`) | `2/0/0`, `132.0 ms`, `0.1282 m` |

*Takeaway:* `OneEuroFilter` delivers comparable standing jitter reduction while cutting phase lag from `66.0 ms` (2 frames at 30 FPS) to `0.0 ms` (sub-frame) and cutting peak ROM attenuation by **`3.6×`** (`3.067° → 0.861°`).

---

## 18. Latency Analysis

- **Measured post-landmark Python latency:** `p99 = 0.2974 ms` (`OneEuroFilter`) — **`6.7×` under** the `2.0 ms p99` target and **`56×` under** the `16.67 ms` 60 FPS total budget.
- **Theoretical expectation (not measured here):** End-to-end CPU frame time will be dominated by local MediaPipe Pose Landmarker inference (tens of milliseconds on CPU), not post-landmark math. Therefore, porting the math core to C++17 (`cpp_core/`) is **low priority** relative to validating on real video.

---

## 19. Limitations & Future Improvements

- **Missing real-video validation:** Install `mediapipe`/`opencv-python`, download a local `.task` model, record a 15–25 s clip, and tune `DetectorThresholds` and `OneEuroFilter` against real jitter, clothing, and lighting.
- **Monocular pose limits:** Wrist deviations, shoulder/hip internal/external rotation, and ankle inversion/eversion cannot be observed reliably from BlazePose 33 alone (marked `"unavailable"` in ROM UI/API).
- **Multi-person & occlusion:** `mediapipe_video_runner` selects pose index `0`; dense backgrounds require persistent subject tracking (e.g., IoU/centroid association).
- **Flight-time quantization:** At 30 FPS (`~33 ms`/frame), single-frame takeoff/landing error shifts ballistic height by `~3–6 cm`; higher FPS (60+ FPS) or foot-contact models (`landmarks[29–32]`) would tighten jump-height MAE.
