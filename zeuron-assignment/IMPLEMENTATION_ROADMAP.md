# Prioritized Implementation Roadmap — Zeuron Streaming CV Biomechanics

Prioritized strictly against the evaluation rubric in [assessments/assignment.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/assessments/assignment.md):

| Rubric Area | Weight | Primary Roadmap Phases |
| --- | --- | --- |
| **Testing Rigor & Fault Injection** | **30%** | Phase 5 (plus test-first failing tests in Phases 1–4) |
| **Debugging & Root Cause Depth** | **25%** | Phase 1 (math/coords/gating) & Phase 3 (state machine) |
| **Signal Processing & Benchmark Quality** | **25%** | Phase 2 (One-Euro filter), Phase 4 (MediaPipe trace), Phase 6 (benchmark) |
| **LLD, Streaming & Code Clarity** | **20%** | Phase 3 (`O(1)` buffer, protocols, `reset()`), Phase 7 (`DESIGN_AND_EVAL.md` + UML) |
| *Optional Bonus* | *Bonus* | Phase 8 (`cpp_core/` C++17 hot path — only after Phases 1–7) |

**Constraint Check:** All inference remains 100% local (local `.task` model, zero cloud APIs). Existing package layout and public dataclass contracts (`PoseFrame`, `Landmark`, `JointAngles`, `FrameMetrics`, `BiomechEvent`, `PipelineOutput`, `PipelineManager`) are preserved.

---

## Phase 1 — Mathematical, Unit & Coordinate Correctness *(Fixes BUG-001 to BUG-009, BUG-018)*
**Goal:** Eliminate every crash and `10³–10⁶×` numerical error before touching filtering or state logic.
1. **`biomechanics/kinematics.py`**
   - Convert `delta_ms → delta_s = delta_ms / 1000.0` in `compute_vertical_velocity` and `compute_angular_velocity` (BUG-002, BUG-003).
   - Convert `flight_time_ms → t_s = flight_time_ms / 1000.0` in `estimate_jump_height_m` (BUG-001).
   - Guard `delta_ms <= 0`, `flight_time_ms <= 0`, and non-finite inputs.
   - Lock down and document vertical-velocity sign convention (`+` upward in image space by negating `Δy`, matching intuition and clinical physics).
2. **`biomechanics/angle_calculator.py`**
   - Add `compute_angle_3d` (for `world_landmarks`) and aspect-ratio-corrected `compute_angle_2d` (scaling `(x, y)` by `(image_width, image_height)`).
   - Guard `isfinite`, use `math.hypot`, return `math.nan` on degenerate vectors (`mag <= 1e-9`), clamp cosine to `[-1.0, 1.0]` (BUG-004, BUG-005).
   - Fix `normalize_angle_degrees` to use `% 360.0` (BUG-007).
   - Document included vs. clinical flexion convention explicitly and provide `included_to_flexion_deg(theta) = clamp(180.0 - theta, 0.0, 180.0)` (BUG-006).
   - Normalize `estimate_leg_extension` by torso length (2D fallback) or compute in 3D meters (`world_landmarks`).
3. **`biomechanics/models.py` & `biomechanics/pose_processor.py`**
   - Safely handle JSON `null` in `Landmark.from_dict` and validate positive image dims (BUG-018).
   - Check landmark list length before indexing (BUG-008).
   - Add `left_heel`/`right_heel`/`left_foot_index`/`right_foot_index` (`29–32`), propagate `world_landmarks` + `image_width`/`image_height`, add per-joint visibility & presence gating, compute lower-body confidence separately, and build `hip_center` only from valid hip(s) (BUG-009).
- **Verify:** Write failing unit tests first for every bug above, apply minimal fixes, confirm green.

---

## Phase 2 — Timestamp-Aware Low-Latency Signal Processing *(Fixes BUG-010)*
**Goal:** Replace naive frame-rate-dependent boxcar smoothing with a responsive, `NaN`-safe filter and preserve a fixed baseline for apples-to-apples benchmarking.
1. Define a clean `Smoother` `Protocol` (`update(value: float, timestamp_ms: int) -> float`, `reset() -> None`).
2. Fix `MovingAverageFilter`: validate `window_size >= 1`, switch to `collections.deque(maxlen=...)` with running sum (`O(1)`), reject/skip non-finite values.
3. Implement `OneEuroFilter` (`min_cutoff`, `beta`, `d_cutoff`):
   - Strictly timestamp-driven (`dt_s = (timestamp_ms - prev_ts) / 1000.0`).
   - Ignores/holds state safely on `NaN`/`Inf` and `dt <= 0` (no poisoning).
   - Low `min_cutoff` kills static standing jitter; `beta` raises cutoff during fast squats/jumps to keep lag low.
   - Optional 3-sample median spike guard (evaluate on real trace before enabling globally).
- **Verify:** Unit tests covering constant signal, step response, variable `dt` (15/30/60 FPS), `NaN` injection/recovery, and `O(1)` memory.

---

## Phase 3 — Stateful FSM & Streaming Pipeline Refactor *(Fixes BUG-011 to BUG-017)*
**Goal:** Make `RepJumpDetector` and `PipelineManager` immune to jitter, countermovement confusion, tracking loss, and long-session memory growth.
1. **`biomechanics/rep_jump_detector.py`**
   - Replace independent booleans with explicit `DetectorState` `Enum`: `STANDING`, `SQUATTING`, `AIRBORNE`, `LANDING_COOLDOWN`, `TRACKING_LOST`.
   - Use mutually-exclusive `if/elif` transitions.
   - Add squat hysteresis (separate enter/exit angle thresholds aligned with clinical squat-depth chart: e.g., enter `> 55°` flexion / exit `< 35°` flexion, or equivalent included angles), minimum depth, and minimum duration (`>= 400 ms`).
   - Calibrate vertical velocity thresholds in `units/s` (normalized by torso/leg length) and require hip/ankle displacement confirmation above standing baseline + leg extension so squat stand-ups and countermovement dips do not trigger false jumps.
   - Add `max_airtime_ms` timeout, `max_squat_duration_ms` timeout, `landing_cooldown_ms`, fix `last_landing_time_ms` update, add `on_tracking_lost()`, and add `reset()`.
2. **`biomechanics/pipeline.py`**
   - Inject `Smoother` factory, `RepJumpDetector`, and `coord_mode` (`"world_3d"` default with `"pixel_2d"` fallback for ROM; normalized torso-scaled image space for jump displacement — since `world_landmarks` are hip-centered!).
   - Smooth `hip_y` *before* differentiating for vertical velocity.
   - Use valid-leg fallback when only one knee is reliable; handle `not tracking_valid` gracefully without corrupting filter or detector state.
   - Guard `delta_ms <= 0` without overwriting `previous_frame` / `previous_knee_angle`.
   - Replace unbounded `frame_buffer` list with `deque(maxlen=max_history)`; return immutable copy from `get_recent_frames()`.
   - Add `reset()` and lightweight per-frame `perf_counter_ns` timing hook.
- **Verify:** State-machine tests for squat vs. jump separation, hysteresis oscillation, mid-jump tracking loss, `reset()`, `dt <= 0`, and bounded buffer capacity.

---

## Phase 4 — Local MediaPipe Adapter & Real Recorded Trace *(Fixes BUG-019, BUG-020)*
**Goal:** Replace synthetic-only validation with real noisy MediaPipe video data.
1. **Environment setup (local only):** Install `mediapipe` and `opencv-python` from `requirements.txt` and download the local `pose_landmarker_lite.task` (or `full`) model into `models/` (gitignored).
2. **Complete `adapters/mediapipe_video_runner.py`:**
   - Implement `_opt_float` helper and validation in `mediapipe_result_to_pose_frame` (BUG-020).
   - Implement `extract_frames_from_video` with `cv2.VideoCapture` + `PoseLandmarker` in `RunningMode.VIDEO`, BGR→RGB conversion, strictly monotonic `timestamp_ms`, empty-detection preservation, and proper cleanup (BUG-019).
3. **Record 15–25s local test video** (kept out of Git):
   - 0–3s standing still
   - 4–5 controlled squats (varying speed/depth)
   - 2–3 vertical jumps (with natural countermovement dip)
   - ≥1 messy condition (brief ankle occlusion, 30° angle, or stepping out of frame)
4. Export `data/recorded_session.jsonl` and manually annotate `data/ground_truth.json` (standing window, squat rep windows, jump takeoff/landing timestamps, messy window).

---

## Phase 5 — Comprehensive Testing & Fault Injection *(30% Rubric Weight)*
**Goal:** Zero flaky assertions, white-box proof of every bug fix, and realistic CV fault simulation.
1. **`tests/test_angle_calculator.py`:** Right/acute/obtuse/straight/collinear at extreme scales, 16:9 & 9:16 pixel scaling, 3D tilted plane, `NaN`/`Inf`, degenerate vectors, clinical flexion mapping, `normalize_angle_degrees`.
2. **`tests/test_pose_processor.py`:** Empty/short frames, visibility & presence gating, single-hip occlusion, `world_landmarks` passthrough, foot landmark mapping.
3. **`tests/test_smoothing.py`:** Constant signal, step response, variable `dt`, `NaN`/`Inf` recovery, `window_size <= 0`, `O(1)` memory, MovingAverage vs One-Euro lag comparison.
4. **`tests/test_kinematics.py`:** Exact SI unit conversions (`units/s`, `deg/s`, `m`), sign convention, `dt == 0`, `dt < 0`, `flight_time <= 0`, `NaN`/`Inf`.
5. **`tests/test_rep_jump_detector.py`:** Standing jitter, 1° threshold oscillation, shallow bend rejection, slow/fast squat, countermovement jump, brisk squat stand-up (no false jump), tuck jump (no false squat), landing cooldown, `max_airtime_ms` abort, mid-jump tracking loss, `reset()`.
6. **`tests/test_pipeline_and_faults.py`:** Replay realistic/recorded trace with injected faults:
   - 5-frame ankle occlusion (`visibility=0.05`)
   - Single-frame outlier spike
   - 10 FPS frame drop (`dt=100 ms`)
   - Duplicate & backward timestamps
   - Complete empty-detection burst (person leaving frame)
   - Bounded buffer check (`> 2 × maxlen`)
7. **`tests/test_adapter.py`:** Mocked `cv2`/`PoseLandmarker` extraction, monotonic timestamps, `result=None`, empty `pose_landmarks`, `visibility=None` vs `0.0`, JSONL round-trip, `Landmark.from_dict` with JSON `null`.

---

## Phase 6 — Reproducible Evaluation Benchmark *(Fixes BUG-021; 25% Rubric Weight)*
**Goal:** Quantify real-trace accuracy, jitter-vs-lag tradeoff, and latency percentiles.
1. Extend `benchmarks/run_benchmark.py` with `--trace`, `--ground-truth`, and filter comparison (`raw` vs `MovingAverageFilter` vs `OneEuroFilter`).
2. Add warmup iterations before collecting `perf_counter_ns` latencies (`p50`, `p95`, `p99` ms/frame; verify `< 2.0 ms p99`).
3. Report:
   - Squat & jump **Precision / Recall / Count Error** and messy-window **false events**
   - **Standing knee angle std dev** & **hip velocity std dev**
   - **Estimated phase lag (ms)** and **peak ROM attenuation (deg)** vs. raw signal
   - Jump height plausibility check (meters, compared against video/physics)
4. Tune `OneEuroFilter` (`min_cutoff`, `beta`) and `DetectorThresholds` using measured numbers — never guess.

---

## Phase 7 — Engineering Write-Up & UML (`DESIGN_AND_EVAL.md`) *(20% Rubric Weight)*
**Goal:** Concise (~1–2 page) evidence-backed submission document matching the final code exactly.
- Root-cause summary referencing `BUG_REGISTER.md` + failing-then-passing test evidence.
- Coordinate-space & physics rationale (`world_landmarks` for 3D ROM vs. torso-scaled normalized image `landmarks` for vertical jump height; clinical goniometry mapping).
- Filter choice + parameter justification + measured jitter-vs-lag table.
- **2–3 concrete trace windows** (`frame_id` / `timestamp_ms`) from `data/recorded_session.jsonl` (noisy standing, countermovement jump, occluded/messy window) showing raw vs. fixed outputs.
- **Mermaid Class/Component UML** matching actual refactored modules/protocols.
- **Mermaid State-Machine UML** matching `RepJumpDetector` states, guards, hysteresis, cooldowns, and tracking-loss transitions.
- Real `p50/p95/p99` latency results & known limitations (severe occlusion, loose clothing, multi-person scenes, camera-angle extremes).

---

## Phase 8 — Optional C++17 Hot Path *(Fixes BUG-022; Defer Until Phases 1–7 Pass)*
**Only pursue if time remains after full Python verification.**
- Install `cmake` (or build directly with `g++ -std=c++17`).
- Fix `std::isfinite` guard and non-`assert` checks in `cpp_core/`.
- Implement `OneEuroFilter` subclass of `StreamingSmoother` + `RepJumpDetector` in C++17.
- Expose via `ctypes` or `pybind11` (or CLI reading `.jsonl`) and compare Python vs. C++ `p50/p95/p99` in `run_benchmark.py`, explicitly noting that MediaPipe inference dominates end-to-end frame time.
