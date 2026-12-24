# Bug Register — Zeuron Streaming CV Biomechanics Engine

All defects below were identified via full line-by-line inspection of the starter repository. Every reproduction marked **Verified** was executed directly against the unmodified repository using Python 3.10.12 (no repository files were edited).

Severity levels: **Critical** (crash, `10³–10⁶×` math error, core feature broken, or corrupted counts), **High** (incorrect results on real video, stuck state, or unbounded memory), **Medium** (edge-case fragility or convention mismatch), **Low** (optional C++ / tooling polish).

---

## Summary Table

| ID | Severity | Location | Short Title |
| --- | --- | --- | --- |
| BUG-001 | Critical | `biomechanics/kinematics.py :: estimate_jump_height_m` | `ms²` vs `s²` unit error (`10⁶×` too large) |
| BUG-002 | Critical | `biomechanics/kinematics.py :: compute_vertical_velocity` | `units/ms` vs `units/s` (`1000×` error), `dt <= 0` crash, sign convention |
| BUG-003 | Critical | `biomechanics/kinematics.py :: compute_angular_velocity` | `deg/ms` vs `deg/s` (`1000×` error), `dt <= 0` crash |
| BUG-004 | Critical | `biomechanics/angle_calculator.py :: compute_angle_2d` | Zero-vector crash & `acos` domain error (`math domain error`) |
| BUG-005 | Critical | `biomechanics/angle_calculator.py :: compute_angle_2d` / `compute_joint_angles` / `estimate_leg_extension` | Normalized `[0,1]` aspect-ratio distortion (`+31.28°` error at 16:9) & ignores 3D |
| BUG-006 | High | `biomechanics/angle_calculator.py :: compute_joint_angles` & `rep_jump_detector.py` | Undocumented included-angle vs clinical flexion-angle mismatch |
| BUG-007 | Medium | `biomechanics/angle_calculator.py :: normalize_angle_degrees` | Single `±360°` adjustment instead of modulo wrap |
| BUG-008 | Critical | `biomechanics/pose_processor.py :: map_landmarks_to_joints` | Unchecked indexing crashes on empty / short landmark lists |
| BUG-009 | High | `biomechanics/pose_processor.py :: average_confidence` / `get_hip_center` / `preprocess_frame` | No visibility/presence gating; drops `world_landmarks` & image dims; omits feet |
| BUG-010 | Critical | `biomechanics/smoothing.py :: MovingAverageFilter` | Ignores `dt`, `NaN` poisoning, `O(n)` `pop(0)`, `window_size <= 0` crash, high lag |
| BUG-011 | Critical | `biomechanics/rep_jump_detector.py :: DetectorThresholds` / `update` | Velocity threshold scale mismatch (`units/ms` vs `units/s`) & uncalibrated thresholds |
| BUG-012 | Critical | `biomechanics/rep_jump_detector.py :: update` | No hysteresis/debounce on squat angle → oscillation double-counting |
| BUG-013 | Critical | `biomechanics/rep_jump_detector.py :: update` | Uncoupled `in_air`/`in_squat`, `if`/`if` instead of `elif`, countermovement confusion |
| BUG-014 | High | `biomechanics/rep_jump_detector.py :: update` / class API | Stuck states (no timeout/cooldown), rejected airtime pollutes state, no `reset()` |
| BUG-015 | High | `biomechanics/pipeline.py :: PipelineManager.frame_buffer` / `get_recent_frames` | Unbounded `O(n)` memory growth & exposes mutable internal list |
| BUG-016 | Critical | `biomechanics/pipeline.py :: process_frame` | Duplicate/negative `dt` crashes or corrupts state; no `reset()` or invalid-frame handling |
| BUG-017 | High | `biomechanics/pipeline.py :: process_frame` | Differentiates raw position before smoothing; unguarded leg average; tight coupling |
| BUG-018 | Medium | `biomechanics/models.py :: Landmark.from_dict` / `PoseFrame.from_dict` | Crashes on JSON `null` visibility/presence; no finite/dimension validation |
| BUG-019 | High | `adapters/mediapipe_video_runner.py :: extract_frames_from_video` | Unimplemented stub (`NotImplementedError`) |
| BUG-020 | Medium | `adapters/mediapipe_video_runner.py :: mediapipe_result_to_pose_frame` | Conflates `None` visibility with `0.0`; no count/finiteness check; hardcoded person 0 |
| BUG-021 | Medium | `benchmarks/run_benchmark.py :: run_benchmark` / `_build_synthetic_sequence` | Static synthetic fallback; no `ground_truth.json`, accuracy, lag, or warmup metrics |
| BUG-022 | Low | `cpp_core/src/biomech_core.cpp` & `test_biomech_core.cpp` | `NaN` bypasses `denom <= 1e-12`, ambiguous `0.0` return, stub smoother, `assert()` |

---

## Detailed Defect Records

### BUG-001 — `ms²` vs `s²` unit error in jump height formula
- **File and function:** [biomechanics/kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py#L22-L24) — `estimate_jump_height_m(flight_time_ms)`
- **Root cause:** Applies $h = \frac{1}{8} g t^2$ with `flight_time_ms` in milliseconds directly instead of converting to seconds (`t_s = flight_time_ms / 1000.0`). Also omits checks for negative or non-finite input.
- **How to reproduce (Verified):** Call `estimate_jump_height_m(400.0)`.
- **Expected behaviour:** `0.125 * 9.81 * (0.4 ** 2) = 0.1962 m` (~19.6 cm).
- **Actual behaviour:** Returns **`196200.0 m`** (`1,000,000×` too large). Propagates into `landing` event metadata and `FrameMetrics.last_jump_height_m`.
- **Proposed minimal fix:** Return `0.0` (or raise/guard consistently) if `not math.isfinite(flight_time_ms) or flight_time_ms <= 0.0`; convert `t_s = flight_time_ms / 1000.0` and return `0.125 * GRAVITY_MPS2 * (t_s * t_s)`.
- **Regression test required:** Parametrized test for `0`, `-100`, `NaN`, `Inf`, `400 ms` (`≈0.1962 m`), and `600 ms` (`≈0.44145 m`).

### BUG-002 — Vertical velocity unit error (`1000×`), `dt <= 0` crash, and undocumented sign
- **File and function:** [biomechanics/kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py#L6-L11) — `compute_vertical_velocity(current_y, previous_y, delta_ms)`
- **Root cause:** Divides by `delta_ms` instead of `delta_ms / 1000.0`, lacks `delta_ms <= 0` and `isfinite` guards, and does not document that image-space `+y` points downward (making upward jumps negative).
- **How to reproduce (Verified):**
  1. `compute_vertical_velocity(0.5, 0.4, 100.0)`
  2. `compute_vertical_velocity(0.5, 0.5, 0.0)`
- **Expected behaviour:** `(1) 1.0` units/s (or `-1.0` if upward-positive convention is explicitly adopted and documented consistently with `RepJumpDetector`); `(2)` safe guard (`0.0` or explicit `ValueError`) without crashing.
- **Actual behaviour:** `(1)` returns **`0.001`** (`1000×` too small, units/ms); `(2)` crashes with **`ZeroDivisionError: float division by zero`**.
- **Proposed minimal fix:** Guard non-finite inputs and `delta_ms <= 0.0`; compute `delta_s = delta_ms / 1000.0`; standardize and document sign convention (`+` upward via `-(current_y - previous_y) / delta_s` in image space, updating `DetectorThresholds` accordingly).
- **Regression test required:** Unit conversion test (`+0.1` over `100 ms` → `±1.0 /s`), sign test (upward jump motion), `dt == 0`, `dt < 0`, `NaN`/`Inf` inputs.

### BUG-003 — Angular velocity unit error (`1000×`) and `dt <= 0` crash
- **File and function:** [biomechanics/kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py#L14-L19) — `compute_angular_velocity(current_angle_deg, previous_angle_deg, delta_ms)`
- **Root cause:** Divides by `delta_ms` instead of `delta_ms / 1000.0`; no `delta_ms <= 0` or `isfinite` guards.
- **How to reproduce (Verified):** `compute_angular_velocity(90.0, 0.0, 1000.0)` and `delta_ms=0.0`.
- **Expected behaviour:** `90.0 deg/s`; safe non-crashing handling when `delta_ms <= 0`.
- **Actual behaviour:** Returns **`0.09`** (`deg/ms`, `1000×` too small); crashes with `ZeroDivisionError` when `delta_ms == 0`.
- **Proposed minimal fix:** Validate finite inputs and `delta_ms > 0.0`, then divide `(current_angle_deg - previous_angle_deg) / (delta_ms / 1000.0)`.
- **Regression test required:** `90°` in `1000 ms` → `90.0 deg/s`, `45°` in `500 ms` → `90.0 deg/s`, `dt == 0`, `dt < 0`, `NaN` inputs.

### BUG-004 — Zero-length vector division and `acos` domain error
- **File and function:** [biomechanics/angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py#L30-L40) — `compute_angle_2d(point_a, point_b, point_c)`
- **Root cause:** Does not check `mag_ab * mag_cb == 0` (or tiny epsilon), does not clamp `cosine` to `[-1.0, 1.0]` before `math.acos`, and does not validate `math.isfinite`.
- **How to reproduce (Verified):**
  1. `compute_angle_2d(Landmark(0.5, 0.5), Landmark(0.5, 0.5), Landmark(0.6, 0.6))`
  2. `compute_angle_2d(Landmark(0.0, 0.0), Landmark(1e-16, 1e-16), Landmark(2e-16, 2e-16))`
     (`dot = -1.9999999999999998e-32`, `mag1 * mag2 = 1.9999999999999996e-32`, `cosine = -1.0000000000000002`)
- **Expected behaviour:** Returns `math.nan` (or documented invalid sentinel) for degenerate/non-finite inputs, and `180.0°` for collinear opposite vectors.
- **Actual behaviour:** `(1)` crashes with **`ZeroDivisionError: float division by zero`**; `(2)` crashes with **`ValueError: math domain error`**.
- **Proposed minimal fix:** Check `math.isfinite` on coordinates; use `math.hypot` for numerical stability; if `mag_ab <= 1e-9 or mag_cb <= 1e-9`, return `math.nan` (and let callers skip/mark invalid); clamp `cosine = max(-1.0, min(1.0, dot / (mag_ab * mag_cb)))`; remove unnecessary `normalize_angle_degrees` call on `acos` output.
- **Regression test required:** Coincident points, collinear `0°` and `180°` at scales `1e-16..1e6`, `NaN`/`Inf` coordinates.

### BUG-005 — Aspect-ratio distortion and missing 3D angle support
- **File and function:** [biomechanics/angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py#L30-L68) — `compute_angle_2d`, `compute_joint_angles`, `estimate_leg_extension`
- **Root cause:** Computes 2D Euclidean distance and dot products directly in normalized `[0, 1]` image space, where `x` spans `image_width` (e.g., `1280`) and `y` spans `image_height` (e.g., `720`). Ignores `z` and `world_landmarks` entirely. `estimate_leg_extension` also scales with camera distance.
- **How to reproduce (Verified):** True `90°` pixel-space angle on `1280×720`:
  `p_b=(0.5, 0.5)`, `p_a=(0.5+100/1280, 0.5+100/720)`, `p_c=(0.5+100/1280, 0.5-100/720)` passed to `compute_angle_2d`.
- **Expected behaviour:** `90.0°`.
- **Actual behaviour:** **`121.28°`** (`+31.28°` systematic error on 16:9 video!).
- **Proposed minimal fix:** Add `compute_angle_3d` for `world_landmarks` (preferred primary ROM source — isotropic meters, 3D, perspective-tolerant) and scale 2D fallback coordinates by `(image_width, image_height)`. Normalize `leg_extension` by torso length (or compute in 3D meters when `world_landmarks` are valid).
- **Regression test required:** True `90°` and `45°` pixel-space angles on `1280×720` and `1080×1920` return exact angles; 3D tilted-plane right angle using `world_landmarks` returns `90.0°`.

### BUG-006 — Clinical goniometry convention mismatch & misleading threshold name
- **File and function:** [biomechanics/angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py#L43-L62) & [biomechanics/rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py#L14)
- **Root cause:** `compute_joint_angles` returns the interior included angle (`180°` = straight limb, `90°` = bent `90°`, `50°` = deep squat `130°` flexion), whereas [goniometer_range.jpeg](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/goniometer_range.jpeg) and the squat-depth reference chart define clinical flexion (`0°` = straight limb, `135–150°` = deep squat). `DetectorThresholds.squat_flexion_deg = 120.0` is actually an **included** angle threshold (`180° - 120° = 60°` clinical flexion).
- **How to reproduce:** Compute standing straight knee (`hip=(0.5, 0.5)`, `knee=(0.5, 0.7)`, `ankle=(0.5, 0.9)`).
- **Expected behaviour:** Explicitly documented convention: either included angle (`180°` standing, with threshold clearly named e.g. `squat_enter_included_deg`) **or** clinical flexion (`0°` standing, `60°` quarter squat, `90°` half/parallel squat, `120–150°` deep squat).
- **Actual behaviour:** Standing straight leg outputs `180.0°` with zero documentation, and `test_smoke.py` only checks `90°` (invariant under `180° - θ`).
- **Proposed minimal fix:** Standardize one documented convention (keep `JointAngles` contract explicit, add helper `included_to_flexion_deg(theta) = max(0.0, min(180.0, 180.0 - theta))`), rename or document `DetectorThresholds` clearly, and record mapping table in `DESIGN_AND_EVAL.md`.
- **Regression test required:** Standing (`0°` flexion / `180°` included), quarter squat (`40–60°` flexion / `120–140°` included), parallel squat (`90–110°` flexion / `70–90°` included), deep squat (`120–150°` flexion / `30–60°` included).

### BUG-007 — `normalize_angle_degrees` fails beyond `[-360°, 720°]`
- **File and function:** [biomechanics/angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py#L22-L27) — `normalize_angle_degrees(angle)`
- **Root cause:** Uses a single `if angle < 0: +360` / `if angle > 360: -360` instead of modulo `% 360.0`.
- **How to reproduce (Verified):** Call `normalize_angle_degrees(725.0)` and `normalize_angle_degrees(-400.0)`.
- **Expected behaviour:** `5.0` and `320.0` (in `[0.0, 360.0)`). Also `360.0` should wrap to `0.0`.
- **Actual behaviour:** Returns **`365.0`** and **`-40.0`**.
- **Proposed minimal fix:** `return angle % 360.0` (after `math.isfinite` guard). Do not apply it to `acos` output in `[0°, 180°]`.
- **Regression test required:** Test `-400`, `-1`, `0`, `360`, `725`, `NaN`.

### BUG-008 — Unchecked landmark list indexing crashes on empty/short frames
- **File and function:** [biomechanics/pose_processor.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pose_processor.py#L34-L35) — `map_landmarks_to_joints(landmarks)`
- **Root cause:** Directly indexes `landmarks[idx]` up to index `28` with no length check, even though [input-schema.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/input-schema.md) specifies `landmarks = []` when no person is detected.
- **How to reproduce (Verified):** `preprocess_frame(PoseFrame(timestamp_ms=0, frame_id=0, landmarks=[]))`.
- **Expected behaviour:** Marks frame as tracking-invalid (`tracking_valid=False`, `confidence=0.0`, no crash) and propagates graceful degradation.
- **Actual behaviour:** Crashes with **`IndexError: list index out of range`**.
- **Proposed minimal fix:** Check `len(landmarks) >= 33` (or `>= max_required_idx + 1`) and return `ProcessedFrame` with `tracking_valid=False` / empty joints when missing.
- **Regression test required:** Empty list `[]`, partial list (length 10, 28), valid 33-landmark list.

### BUG-009 — No visibility/presence gating; drops `world_landmarks`, image dims, and foot joints
- **File and function:** [biomechanics/pose_processor.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pose_processor.py#L8-L63) — `MEDIAPIPE_JOINT_MAP`, `average_confidence`, `get_hip_center`, `preprocess_frame`
- **Root cause:**
  1. `average_confidence` averages `visibility` across all 13 joints indiscriminately (occluded ankle `0.05` is hidden inside a `~0.92` mean!) and ignores `presence`.
  2. `get_hip_center` averages both hips even if one is occluded or `NaN`.
  3. `preprocess_frame` discards `frame.world_landmarks`, `frame.image_width`, and `frame.image_height`.
  4. Omits MediaPipe indices `29–32` (`left/right_heel`, `left/right_foot_index`).
- **How to reproduce:** Pass a 33-landmark frame where `left_ankle` (`27`) has `visibility=0.05` and all others have `visibility=0.99`; `average_confidence` reports `0.9177` and angles still use the occluded ankle.
- **Expected behaviour:** Per-joint validity check using both `visibility` and `presence` thresholds (e.g., `>= 0.5`), finite-coordinate validation, lower-body confidence separate from overall confidence, and passthrough of `world_landmarks` + image dimensions.
- **Actual behaviour:** Occluded/unreliable joints silently corrupt angles, `hip_center`, and downstream state.
- **Proposed minimal fix:** Add `is_joint_valid(lm, min_visibility, min_presence)`, expose `world_joints` + `image_width`/`image_height` on `ProcessedFrame`, add `left_heel`/`right_heel`/`left_foot_index`/`right_foot_index`, compute hip center only from valid hip(s) (preferring both when valid), and flag `tracking_valid` for core lower-body chain.
- **Regression test required:** 5-frame ankle occlusion (`visibility=0.05`), single occluded hip fallback, `NaN` coordinate joint rejection, `world_landmarks` passthrough.

### BUG-010 — `MovingAverageFilter` ignores `dt`, poisons on `NaN`, is `O(n)`, crashes on `0`, and lags
- **File and function:** [biomechanics/smoothing.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/smoothing.py#L4-L19) — `MovingAverageFilter`
- **Root cause:**
  1. `del timestamp_ms` discards timestamps — cutoff frequency shifts whenever FPS changes or frames drop.
  2. No `math.isfinite` guard — one `NaN` poisons the next `window_size` outputs.
  3. `self._samples.pop(0)` is `O(n)` instead of `deque(maxlen=...)` `O(1)`.
  4. No validation for `window_size <= 0` (`ZeroDivisionError`).
  5. Fixed boxcar average adds `(N - 1)/2` frames of lag (~66.7 ms at 30 FPS for `N=5`) and attenuates rapid peaks.
- **How to reproduce (Verified):**
  - `NaN` poisoning (`window_size=3`): `update(100)→100.0`, `update(nan)→nan`, `update(100)→nan`, `update(100)→nan`, `update(100)→100.0`.
  - `MovingAverageFilter(window_size=0).update(10.0)` → **`ZeroDivisionError`**.
- **Expected behaviour:** `Smoother` protocol implemented with a timestamp-aware low-latency filter (e.g., **One-Euro Filter**) that rejects/holds past `NaN`/`Inf`, handles `dt <= 0`, runs in `O(1)` time & memory, and keeps `MovingAverageFilter` fixed (deque + guards) strictly as a baseline for benchmark comparison.
- **Actual behaviour:** Breaks under variable FPS, `NaN` spikes, and invalid window sizes; adds heavy lag on fast reps.
- **Proposed minimal fix:** Define a `Smoother` Protocol; fix `MovingAverageFilter` (`window_size >= 1`, `deque(maxlen=...)`, running sum, `NaN` skip); implement `OneEuroFilter` (adaptive cutoff: low `min_cutoff` at rest to kill jitter, higher `beta` during motion to limit phase lag) with `NaN` and `dt <= 0` handling.
- **Regression test required:** Constant signal invariance, step response & lag measurement, variable `dt` (15/30/60 FPS), `NaN`/`Inf` injection & recovery, `window_size <= 0` raises `ValueError`, bounded `O(1)` memory.

### BUG-011 — `DetectorThresholds` velocity scale mismatch (`1000×`) & uncalibrated defaults
- **File and function:** [biomechanics/rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py#L9-L14) — `DetectorThresholds`
- **Root cause:** `takeoff_velocity = -0.12` and `landing_velocity = 0.18` are compared against `compute_vertical_velocity` which currently outputs `units/ms`. Reaching `-0.12` units/ms requires moving **`120` screen-heights per second**! Even after fixing units to `units/s`, `-0.12` screen-heights/s is too sensitive and triggers on brisk standing up from a squat.
- **How to reproduce:** Run a realistic jump in `units/ms` (e.g., `hip_y` rising `0.15` in `250 ms` → `-0.0006` units/ms): never exceeds `-0.12`, so `jump_count == 0`. Conversely, in `units/s`, standing up `0.25` in `0.8 s` → `-0.31 /s`, triggering a false takeoff.
- **Expected behaviour:** Velocity thresholds in calibrated physical/normalized units per second (e.g., torso-length/s or leg-length/s), documented and tuned against real MediaPipe traces.
- **Actual behaviour:** Real jumps never trigger before fixing BUG-002; false takeoffs occur on squat ascents after fixing BUG-002 if thresholds stay `-0.12`/`0.18`.
- **Proposed minimal fix:** Calibrate thresholds in normalized `units/s` (ideally normalized by torso length) after fixing BUG-002, and combine velocity with ankle/hip height displacement relative to a calibrated standing baseline.
- **Regression test required:** Synthetic standing, slow/fast squat stand-up, and realistic jump (countermovement → takeoff → flight → landing) in `units/s`.

### BUG-012 — Squat threshold oscillation / double counting (no hysteresis or debounce)
- **File and function:** [biomechanics/rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py#L76-L94) — `RepJumpDetector.update`
- **Root cause:** Uses a single threshold (`squat_flexion_deg = 120.0`) for both entering (`< 120`) and exiting (`>= 120`) `in_squat`, with no minimum squat depth requirement and no minimum duration / debounce.
- **How to reproduce (Verified):** Feed knee angles `[121, 119, 120, 119, 120, 119, 120]` at `33 ms` steps.
- **Expected behaviour:** `0` squat reps (1° noise around threshold).
- **Actual behaviour:** Emits **`3` `squat_rep` events** (`duration_ms=33`, `min_knee_deg=119.0`).
- **Proposed minimal fix:** Add dual-threshold hysteresis (e.g., enter below `enter_deg` / exit above `exit_deg` with ≥10–15° gap, or clinical flexion enter `> 55°` / exit `< 35°`), minimum valid rep duration (e.g., `>= 400 ms`), minimum peak depth confirmation, and optional cooldown.
- **Regression test required:** Oscillation around entry threshold yields `0` reps; single slow/fast squat with ±3° noise yields exactly `1` rep; shallow knee bend below depth threshold yields `0` reps.

### BUG-013 — Uncoupled `in_air`/`in_squat` states & countermovement squat-vs-jump confusion
- **File and function:** [biomechanics/rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py#L44-L94) — `RepJumpDetector.update`
- **Root cause:**
  1. Uses two sequential `if` blocks (`if not self.in_air ...` then `if self.in_air ...`) instead of `elif` / explicit finite state machine.
  2. `in_air` and `in_squat` are completely independent booleans: a countermovement dip before a jump triggers `in_squat`, explosive push-off triggers `in_air`, and a tuck jump can trigger a fake `squat_rep`.
  3. Stand-up from a squat (upward velocity followed by deceleration) satisfies `takeoff` → `≥80 ms` → `landing`!
- **How to reproduce (Verified):** Feed `ts=100, v=-0.2` (triggers `takeoff`, `in_air=True`), then `ts=250, v=+0.2` (triggers `landing`, `jump_count=1`, `jump_height_m=27590.625` due to BUG-001). No check requires actual hip/ankle elevation above standing baseline or forbids concurrent squat.
- **Expected behaviour:** Explicit mutually-exclusive state machine (e.g., `STANDING`, `SQUATTING`, `TAKEOFF_CANDIDATE`/`AIRBORNE`, `LANDING_COOLDOWN`, `TRACKING_LOST`) preventing squat stand-ups and countermovement dips from registering as false jumps (and tuck jumps from registering as squats).
- **Actual behaviour:** Squat countermovement and stand-ups can double-trigger both squat and jump events.
- **Proposed minimal fix:** Implement an explicit `Enum` FSM with mutually-exclusive transitions (`if/elif`), ankle/hip elevation confirmation above standing baseline, leg-extension check during flight, and explicit `COUNTERMOVEMENT` / `AIRBORNE` gating.
- **Regression test required:** Countermovement jump sequence emits `0` squats + `1` jump; deep squat with brisk stand-up emits `1` squat + `0` jumps; tuck jump emits `0` squats + `1` jump.

### BUG-014 — Stuck states, missing timeout/cooldown, rejected airtime side effect, no `reset()`
- **File and function:** [biomechanics/rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py#L17-L74) — `RepJumpDetector`
- **Root cause:**
  1. No `max_airtime_ms` timeout (if tracking drops mid-jump or a false takeoff occurs, `in_air` remains `True` indefinitely).
  2. No `max_squat_duration_ms` / tracking-loss abort for `in_squat`.
  3. No post-landing cooldown/refractory period (landing rebound immediately triggers another takeoff).
  4. `self.last_landing_time_ms = timestamp_ms` executes even when `airtime_ms < min_airtime_ms`.
  5. No `reset()` method to start a new exercise session.
- **How to reproduce:** Trigger `takeoff` at `ts=100`, then send steady `vertical_velocity=0.0` for `5000 ms` — `in_air` stays `True` forever.
- **Expected behaviour:** State aborts cleanly after `max_airtime_ms` (e.g., `1200–1500 ms`), tracking loss resets transient state without emitting bogus events, landing enters a short cooldown, `last_landing_time_ms` updates only on valid landings, and `reset()` clears all counters/timers/state.
- **Actual behaviour:** Detector locks in `in_air=True` or `in_squat=True` permanently; no `reset()` exists.
- **Proposed minimal fix:** Add `max_airtime_ms`, `max_squat_duration_ms`, `landing_cooldown_ms`, `on_tracking_lost()`, and `reset()`.
- **Regression test required:** Mid-jump tracking loss recovers cleanly; `airtime > max_airtime_ms` aborts without incrementing `jump_count`; landing bounce within cooldown does not double-count; `reset()` restores exact initial state.

### BUG-015 — Unbounded `O(n)` memory growth & mutable buffer exposure
- **File and function:** [biomechanics/pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py#L21,L77,L80-L81) — `PipelineManager.frame_buffer`, `get_recent_frames()`
- **Root cause:** Uses an unbounded Python `list` (`self.frame_buffer.append(output)`) violating the `O(1)` bounded-memory streaming requirement in [architecture-and-lld.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/architecture-and-lld.md). `get_recent_frames()` returns the live internal list directly.
- **How to reproduce (Verified):** Process 500 frames; `len(pm.get_recent_frames()) == 500`. Over a 30-min 60 FPS session that retains 108,000 `PipelineOutput` objects.
- **Expected behaviour:** Fixed-capacity `collections.deque(maxlen=buffer_size)` (`O(1)` append, constant memory); `get_recent_frames()` returns an immutable snapshot (`list(...)` or `tuple(...)`).
- **Actual behaviour:** Memory grows linearly with session length; callers can mutate internal buffer state.
- **Proposed minimal fix:** Replace `self.frame_buffer` with `deque(maxlen=max_history)` (configurable, e.g., default `300`) and return a copy in `get_recent_frames()`.
- **Regression test required:** Process `2 * buffer_size + 50` frames, assert `len(get_recent_frames()) == buffer_size` and mutating the returned list does not affect internal buffer.

### BUG-016 — Crashes/corruption on `dt <= 0`, empty frames, missing `reset()` & tracking-loss flow
- **File and function:** [biomechanics/pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py#L23-L78) — `PipelineManager.process_frame`
- **Root cause:**
  1. Duplicate timestamp (`delta_ms == 0`) triggers `ZeroDivisionError` in `kinematics.py`.
  2. Negative `dt` (out-of-order frame) flips velocity sign and corrupts state.
  3. `self.previous_frame` and `self.previous_knee_angle` are unconditionally overwritten even when `delta_ms <= 0` or tracking is invalid.
  4. Hardcoded `delta_ms = 16.0` fallback assumes 60 FPS (dead on frame 0 today, fragile smell).
  5. No `reset()` method; crashes on empty `frame.landmarks`.
- **How to reproduce (Verified):**
  - Duplicate timestamp (`ts=100` then `ts=100`) → **`ZeroDivisionError`**.
  - Negative `dt` (`ts=200, hip_y=0.5` then `ts=100, hip_y=0.4`) → `vertical_velocity = +0.0005` (wrong sign!).
- **Expected behaviour:** Duplicate/backward timestamps are rejected/ignored safely without updating `previous_frame` or crashing; empty/low-confidence frames return a safe `PipelineOutput` with tracking-lost status and `NaN`/held metrics without corrupting filters or detector; `reset()` resets filters, detector, buffer, and previous state.
- **Actual behaviour:** Pipeline crashes or silently corrupts velocity and detector state.
- **Proposed minimal fix:** Add explicit `if delta_ms <= 0` guard (keep last valid state), handle `not processed.tracking_valid`, remove `16.0` magic number, add `reset()`.
- **Regression test required:** Duplicate timestamp, backward timestamp, 10 FPS drop (`dt=100 ms`), empty frame mid-sequence, `reset()` mid-rep.

### BUG-017 — Differentiating raw position before smoothing, unguarded knee average, coupling
- **File and function:** [biomechanics/pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py#L15-L55) — `PipelineManager.__init__`, `process_frame`
- **Root cause:**
  1. Computes `raw_velocity` from **unsmoothed** `hip_center.y` (amplifying jitter by `1/dt`), then smooths velocity after differentiation.
  2. Computes `raw_knee = (angles.left_knee + angles.right_knee) / 2.0` even if one leg is occluded or `NaN` — poisoning `smoothed_knee` and detector input.
  3. Hardcodes `MovingAverageFilter` and `RepJumpDetector` inside `__init__` with no protocols/DI, and includes no internal per-frame latency timing (`perf_counter_ns`).
- **How to reproduce:** Occlude `left_ankle` so `left_knee` is `NaN` while `right_knee` is valid `90°`: `(NaN + 90.0) / 2.0 = NaN`, poisoning the whole pipeline.
- **Expected behaviour:** Smooth position *before* (or alongside) differentiation; fall back to the valid side when only one leg is visible/finite (with reduced confidence) or mark tracking invalid when neither is valid; accept pluggable filter/detector interfaces and coordinate mode (`world_3d` vs `pixel_2d`); optionally record `elapsed_ns`.
- **Actual behaviour:** Noise amplified into velocity spikes; single occluded leg ruins bilateral knee angle; hard to swap filters for benchmarking.
- **Proposed minimal fix:** Smooth `hip_y` (or use `OneEuroFilter` on position + derivative smoothing); compute bilateral knee using valid-joint fallback; inject `Smoother` factory and `Detector` protocol.
- **Regression test required:** Single-leg occlusion preserves valid leg angle; high-frequency positional jitter does not produce velocity spikes.

### BUG-018 — `Landmark.from_dict` crashes on JSON `null` and lacks validation
- **File and function:** [biomechanics/models.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/models.py#L16-L46) — `Landmark.from_dict`, `PoseFrame.from_dict`
- **Root cause:** `data.get("visibility", 1.0)` returns `None` when the key exists with JSON value `null`; `float(None)` raises `TypeError`. Neither method checks for negative `image_width`/`image_height`.
- **How to reproduce:** `Landmark.from_dict({"x": 0.5, "y": 0.5, "visibility": None})`.
- **Expected behaviour:** Explicit handling of `None` (defaulting safely and consistently with adapter, e.g., `0.0` for missing visibility or validating explicitly) and non-negative image dimensions.
- **Actual behaviour:** Raises `TypeError: float() argument must be a string or a real number, not 'NoneType'`.
- **Proposed minimal fix:** Coalesce `None` explicitly before `float(...)` and validate `image_width > 0` / `image_height > 0` when scaling is used.
- **Regression test required:** JSON dict with `visibility: null`, `presence: null`, missing `z`, and invalid dimensions.

### BUG-019 — `extract_frames_from_video` is unimplemented
- **File and function:** [adapters/mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py#L66-L78) — `extract_frames_from_video`
- **Root cause:** Starter stub raises `NotImplementedError`. Also note `mediapipe` and `opencv-python` are not yet installed in this environment.
- **How to reproduce:** Run `python3 -m adapters.mediapipe_video_runner --video clip.mp4 --model pose_landmarker_lite.task`.
- **Expected behaviour:** Opens video via `cv2.VideoCapture`, converts BGR→RGB, runs local `PoseLandmarker` in `RunningMode.VIDEO` with strictly monotonic `timestamp_ms`, yields `PoseFrame` for every frame (including empty detections), closes resources cleanly.
- **Actual behaviour:** Raises **`NotImplementedError`**.
- **Proposed minimal fix:** Implement per [docs/mediapipe-setup.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/mediapipe-setup.md) using `mediapipe.tasks.python.vision.PoseLandmarker` and `cv2.VideoCapture`, ensuring strictly increasing `timestamp_ms` even if container timestamps repeat/jump.
- **Regression test required:** Unit test with mocked `VideoCapture` and `PoseLandmarker` verifying BGR→RGB, monotonic timestamps, empty detections, and resource cleanup; plus one local end-to-end smoke run once `mediapipe`/`opencv-python`/`.task` model are installed.

### BUG-020 — Adapter visibility coercion, missing checks, and person-0 selection
- **File and function:** [adapters/mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py#L17-L63) — `mediapipe_result_to_pose_frame`
- **Root cause:**
  1. `float(getattr(lm, "visibility", 1.0) or 0.0)` turns an explicit `None` into `0.0` (while a missing attribute defaults to `1.0`) — inconsistent with `models.py`.
  2. Does not validate `len(raw_landmarks) == 33` or `len(raw_world) == 33`.
  3. Does not handle non-finite floats or `result is None`.
  4. Always takes `result.pose_landmarks[0]` (multi-person identity-swap risk in crowded backgrounds).
- **How to reproduce (Verified):** Missing `visibility` attribute yields `1.0`, while `visibility=0.0` yields `0.0`, and `visibility=None` yields `0.0` silently.
- **Expected behaviour:** Consistent helper for optional float fields, safe handling of `result=None` / empty / partial lists, and documented single-person selection policy (e.g., highest-confidence or largest bbox if `num_poses > 1`, otherwise configured `num_poses=1`).
- **Actual behaviour:** Subtle inconsistency between missing attribute vs `None` and no validation of malformed detections.
- **Proposed minimal fix:** Add `_opt_float(obj, attr, default)` helper; handle `result is None` and partial arrays; validate `len == 33` before treating as complete.
- **Regression test required:** Test `None` result, empty `pose_landmarks`, missing `pose_world_landmarks`, `visibility=None`, `visibility=0.0`, partial (<33) landmarks.

### BUG-021 — Benchmark harness lacks ground-truth evaluation & uses flat synthetic fallback
- **File and function:** [benchmarks/run_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/run_benchmark.py#L25-L100) — `_build_synthetic_sequence`, `run_benchmark`
- **Root cause:** `_build_synthetic_sequence` emits 300 identical standing frames (0 squats, 0 jumps, 0 jitter). `run_benchmark` does not load `data/ground_truth.json`, does not compute Precision/Recall/Count Error, standing-window std dev, phase lag, or peak ROM attenuation, and skips warmup frames before timing latency.
- **How to reproduce (Verified):** Run `python3 -m benchmarks.run_benchmark` → outputs `Knee std = 0.0000`, `Squat count = 0`, `Jump count = 0`.
- **Expected behaviour:** Loads `data/recorded_session.jsonl` + `data/ground_truth.json`, runs warmup, compares raw vs. baseline `MovingAverageFilter` vs. chosen filter (e.g., `OneEuroFilter`), and prints P/R/Count Error, standing jitter (knee angle & hip velocity std dev), phase lag / peak ROM attenuation, and `p50/p95/p99` ms/frame.
- **Actual behaviour:** Reports only latency on a constant frame and total knee std (`0.0000`).
- **Proposed minimal fix:** Extend CLI with `--ground-truth` and `--filter` comparison modes; compute timestamp-window matching for squats & jumps, messy-window false-positive count, standing jitter, cross-correlation phase lag & peak attenuation, and warmed-up latency percentiles.
- **Regression test required:** Unit tests for metric helpers (`precision_recall`, `standing_jitter`, `estimate_phase_lag_ms`, `percentile`).

### BUG-022 — Optional C++ core gaps (`NaN` bypass, ambiguous `0.0`, stub smoother, `assert()`)
- **File and function:** [cpp_core/src/biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/src/biomech_core.cpp#L12-L31) & [cpp_core/tests/test_biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/tests/test_biomech_core.cpp#L7-L27)
- **Root cause:**
  1. In IEEE-754, `NaN <= 1e-12` is `false`, so `NaN` inputs bypass the guard and return `NaN` silently.
  2. Returns `0.0` for zero-length vectors, indistinguishable from a true `0°` acute angle.
  3. `StreamingSmoother` has no concrete implementation; no kinematics or detector exist.
  4. `test_biomech_core.cpp` uses `<cassert>` (`assert(...)`), which is stripped out in Release builds (`-DNDEBUG`).
- **How to reproduce:** Pass `Vec3{NaN, 0, 0}` to `compute_angle_deg`, or compile `test_biomech_core.cpp` with `-DNDEBUG`.
- **Expected behaviour:** Explicit `std::isfinite` check, unambiguous invalid value (`NaN` or `std::optional<double>`), concrete `OneEuroFilter` if C++ track is pursued, and assertions that stay active in Release builds.
- **Actual behaviour:** Only safe for finite non-degenerate/degenerate `double` values in Debug builds.
- **Proposed minimal fix:** **Deferred (optional C++ track).** Only fix if pursuing the C++ bonus after Python passes all tests and real-trace benchmarks.
- **Regression test required:** C++ test covering `NaN`/`Inf`, degenerate vectors, `0°`/`180°` collinear vectors, and non-`assert` checks.
