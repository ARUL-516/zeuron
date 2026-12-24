# Complete Repository Audit Report — Zeuron Streaming CV Biomechanics

**Scope:** Read-only audit of all 28 files in `zeuron-assignment/`, both supplied clinical reference images, baseline test suite, baseline benchmark, and optional C++17 core. No existing repository files were modified.

---

## 1. Executive Summary

The starter repository in [zeuron-assignment](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment) is a clean, small Python 3.10+ scaffold whose 3 smoke tests pass (`0.08s`), **but the core biomechanics pipeline is mathematically and structurally broken for real streaming MediaPipe input**. The most critical defects are:

1. **Order-of-magnitude unit errors** in [kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py): velocities are `1000×` too small (`units/ms` and `deg/ms` instead of `/s`), and jump height is **`1,000,000×` too large** (`400 ms` flight time returns **`196,200.0 m`** instead of **`0.1962 m`**).
2. **Coordinate-frame & goniometry errors** in [angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py): computing 2D angles directly on normalized `[0, 1]` coordinates distorts a true `90°` angle on a `1280×720` frame to **`121.28°`** (`+31.28°` error). Angles also use **included-angle** semantics (`180°` = straight leg) while the clinical reference charts use **flexion** semantics (`0°` = straight leg), creating a naming mismatch with `DetectorThresholds.squat_flexion_deg`.
3. **Uncaught crashes & numerical fragility**: empty landmarks (`IndexError`), zero-length vectors (`ZeroDivisionError`), floating-point `acos` overshoot (`ValueError: math domain error` reproduced at `s=1e-16`), `dt == 0` (`ZeroDivisionError`), `window_size <= 0` (`ZeroDivisionError`), and `NaN` poisoning across `MovingAverageFilter`.
4. **State-machine & streaming defects**: threshold unit mismatch (`-0.12` units/ms requires 120 frame-heights/sec!), no hysteresis/debounce (1° jitter yields 3 fake squat reps), uncoupled `in_air`/`in_squat` states allowing countermovement squat-vs-jump confusion, no airtime timeout / cooldown / `reset()`, and unbounded `O(n)` `frame_buffer` growth.
5. **Unimplemented evaluation path**: [mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py) raises `NotImplementedError` in `extract_frames_from_video`, and [run_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/run_benchmark.py) falls back to a noise-free flat standing sequence with no `ground_truth.json` scoring.

The optional C++17 core ([cpp_core/](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core)) compiles cleanly and its `compute_angle_deg` is safer than Python's 2D implementation, **but Python is already `~28×` faster than the `2.0 ms p99` post-landmark budget** on synthetic data (`p99 = 0.0714 ms`). C++ should remain strictly deferred until Python is correct and benchmarked on a real recorded MediaPipe trace.

---

## 2. Repository Inventory (All 28 Files Inspected)

| Group | Files | Audit Status |
| --- | --- | --- |
| Docs & Spec | [README.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/README.md), [assignment.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/assessments/assignment.md), [architecture-and-lld.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/architecture-and-lld.md), [input-schema.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/input-schema.md), [mediapipe-setup.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/mediapipe-setup.md), [goniometer_range.jpeg](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/goniometer_range.jpeg) | Read completely |
| Config | [pyproject.toml](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/pyproject.toml), [requirements.txt](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/requirements.txt), [.gitignore](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/.gitignore) | Read completely |
| Core Engine | [biomechanics/\_\_init\_\_.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/__init__.py), [models.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/models.py), [pose_processor.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pose_processor.py), [smoothing.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/smoothing.py), [angle_calculator.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/angle_calculator.py), [kinematics.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/kinematics.py), [rep_jump_detector.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/rep_jump_detector.py), [pipeline.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/biomechanics/pipeline.py) | Read completely |
| Adapters | [adapters/\_\_init\_\_.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/__init__.py), [mediapipe_video_runner.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/adapters/mediapipe_video_runner.py) | Read completely |
| Benchmarks | [benchmarks/\_\_init\_\_.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/__init__.py), [run_benchmark.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/benchmarks/run_benchmark.py) | Read completely |
| Tests | [tests/README.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/README.md), [tests/test_smoke.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/test_smoke.py), [tests/helpers/sample_frames.py](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/tests/helpers/sample_frames.py) | Read completely |
| Optional C++ | [CMakeLists.txt](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/CMakeLists.txt), [biomech_core.hpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/include/biomech_core.hpp), [biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/src/biomech_core.cpp), [test_biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/tests/test_biomech_core.cpp) | Read completely & compiled with `g++` |

---

## 3. Baseline Execution Results (Actual, Unmodified Repo)

### Environment
- **Python:** `3.10.12` (Linux x86_64)
- **Installed packages:** `numpy` (True), `pytest` `9.1.1` (True), `mediapipe` (**False**), `opencv-python` / `cv2` (**False**), `pytest-cov` (**False**), `pybind11` (**False**)
- **C++ toolchain:** `g++ 11.4.0` (installed), `cmake` (**not installed**)

### Pytest Baseline (`pytest -v`)
```text
collected 3 items

tests/test_smoke.py::SmokeTests::test_compute_angle_2d_right_angle PASSED [ 33%]
tests/test_smoke.py::SmokeTests::test_mediapipe_result_adapter_maps_landmarks PASSED [ 66%]
tests/test_smoke.py::SmokeTests::test_pipeline_produces_output_on_clean_frame PASSED [100%]

============================== 3 passed in 0.08s ===============================
```
*Note:* None of the 3 smoke tests exercise `previous_frame is not None`, `world_landmarks`, empty detections, `dt <= 0`, non-90° angles (where included vs. flexion conventions diverge), occlusion, or state transitions.

### Benchmark Baseline (`python3 -m benchmarks.run_benchmark`)
```text
Benchmark source : synthetic_fallback (record your video trace for real eval)
Frames processed : 300
Latency p50 (ms) : 0.0301
Latency p95 (ms) : 0.0412
Latency p99 (ms) : 0.0714
Knee std (deg)   : 0.0000
Squat count      : 0
Jump count       : 0
```
*Note:* Because `data/recorded_session.jsonl` does not exist yet, this ran on the flat static synthetic fallback. It confirms raw Python compute headroom only — **not** real MediaPipe accuracy, jitter, or inference latency.

### Optional C++ Core Smoke Test
Compiled directly with `g++ -std=c++17 -Wall -Wextra -Wpedantic` (no `cmake` installed; binary written to `/tmp` and removed afterward):
```text
cpp_core smoke test passed
```
Zero compiler warnings or errors.

---

## 4. Inspection of Clinical Reference Images

### Image 1: Goniometry Normal Range of Motion ([goniometer_range.jpeg](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/docs/goniometer_range.jpeg), matches uploaded image 1)

| Joint | Movement | Normal ROM | Goniometer Placement |
| --- | --- | --- | --- |
| Shoulder | Flexion / Extension / Abduction / Adduction / Ext. Rot / Int. Rot | `0–180°` / `0–60°` / `0–180°` / `0–45°` / `0–90°` / `0–70°` | Axis: greater tubercle; stationary arm: mid-axillary line |
| Elbow | Flexion / Extension | `0–150°` / `150–0°` | Axis: lateral epicondyle; stationary arm: parallel to humerus |
| Wrist | Flexion / Extension / Radial dev. / Ulnar dev. | `0–80°` / `0–70°` / `0–20°` / `0–30°` | Axis: radial styloid process; stationary arm: along forearm |
| Hip | Flexion / Extension / Abduction / Adduction / Int. Rot / Ext. Rot | `0–120°` / `0–30°` / `0–45°` / `0–30°` / `0–40°` / `0–45°` | Axis: greater trochanter; stationary arm: mid-axillary line |
| Knee | Flexion / Extension | `0–135°` / `135–0°` | Axis: lateral epicondyle; stationary arm: parallel to fibula |
| Ankle | Dorsiflexion / Plantarflexion / Inversion / Eversion | `0–20°` / `0–50°` / `0–30°` / `0–20°` | Axis: lateral malleolus; stationary arm: lateral aspect of leg |

### Image 2: Physiotherapy Squat Depth Reference (uploaded image 2)

| Squat Depth | Hip Flexion | Knee Flexion | Equivalent Included Angle (`180° − flexion`) |
| --- | --- | --- | --- |
| Quarter squat | `40–60°` | `40–60°` | `120–140°` |
| Half squat | `70–90°` | `70–90°` | `90–110°` |
| Parallel squat (thighs parallel to floor) | `90–100°` | `90–110°` | `70–90°` (knee), `80–90°` (hip) |
| Deep / full squat | `110–130°` | `120–150°` | `30–60°` (knee), `50–70°` (hip) |

### Key Goniometry Takeaway
Both reference images define **anatomical neutral (fully extended straight limb) as `0°` flexion**, increasing with flexion. By contrast, `angle_calculator.py` computes the **interior included angle** `∠ABC` (`180°` = straight limb, decreasing with flexion). Because `test_smoke.py` only tests `90°` — the single angle where `θ == 180° − θ` — the convention difference is completely hidden by existing tests.

Moreover, `DetectorThresholds.squat_flexion_deg = 120.0` checks `knee_angle_deg < 120.0`: that corresponds to `60°` clinical knee flexion (the upper bound of a **quarter squat**), which is reasonable as a squat entry boundary **if and only if** angle units are explicitly documented and kept consistent across `JointAngles`, `RepJumpDetector`, and `DESIGN_AND_EVAL.md`.

*Note on ROM scope:* `JointAngles` models 6 angles (`left/right_knee`, `left/right_elbow`, `left/right_hip`). Shoulder, wrist, and ankle angles are shown in the reference chart but not present in `JointAngles` — adding them is not required to fix the existing contract, though documenting landmarks `29–32` (heel/foot_index) is useful if ankle ROM or foot-contact jump detection is added later.

---

## 5. End-to-End Data Flow Analysis

```text
MediaPipe PoseLandmarker (VIDEO mode) [NOT IMPLEMENTED: raises NotImplementedError]
  ├─ pose_landmarks[0]       (33 pts, normalized [0..1], +y down, z ≈ x-scale rel. hip midpoint)
  └─ pose_world_landmarks[0] (33 pts, meters, origin fixed at hip midpoint!)
        │
        ▼
adapters/mediapipe_video_runner.py :: mediapipe_result_to_pose_frame()
  • Converts `None` visibility/presence to `0.0` (inconsistent with models.py default 1.0)
  • No length==33 or finiteness checks; always picks person index 0
        │
        ▼
biomechanics/pose_processor.py :: preprocess_frame()
  • Drops `world_landmarks`, `image_width`, `image_height` completely
  • Maps 13 joints (no bounds check -> IndexError on empty list)
  • Averages `visibility` over all 13 joints; ignores `presence`; NO visibility gating
  • Computes `hip_center` as mean of left/right hip even if occluded/NaN
        │
        ▼
biomechanics/angle_calculator.py :: compute_joint_angles(), estimate_leg_extension()
  • 2D included angle directly on normalized (x, y) -> 16:9 aspect-ratio distortion!
  • No zero-length guard, no acos clamp [-1, 1], no isfinite check
  • `leg_extension` is distance-to-camera & aspect-ratio dependent
        │
        ▼
biomechanics/pipeline.py :: PipelineManager.process_frame()
  • Averages raw left_knee & right_knee unconditionally (single bad leg poisons both)
  • Smooths knee angle via naive MovingAverageFilter (ignores dt, NaN poisons window, O(n) pop(0))
  • Differentiates RAW hip_center.y / delta_ms (1000x unit bug + noise amplification!)
  • Differentiates smoothed_knee / delta_ms (1000x unit bug)
  • Smooths raw velocity after differentiation
        │
        ▼
biomechanics/rep_jump_detector.py :: RepJumpDetector.update()
  • Compares velocity (units/ms) vs threshold (-0.12, +0.18) -> broken by 1000x
  • Uses `if`/`if` (not `elif`), no hysteresis/debounce, no cooldown, no max airtime
  • `in_air` and `in_squat` run independently (countermovement squat <-> jump confusion)
  • `estimate_jump_height_m(airtime_ms)` uses ms^2 -> 10^6x unit error
  • Missing `reset()` and tracking-loss handling
        │
        ▼
PipelineOutput appended to unbounded `self.frame_buffer` (O(n) memory leak)
```

### Critical Coordinate-Space Architecture Insight
- **`world_landmarks` (meters, hip-centered)** are the right space for **joint angles (ROM)** because they are 3D (perspective-tolerant), isotropic (no aspect-ratio distortion), and scale-invariant.
- **HOWEVER**, because `world_landmarks` fix their origin at the hip midpoint (`(0, 0, 0)`), they **cannot** be used to measure vertical jump displacement of the hip!
- For **vertical jump motion**, you must use **image-space `landmarks`** (normalized by torso length or leg length to compensate for camera distance, or tracked against an ankle/ground baseline) — or compute a hybrid metric combining hip `y` in normalized space with ankle/knee extension and foot-height dynamics.

---

## 6. Mandatory vs. Optional Requirements

Derived directly from [assessments/assignment.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/assessments/assignment.md) and [README.md](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/README.md):

| Requirement | Status | Source / Notes |
| --- | --- | --- |
| Complete `adapters/mediapipe_video_runner.py` (`VIDEO` mode, local `.task` model) | **Mandatory** | Section 1 & MediaPipe guide (no external APIs allowed) |
| Record 15–25s local video (standing, 4–5 squats, 2–3 jumps, ≥1 messy condition) | **Mandatory** | Export `data/recorded_session.jsonl` + `data/ground_truth.json`; do **not** commit `.mp4`/`.task` |
| Debug & fix core engine (`pose_processor`, `angle_calculator`, `kinematics`, `rep_jump_detector`, `pipeline`) | **Mandatory** | Section 2; preserve existing package structure & public contracts |
| Timestamp-aware, low-latency, `NaN`-safe smoothing filter (e.g., One-Euro / EMA / Kalman) | **Mandatory** | Section 3; quantify jitter vs. lag tradeoff on real trace |
| Bounded `O(1)` ring buffer, pluggable protocols, `reset()`, tracking-loss recovery, latency timing | **Mandatory** | Section 4 (LLD & Streaming) |
| `DESIGN_AND_EVAL.md` (~1–2 pages) with Class/Component UML + `RepJumpDetector` State-Machine UML | **Mandatory** | Section 4 & Deliverables (plus trace-grounded `frame_id`/`timestamp_ms` windows) |
| White-box unit tests + adversarial/fault-injection tests (`pytest`) | **Mandatory** | Section 5 (30% rubric weight!) |
| Evaluation benchmark in `benchmarks/run_benchmark.py` with `ground_truth.json` (P/R/count error, jitter, lag, `p50/p95/p99`) | **Mandatory** | Section 5 (25% rubric weight!) |
| C++17 hot-path port in `cpp_core/` + CTest + Python vs. C++ benchmark | **Optional (Bonus)** | Section 6; "rock-solid Python scores full marks" |
| Extra joints beyond `JointAngles` (wrist, full 6-DoF shoulder, ankle inversion/eversion) | **Optional / Out of scope** | Shown on clinical chart; do not alter `JointAngles` unexpectedly |

---

## 7. Optional C++17 Track Assessment (`cpp_core/`)

**Files reviewed:** [CMakeLists.txt](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/CMakeLists.txt), [biomech_core.hpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/include/biomech_core.hpp), [biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/src/biomech_core.cpp), [test_biomech_core.cpp](file:///home/arul/Desktop/zeuron_assesment_/zeuron-assignment/cpp_core/tests/test_biomech_core.cpp).

**What's good:**
- Clean C++17 with `-Wall -Wextra -Wpedantic`.
- `compute_angle_deg` computes true 3D angles, guards `denom <= 1e-12`, and clamps cosine to `[-1.0, 1.0]`.

**What's missing/flawed:**
- No `std::isfinite` guard (`NaN` slips past `denom <= 1e-12` and propagates).
- Returns `0.0` for degenerate vectors (ambiguous with a real `0°` acute angle).
- `StreamingSmoother` is a pure abstract class with no concrete filter.
- No kinematics, detector, JSONL runner, or `pybind11`/`ctypes` bridge.
- Test uses `assert(...)`, which compiles away under `-DNDEBUG`.
- `cmake` is not installed in this environment (though `g++ 11.4.0` is).

**Recommendation: Defer C++ until Python is 100% complete and verified.**
Measured Python baseline is `p50 = 0.0301 ms`, `p95 = 0.0412 ms`, `p99 = 0.0714 ms` — already **`28×` below** the `2.0 ms p99` post-landmark budget. In an end-to-end streaming pipeline, local MediaPipe Pose Landmarker inference dominates CPU frame time (not measured here yet since `mediapipe` is not installed). Porting to C++ is only worthwhile *after* Python passes every test and real-trace benchmark, as an optional bonus for predictable zero-allocation tail latency or native deployment.
