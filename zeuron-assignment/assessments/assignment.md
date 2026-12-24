# Zeuron Assignment: Streaming CV Biomechanics Engine — Debug, Smooth, Test & Benchmark

> **Evaluation-Only & IP Notice:**  
> Your submission (code, tests, benchmarks, notes, and any video or landmark recordings) will **strictly not be used in Zeuron's production systems or commercial products**. This assignment is solely an evaluation exercise based on engineering problems already implemented at Zeuron.

> **Local Execution Only (No External APIs):**  
> Both the MediaPipe Pose Landmarker model (`.task` file downloaded locally) and the entire biomechanics pipeline must run **100% locally**—do **not** use any external cloud APIs, remote inference endpoints, or third-party video/pose SaaS services.

> **AI / LLM Usage Policy:**  
> You are **welcome to use LLMs/AI tools** to accelerate coding, boilerplate, and brainstorming—we care about great engineering output. However, **you are accountable for every line, equation, diagram, and test**. Submissions that look like copy-pasted AI slop (generic happy-path tests, fabricated benchmark claims, UML that contradicts the code, or surface-level fixes that fail on real video) will fail evaluation. Verify everything against real MediaPipe output, justify your design tradeoffs, and be ready to explain your code, UML, and test failures in detail.

---

## Duration & Scope
- **Window:** 1–2 days (target **5–8 hours** of focused engineering time).
- **Focus:** Testing, debugging, signal processing, and streaming design for CV exergame & physiotherapy applications.
- **Execution Constraint:** Local model & local processing only (no external APIs).
- **Primary Language:** **Python 3.10+**
- **Optional Performance Track:** **C++17** (see `cpp_core/` — recommended if you are confident in C++ and want to showcase real-time low-latency optimization).

---

## Context
At Zeuron, we build camera-based exergames and physiotherapy/rehab applications where users perform exercises (such as squats, jumps, and upper/lower-limb movements) in front of a webcam or mobile camera. For these apps to feel responsive and clinically useful, the streaming pose pipeline must:
- Stay **accurate** across camera angles, subject distances, and noisy detections,
- **Smooth jitter** without introducing heavy lag that breaks real-time game feedback,
- Avoid **false rep/jump triggers** during transitions, idle standing, or brief occlusions,
- Run within a strict **per-frame latency budget** (target `< 16.6 ms` total engine step for 60 FPS; ideally `< 2 ms` for the post-landmark math/state pipeline).

The starter codebase in `biomechanics/` is **intentionally flawed**. It passes basic smoke tests on clean synthetic data, but fails in subtle ways on real MediaPipe video streams and adversarial inputs.

---

## What You Need to Do

### 1. Record Your Own Short Test Video & Wire MediaPipe
We intentionally **do not** provide pre-recorded video files. Record **1–2 short videos (15–25 seconds total)** using your phone or laptop camera (MP4/MOV) containing:
1. **3 seconds of standing still** (baseline static jitter check)
2. **4–5 controlled squats** (varying depth/speed; tests ROM angle accuracy & rep counting)
3. **2–3 vertical jumps** (tests countermovement dip vs. actual takeoff/landing, flight time)
4. **At least one messy real-world condition** (e.g., partial body leaving frame / brief ankle occlusion / 30° angled view / stepping closer to camera)

Then:
- Complete `adapters/mediapipe_video_runner.py` using **MediaPipe Pose Landmarker (Python)** to process your video frame-by-frame and export extracted landmarks (`landmarks` + `world_landmarks` + timestamps) to a reproducible `.jsonl` trace in `data/` (keep raw `.mp4` files out of Git or share via an unlisted link if requested; the `.jsonl` trace + ground-truth JSON makes your benchmark reproducible).
- Create a lightweight ground-truth annotation file (e.g., `data/ground_truth.json`) marking your video's true squat rep windows, jump takeoff/landing timestamps, and expected behavior during the messy segment.

*(See [`docs/mediapipe-setup.md`](./../docs/mediapipe-setup.md) for setup details.)*

---

### 2. Inspect, Debug, and Fix the Core Engine (`biomechanics/`)
Read every module in `biomechanics/` closely and verify how data flows from landmarks to outputs. Identify and fix concrete defects across:
- **Coordinate frames, goniometry & kinematic units:** Check how `x, y, z`, image-space orientation, scale, and `delta_ms` are handled in `pose_processor.py`, `angle_calculator.py`, and `kinematics.py`. Compare the starter angle outputs against clinical goniometry ROM conventions and normal joint ranges in [`docs/goniometer_range.jpeg`](./../docs/goniometer_range.jpeg).
- **Numerical & occlusion edge cases:** Missing/empty landmarks, low `visibility`/`presence`, `NaN`/`Inf`, zero-length vectors, `dt <= 0` or backward timestamps, `acos` domain errors.
- **Stateful rep & jump detection (`rep_jump_detector.py`):** Countermovement squat-vs-jump confusion, threshold oscillation / double-counting, stuck states after tracking loss or invalid airtime, missing reset behavior.
- **Streaming & memory behavior (`pipeline.py`):** Unbounded history buffers, state corruption when frames are skipped/invalid, tight coupling.

Document every real bug you expose with **root cause + failing test proof + minimal fix**.

---

### 3. Signal Processing: Smoothing vs. Latency
Real MediaPipe keypoints jitter even when a person stands still, and differentiating raw positions or joint angles amplifies noise into unusable velocity spikes.

- Replace or augment `MovingAverageFilter` in `biomechanics/smoothing.py` with a **timestamp-aware, low-latency filter** suitable for interactive exergames/physio (e.g., **One-Euro Filter**, **timestamp-aware EMA**, **Kalman**, or **median-prefilter + EMA**).
- Guard against `NaN`/missing values so one bad frame does not poison subsequent frames.
- Quantify the tradeoff between:
  - **Static jitter reduction** (std dev of knee angle / hip velocity while standing still), and
  - **Phase lag / peak attenuation** (delay in milliseconds or peak ROM compression during fast reps).

---

### 4. Low-Level Design (LLD), UML & Streaming Architecture
Refactor or structure the engine cleanly for real-time streaming:
- Clean abstractions/protocols for pluggable filters, detectors, and coordinate modes (2D normalized vs. 3D world landmarks).
- Fixed-size ring buffer (`O(1)` append, bounded memory for long sessions).
- Explicit session lifecycle (`reset()`, tracking-lost / tracking-recovered handling).
- Per-frame latency instrumentation (`perf_counter_ns`) without heavy overhead.
- **UML Diagrams (Required in `DESIGN_AND_EVAL.md`):**
  - **Class / Component Diagram** matching your actual refactored modules, interfaces, and dependencies.
  - **State Machine Diagram** for `RepJumpDetector` showing every state, transition guard, hysteresis/cooldown rule, and tracking-loss recovery path.

---

### 5. Testing & Evaluation Benchmarks
This assignment balances **testing and development**. Your tests should prove correctness, not just chase coverage lines:

1. **White-Box & Edge-Case Unit Tests (`pytest`)**
   - Angle math (straight, flexed, degenerate/collinear, 2D vs. 3D, NaN/Inf)
   - Filter behavior (constant signal, step response, variable `dt`, NaN recovery, `O(1)` memory bound)
   - Kinematic & jump analytics (vertical/angular velocity units, sign conventions, flight time, jump height, `dt == 0`, negative `dt`, noise spike resistance)
   - State machine transitions (squat vs. jump separation, hysteresis/debounce, mid-jump tracking loss, `reset()`)
2. **Adversarial / Fault-Injection Tests**
   - Replay a real MediaPipe trace (or structured sequence) with injected faults: 5-frame ankle occlusion (`visibility=0.05`), single-frame outlier spike, 10 FPS frame drop, duplicate timestamps.
3. **Evaluation Benchmark (`benchmarks/run_benchmark.py`)**
   - Run against your recorded `.jsonl` trace + `ground_truth.json` and print:
     - Squat & jump **Precision / Recall / Count Error**
     - **Knee angle jitter** (standing std dev) and **estimated phase lag**
     - **Latency percentiles (`p50`, `p95`, `p99` ms/frame)** for the engine step

---

### 6. Optional C++17 Track (`cpp_core/`)
If you know C++ and believe you can improve streaming latency or memory determinism:
- Implement the core filter + angle + detector hot path in `cpp_core/` (either standalone reading `.jsonl`/`.csv` via CLI or exposed to Python via `pybind11` / `ctypes`),
- Add `GoogleTest` or standalone C++ unit tests runnable via `ctest`,
- Benchmark Python vs. C++ `p95`/`p99` per-frame latency in `benchmarks/run_benchmark.py` and explain where C++ actually helps (and where MediaPipe inference dominates).

*Note: C++ is strictly optional. A rock-solid Python submission scores full marks; a thoughtful C++ extension adds bonus credit for systems/performance depth.*

---

## Expected Deliverables

1. **Updated Codebase (`biomechanics/`, `adapters/`, and optionally `cpp_core/`)** with clean commits or clear summary of changes.
2. **Automated Test Suite (`tests/`)** runnable via a single command (`pytest`).
3. **Evaluation Benchmark (`benchmarks/run_benchmark.py`)** + your extracted trace (`data/recorded_session.jsonl`) and annotations (`data/ground_truth.json`). *(Do not commit large video files; include a short note/link if needed.)*
4. **Concise Engineering Note (`DESIGN_AND_EVAL.md`, ~1–2 pages)** covering:
   - **Bugs Found:** File/function, root cause, reproduction test, and fix.
   - **Coordinate & Physics Choices:** Which coordinate representation (`landmarks` vs. `world_landmarks`, scaling, sign conventions) you used for joint angles vs. vertical jump motion, and why.
   - **Signal Processing Choice:** Why you chose your filter + parameters, and measured jitter vs. lag results from your recorded trace.
   - **Trace-Grounded Evidence:** Walk through **2–3 specific `frame_id` / `timestamp_ms` windows** from your own `data/recorded_session.jsonl` (e.g., a countermovement jump, a messy/occluded segment, and a noisy standing segment) showing raw vs. fixed outputs.
   - **LLD & UML Diagrams:** Class/component UML + `RepJumpDetector` state-machine UML (Mermaid or embedded diagram) consistent with your code, plus streaming latency (`p50/p95/p99`).
   - **Known Limitations:** What still breaks (e.g., severe occlusion, loose clothing, multi-person background) and how you'd validate it next.

---

## Evaluation Rubric

| Area | Weight | What We Look For |
| --- | --- | --- |
| **Testing Rigor & Fault Injection** | **30%** | Implementation-driven tests, numerical/geometric/temporal edge cases, adversarial CV fault simulation, zero flaky assertions. |
| **Debugging & Root Cause Depth** | **25%** | Exposes real coordinate, unit, numerical, and state bugs with test evidence and minimal, accurate fixes. |
| **Signal Processing & Benchmark Quality** | **25%** | Thoughtful noise-vs-lag filtering on real MediaPipe data, reproducible ground-truth benchmark (accuracy, jitter, lag, p99 latency). |
| **LLD, Streaming & Code Clarity** | **20%** | Clean interfaces, `O(1)` bounded buffers, tracking-loss recovery, readable Python (plus bonus for clean C++17 hot path). |
