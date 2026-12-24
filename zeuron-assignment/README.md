# Zeuron Assignment — Streaming CV Biomechanics Engine (Python + Optional C++)

> **Evaluation-Only & IP Notice:**  
> This repository and any code, tests, benchmarks, documentation, or recorded test clips you submit are used **strictly for technical evaluation**. **Your work will strictly not be used in Zeuron's production systems or commercial products** — this assignment is solely an evaluation exercise modeled on engineering problems we have already implemented internally at Zeuron.

> **Local Execution Only (No External APIs):**  
> All pose inference (MediaPipe Pose Landmarker `.task` model) and biomechanics processing must run **100% locally on your machine**. Do **not** call any external cloud APIs or hosted inference services.

> **AI / LLM Policy:**  
> You are **free to use LLMs and AI coding assistants** as productivity tools. However, we evaluate **your** engineering judgment—not raw AI output. Submissions with unverified "AI slop" (generic tests, hallucinated metrics, mismatched UML diagrams, or unexplained code) will not pass evaluation. You must demonstrate clear understanding of the **low-level design, UML diagrams, coordinate/signal math, test cases, and benchmark results** (and be ready to walk through them in a follow-up discussion).

---

## Overview

This repository is the starter codebase for the **Zeuron Assignment**:
- Full brief: [`assessments/assignment.md`](./assessments/assignment.md)

The codebase implements a minimal, **intentionally flawed** streaming pose-to-biomechanics pipeline (goniometric/joint angles, smoothing, kinematic velocities, squat rep counting, and jump analytics such as flight time and jump height) designed around CV exergames and physiotherapy applications.

Your goal is to:
1. **Run MediaPipe Pose Landmarker on a short video you record yourself** and stream frames into the engine.
2. **Diagnose and fix** real numerical, coordinate-frame, signal-processing, and state-machine defects.
3. **Improve signal quality & low-level design (LLD)** so smoothing, buffering, and streaming remain responsive under real-time frame budgets.
4. **Build a rigorous test suite & evaluation benchmark** (accuracy, jitter, lag, fault injection, and latency).
5. *(Optional)* Port the hot-path core into **C++17** (see [`cpp_core/`](./cpp_core/)) if you want to demonstrate lower latency / zero-allocation streaming performance.

---

## Layout

```text
adapters/       MediaPipe video runner & frame conversion boundary
assessments/    Assignment brief, recording guide, and rubric
biomechanics/   Core streaming Python engine (intentionally imperfect)
benchmarks/     Latency & accuracy evaluation harness
cpp_core/       Optional C++17 streaming core + CMake/CTest starter
docs/           Architecture/LLD notes, input schema, and MediaPipe guide
tests/          Starter smoke tests (expand with white-box & fault tests)
```

---

## Quick Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run starter tests:

```bash
pytest
# or with zero external deps:
python3 -m unittest discover -s tests -v
```

Run starter latency benchmark (uses synthetic frames until you wire your recorded MediaPipe trace):

```bash
python3 -m benchmarks.run_benchmark
```

Optional C++ build & test:

```bash
cmake -S cpp_core -B cpp_core/build
cmake --build cpp_core/build
ctest --test-dir cpp_core/build --output-on-failure
```

---

## Key Documentation
- [`assessments/assignment.md`](./assessments/assignment.md) — Task instructions, video capture guide, deliverables, and grading rubric
- [`docs/architecture-and-lld.md`](./docs/architecture-and-lld.md) — Streaming architecture, coordinate spaces, and latency targets
- [`docs/input-schema.md`](./docs/input-schema.md) — Engine frame schema (2D normalized + 3D world landmarks)
- [`docs/mediapipe-setup.md`](./docs/mediapipe-setup.md) — Setting up MediaPipe Pose Landmarker in Python on recorded video
- [`docs/goniometer_range.jpeg`](./docs/goniometer_range.jpeg) — Clinical goniometry normal Range of Motion (ROM) reference chart
