# Architecture, LLD & Real-Time Streaming Notes

> **Note:** This architecture note describes the assessment exercise modeled on CV exergame/physio streaming patterns. All submitted work is strictly for technical evaluation and will not be used in Zeuron's production systems.

---

## Streaming Dataflow

```text
Video / Camera Frame (OpenCV)
   │
   ▼
MediaPipe Pose Landmarker (VIDEO mode)
   │  33 normalized landmarks (0..1, +y down)
   │  33 world landmarks (meters, hip-centered)
   ▼
Adapter (adapters/mediapipe_video_runner.py)
   │  PoseFrame(timestamp_ms, frame_id, landmarks, world_landmarks)
   ▼
PoseProcessor (biomechanics/pose_processor.py)
   │  Joint selection, visibility gating, tracking-valid check
   ▼
Smoothing / Filtering (biomechanics/smoothing.py)
   │  Timestamp-aware denoising (jitter vs. phase lag tradeoff)
   ▼
Angle & Kinematic Estimation (angle_calculator.py, kinematics.py)
   │  Joint angles / ROM, angular velocity, vertical velocity, flight-time jump height
   ▼
Rep & Jump State Machine (rep_jump_detector.py)
   │  Stateful transitions: standing / squatting / airborne + events
   ▼
PipelineOutput + Latency Metrics (pipeline.py)
```

---

## Coordinate Systems

MediaPipe Pose Landmarker outputs **two** distinct landmark sets:

1. **Normalized Image Landmarks (`pose_landmarks`):**
   - `x` in `[0, 1]` left → right
   - `y` in `[0, 1]` top → bottom
   - `z` scaled roughly like `x` relative to hip midpoint

2. **3D World Landmarks (`pose_world_landmarks`):**
   - Real-world 3D coordinates in **meters**, with the origin at the hip midpoint.

Document which coordinate space(s) you use for **joint angles (ROM)** vs. **vertical jump motion**, how your reported angles relate to clinical goniometry conventions ([`goniometer_range.jpeg`](./goniometer_range.jpeg)), and explain why.

---

## Real-Time Streaming & Latency Budget

For smooth 60 FPS exergame / physio biofeedback:
- Total frame budget: **16.67 ms** (at 30 FPS: **33.33 ms**).
- Because MediaPipe inference takes most of that budget on CPU/mobile, the **post-landmark biomechanics pipeline** (`PipelineManager.process_frame`) should stay well under **2.0 ms p99** in Python (and sub-100 µs in C++).
- Streaming rules to enforce:
  - **Bounded memory (`O(1)` per frame):** Long sessions (15–30 min physio routines) must never grow buffers without limit.
  - **Timestamp-driven (`dt`):** Real cameras drop frames and vary FPS; filters and derivatives must use `timestamp_ms`, not fixed `16 ms` assumptions.
  - **Graceful degradation:** Temporary occlusion or `0` detected poses must not crash the pipeline or poison filter state with `NaN`.
