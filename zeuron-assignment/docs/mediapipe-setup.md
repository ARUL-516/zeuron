# MediaPipe Video Setup Guide (Python)

## Objective
Run **MediaPipe Pose Landmarker** on a short video **you record yourself**, stream/export the extracted landmarks into the engine, and evaluate accuracy + latency on real noisy CV data.

We do **not** provide pre-recorded videos so you can experience real camera effects (lighting, motion blur, perspective, occlusion, and variable frame timing).

---

## 1. Recording Your Test Video (15–25 seconds)
Record a single continuous clip on your phone or laptop webcam (720p or 1080p, full body visible from head to ankles):
1. **0–3s:** Stand still facing the camera (or ~15–30° angled).
2. **3–11s:** Perform **4–5 squats** (vary speed slightly: a couple slow, a couple brisk).
3. **11–16s:** Perform **2–3 vertical jumps** (include a natural countermovement dip before jumping!).
4. **16–20s:** Include at least **one realistic edge case** (e.g., step sideways so one ankle is briefly occluded, walk closer/farther, or step out of frame for ~1 second and return).

> Keep raw `.mp4` files out of your Git submission (`.gitignore` excludes `*.mp4`). Commit your extracted `data/recorded_session.jsonl` + `data/ground_truth.json` so the benchmark is 100% reproducible without video files.

---

## 2. Installing MediaPipe & Downloading the Model

Install Python dependencies:
```bash
pip install -r requirements.txt
```

Download the official **Pose Landmarker** `.task` model bundle (`lite` or `full` variant) from Google AI Edge:
- Overview & model links: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
- Python Video guide: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python

Save the downloaded `.task` model locally (e.g., `models/pose_landmarker_lite.task` or pass `--model /path/to/pose_landmarker_full.task`).

> **Local-Only Requirement:** All MediaPipe inference and downstream biomechanics processing must execute **strictly locally** using the local `.task` model file—do **not** send video frames or landmarks to any external/cloud APIs.

---

## 3. Running in `VIDEO` Mode

In `adapters/mediapipe_video_runner.py`, use `mediapipe.tasks.python.vision.PoseLandmarker` with:
- `running_mode=vision.RunningMode.VIDEO`
- `detect_for_video(mp_image, timestamp_ms)` where `timestamp_ms` is strictly monotonically increasing (compute from OpenCV frame timestamp or `frame_idx * 1000 / fps`).
- Extract **both** `result.pose_landmarks[0]` and `result.pose_world_landmarks[0]` when present, and handle `len(result.pose_landmarks) == 0` gracefully when no pose is detected!

Example CLI workflow once implemented:
```bash
python3 -m adapters.mediapipe_video_runner \
  --video /path/to/your_clip.mp4 \
  --model /path/to/pose_landmarker_lite.task \
  --out data/recorded_session.jsonl
```
