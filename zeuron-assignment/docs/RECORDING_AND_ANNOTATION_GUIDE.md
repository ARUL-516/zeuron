# Recording & Ground-Truth Annotation Guide

All pose extraction runs **100% locally** using a downloaded MediaPipe Pose Landmarker `.task` model file and OpenCV. Do **not** upload videos to cloud APIs or commit raw `.mp4`/`.mov`/`.task` files to Git (they are ignored by `.gitignore`).

---

## 1. Local Setup

Install vision dependencies:
```bash
pip install -r requirements.txt
```

Download an official Pose Landmarker `.task` model bundle (`lite` or `full`) from:
- https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker

Place it locally, for example:
```text
models/pose_landmarker_lite.task
```

---

## 2. Recording Your Test Clip (15–25 seconds, MP4 or MOV)

Use a fixed phone/laptop camera (720p or 1080p, 30 FPS recommended) with good lighting, fitted clothing (avoids loose fabric hiding knee/hip landmarks), and **full body visible from head to ankles**. Record a single continuous clip:

1. **0–3 s — Standing Still:** Face the camera (or ~15–30° angled) with feet planted. Used to measure baseline static jitter.
2. **3–11 s — 4 to 5 Controlled Squats:** Include varying depth (e.g., quarter, half/parallel, deep) and speed (slow vs. brisk).
3. **11–16 s — 2 to 3 Vertical Jumps:** Include a natural countermovement dip before takeoff, full extension, and clear landing recovery.
4. **16–20+ s — At Least One Real-World Messy Condition:**
   - Brief ankle occlusion (step behind a chair edge or cross sideways for ~1 s), OR
   - Walk closer/farther from camera, OR
   - Step briefly out of frame (~1 s) and return.

*Tips:* Keep a single person in frame, avoid strong backlighting, and keep the camera stationary (no handheld panning).

---

## 3. Extracting Landmarks Locally to JSONL

Run the adapter CLI:
```bash
python3 -m adapters.mediapipe_video_runner \
  --video /path/to/your_recording.mp4 \
  --model models/pose_landmarker_lite.task \
  --out data/recorded_session.jsonl
```

This writes one sorted-key JSON record per video frame containing:
- `timestamp_ms` (strictly monotonic milliseconds)
- `frame_id` (0-indexed sequential integer)
- `image_width`, `image_height` (actual decoded pixel dimensions)
- `landmarks` (33 normalized image landmarks with `x, y, z, visibility, presence`, or `[]` when no pose is detected)
- `world_landmarks` (33 metric hip-centered 3D landmarks when available, or `[]`)

---

## 4. Annotating `data/ground_truth.json`

Scrub your video in any local player (VLC, QuickTime, ffplay, etc.) that displays milliseconds or frame numbers (`timestamp_ms ≈ frame_idx * 1000 / fps`), and record true event windows in `data/ground_truth.json`:

```json
{
  "video_note": "20s indoor clip: 3s standing, 5 squats, 3 jumps, 1.2s ankle occlusion",
  "fps": 30,
  "standing_window_ms": [0, 3000],
  "squats": [
    {"rep": 1, "start_ms": 3400, "bottom_ms": 4200, "end_ms": 5100, "approx_min_knee_deg": 85},
    {"rep": 2, "start_ms": 5600, "bottom_ms": 6350, "end_ms": 7100, "approx_min_knee_deg": 75}
  ],
  "jumps": [
    {"jump": 1, "takeoff_ms": 11200, "landing_ms": 11620},
    {"jump": 2, "takeoff_ms": 13100, "landing_ms": 13540}
  ],
  "messy_windows": [
    {"type": "occlusion", "start_ms": 16500, "end_ms": 17700, "expected_events": 0}
  ]
}
```

### Annotation Rules
- **`standing_window_ms`:** Start/end timestamps where you are completely still before the first squat.
- **`squats[].start_ms / bottom_ms / end_ms`:** First downward knee bend, lowest hip position, and return to upright standing. `approx_min_knee_deg` refers to the **included** knee angle (`180° - clinical_flexion_deg`).
- **`jumps[].takeoff_ms / landing_ms`:** First frame feet leave the ground and first frame feet touch back down.
- **`messy_windows`:** Occlusion, out-of-frame, or lighting-drop intervals where `expected_events` is typically `0`.

Verify your trace loads cleanly into the pipeline and benchmark:
```bash
python3 -m benchmarks.run_benchmark --trace data/recorded_session.jsonl
```
