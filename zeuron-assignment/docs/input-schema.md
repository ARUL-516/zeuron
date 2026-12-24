# Input Schema

## Engine Frame Contract

The Python biomechanics engine consumes `PoseFrame` objects (defined in `biomechanics/models.py`), or JSONL records with the same structure:

```json
{
  "timestamp_ms": 1710000000120,
  "frame_id": 4,
  "image_width": 1280,
  "image_height": 720,
  "landmarks": [
    {"x": 0.51, "y": 0.22, "z": -0.14, "visibility": 0.99, "presence": 0.99}
  ],
  "world_landmarks": [
    {"x": 0.02, "y": -0.58, "z": -0.05, "visibility": 0.99, "presence": 0.99}
  ]
}
```

### Fields
- `timestamp_ms` (`int`): Monotonically increasing frame timestamp in milliseconds.
- `frame_id` (`int`): Sequential frame index (`0, 1, 2, ...`).
- `image_width`, `image_height` (`int`): Source frame dimensions (helpful if scaling normalized coordinates).
- `landmarks` (`list[Landmark]`): 33 MediaPipe Pose landmarks in normalized image space, or `[]` when no person is detected in that frame.
- `world_landmarks` (`list[Landmark]`, optional): 33 MediaPipe 3D world landmarks in meters (hip-centered), or `[]` when unavailable.

---

## Key MediaPipe Pose Landmark Indices (33-point BlazePose layout)

```text
0   nose
11  left_shoulder
12  right_shoulder
13  left_elbow
14  right_elbow
15  left_wrist
16  right_wrist
23  left_hip
24  right_hip
25  left_knee
26  right_knee
27  left_ankle
28  right_ankle
29  left_heel
30  right_heel
31  left_foot_index
32  right_foot_index
```

---

## Ground-Truth Annotation Format (`data/ground_truth.json`)

For your recorded test video, create a lightweight ground-truth file so `benchmarks/run_benchmark.py` can score your pipeline quantitatively:

```json
{
  "video_note": "18s indoor clip: 3s standing, 5 squats, 3 jumps, 2s partial occlusion",
  "fps": 30,
  "standing_window_ms": [0, 3000],
  "squats": [
    {"rep": 1, "start_ms": 3400, "bottom_ms": 4200, "end_ms": 5100, "approx_min_knee_deg": 85}
  ],
  "jumps": [
    {"jump": 1, "takeoff_ms": 11200, "landing_ms": 11620}
  ],
  "messy_windows": [
    {"type": "occlusion", "start_ms": 15000, "end_ms": 16200, "expected_events": 0}
  ]
}
```
