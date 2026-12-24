"""Local MediaPipe Pose Landmarker (VIDEO mode) runner and JSONL trace utilities.

All inference runs 100% locally against a downloaded ``.task`` model bundle
using ``mediapipe.tasks.python.vision.PoseLandmarker`` and OpenCV. No cloud or
remote inference APIs are ever called.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterator

from biomechanics.models import Landmark, PoseFrame

EXPECTED_LANDMARK_COUNT = 33
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov"}
DEFAULT_FALLBACK_FPS = 30.0


def _opt_float(obj: Any, attr: str, default: float) -> float:
    """Read an optional float attribute from a MediaPipe landmark object.

    - Missing attribute -> ``default`` (keeps compatibility with minimal objects).
    - Explicit ``None`` or non-finite value -> ``0.0`` (fails closed under gating).
    """
    if not hasattr(obj, attr):
        return default
    raw = getattr(obj, attr)
    if raw is None:
        return 0.0
    val = float(raw)
    return val if math.isfinite(val) else 0.0


def _convert_landmark_list(raw_landmarks: Any) -> list[Landmark]:
    """Convert a sequence of 33 MediaPipe landmarks, returning ``[]`` if incomplete."""
    if not raw_landmarks:
        return []
    items = list(raw_landmarks)
    if len(items) != EXPECTED_LANDMARK_COUNT:
        return []
    return [
        Landmark(
            x=float(lm.x),
            y=float(lm.y),
            z=_opt_float(lm, "z", 0.0),
            visibility=_opt_float(lm, "visibility", 1.0),
            presence=_opt_float(lm, "presence", 1.0),
        )
        for lm in items
    ]


def mediapipe_result_to_pose_frame(
    result: Any,
    *,
    timestamp_ms: int,
    frame_id: int,
    image_width: int,
    image_height: int,
) -> PoseFrame:
    """Convert a ``PoseLandmarkerResult`` into a ``PoseFrame``.

    Gracefully handles ``result=None``, empty detections, missing
    ``pose_world_landmarks``, explicit ``None`` visibility/presence, and
    incomplete landmark arrays (< 33 points).
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"image dimensions must be positive, got {image_width}x{image_height}"
        )

    pose_sets = getattr(result, "pose_landmarks", None) if result is not None else None
    world_sets = (
        getattr(result, "pose_world_landmarks", None) if result is not None else None
    )

    raw_landmarks = pose_sets[0] if pose_sets else []
    raw_world = world_sets[0] if world_sets else []

    landmarks = _convert_landmark_list(raw_landmarks)
    world_landmarks = _convert_landmark_list(raw_world) if landmarks else []

    return PoseFrame(
        timestamp_ms=int(timestamp_ms),
        frame_id=int(frame_id),
        landmarks=landmarks,
        world_landmarks=world_landmarks,
        image_width=int(image_width),
        image_height=int(image_height),
    )


def validate_video_and_model_paths(video_path: Path, model_path: Path) -> None:
    """Validate local MP4/MOV video path and local ``.task`` model path."""
    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if video_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{video_path.suffix}'. Expected one of: "
            f"{', '.join(sorted(SUPPORTED_VIDEO_EXTENSIONS))}"
        )
    if video_path.stat().st_size == 0:
        raise ValueError(f"Video file is empty (0 bytes): {video_path}")

    if not model_path.exists() or not model_path.is_file():
        raise FileNotFoundError(f"Local MediaPipe model file not found: {model_path}")
    if model_path.suffix.lower() != ".task":
        raise ValueError(
            f"Invalid model file extension '{model_path.suffix}'. "
            "Expected a local MediaPipe '.task' bundle."
        )
    if model_path.stat().st_size == 0:
        raise ValueError(f"Model file is empty (0 bytes): {model_path}")


def _compute_monotonic_timestamp_ms(
    *,
    cap: Any,
    cv2_mod: Any,
    frame_id: int,
    fps: float,
    previous_timestamp_ms: int | None,
) -> int:
    """Compute a strictly monotonically increasing timestamp in milliseconds."""
    pos_msec = cap.get(cv2_mod.CAP_PROP_POS_MSEC)
    if (
        isinstance(pos_msec, (int, float))
        and math.isfinite(pos_msec)
        and (pos_msec > 0.0 or frame_id == 0)
    ):
        candidate_ms = int(round(pos_msec))
    else:
        effective_fps = fps if math.isfinite(fps) and fps > 0.0 else DEFAULT_FALLBACK_FPS
        candidate_ms = int(round((frame_id * 1000.0) / effective_fps))

    if previous_timestamp_ms is not None and candidate_ms <= previous_timestamp_ms:
        return previous_timestamp_ms + 1
    return candidate_ms


def _load_vision_dependencies() -> tuple[Any, Any, Any]:
    """Lazily import local ``cv2`` and ``mediapipe`` packages."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python is required for video extraction. Install with: "
            "pip install -r requirements.txt"
        ) from exc

    try:
        import mediapipe as mp  # type: ignore[import-not-found]
        from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
        from mediapipe.tasks.python import vision  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "mediapipe is required for local Pose Landmarker inference. Install with: "
            "pip install -r requirements.txt"
        ) from exc

    return cv2, mp, (mp_python, vision)


def extract_frames_from_video(
    video_path: Path,
    model_path: Path,
    *,
    num_poses: int = 1,
    min_pose_detection_confidence: float = 0.5,
    min_pose_presence_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> Iterator[PoseFrame]:
    """Stream ``PoseFrame`` objects from a local MP4/MOV via MediaPipe VIDEO mode."""
    validate_video_and_model_paths(video_path, model_path)
    if num_poses < 1:
        raise ValueError(f"num_poses must be >= 1, got {num_poses}")

    cv2, mp, (mp_python, vision) = _load_vision_dependencies()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video (corrupt or unsupported codec): {video_path}")

    landmarker: Any | None = None
    try:
        fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_raw if math.isfinite(fps_raw) and fps_raw > 0.0 else DEFAULT_FALLBACK_FPS

        base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=min_pose_detection_confidence,
            min_pose_presence_confidence=min_pose_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        landmarker = vision.PoseLandmarker.create_from_options(options)

        frame_id = 0
        previous_timestamp_ms: int | None = None

        while True:
            ret, bgr_frame = cap.read()
            if not ret:
                if frame_id == 0:
                    raise ValueError(
                        f"Video is empty or first frame could not be read: {video_path}"
                    )
                break

            if (
                bgr_frame is None
                or getattr(bgr_frame, "size", 0) == 0
                or len(getattr(bgr_frame, "shape", ())) < 2
            ):
                raise RuntimeError(
                    f"Failed frame read (invalid image buffer) at frame_id={frame_id}"
                )

            image_height = int(bgr_frame.shape[0])
            image_width = int(bgr_frame.shape[1])
            if image_width <= 0 or image_height <= 0:
                raise RuntimeError(
                    f"Invalid frame dimensions {image_width}x{image_height} at frame_id={frame_id}"
                )

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = _compute_monotonic_timestamp_ms(
                cap=cap,
                cv2_mod=cv2,
                frame_id=frame_id,
                fps=fps,
                previous_timestamp_ms=previous_timestamp_ms,
            )
            previous_timestamp_ms = timestamp_ms

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            yield mediapipe_result_to_pose_frame(
                result,
                timestamp_ms=timestamp_ms,
                frame_id=frame_id,
                image_width=image_width,
                image_height=image_height,
            )
            frame_id += 1
    finally:
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()
        cap.release()


def save_frames_jsonl(frames: Iterator[PoseFrame], out_path: Path) -> int:
    """Write ``PoseFrame`` records as reproducible, sorted-key JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for frame in frames:
            fh.write(json.dumps(frame.to_dict(), sort_keys=True) + "\n")
            count += 1
    return count


def load_frames_jsonl(jsonl_path: Path) -> list[PoseFrame]:
    """Load ``PoseFrame`` records from a JSONL trace produced by this runner."""
    frames: list[PoseFrame] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {jsonl_path} at line {line_no}: {exc}"
                ) from exc
            frames.append(PoseFrame.from_dict(payload))
    return frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run local MediaPipe Pose Landmarker (VIDEO mode) on MP4/MOV video."
    )
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to local recorded MP4 or MOV video file.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to locally downloaded MediaPipe Pose Landmarker .task model.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/recorded_session.jsonl"),
        help="Output JSONL trace path (default: data/recorded_session.jsonl).",
    )
    args = parser.parse_args(argv)

    try:
        frames = extract_frames_from_video(args.video, args.model)
        total = save_frames_jsonl(frames, args.out)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved {total} PoseFrame records to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
