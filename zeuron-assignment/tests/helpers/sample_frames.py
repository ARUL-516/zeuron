from __future__ import annotations

from biomechanics.models import Landmark, PoseFrame


def make_pose_frame(
    *,
    timestamp_ms: int = 0,
    frame_id: int = 0,
    hip_y: float = 0.52,
    knee_y: float = 0.71,
    ankle_y: float = 0.90,
    shoulder_y: float = 0.25,
    elbow_y: float = 0.38,
    wrist_y: float = 0.50,
    visibility: float = 0.99,
) -> PoseFrame:
    landmarks = [Landmark(x=0.5, y=0.5, z=0.0, visibility=visibility) for _ in range(33)]
    landmarks[0] = Landmark(x=0.50, y=0.12, z=0.0, visibility=visibility)
    landmarks[11] = Landmark(x=0.45, y=shoulder_y, z=0.0, visibility=visibility)
    landmarks[12] = Landmark(x=0.55, y=shoulder_y, z=0.0, visibility=visibility)
    landmarks[13] = Landmark(x=0.43, y=elbow_y, z=0.0, visibility=visibility)
    landmarks[14] = Landmark(x=0.57, y=elbow_y, z=0.0, visibility=visibility)
    landmarks[15] = Landmark(x=0.42, y=wrist_y, z=0.0, visibility=visibility)
    landmarks[16] = Landmark(x=0.58, y=wrist_y, z=0.0, visibility=visibility)
    landmarks[23] = Landmark(x=0.46, y=hip_y, z=0.0, visibility=visibility)
    landmarks[24] = Landmark(x=0.54, y=hip_y, z=0.0, visibility=visibility)
    landmarks[25] = Landmark(x=0.46, y=knee_y, z=0.0, visibility=visibility)
    landmarks[26] = Landmark(x=0.54, y=knee_y, z=0.0, visibility=visibility)
    landmarks[27] = Landmark(x=0.46, y=ankle_y, z=0.0, visibility=visibility)
    landmarks[28] = Landmark(x=0.54, y=ankle_y, z=0.0, visibility=visibility)

    return PoseFrame(
        timestamp_ms=timestamp_ms,
        frame_id=frame_id,
        landmarks=landmarks,
    )
