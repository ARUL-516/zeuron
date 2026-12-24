from __future__ import annotations

import math

import pytest

from biomechanics.models import Landmark, PoseFrame


def make_articulated_frame(
    *,
    timestamp_ms: int,
    frame_id: int,
    knee_flexion_deg: float = 0.0,
    hip_rise_norm: float = 0.0,
    hip_x_shift: float = 0.0,
    visibility: float = 0.99,
    presence: float = 0.99,
    image_width: int = 1280,
    image_height: int = 720,
    include_world: bool = False,
) -> PoseFrame:
    """Build a physically consistent side-symmetric PoseFrame.

    Places ankle on a virtual floor (y=0.90 when grounded) and solves knee/hip
    positions in pixel space so the true clinical knee flexion angle equals
    ``knee_flexion_deg`` (0° straight, 90° half/parallel, 120° deep squat).
    ``hip_rise_norm`` shifts the entire body upward (+ reduces image y).
    """
    half_angle_rad = math.radians(knee_flexion_deg) * 0.5
    # Segment length in pixels (~20% of 720px frame height each for thigh and shank).
    seg_px = 0.20 * image_height
    dx_px = seg_px * math.sin(half_angle_rad)
    dy_px = seg_px * math.cos(half_angle_rad)

    dx_n = dx_px / image_width
    dy_n = dy_px / image_height

    ankle_y = 0.90 - hip_rise_norm
    knee_y = ankle_y - dy_n
    hip_y = knee_y - dy_n
    shoulder_y = hip_y - 0.25

    left_x = 0.46 + hip_x_shift
    right_x = 0.54 + hip_x_shift

    lms = [
        Landmark(x=0.5 + hip_x_shift, y=0.5, z=0.0, visibility=visibility, presence=presence)
        for _ in range(33)
    ]
    lms[0] = Landmark(0.50 + hip_x_shift, max(0.02, shoulder_y - 0.12), 0.0, visibility, presence)
    lms[11] = Landmark(left_x - 0.01, shoulder_y, 0.0, visibility, presence)
    lms[12] = Landmark(right_x + 0.01, shoulder_y, 0.0, visibility, presence)
    lms[13] = Landmark(left_x - 0.03, shoulder_y + 0.12, 0.0, visibility, presence)
    lms[14] = Landmark(right_x + 0.03, shoulder_y + 0.12, 0.0, visibility, presence)
    lms[15] = Landmark(left_x - 0.04, shoulder_y + 0.24, 0.0, visibility, presence)
    lms[16] = Landmark(right_x + 0.04, shoulder_y + 0.24, 0.0, visibility, presence)
    lms[23] = Landmark(left_x, hip_y, 0.0, visibility, presence)
    lms[24] = Landmark(right_x, hip_y, 0.0, visibility, presence)
    lms[25] = Landmark(left_x + dx_n, knee_y, 0.0, visibility, presence)
    lms[26] = Landmark(right_x + dx_n, knee_y, 0.0, visibility, presence)
    lms[27] = Landmark(left_x, ankle_y, 0.0, visibility, presence)
    lms[28] = Landmark(right_x, ankle_y, 0.0, visibility, presence)
    lms[29] = Landmark(left_x - 0.01, ankle_y + 0.02, 0.0, visibility, presence)
    lms[30] = Landmark(right_x - 0.01, ankle_y + 0.02, 0.0, visibility, presence)
    lms[31] = Landmark(left_x + 0.03, ankle_y + 0.02, 0.0, visibility, presence)
    lms[32] = Landmark(right_x + 0.03, ankle_y + 0.02, 0.0, visibility, presence)

    world_lms: list[Landmark] = []
    if include_world:
        seg_m = 0.42
        dx_m = seg_m * math.sin(half_angle_rad)
        dy_m = seg_m * math.cos(half_angle_rad)
        world_lms = [
            Landmark(0.0, 0.0, 0.0, visibility=visibility, presence=presence) for _ in range(33)
        ]
        world_lms[11] = Landmark(-0.20, -0.50, 0.0, visibility, presence)
        world_lms[12] = Landmark(0.20, -0.50, 0.0, visibility, presence)
        world_lms[23] = Landmark(-0.10, 0.0, 0.0, visibility, presence)
        world_lms[24] = Landmark(0.10, 0.0, 0.0, visibility, presence)
        world_lms[25] = Landmark(-0.10, dy_m, dx_m, visibility, presence)
        world_lms[26] = Landmark(0.10, dy_m, dx_m, visibility, presence)
        world_lms[27] = Landmark(-0.10, 2.0 * dy_m, 0.0, visibility, presence)
        world_lms[28] = Landmark(0.10, 2.0 * dy_m, 0.0, visibility, presence)

    return PoseFrame(
        timestamp_ms=timestamp_ms,
        frame_id=frame_id,
        landmarks=lms,
        world_landmarks=world_lms,
        image_width=image_width,
        image_height=image_height,
    )


def build_squat_sequence(
    *,
    start_ms: int = 0,
    start_frame: int = 0,
    dt_ms: int = 33,
    peak_flexion_deg: float = 100.0,
    num_frames: int = 45,
) -> list[PoseFrame]:
    """Generate a smooth cosine-shaped squat from standing -> bottom -> standing."""
    frames: list[PoseFrame] = []
    for i in range(num_frames):
        phase = i / max(1, num_frames - 1)
        flexion = peak_flexion_deg * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase))
        frames.append(
            make_articulated_frame(
                timestamp_ms=start_ms + i * dt_ms,
                frame_id=start_frame + i,
                knee_flexion_deg=flexion,
            )
        )
    return frames


def build_jump_sequence(
    *,
    start_ms: int = 0,
    start_frame: int = 0,
    dt_ms: int = 33,
    countermovement: bool = True,
    peak_rise_norm: float = 0.22,
) -> list[PoseFrame]:
    """Generate a realistic vertical jump trace with optional countermovement dip."""
    frames: list[PoseFrame] = []
    ts = start_ms
    fid = start_frame

    if countermovement:
        # 10 frames (~330 ms) countermovement dip into knee flexion ~65° then extend.
        for i in range(10):
            phase = i / 9.0
            flex = 65.0 * math.sin(math.pi * phase)
            frames.append(
                make_articulated_frame(timestamp_ms=ts, frame_id=fid, knee_flexion_deg=flex)
            )
            ts += dt_ms
            fid += 1

    # 15 frames (~495 ms) parabolic ballistic flight above ground baseline.
    for i in range(1, 16):
        u = i / 15.0
        rise = peak_rise_norm * 4.0 * u * (1.0 - u)
        frames.append(
            make_articulated_frame(
                timestamp_ms=ts,
                frame_id=fid,
                knee_flexion_deg=8.0,
                hip_rise_norm=rise,
            )
        )
        ts += dt_ms
        fid += 1

    # 15 frames (~495 ms) grounded recovery past cooldown.
    for _ in range(15):
        frames.append(
            make_articulated_frame(timestamp_ms=ts, frame_id=fid, knee_flexion_deg=5.0)
        )
        ts += dt_ms
        fid += 1

    return frames


@pytest.fixture
def articulated_frame_factory():
    return make_articulated_frame
