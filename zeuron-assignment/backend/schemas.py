"""Typed Pydantic v2 contracts for the Zeuron Motion Lab API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class LandmarkDTO(BaseModel):
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0


class PoseFrameDTO(BaseModel):
    timestamp_ms: int
    frame_id: int
    landmarks: list[LandmarkDTO] = Field(default_factory=list)
    world_landmarks: list[LandmarkDTO] = Field(default_factory=list)
    image_width: int = Field(default=1280, gt=0)
    image_height: int = Field(default=720, gt=0)


class JointAnglesDTO(BaseModel):
    left_knee: float | None = None
    right_knee: float | None = None
    left_elbow: float | None = None
    right_elbow: float | None = None
    left_hip: float | None = None
    right_hip: float | None = None


class BiomechEventDTO(BaseModel):
    event_type: str
    timestamp_ms: int
    metadata: dict[str, float | int | str] = Field(default_factory=dict)


class FrameMetricsDTO(BaseModel):
    leg_extension: float | None = None
    vertical_velocity: float = 0.0
    knee_angular_velocity: float = 0.0
    smoothed_knee_angle: float | None = None
    smoothed_knee_flexion_deg: float | None = None
    hip_height: float | None = None
    last_flight_time_ms: float = 0.0
    last_jump_height_m: float = 0.0


class FrameResultDTO(BaseModel):
    timestamp_ms: int
    frame_id: int
    confidence: float
    lower_body_confidence: float
    tracking_valid: bool
    coord_mode: str
    angle_convention: str
    detector_state: str
    in_air: bool
    squat_count: int
    jump_count: int
    angles: JointAnglesDTO
    flexion_angles: JointAnglesDTO
    metrics: FrameMetricsDTO
    events: list[BiomechEventDTO]
    invalid_landmarks: list[str]
    process_time_ms: float
    landmarks: list[LandmarkDTO] = Field(default_factory=list)


class SessionSummaryDTO(BaseModel):
    session_id: str
    name: str
    filter_profile: Literal["one_euro", "moving_average"]
    coord_mode: Literal["auto", "world_3d", "pixel_2d"]
    source_type: str
    frame_count: int
    valid_frame_count: int
    squat_count: int
    jump_count: int
    detector_state: str
    created_at_iso: str
    last_timestamp_ms: int | None = None


class CreateSessionRequest(BaseModel):
    name: str = "Session"
    filter_profile: Literal["one_euro", "moving_average"] = "one_euro"
    coord_mode: Literal["auto", "world_3d", "pixel_2d"] = "auto"
    max_history: int = Field(default=600, ge=30, le=5000)


class IngestFramesRequest(BaseModel):
    frames: list[PoseFrameDTO]


class LoadTraceRequest(BaseModel):
    trace_path: str = "data/recorded_session.jsonl"


class RomReferenceMovement(BaseModel):
    movement: str
    min_deg: float
    max_deg: float
    measurement_note: str
    supported_by_engine: bool = False


class RomJointReference(BaseModel):
    joint: Literal["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
    label: str
    axis_note: str
    movements: list[RomReferenceMovement]


class SquatDepthReference(BaseModel):
    label: str
    hip_flexion_range: str
    knee_flexion_range: str
    knee_min_deg: float
    knee_max_deg: float


class RomReferencesConfig(BaseModel):
    joints: list[RomJointReference]
    squat_depth_table: list[SquatDepthReference]


class SquatRepDTO(BaseModel):
    rep: int
    start_ms: int
    bottom_ms: int | None = None
    end_ms: int
    duration_ms: int
    descent_ms: int | None = None
    ascent_ms: int | None = None
    max_knee_flexion_deg: float
    min_included_knee_deg: float
    max_hip_flexion_deg: float | None = None
    depth_class: str


class SquatAnalyticsDTO(BaseModel):
    session_id: str
    has_data: bool
    rep_count: int
    consistency_knee_std_deg: float | None = None
    consistency_duration_std_ms: float | None = None
    mean_duration_ms: float | None = None
    mean_max_knee_flexion_deg: float | None = None
    depth_distribution: dict[str, int]
    reps: list[SquatRepDTO]
    depth_reference: list[SquatDepthReference]


class JumpRecordDTO(BaseModel):
    jump: int
    takeoff_ms: int
    landing_ms: int
    flight_time_ms: float
    jump_height_m: float
    from_countermovement: bool


class JumpAnalyticsDTO(BaseModel):
    session_id: str
    has_data: bool
    jump_count: int
    mean_flight_time_ms: float | None = None
    max_jump_height_m: float | None = None
    last_flight_time_ms: float
    last_jump_height_m: float
    jumps: list[JumpRecordDTO]
    timeline: list[BiomechEventDTO]


class SignalPointDTO(BaseModel):
    frame_id: int
    timestamp_ms: int
    raw_knee_flexion_deg: float | None = None
    filtered_knee_flexion_deg: float | None = None
    raw_hip_velocity: float | None = None
    filtered_hip_velocity: float | None = None
    hip_height: float | None = None
    tracking_valid: bool
    outlier_flag: bool = False


class SignalLabDTO(BaseModel):
    session_id: str
    has_data: bool
    filter_profile: str
    point_count: int
    raw_jitter_std_deg: float | None = None
    filtered_jitter_std_deg: float | None = None
    jitter_reduction_pct: float | None = None
    estimated_phase_lag_ms: float | None = None
    peak_rom_attenuation_deg: float | None = None
    outlier_frames_detected: int = 0
    points: list[SignalPointDTO]


class MeasuredRomMovementDTO(BaseModel):
    movement: str
    ref_min_deg: float
    ref_max_deg: float
    measured_min_deg: float | None = None
    measured_max_deg: float | None = None
    current_deg: float | None = None
    status: Literal["within_range", "below_range", "above_range", "unavailable"]
    note: str
    supported_by_engine: bool


class MeasuredRomJointDTO(BaseModel):
    joint: str
    label: str
    axis_note: str
    movements: list[MeasuredRomMovementDTO]


class RomAssessmentDTO(BaseModel):
    session_id: str
    has_data: bool
    coord_mode: str
    angle_convention: str
    joints: list[MeasuredRomJointDTO]


class RunBenchmarkRequest(BaseModel):
    mode: Literal["auto", "trace", "synthetic", "fault"] = "synthetic"
    filter_mode: Literal["one_euro", "moving_average", "compare"] = "compare"
    include_faults: bool = True
    seed: int = 42
    squat_tol_ms: int = Field(default=500, ge=50, le=2000)
    jump_tol_ms: int = Field(default=250, ge=50, le=1500)


class MediaPipeStatusDTO(BaseModel):
    mediapipe_installed: bool
    opencv_installed: bool
    dependencies_installed: bool
    configured_model_path: str
    model_path_source: Literal["env:POSE_MODEL_PATH", "default", "override"]
    model_found: bool
    model_valid: bool
    model_loaded: bool
    model_status: Literal[
        "model_loaded",
        "model_found",
        "model_unavailable",
        "dependencies_missing",
    ]
    model_error: str | None = None
    recovery_steps: list[str] = Field(default_factory=list)


class DiagnosticsDTO(BaseModel):
    status: Literal["ok"]
    python_version: str
    packages: dict[str, bool]
    local_models_found: list[str]
    mediapipe: MediaPipeStatusDTO
    recorded_trace_exists: bool
    recorded_trace_path: str
    ground_truth_exists: bool
    active_sessions: int
    latency_budget_p99_ms: float
    frame_budget_60fps_ms: float
    latest_benchmark_available: bool
    local_inference_only: bool = True


class HealthDTO(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    timestamp_iso: str
    active_sessions: int
    engine_ready: bool
    local_video_inference_ready: bool
    mediapipe: MediaPipeStatusDTO
    details: dict[str, Any] = Field(default_factory=dict)
