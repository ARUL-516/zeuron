"""Session manager and biomechanics analytics service backing FastAPI."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import statistics
import sys
import tempfile
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from adapters.mediapipe_video_runner import (
    extract_frames_from_video,
    load_frames_jsonl,
)
from backend.schemas import (
    BiomechEventDTO,
    CreateSessionRequest,
    DiagnosticsDTO,
    FrameMetricsDTO,
    FrameResultDTO,
    JointAnglesDTO,
    JumpAnalyticsDTO,
    JumpRecordDTO,
    LandmarkDTO,
    MeasuredRomJointDTO,
    MeasuredRomMovementDTO,
    MediaPipeStatusDTO,
    PoseFrameDTO,
    RomAssessmentDTO,
    RomJointReference,
    RomReferenceMovement,
    RomReferencesConfig,
    SessionSummaryDTO,
    SignalLabDTO,
    SignalPointDTO,
    SquatAnalyticsDTO,
    SquatDepthReference,
    SquatRepDTO,
)
from benchmarks.run_benchmark import (
    build_report,
    estimate_peak_rom_attenuation_deg,
    estimate_phase_lag_ms,
)
from biomechanics.angle_calculator import (
    compute_angle_2d,
    compute_angle_3d,
    compute_joint_angles,
    to_flexion_angles,
)
from biomechanics.kinematics import compute_vertical_velocity
from biomechanics.models import JointAngles, Landmark, PoseFrame
from biomechanics.pipeline import PipelineManager
from biomechanics.pose_processor import preprocess_frame
from biomechanics.smoothing import MovingAverageFilter, OneEuroFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE_PATH = REPO_ROOT / "data" / "recorded_session.jsonl"
DEFAULT_GT_PATH = REPO_ROOT / "data" / "ground_truth.json"
MODELS_DIR = REPO_ROOT / "models"
DEFAULT_MODEL_PATH = (MODELS_DIR / "pose_landmarker_lite.task").resolve()


def _clean_float(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), 4)


def _angles_to_dto(angles: JointAngles | None) -> JointAnglesDTO:
    if angles is None:
        return JointAnglesDTO()
    return JointAnglesDTO(
        left_knee=_clean_float(angles.left_knee),
        right_knee=_clean_float(angles.right_knee),
        left_elbow=_clean_float(angles.left_elbow),
        right_elbow=_clean_float(angles.right_elbow),
        left_hip=_clean_float(angles.left_hip),
        right_hip=_clean_float(angles.right_hip),
    )


def default_rom_references() -> RomReferencesConfig:
    """Reference tables derived strictly from supplied clinical goniometry images."""
    return RomReferencesConfig(
        joints=[
            RomJointReference(
                joint="shoulder",
                label="Shoulder",
                axis_note="Axis over greater tubercle; stationary arm parallel to mid-axillary line.",
                movements=[
                    RomReferenceMovement(
                        movement="Flexion / Elevation",
                        min_deg=0.0,
                        max_deg=180.0,
                        measurement_note="Hip→Shoulder→Elbow angle; monocular view combines flexion/abduction.",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Extension",
                        min_deg=0.0,
                        max_deg=60.0,
                        measurement_note="Requires sagittal plane polarity separating posterior swing.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Abduction",
                        min_deg=0.0,
                        max_deg=180.0,
                        measurement_note="Requires frontal plane decomposition.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="External Rotation",
                        min_deg=0.0,
                        max_deg=90.0,
                        measurement_note="Requires humeral axial rotation (not observable in BlazePose 33).",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Internal Rotation",
                        min_deg=0.0,
                        max_deg=70.0,
                        measurement_note="Requires humeral axial rotation (not observable in BlazePose 33).",
                        supported_by_engine=False,
                    ),
                ],
            ),
            RomJointReference(
                joint="elbow",
                label="Elbow",
                axis_note="Axis over lateral epicondyle; stationary arm parallel to humerus.",
                movements=[
                    RomReferenceMovement(
                        movement="Flexion",
                        min_deg=0.0,
                        max_deg=150.0,
                        measurement_note="Anatomical flexion (0° straight = full extension).",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Extension",
                        min_deg=0.0,
                        max_deg=150.0,
                        measurement_note="Measured as minimum flexion reached (150°→0° return).",
                        supported_by_engine=True,
                    ),
                ],
            ),
            RomJointReference(
                joint="wrist",
                label="Wrist",
                axis_note="Axis over radial styloid process; stationary arm along forearm.",
                movements=[
                    RomReferenceMovement(
                        movement="Flexion",
                        min_deg=0.0,
                        max_deg=80.0,
                        measurement_note="Requires MediaPipe Hand Landmarker (palm/metacarpal vector).",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Extension",
                        min_deg=0.0,
                        max_deg=70.0,
                        measurement_note="Requires MediaPipe Hand Landmarker.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Radial Deviation",
                        min_deg=0.0,
                        max_deg=20.0,
                        measurement_note="Requires MediaPipe Hand Landmarker.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Ulnar Deviation",
                        min_deg=0.0,
                        max_deg=30.0,
                        measurement_note="Requires MediaPipe Hand Landmarker.",
                        supported_by_engine=False,
                    ),
                ],
            ),
            RomJointReference(
                joint="hip",
                label="Hip",
                axis_note="Axis over greater trochanter; stationary arm parallel to mid-axillary line.",
                movements=[
                    RomReferenceMovement(
                        movement="Flexion",
                        min_deg=0.0,
                        max_deg=120.0,
                        measurement_note="Anatomical flexion from shoulder→hip→knee (0° upright).",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Extension",
                        min_deg=0.0,
                        max_deg=30.0,
                        measurement_note="Requires signed sagittal hip angle.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Abduction",
                        min_deg=0.0,
                        max_deg=45.0,
                        measurement_note="Requires frontal plane decomposition.",
                        supported_by_engine=False,
                    ),
                    RomReferenceMovement(
                        movement="Internal / External Rotation",
                        min_deg=0.0,
                        max_deg=45.0,
                        measurement_note="Not observable in monocular BlazePose 33.",
                        supported_by_engine=False,
                    ),
                ],
            ),
            RomJointReference(
                joint="knee",
                label="Knee",
                axis_note="Axis over lateral epicondyle; stationary arm parallel to fibula.",
                movements=[
                    RomReferenceMovement(
                        movement="Flexion",
                        min_deg=0.0,
                        max_deg=135.0,
                        measurement_note="Anatomical flexion from hip→knee→ankle (0° straight leg).",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Extension",
                        min_deg=0.0,
                        max_deg=135.0,
                        measurement_note="Measured as minimum flexion reached (135°→0° return).",
                        supported_by_engine=True,
                    ),
                ],
            ),
            RomJointReference(
                joint="ankle",
                label="Ankle",
                axis_note="Axis over lateral malleolus; stationary arm along lateral aspect of leg.",
                movements=[
                    RomReferenceMovement(
                        movement="Dorsiflexion",
                        min_deg=0.0,
                        max_deg=20.0,
                        measurement_note="Estimated as 90° - ∠knee→ankle→foot_index when landmarks 29–32 are valid.",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Plantarflexion",
                        min_deg=0.0,
                        max_deg=50.0,
                        measurement_note="Estimated as ∠knee→ankle→foot_index - 90° when landmarks 29–32 are valid.",
                        supported_by_engine=True,
                    ),
                    RomReferenceMovement(
                        movement="Inversion / Eversion",
                        min_deg=0.0,
                        max_deg=30.0,
                        measurement_note="Requires rearfoot/subtalar tracking not present in BlazePose 33.",
                        supported_by_engine=False,
                    ),
                ],
            ),
        ],
        squat_depth_table=[
            SquatDepthReference(
                label="Quarter squat",
                hip_flexion_range="40–60°",
                knee_flexion_range="40–60°",
                knee_min_deg=40.0,
                knee_max_deg=60.0,
            ),
            SquatDepthReference(
                label="Half squat",
                hip_flexion_range="70–90°",
                knee_flexion_range="70–90°",
                knee_min_deg=70.0,
                knee_max_deg=90.0,
            ),
            SquatDepthReference(
                label="Parallel squat (thighs parallel to floor)",
                hip_flexion_range="90–100°",
                knee_flexion_range="90–110°",
                knee_min_deg=90.0,
                knee_max_deg=110.0,
            ),
            SquatDepthReference(
                label="Deep / full squat",
                hip_flexion_range="110–130°",
                knee_flexion_range="120–150°",
                knee_min_deg=120.0,
                knee_max_deg=150.0,
            ),
        ],
    )


def _make_pipeline(
    filter_profile: Literal["one_euro", "moving_average"],
    coord_mode: Literal["auto", "world_3d", "pixel_2d"],
    max_history: int,
) -> PipelineManager:
    if filter_profile == "moving_average":
        return PipelineManager(
            knee_smoother_factory=lambda: MovingAverageFilter(window_size=5),
            hip_smoother_factory=lambda: MovingAverageFilter(window_size=5),
            velocity_smoother_factory=lambda: MovingAverageFilter(window_size=5),
            coord_mode=coord_mode,
            max_history=max_history,
        )
    return PipelineManager(
        knee_smoother_factory=lambda: OneEuroFilter(min_cutoff=1.2, beta=0.05, d_cutoff=1.0),
        hip_smoother_factory=lambda: OneEuroFilter(min_cutoff=1.5, beta=2.0, d_cutoff=1.0),
        velocity_smoother_factory=lambda: OneEuroFilter(min_cutoff=2.0, beta=0.5, d_cutoff=1.0),
        coord_mode=coord_mode,
        max_history=max_history,
    )


@dataclass
class MotionSession:
    session_id: str
    name: str
    filter_profile: Literal["one_euro", "moving_average"]
    coord_mode: Literal["auto", "world_3d", "pixel_2d"]
    max_history: int
    pipeline: PipelineManager
    created_at_iso: str
    source_type: str = "empty"
    frame_count: int = 0
    valid_frame_count: int = 0
    latest_result: FrameResultDTO | None = None
    signal_history: deque[SignalPointDTO] = field(default_factory=deque)
    squat_reps: list[SquatRepDTO] = field(default_factory=list)
    jump_records: list[JumpRecordDTO] = field(default_factory=list)
    event_timeline: deque[BiomechEventDTO] = field(default_factory=deque)
    rom_series: dict[str, deque[float]] = field(default_factory=dict)
    _prev_raw_hip_y: float | None = None
    _prev_raw_ts: int | None = None
    _prev_raw_knee: float | None = None
    _pending_squat_start: int | None = None
    _pending_squat_bottom_ts: int | None = None
    _pending_squat_peak_knee: float = 0.0
    _pending_squat_peak_hip: float | None = None
    _pending_takeoff_from_cm: bool = False

    def __post_init__(self) -> None:
        self.signal_history = deque(maxlen=self.max_history)
        self.event_timeline = deque(maxlen=250)
        self.rom_series = {
            "shoulder_elev": deque(maxlen=self.max_history),
            "elbow_flex": deque(maxlen=self.max_history),
            "hip_flex": deque(maxlen=self.max_history),
            "knee_flex": deque(maxlen=self.max_history),
            "ankle_dorsi": deque(maxlen=self.max_history),
            "ankle_plantar": deque(maxlen=self.max_history),
        }

    def reset(self) -> None:
        self.pipeline.reset()
        self.source_type = "empty"
        self.frame_count = 0
        self.valid_frame_count = 0
        self.latest_result = None
        self.signal_history.clear()
        self.squat_reps.clear()
        self.jump_records.clear()
        self.event_timeline.clear()
        for values in self.rom_series.values():
            values.clear()
        self._prev_raw_hip_y = None
        self._prev_raw_ts = None
        self._prev_raw_knee = None
        self._pending_squat_start = None
        self._pending_squat_bottom_ts = None
        self._pending_squat_peak_knee = 0.0
        self._pending_squat_peak_hip = None
        self._pending_takeoff_from_cm = False


class MotionLabService:
    """In-memory orchestrator wrapping the real Python biomechanics engine."""

    def __init__(self) -> None:
        self._sessions: dict[str, MotionSession] = {}
        self._rom_references: RomReferencesConfig = default_rom_references()
        self._latest_benchmark: dict[str, Any] | None = None
        # Create one clean empty default session ready for immediate demo interaction.
        self.create_session(CreateSessionRequest(name="Default Session"))

    def list_sessions(self) -> list[SessionSummaryDTO]:
        return [self._summary(s) for s in self._sessions.values()]

    def create_session(self, req: CreateSessionRequest) -> SessionSummaryDTO:
        sid = str(uuid.uuid4())[:8]
        session = MotionSession(
            session_id=sid,
            name=req.name,
            filter_profile=req.filter_profile,
            coord_mode=req.coord_mode,
            max_history=req.max_history,
            pipeline=_make_pipeline(req.filter_profile, req.coord_mode, req.max_history),
            created_at_iso=datetime.now(timezone.utc).isoformat(),
        )
        self._sessions[sid] = session
        return self._summary(session)

    def get_session(self, session_id: str) -> MotionSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session_id: {session_id}")
        return self._sessions[session_id]

    def get_session_summary(self, session_id: str) -> SessionSummaryDTO:
        return self._summary(self.get_session(session_id))

    def reset_session(self, session_id: str) -> SessionSummaryDTO:
        session = self.get_session(session_id)
        session.reset()
        return self._summary(session)

    def delete_session(self, session_id: str) -> None:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session_id: {session_id}")
        del self._sessions[session_id]

    def _summary(self, s: MotionSession) -> SessionSummaryDTO:
        return SessionSummaryDTO(
            session_id=s.session_id,
            name=s.name,
            filter_profile=s.filter_profile,
            coord_mode=s.coord_mode,
            source_type=s.source_type,
            frame_count=s.frame_count,
            valid_frame_count=s.valid_frame_count,
            squat_count=s.pipeline.detector.squat_count,
            jump_count=s.pipeline.detector.jump_count,
            detector_state=s.pipeline.detector.state.value,
            created_at_iso=s.created_at_iso,
            last_timestamp_ms=s.latest_result.timestamp_ms if s.latest_result else None,
        )

    def _record_rom(
        self,
        session: MotionSession,
        processed: Any,
        flexion: JointAngles | None,
        use_3d: bool,
    ) -> None:
        def _push(key: str, val: float) -> None:
            if math.isfinite(val):
                session.rom_series[key].append(val)

        if flexion is not None:
            for side_val in (flexion.left_elbow, flexion.right_elbow):
                _push("elbow_flex", side_val)
            for side_val in (flexion.left_hip, flexion.right_hip):
                _push("hip_flex", side_val)
            for side_val in (flexion.left_knee, flexion.right_knee):
                _push("knee_flex", side_val)

        joints = processed.world_joints if use_3d else processed.joints
        validity = processed.world_joint_validity if use_3d else processed.joint_validity

        def _angle(a: str, b: str, c: str) -> float:
            if not (validity.get(a) and validity.get(b) and validity.get(c)):
                return math.nan
            if use_3d:
                return compute_angle_3d(joints[a], joints[b], joints[c])
            return compute_angle_2d(
                joints[a],
                joints[b],
                joints[c],
                image_width=processed.image_width,
                image_height=processed.image_height,
            )

        # Shoulder elevation: angle between trunk (hip→shoulder) and upper arm (shoulder→elbow)
        for hip, sh, el in (
            ("left_hip", "left_shoulder", "left_elbow"),
            ("right_hip", "right_shoulder", "right_elbow"),
        ):
            _push("shoulder_elev", _angle(hip, sh, el))

        # Ankle dorsi/plantar relative to 90° neutral using knee→ankle→foot_index
        for knee, ankle, toe in (
            ("left_knee", "left_ankle", "left_foot_index"),
            ("right_knee", "right_ankle", "right_foot_index"),
        ):
            ank_ang = _angle(knee, ankle, toe)
            if math.isfinite(ank_ang):
                if ank_ang <= 90.0:
                    _push("ankle_dorsi", 90.0 - ank_ang)
                else:
                    _push("ankle_plantar", ank_ang - 90.0)

    def ingest_pose_frame(
        self,
        session_id: str,
        frame: PoseFrame,
        *,
        source_type: str = "live_frames",
    ) -> FrameResultDTO:
        session = self.get_session(session_id)
        session.source_type = source_type

        prev_state = session.pipeline.detector.state.value
        processed = preprocess_frame(
            frame,
            min_visibility=session.pipeline.min_visibility,
            min_presence=session.pipeline.min_presence,
        )
        out = session.pipeline.process_frame(frame)
        session.frame_count += 1
        if out.tracking_valid:
            session.valid_frame_count += 1

        use_3d = out.coord_mode == "world_3d"
        if out.tracking_valid:
            self._record_rom(session, processed, out.flexion_angles, use_3d)

        # Raw knee flexion & raw hip velocity for Signal Processing Lab
        raw_knees: list[float] = []
        if out.flexion_angles is not None:
            raw_knees = [
                v
                for v in (out.flexion_angles.left_knee, out.flexion_angles.right_knee)
                if math.isfinite(v)
            ]
        raw_knee = sum(raw_knees) / len(raw_knees) if raw_knees else None

        raw_vel: float | None = None
        if out.tracking_valid and math.isfinite(processed.hip_center.y):
            if session._prev_raw_hip_y is not None and session._prev_raw_ts is not None:
                dt = float(frame.timestamp_ms - session._prev_raw_ts)
                if dt > 0:
                    raw_vel = compute_vertical_velocity(
                        processed.hip_center.y, session._prev_raw_hip_y, dt, y_down=True
                    )
            else:
                raw_vel = 0.0
            session._prev_raw_hip_y = processed.hip_center.y
            session._prev_raw_ts = frame.timestamp_ms
        else:
            session._prev_raw_hip_y = None
            session._prev_raw_ts = None

        outlier_flag = False
        if raw_knee is not None and session._prev_raw_knee is not None:
            if abs(raw_knee - session._prev_raw_knee) >= 35.0:
                outlier_flag = True
        if raw_knee is not None:
            session._prev_raw_knee = raw_knee

        session.signal_history.append(
            SignalPointDTO(
                frame_id=out.frame_id,
                timestamp_ms=out.timestamp_ms,
                raw_knee_flexion_deg=_clean_float(raw_knee),
                filtered_knee_flexion_deg=_clean_float(out.metrics.smoothed_knee_flexion_deg),
                raw_hip_velocity=_clean_float(raw_vel),
                filtered_hip_velocity=_clean_float(out.metrics.vertical_velocity),
                hip_height=_clean_float(out.metrics.hip_height),
                tracking_valid=out.tracking_valid,
                outlier_flag=outlier_flag,
            )
        )

        # Track squat descent / bottom / ascent phases using actual detector transitions
        cur_state = out.detector_state
        cur_knee = out.metrics.smoothed_knee_flexion_deg
        hip_vals = (
            [v for v in (out.flexion_angles.left_hip, out.flexion_angles.right_hip) if math.isfinite(v)]
            if out.flexion_angles is not None
            else []
        )
        cur_hip = sum(hip_vals) / len(hip_vals) if hip_vals else None
        if prev_state != "squatting" and cur_state == "squatting":
            session._pending_squat_start = out.timestamp_ms
            session._pending_squat_bottom_ts = out.timestamp_ms
            session._pending_squat_peak_knee = cur_knee if math.isfinite(cur_knee) else 0.0
            session._pending_squat_peak_hip = cur_hip
        elif cur_state == "squatting":
            if math.isfinite(cur_knee) and cur_knee > session._pending_squat_peak_knee:
                session._pending_squat_peak_knee = cur_knee
                session._pending_squat_bottom_ts = out.timestamp_ms
            if cur_hip is not None and (
                session._pending_squat_peak_hip is None or cur_hip > session._pending_squat_peak_hip
            ):
                session._pending_squat_peak_hip = cur_hip

        events_dto: list[BiomechEventDTO] = []
        for ev in out.events:
            dto = BiomechEventDTO(
                event_type=ev.event_type,
                timestamp_ms=ev.timestamp_ms,
                metadata=dict(ev.metadata),
            )
            events_dto.append(dto)
            session.event_timeline.append(dto)

            if ev.event_type == "squat_rep":
                duration_ms = int(ev.metadata.get("duration_ms", 0))
                end_ms = ev.timestamp_ms
                start_ms = (
                    session._pending_squat_start
                    if session._pending_squat_start is not None
                    else end_ms - duration_ms
                )
                bottom_ts = session._pending_squat_bottom_ts
                descent_ms = (bottom_ts - start_ms) if bottom_ts is not None and bottom_ts >= start_ms else None
                ascent_ms = (end_ms - bottom_ts) if bottom_ts is not None and end_ms >= bottom_ts else None
                session.squat_reps.append(
                    SquatRepDTO(
                        rep=len(session.squat_reps) + 1,
                        start_ms=start_ms,
                        bottom_ms=bottom_ts,
                        end_ms=end_ms,
                        duration_ms=duration_ms,
                        descent_ms=descent_ms,
                        ascent_ms=ascent_ms,
                        max_knee_flexion_deg=round(float(ev.metadata.get("max_flexion_deg", 0.0)), 2),
                        min_included_knee_deg=round(float(ev.metadata.get("min_knee_deg", 180.0)), 2),
                        max_hip_flexion_deg=_clean_float(session._pending_squat_peak_hip),
                        depth_class=str(ev.metadata.get("depth_class", "unknown")),
                    )
                )
                session._pending_squat_start = None
                session._pending_squat_bottom_ts = None
                session._pending_squat_peak_knee = 0.0
                session._pending_squat_peak_hip = None
            elif ev.event_type == "takeoff":
                session._pending_takeoff_from_cm = bool(ev.metadata.get("from_countermovement", 0))
            elif ev.event_type == "landing":
                takeoff_ts = int(ev.metadata.get("takeoff_time_ms", ev.timestamp_ms))
                session.jump_records.append(
                    JumpRecordDTO(
                        jump=len(session.jump_records) + 1,
                        takeoff_ms=takeoff_ts,
                        landing_ms=ev.timestamp_ms,
                        flight_time_ms=round(float(ev.metadata.get("airtime_ms", 0.0)), 2),
                        jump_height_m=round(float(ev.metadata.get("jump_height_m", 0.0)), 4),
                        from_countermovement=session._pending_takeoff_from_cm,
                    )
                )
                session._pending_takeoff_from_cm = False
            elif ev.event_type in ("squat_aborted", "tracking_lost"):
                session._pending_squat_start = None
                session._pending_squat_bottom_ts = None
                session._pending_squat_peak_knee = 0.0
                session._pending_squat_peak_hip = None

        invalid_landmarks = sorted(
            name for name, valid in processed.joint_validity.items() if not valid
        )
        effective_angles = out.angles
        effective_flexion = out.flexion_angles
        if not out.tracking_valid and processed.joints:
            use_3d_partial = processed.has_valid_world_landmarks and session.pipeline.coord_mode in (
                "auto",
                "world_3d",
            )
            partial_joints = processed.world_joints if use_3d_partial else processed.joints
            partial_validity = processed.world_joint_validity if use_3d_partial else processed.joint_validity
            effective_angles = compute_joint_angles(
                partial_joints,
                use_3d=use_3d_partial,
                image_width=processed.image_width,
                image_height=processed.image_height,
                joint_validity=partial_validity,
                as_flexion=False,
            )
            effective_flexion = to_flexion_angles(effective_angles)
        result = FrameResultDTO(
            timestamp_ms=out.timestamp_ms,
            frame_id=out.frame_id,
            confidence=round(out.confidence, 4),
            lower_body_confidence=round(processed.lower_body_confidence, 4),
            tracking_valid=out.tracking_valid,
            coord_mode=out.coord_mode,
            angle_convention=out.angle_convention,
            detector_state=out.detector_state,
            in_air=out.in_air,
            squat_count=out.squat_count,
            jump_count=out.jump_count,
            angles=_angles_to_dto(effective_angles),
            flexion_angles=_angles_to_dto(effective_flexion),
            metrics=FrameMetricsDTO(
                leg_extension=_clean_float(out.metrics.leg_extension),
                vertical_velocity=round(out.metrics.vertical_velocity, 4),
                knee_angular_velocity=round(out.metrics.knee_angular_velocity, 4),
                smoothed_knee_angle=_clean_float(out.metrics.smoothed_knee_angle),
                smoothed_knee_flexion_deg=_clean_float(out.metrics.smoothed_knee_flexion_deg),
                hip_height=_clean_float(out.metrics.hip_height),
                last_flight_time_ms=round(out.metrics.last_flight_time_ms, 2),
                last_jump_height_m=round(out.metrics.last_jump_height_m, 4),
            ),
            events=events_dto,
            invalid_landmarks=invalid_landmarks,
            process_time_ms=round(out.process_time_ms, 4),
            landmarks=[
                LandmarkDTO(
                    x=round(lm.x, 5),
                    y=round(lm.y, 5),
                    z=round(lm.z, 5),
                    visibility=round(lm.visibility, 4),
                    presence=round(lm.presence, 4),
                )
                for lm in frame.landmarks
            ],
        )
        session.latest_result = result
        return result

    def ingest_dto_frames(
        self,
        session_id: str,
        frames: list[PoseFrameDTO],
        *,
        source_type: str = "uploaded_frames",
    ) -> list[FrameResultDTO]:
        results: list[FrameResultDTO] = []
        for dto in frames:
            pf = PoseFrame(
                timestamp_ms=dto.timestamp_ms,
                frame_id=dto.frame_id,
                image_width=dto.image_width,
                image_height=dto.image_height,
                landmarks=[
                    Landmark(
                        x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility, presence=lm.presence
                    )
                    for lm in dto.landmarks
                ],
                world_landmarks=[
                    Landmark(
                        x=lm.x, y=lm.y, z=lm.z, visibility=lm.visibility, presence=lm.presence
                    )
                    for lm in dto.world_landmarks
                ],
            )
            results.append(self.ingest_pose_frame(session_id, pf, source_type=source_type))
        return results

    def load_jsonl_file(self, session_id: str, jsonl_path: Path) -> dict[str, Any]:
        if not jsonl_path.exists():
            raise FileNotFoundError(f"JSONL trace not found: {jsonl_path}")
        frames = load_frames_jsonl(jsonl_path)
        if not frames:
            raise ValueError(f"JSONL trace is empty: {jsonl_path}")
        session = self.get_session(session_id)
        session.reset()
        results = [
            self.ingest_pose_frame(session_id, frame, source_type=f"jsonl:{jsonl_path.name}")
            for frame in frames
        ]
        return {
            "session": self._summary(session),
            "frames_processed": len(results),
            "latest": results[-1] if results else None,
        }

    def process_uploaded_jsonl_bytes(
        self, session_id: str, content: bytes, filename: str
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        text = content.decode("utf-8")
        frames: list[PoseFrame] = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at line {line_no}: {exc}") from exc
            frames.append(PoseFrame.from_dict(payload))
        if not frames:
            raise ValueError("Uploaded JSONL contains 0 frames.")
        session.reset()
        results = [
            self.ingest_pose_frame(session_id, frame, source_type=f"jsonl:{filename}")
            for frame in frames
        ]
        return {
            "session": self._summary(session),
            "frames_processed": len(results),
            "latest": results[-1] if results else None,
        }

    def process_uploaded_video(
        self,
        session_id: str,
        content: bytes,
        filename: str,
        model_path: Path | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id)
        mp_status = self.get_mediapipe_status(override_model_path=model_path)

        if not mp_status.dependencies_installed:
            missing = []
            if not mp_status.mediapipe_installed:
                missing.append("mediapipe")
            if not mp_status.opencv_installed:
                missing.append("opencv-python")
            raise RuntimeError(
                f"Python dependency missing ({', '.join(missing)}). "
                "Install with: pip install -r requirements.txt"
            )

        if not mp_status.model_valid:
            raise RuntimeError(
                mp_status.model_error
                or f"Local MediaPipe model unavailable at {mp_status.configured_model_path}"
            )

        resolved_model = Path(mp_status.configured_model_path)
        suffix = Path(filename).suffix.lower() or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        try:
            session.reset()
            results = [
                self.ingest_pose_frame(session_id, frame, source_type=f"video:{filename}")
                for frame in extract_frames_from_video(tmp_path, resolved_model)
            ]
        finally:
            tmp_path.unlink(missing_ok=True)

        return {
            "session": self._summary(session),
            "frames_processed": len(results),
            "latest": results[-1] if results else None,
        }

    def get_rom_references(self) -> RomReferencesConfig:
        return self._rom_references

    def update_rom_references(self, config: RomReferencesConfig) -> RomReferencesConfig:
        self._rom_references = config
        return self._rom_references

    def get_rom_assessment(self, session_id: str) -> RomAssessmentDTO:
        session = self.get_session(session_id)
        has_data = session.valid_frame_count > 0
        latest_flex = session.latest_result.flexion_angles if session.latest_result else None

        def _range_status(
            samples: list[float], ref_min: float, ref_max: float
        ) -> tuple[float | None, float | None, str]:
            if not samples:
                return None, None, "unavailable"
            lo, hi = min(samples), max(samples)
            if hi > ref_max:
                return round(lo, 2), round(hi, 2), "above_range"
            if hi < ref_min:
                return round(lo, 2), round(hi, 2), "below_range"
            return round(lo, 2), round(hi, 2), "within_range"

        joints_out: list[MeasuredRomJointDTO] = []
        for j_ref in self._rom_references.joints:
            movs: list[MeasuredRomMovementDTO] = []
            for m in j_ref.movements:
                measured_min: float | None = None
                measured_max: float | None = None
                current_val: float | None = None
                status: Literal["within_range", "below_range", "above_range", "unavailable"] = "unavailable"

                if has_data and m.supported_by_engine:
                    key_map = {
                        ("shoulder", "Flexion / Elevation"): ("shoulder_elev", None),
                        ("elbow", "Flexion"): ("elbow_flex", latest_flex.left_elbow if latest_flex else None),
                        ("elbow", "Extension"): ("elbow_flex", latest_flex.left_elbow if latest_flex else None),
                        ("hip", "Flexion"): ("hip_flex", latest_flex.left_hip if latest_flex else None),
                        ("knee", "Flexion"): ("knee_flex", latest_flex.left_knee if latest_flex else None),
                        ("knee", "Extension"): ("knee_flex", latest_flex.left_knee if latest_flex else None),
                        ("ankle", "Dorsiflexion"): ("ankle_dorsi", None),
                        ("ankle", "Plantarflexion"): ("ankle_plantar", None),
                    }
                    entry = key_map.get((j_ref.joint, m.movement))
                    if entry is not None:
                        series_key, cur = entry
                        measured_min, measured_max, status = _range_status(
                            session.rom_series.get(series_key, []), m.min_deg, m.max_deg
                        )
                        current_val = cur

                movs.append(
                    MeasuredRomMovementDTO(
                        movement=m.movement,
                        ref_min_deg=m.min_deg,
                        ref_max_deg=m.max_deg,
                        measured_min_deg=measured_min,
                        measured_max_deg=measured_max,
                        current_deg=current_val,
                        status=status,
                        note=m.measurement_note,
                        supported_by_engine=m.supported_by_engine,
                    )
                )
            joints_out.append(
                MeasuredRomJointDTO(
                    joint=j_ref.joint,
                    label=j_ref.label,
                    axis_note=j_ref.axis_note,
                    movements=movs,
                )
            )

        return RomAssessmentDTO(
            session_id=session.session_id,
            has_data=has_data,
            coord_mode=session.latest_result.coord_mode if session.latest_result else session.coord_mode,
            angle_convention="anatomical_flexion_deg (0° = neutral)",
            joints=joints_out,
        )

    def get_squat_analytics(self, session_id: str) -> SquatAnalyticsDTO:
        session = self.get_session(session_id)
        reps = session.squat_reps
        depth_dist: dict[str, int] = {}
        for r in reps:
            depth_dist[r.depth_class] = depth_dist.get(r.depth_class, 0) + 1

        knee_peaks = [r.max_knee_flexion_deg for r in reps]
        durations = [float(r.duration_ms) for r in reps]

        return SquatAnalyticsDTO(
            session_id=session.session_id,
            has_data=session.valid_frame_count > 0,
            rep_count=len(reps),
            consistency_knee_std_deg=round(statistics.pstdev(knee_peaks), 2) if len(knee_peaks) > 1 else None,
            consistency_duration_std_ms=round(statistics.pstdev(durations), 1) if len(durations) > 1 else None,
            mean_duration_ms=round(statistics.fmean(durations), 1) if durations else None,
            mean_max_knee_flexion_deg=round(statistics.fmean(knee_peaks), 2) if knee_peaks else None,
            depth_distribution=depth_dist,
            reps=reps,
            depth_reference=self._rom_references.squat_depth_table,
        )

    def get_jump_analytics(self, session_id: str) -> JumpAnalyticsDTO:
        session = self.get_session(session_id)
        jumps = session.jump_records
        flights = [j.flight_time_ms for j in jumps]
        heights = [j.jump_height_m for j in jumps]
        return JumpAnalyticsDTO(
            session_id=session.session_id,
            has_data=session.valid_frame_count > 0,
            jump_count=len(jumps),
            mean_flight_time_ms=round(statistics.fmean(flights), 2) if flights else None,
            max_jump_height_m=round(max(heights), 4) if heights else None,
            last_flight_time_ms=round(session.pipeline.detector.last_flight_time_ms, 2),
            last_jump_height_m=round(session.pipeline.detector.last_jump_height_m, 4),
            jumps=jumps,
            timeline=list(session.event_timeline),
        )

    def get_signal_lab(self, session_id: str) -> SignalLabDTO:
        session = self.get_session(session_id)
        pts = list(session.signal_history)
        raw_k = [p.raw_knee_flexion_deg if p.raw_knee_flexion_deg is not None else math.nan for p in pts]
        filt_k = [
            p.filtered_knee_flexion_deg if p.filtered_knee_flexion_deg is not None else math.nan
            for p in pts
        ]
        ts = [p.timestamp_ms for p in pts]

        raw_finite = [v for v in raw_k if math.isfinite(v)]
        filt_finite = [v for v in filt_k if math.isfinite(v)]
        raw_std = statistics.pstdev(raw_finite) if len(raw_finite) > 1 else None
        filt_std = statistics.pstdev(filt_finite) if len(filt_finite) > 1 else None
        red = ((1.0 - (filt_std / raw_std)) * 100.0) if (raw_std and filt_std is not None and raw_std > 0) else None
        lag = estimate_phase_lag_ms(raw_k, filt_k, ts)
        att = estimate_peak_rom_attenuation_deg(raw_k, filt_k)

        return SignalLabDTO(
            session_id=session.session_id,
            has_data=bool(pts),
            filter_profile=session.filter_profile,
            point_count=len(pts),
            raw_jitter_std_deg=round(raw_std, 4) if raw_std is not None else None,
            filtered_jitter_std_deg=round(filt_std, 4) if filt_std is not None else None,
            jitter_reduction_pct=round(red, 2) if red is not None else None,
            estimated_phase_lag_ms=round(lag, 2) if lag is not None else None,
            peak_rom_attenuation_deg=round(att, 3) if att is not None else None,
            outlier_frames_detected=sum(1 for p in pts if p.outlier_flag),
            points=pts,
        )

    def run_benchmark(
        self,
        *,
        mode: Literal["auto", "trace", "synthetic", "fault"],
        filter_mode: Literal["one_euro", "moving_average", "compare"],
        include_faults: bool,
        seed: int,
        squat_tol_ms: int,
        jump_tol_ms: int,
    ) -> dict[str, Any]:
        report = build_report(
            mode=mode,
            trace_path=DEFAULT_TRACE_PATH,
            ground_truth_path=DEFAULT_GT_PATH,
            filter_mode=filter_mode,
            include_faults=include_faults,
            seed=seed,
            squat_tol_ms=squat_tol_ms,
            jump_tol_ms=jump_tol_ms,
        )
        self._latest_benchmark = report
        return report

    def get_latest_benchmark(self) -> dict[str, Any] | None:
        return self._latest_benchmark

    @staticmethod
    def _has_pkg(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    @staticmethod
    def _find_local_models() -> list[str]:
        if not MODELS_DIR.exists():
            return []
        return sorted(str(p.relative_to(REPO_ROOT)) for p in MODELS_DIR.glob("*.task"))

    def _find_default_local_model(self) -> Path | None:
        if not MODELS_DIR.exists():
            return None
        matches = sorted(MODELS_DIR.glob("*.task"))
        return matches[0] if matches else None

    def _resolve_model_path(
        self, override_model_path: Path | None = None
    ) -> tuple[Path, Literal["env:POSE_MODEL_PATH", "default", "override"]]:
        if override_model_path is not None:
            p = override_model_path.expanduser()
            resolved = p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
            return resolved, "override"

        env_raw = os.environ.get("POSE_MODEL_PATH", "").strip()
        if env_raw:
            p = Path(env_raw).expanduser()
            resolved = p.resolve() if p.is_absolute() else (REPO_ROOT / p).resolve()
            return resolved, "env:POSE_MODEL_PATH"

        return DEFAULT_MODEL_PATH, "default"

    def get_mediapipe_status(
        self,
        *,
        override_model_path: Path | None = None,
        probe_load: bool = False,
    ) -> MediaPipeStatusDTO:
        """Report exact dependency, model-path, and local load status without auto-downloading."""
        mp_ok = self._has_pkg("mediapipe")
        cv2_ok = self._has_pkg("cv2")
        deps_ok = mp_ok and cv2_ok

        model_path, source = self._resolve_model_path(override_model_path)
        model_found = model_path.exists() and model_path.is_file()
        model_valid = False
        model_loaded = False
        model_error: str | None = None
        recovery_steps: list[str] = []

        if not deps_ok:
            missing = []
            if not mp_ok:
                missing.append("mediapipe")
            if not cv2_ok:
                missing.append("opencv-python")
            recovery_steps.append(f"Install missing Python package(s): pip install {' '.join(missing)}")

        if not model_found:
            model_error = f"Model file not found at {model_path}"
            recovery_steps.append(
                f"Download pose_landmarker_lite.task locally and place it at {DEFAULT_MODEL_PATH}"
            )
            recovery_steps.append(
                "Or set POSE_MODEL_PATH=/absolute/path/to/pose_landmarker_lite.task before starting uvicorn"
            )
        elif model_path.suffix.lower() != ".task":
            model_error = f"Invalid model extension '{model_path.suffix}' at {model_path} (expected .task)"
            recovery_steps.append("Provide a valid MediaPipe Pose Landmarker '.task' bundle.")
        elif model_path.stat().st_size == 0:
            model_error = f"Model file is empty (0 bytes): {model_path}"
            recovery_steps.append("Re-download the complete '.task' model bundle locally.")
        else:
            model_valid = True

        if not deps_ok:
            model_status: Literal[
                "model_loaded", "model_found", "model_unavailable", "dependencies_missing"
            ] = "dependencies_missing"
            if model_error is None:
                model_error = "Python dependencies for MediaPipe video inference are missing."
        elif not model_valid:
            model_status = "model_unavailable"
        else:
            model_status = "model_found"
            if probe_load:
                try:
                    from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
                    from mediapipe.tasks.python import vision  # type: ignore[import-not-found]

                    opts = vision.PoseLandmarkerOptions(
                        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                        running_mode=vision.RunningMode.VIDEO,
                        num_poses=1,
                    )
                    landmarker = vision.PoseLandmarker.create_from_options(opts)
                    landmarker.close()
                    model_loaded = True
                    model_status = "model_loaded"
                except Exception as exc:
                    model_status = "model_unavailable"
                    model_error = f"Failed to initialize MediaPipe PoseLandmarker: {exc}"
                    recovery_steps.append(
                        "Verify the .task model file is compatible with the installed mediapipe version."
                    )

        return MediaPipeStatusDTO(
            mediapipe_installed=mp_ok,
            opencv_installed=cv2_ok,
            dependencies_installed=deps_ok,
            configured_model_path=str(model_path),
            model_path_source=source,
            model_found=model_found,
            model_valid=model_valid,
            model_loaded=model_loaded,
            model_status=model_status,
            model_error=model_error,
            recovery_steps=recovery_steps,
        )

    def get_diagnostics(self) -> DiagnosticsDTO:
        mp_status = self.get_mediapipe_status()
        pkgs = {
            name: self._has_pkg(name)
            for name in ("numpy", "mediapipe", "cv2", "fastapi", "uvicorn", "pytest")
        }
        return DiagnosticsDTO(
            status="ok",
            python_version=sys.version.split()[0],
            packages=pkgs,
            local_models_found=self._find_local_models(),
            mediapipe=mp_status,
            recorded_trace_exists=DEFAULT_TRACE_PATH.exists(),
            recorded_trace_path="data/recorded_session.jsonl",
            ground_truth_exists=DEFAULT_GT_PATH.exists(),
            active_sessions=len(self._sessions),
            latency_budget_p99_ms=2.0,
            frame_budget_60fps_ms=16.67,
            latest_benchmark_available=self._latest_benchmark is not None,
            local_inference_only=True,
        )
