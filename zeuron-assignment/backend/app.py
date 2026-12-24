"""FastAPI application for Zeuron Motion Lab (100% local inference)."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    CreateSessionRequest,
    DiagnosticsDTO,
    FrameResultDTO,
    HealthDTO,
    IngestFramesRequest,
    JumpAnalyticsDTO,
    LoadTraceRequest,
    MediaPipeStatusDTO,
    PoseFrameDTO,
    RomAssessmentDTO,
    RomReferencesConfig,
    RunBenchmarkRequest,
    SessionSummaryDTO,
    SignalLabDTO,
    SquatAnalyticsDTO,
)
from backend.service import MotionLabService, REPO_ROOT

API_VERSION = "1.0.0"

app = FastAPI(
    title="Zeuron Motion Lab API",
    description="Real-time local biomechanics intelligence backend wrapping biomechanics/.",
    version=API_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = MotionLabService()


def _not_found(exc: KeyError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


@app.get("/api/health", response_model=HealthDTO)
def health() -> HealthDTO:
    diag = service.get_diagnostics()
    video_ready = diag.mediapipe.dependencies_installed and diag.mediapipe.model_valid
    return HealthDTO(
        status="ok",
        service="zeuron-motion-lab",
        version=API_VERSION,
        timestamp_iso=datetime.now(timezone.utc).isoformat(),
        active_sessions=diag.active_sessions,
        engine_ready=True,
        local_video_inference_ready=video_ready,
        mediapipe=diag.mediapipe,
        details={
            "local_models_found": diag.local_models_found,
            "recorded_trace_exists": diag.recorded_trace_exists,
        },
    )


@app.post("/api/mediapipe/probe", response_model=MediaPipeStatusDTO)
def probe_mediapipe(model_path: str | None = Form(default=None)) -> MediaPipeStatusDTO:
    """Explicitly test loading the local MediaPipe model without crashing startup."""
    override = Path(model_path).expanduser() if model_path else None
    return service.get_mediapipe_status(override_model_path=override, probe_load=True)


@app.get("/api/diagnostics", response_model=DiagnosticsDTO)
def diagnostics() -> DiagnosticsDTO:
    return service.get_diagnostics()


@app.get("/api/sessions", response_model=list[SessionSummaryDTO])
def list_sessions() -> list[SessionSummaryDTO]:
    return service.list_sessions()


@app.post("/api/sessions", response_model=SessionSummaryDTO, status_code=201)
def create_session(req: CreateSessionRequest) -> SessionSummaryDTO:
    return service.create_session(req)


@app.get("/api/sessions/{session_id}", response_model=SessionSummaryDTO)
def get_session(session_id: str) -> SessionSummaryDTO:
    try:
        return service.get_session_summary(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.post("/api/sessions/{session_id}/reset", response_model=SessionSummaryDTO)
def reset_session(session_id: str) -> SessionSummaryDTO:
    try:
        return service.reset_session(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.delete("/api/sessions/{session_id}", status_code=204)
def delete_session(session_id: str) -> None:
    try:
        service.delete_session(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.post("/api/sessions/{session_id}/frames", response_model=list[FrameResultDTO])
def ingest_frames(session_id: str, req: IngestFramesRequest) -> list[FrameResultDTO]:
    try:
        return service.ingest_dto_frames(session_id, req.frames, source_type="api_frames")
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.post("/api/sessions/{session_id}/load-trace")
def load_local_trace(session_id: str, req: LoadTraceRequest) -> dict[str, Any]:
    path = (REPO_ROOT / req.trace_path).resolve()
    if REPO_ROOT not in path.parents and path != REPO_ROOT:
        raise HTTPException(status_code=400, detail="trace_path must stay inside repository root")
    try:
        return service.load_jsonl_file(session_id, path)
    except KeyError as exc:
        raise _not_found(exc) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/jsonl")
async def upload_jsonl(session_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read()
    try:
        return service.process_uploaded_jsonl_bytes(
            session_id, content, file.filename or "uploaded.jsonl"
        )
    except KeyError as exc:
        raise _not_found(exc) from exc
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/video")
async def upload_video(
    session_id: str,
    file: UploadFile = File(...),
    model_path: str | None = Form(default=None),
) -> dict[str, Any]:
    content = await file.read()
    resolved_model: Path | None = None
    if model_path:
        resolved_model = Path(model_path).expanduser()

    try:
        return service.process_uploaded_video(
            session_id, content, file.filename or "upload.mp4", model_path=resolved_model
        )
    except KeyError as exc:
        raise _not_found(exc) from exc
    except RuntimeError as exc:
        # Missing local mediapipe / cv2 / .task model — never fabricate detections.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/api/sessions/{session_id}/live")
async def live_stream(websocket: WebSocket, session_id: str) -> None:
    try:
        service.get_session(session_id)
    except KeyError:
        await websocket.close(code=4404, reason="Unknown session_id")
        return

    await websocket.accept()
    try:
        while True:
            payload = await websocket.receive_json()
            dto = PoseFrameDTO.model_validate(payload)
            result = service.ingest_dto_frames(session_id, [dto], source_type="websocket_live")[0]
            await websocket.send_json(result.model_dump())
    except WebSocketDisconnect:
        return
    except Exception as exc:
        await websocket.send_json({"error": str(exc)})
        await websocket.close(code=1011)


@app.websocket("/api/sessions/{session_id}/live-webcam")
async def live_webcam_stream(websocket: WebSocket, session_id: str) -> None:
    """Receive binary JPEG webcam frames, run local MediaPipe PoseLandmarker, and return FrameResultDTO."""
    try:
        service.get_session(session_id)
    except KeyError:
        await websocket.close(code=4404, reason="Unknown session_id")
        return

    mp_status = service.get_mediapipe_status()
    if not mp_status.dependencies_installed or not mp_status.model_valid:
        await websocket.accept()
        await websocket.send_json({
            "error": mp_status.model_error or "Local MediaPipe dependencies or .task model missing."
        })
        await websocket.close(code=1011)
        return

    import cv2  # type: ignore[import-not-found]
    import mediapipe as mp  # type: ignore[import-not-found]
    import numpy as np
    from mediapipe.tasks import python as mp_python  # type: ignore[import-not-found]
    from mediapipe.tasks.python import vision  # type: ignore[import-not-found]
    from adapters.mediapipe_video_runner import mediapipe_result_to_pose_frame

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=mp_status.configured_model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(opts)
    await websocket.accept()

    start_ms = int(time.monotonic() * 1000)
    last_ts_ms = -1
    frame_idx = 0

    def _process_jpeg(raw_bytes: bytes, ts_ms: int, idx: int) -> dict[str, Any] | None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        mp_result = landmarker.detect_for_video(mp_image, ts_ms)
        pose_frame = mediapipe_result_to_pose_frame(
            mp_result,
            timestamp_ms=ts_ms,
            frame_id=idx,
            image_width=w,
            image_height=h,
        )
        res = service.ingest_pose_frame(session_id, pose_frame, source_type="live_webcam")
        return res.model_dump()

    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            now_ms = int(time.monotonic() * 1000) - start_ms
            ts_ms = now_ms if now_ms > last_ts_ms else last_ts_ms + 1
            last_ts_ms = ts_ms
            idx = frame_idx
            frame_idx += 1

            payload = await asyncio.to_thread(_process_jpeg, raw_bytes, ts_ms, idx)
            if payload is not None:
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        return
    except Exception as exc:
        try:
            await websocket.send_json({"error": str(exc)})
            await websocket.close(code=1011)
        except Exception:
            pass
    finally:
        landmarker.close()


@app.get("/api/sessions/{session_id}/metrics", response_model=FrameResultDTO | None)
def latest_metrics(session_id: str) -> FrameResultDTO | None:
    try:
        return service.get_session(session_id).latest_result
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.get("/api/sessions/{session_id}/rom", response_model=RomAssessmentDTO)
def rom_assessment(session_id: str) -> RomAssessmentDTO:
    try:
        return service.get_rom_assessment(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.get("/api/rom/references", response_model=RomReferencesConfig)
def get_rom_references() -> RomReferencesConfig:
    return service.get_rom_references()


@app.put("/api/rom/references", response_model=RomReferencesConfig)
def put_rom_references(config: RomReferencesConfig) -> RomReferencesConfig:
    return service.update_rom_references(config)


@app.get("/api/sessions/{session_id}/squats", response_model=SquatAnalyticsDTO)
def squat_analytics(session_id: str) -> SquatAnalyticsDTO:
    try:
        return service.get_squat_analytics(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.get("/api/sessions/{session_id}/jumps", response_model=JumpAnalyticsDTO)
def jump_analytics(session_id: str) -> JumpAnalyticsDTO:
    try:
        return service.get_jump_analytics(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.get("/api/sessions/{session_id}/signals", response_model=SignalLabDTO)
def signal_lab(session_id: str) -> SignalLabDTO:
    try:
        return service.get_signal_lab(session_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@app.get("/api/benchmarks/latest")
def latest_benchmark() -> dict[str, Any]:
    report = service.get_latest_benchmark()
    if report is None:
        return {"available": False, "report": None}
    return {"available": True, "report": report}


@app.post("/api/benchmarks/run")
def run_benchmark_endpoint(req: RunBenchmarkRequest) -> dict[str, Any]:
    try:
        report = service.run_benchmark(
            mode=req.mode,
            filter_mode=req.filter_mode,
            include_faults=req.include_faults,
            seed=req.seed,
            squat_tol_ms=req.squat_tol_ms,
            jump_tol_ms=req.jump_tol_ms,
        )
        return {"available": True, "report": report}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# Serve built frontend assets when frontend/dist exists (single-command demo mode).
_DIST_DIR = REPO_ROOT / "frontend" / "dist"
if _DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        candidate = _DIST_DIR / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(
            str(_DIST_DIR / "index.html"),
            headers={"Cache-Control": "no-store, must-revalidate"},
        )
