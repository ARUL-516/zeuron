from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import app, service
from tests.conftest import make_articulated_frame


class TestMediaPipeStatusAndVideoUpload:
    def test_missing_dependencies_reported_separately_from_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        model = tmp_path / "pose_landmarker_lite.task"
        model.write_bytes(b"fake-task-bytes")
        monkeypatch.setenv("POSE_MODEL_PATH", str(model))
        monkeypatch.setattr(service, "_has_pkg", lambda name: name == "numpy")

        st = service.get_mediapipe_status()
        assert st.dependencies_installed is False
        assert st.mediapipe_installed is False
        assert st.opencv_installed is False
        assert st.model_found is True
        assert st.model_valid is True
        assert st.model_status == "dependencies_missing"
        assert st.model_path_source == "env:POSE_MODEL_PATH"
        assert any("pip install" in step for step in st.recovery_steps)

    def test_deps_present_missing_model_does_not_blame_mediapipe(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        missing = tmp_path / "missing_pose.task"
        monkeypatch.setenv("POSE_MODEL_PATH", str(missing))
        monkeypatch.setattr(service, "_has_pkg", lambda name: True)

        st = service.get_mediapipe_status()
        assert st.dependencies_installed is True
        assert st.mediapipe_installed is True
        assert st.opencv_installed is True
        assert st.model_found is False
        assert st.model_valid is False
        assert st.model_status == "model_unavailable"
        assert "not found" in (st.model_error or "").lower()

        client = TestClient(app)
        sid = client.post("/api/sessions", json={"name": "NoModel"}).json()["session_id"]
        resp = client.post(
            f"/api/sessions/{sid}/video",
            files={"file": ("clip.mp4", b"mp4-bytes", "video/mp4")},
        )
        assert resp.status_code == 503
        assert "not found" in resp.json()["detail"].lower()
        assert "dependency missing" not in resp.json()["detail"].lower()
        client.delete(f"/api/sessions/{sid}")

    def test_invalid_extension_and_empty_model_rejected(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(service, "_has_pkg", lambda name: True)

        bad_ext = tmp_path / "model.onnx"
        bad_ext.write_bytes(b"onnx")
        st_ext = service.get_mediapipe_status(override_model_path=bad_ext)
        assert st_ext.model_valid is False
        assert st_ext.model_status == "model_unavailable"
        assert ".task" in (st_ext.model_error or "")

        empty = tmp_path / "empty.task"
        empty.write_bytes(b"")
        st_empty = service.get_mediapipe_status(override_model_path=empty)
        assert st_empty.model_valid is False
        assert "empty" in (st_empty.model_error or "").lower()

    def test_valid_local_model_reports_found_and_routes_uploaded_video(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        model = tmp_path / "pose_landmarker_lite.task"
        model.write_bytes(b"valid-task-content")
        monkeypatch.setenv("POSE_MODEL_PATH", str(model))
        monkeypatch.setattr(service, "_has_pkg", lambda name: True)

        client = TestClient(app)
        health = client.get("/api/health").json()
        assert health["local_video_inference_ready"] is True
        assert health["mediapipe"]["model_status"] == "model_found"
        assert health["mediapipe"]["configured_model_path"] == str(model.resolve())

        diag = client.get("/api/diagnostics").json()
        assert diag["mediapipe"]["model_valid"] is True

        # Mock only the external video extraction iterator boundary to verify end-to-end routing.
        monkeypatch.setattr(
            "backend.service.extract_frames_from_video",
            lambda video_path, model_path: iter(
                [
                    make_articulated_frame(timestamp_ms=0, frame_id=0, knee_flexion_deg=5.0),
                    make_articulated_frame(timestamp_ms=33, frame_id=1, knee_flexion_deg=10.0),
                ]
            ),
        )
        sid = client.post("/api/sessions", json={"name": "ValidVideo"}).json()["session_id"]
        resp = client.post(
            f"/api/sessions/{sid}/video",
            files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["frames_processed"] == 2
        assert body["session"]["source_type"] == "video:clip.mp4"
        client.delete(f"/api/sessions/{sid}")

    def test_probe_endpoint_returns_structured_status(self) -> None:
        client = TestClient(app)
        resp = client.post("/api/mediapipe/probe")
        assert resp.status_code == 200
        data = resp.json()
        assert "mediapipe_installed" in data
        assert "opencv_installed" in data
        assert "configured_model_path" in data
        assert "model_status" in data
