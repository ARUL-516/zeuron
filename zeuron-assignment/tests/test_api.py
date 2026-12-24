from __future__ import annotations

import json

from fastapi.testclient import TestClient

from backend.app import app
from tests.conftest import build_jump_sequence, build_squat_sequence, make_articulated_frame


def _frame_to_payload(frame) -> dict:
    return frame.to_dict()


class TestMotionLabAPI:
    def test_health_and_diagnostics(self) -> None:
        client = TestClient(app)
        h = client.get("/api/health")
        assert h.status_code == 200
        h_body = h.json()
        assert h_body["status"] == "ok"
        assert h_body["engine_ready"] is True

        d = client.get("/api/diagnostics")
        assert d.status_code == 200
        d_body = d.json()
        assert d_body["local_inference_only"] is True
        assert d_body["latency_budget_p99_ms"] == 2.0

    def test_session_lifecycle_frames_analytics_and_reset(self) -> None:
        client = TestClient(app)
        created = client.post(
            "/api/sessions",
            json={"name": "API Eval", "filter_profile": "one_euro", "coord_mode": "pixel_2d"},
        )
        assert created.status_code == 201
        sid = created.json()["session_id"]

        # Empty session reports honest unavailable state
        assert client.get(f"/api/sessions/{sid}/metrics").json() is None
        assert client.get(f"/api/sessions/{sid}/squats").json()["has_data"] is False
        assert client.get(f"/api/sessions/{sid}/jumps").json()["has_data"] is False
        assert client.get(f"/api/sessions/{sid}/rom").json()["has_data"] is False

        # Ingest real standing + 1 squat + 1 countermovement jump frames
        frames = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(10)
        ]
        sq = build_squat_sequence(start_ms=330, start_frame=10, peak_flexion_deg=100.0)
        frames.extend(sq)
        stand_ts = sq[-1].timestamp_ms + 33
        stand_fid = sq[-1].frame_id + 1
        for i in range(10):
            frames.append(
                make_articulated_frame(
                    timestamp_ms=stand_ts + i * 33,
                    frame_id=stand_fid + i,
                    knee_flexion_deg=5.0,
                )
            )
        jmp = build_jump_sequence(
            start_ms=stand_ts + 330,
            start_frame=stand_fid + 10,
            countermovement=True,
        )
        frames.extend(jmp)

        res = client.post(
            f"/api/sessions/{sid}/frames",
            json={"frames": [_frame_to_payload(f) for f in frames]},
        )
        assert res.status_code == 200
        assert len(res.json()) == len(frames)

        squats = client.get(f"/api/sessions/{sid}/squats").json()
        assert squats["has_data"] is True
        assert squats["rep_count"] == 1
        # Peak hip flexion during a 100° squat is ~50°, strictly higher than exit frame.
        assert squats["reps"][0]["max_hip_flexion_deg"] is not None
        assert squats["reps"][0]["max_hip_flexion_deg"] >= 40.0

        jumps = client.get(f"/api/sessions/{sid}/jumps").json()
        assert jumps["jump_count"] == 1
        assert jumps["jumps"][0]["flight_time_ms"] >= 120.0
        assert jumps["jumps"][0]["jump_height_m"] > 0.0

        signals = client.get(f"/api/sessions/{sid}/signals").json()
        assert signals["has_data"] is True
        assert signals["point_count"] == len(frames)

        rom = client.get(f"/api/sessions/{sid}/rom").json()
        assert rom["has_data"] is True
        joint_names = [j["joint"] for j in rom["joints"]]
        assert joint_names == ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]

        # Wrist stays honestly unavailable (requires Hand Landmarker)
        wrist = next(j for j in rom["joints"] if j["joint"] == "wrist")
        assert all(m["status"] == "unavailable" for m in wrist["movements"])

        # Reset clears everything cleanly
        assert client.post(f"/api/sessions/{sid}/reset").status_code == 200
        assert client.get(f"/api/sessions/{sid}/metrics").json() is None
        assert client.delete(f"/api/sessions/{sid}").status_code == 204
        assert client.get(f"/api/sessions/{sid}").status_code == 404

    def test_upload_jsonl_and_websocket_live(self) -> None:
        client = TestClient(app)
        sid = client.post("/api/sessions", json={"name": "JSONL"}).json()["session_id"]

        frames = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(5)
        ]
        jsonl_bytes = "\n".join(json.dumps(f.to_dict()) for f in frames).encode("utf-8")
        up = client.post(
            f"/api/sessions/{sid}/jsonl",
            files={"file": ("sample.jsonl", jsonl_bytes, "application/x-ndjson")},
        )
        assert up.status_code == 200
        assert up.json()["frames_processed"] == 5

        with client.websocket_connect(f"/api/sessions/{sid}/live") as ws:
            next_frame = make_articulated_frame(timestamp_ms=300, frame_id=10, knee_flexion_deg=45.0)
            ws.send_json(next_frame.to_dict())
            reply = ws.receive_json()
            assert reply["frame_id"] == 10
            assert reply["tracking_valid"] is True

        client.delete(f"/api/sessions/{sid}")

    def test_video_upload_returns_503_when_local_mediapipe_unavailable(self) -> None:
        client = TestClient(app)
        sid = client.post("/api/sessions", json={"name": "Video"}).json()["session_id"]
        resp = client.post(
            f"/api/sessions/{sid}/video",
            files={"file": ("test.mp4", b"fake-mp4", "video/mp4")},
        )
        assert resp.status_code == 503
        client.delete(f"/api/sessions/{sid}")

    def test_benchmarks_and_rom_reference_update(self) -> None:
        client = TestClient(app)
        bench = client.post(
            "/api/benchmarks/run",
            json={"mode": "synthetic", "filter_mode": "compare", "include_faults": True},
        )
        assert bench.status_code == 200
        report = bench.json()["report"]
        assert report["source_type"] == "synthetic_controlled"
        assert len(report["evaluations"]) == 2

        latest = client.get("/api/benchmarks/latest")
        assert latest.status_code == 200
        assert latest.json()["available"] is True

        refs = client.get("/api/rom/references").json()
        refs["joints"][4]["movements"][0]["max_deg"] = 140.0  # knee flexion ref edit
        updated = client.put("/api/rom/references", json=refs)
        assert updated.status_code == 200
        assert updated.json()["joints"][4]["movements"][0]["max_deg"] == 140.0

    def test_load_trace_rejects_traversal_and_missing_file(self) -> None:
        client = TestClient(app)
        sid = client.post("/api/sessions", json={"name": "TraceSec"}).json()["session_id"]
        bad = client.post(f"/api/sessions/{sid}/load-trace", json={"trace_path": "../../etc/passwd"})
        assert bad.status_code == 400
        missing = client.post(
            f"/api/sessions/{sid}/load-trace", json={"trace_path": "data/does_not_exist.jsonl"}
        )
        assert missing.status_code == 404
        client.delete(f"/api/sessions/{sid}")
