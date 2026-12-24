from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from adapters import mediapipe_video_runner as runner
from biomechanics.pipeline import PipelineManager


def _make_fake_landmarks(count: int = 33, *, visibility: float | None = 0.92, presence: float | None = 0.97):
    return [
        SimpleNamespace(
            x=0.5,
            y=0.2 + (i % 10) * 0.06,
            z=-0.05,
            visibility=visibility,
            presence=presence,
        )
        for i in range(count)
    ]


class TestResultConversion:
    def test_preserves_33_normalized_and_world_landmarks(self) -> None:
        norm = _make_fake_landmarks(33, visibility=0.88, presence=0.94)
        world = _make_fake_landmarks(33, visibility=0.91, presence=0.96)
        res = SimpleNamespace(pose_landmarks=[norm], pose_world_landmarks=[world])

        pf = runner.mediapipe_result_to_pose_frame(
            res, timestamp_ms=100, frame_id=3, image_width=1920, image_height=1080
        )
        assert len(pf.landmarks) == 33
        assert len(pf.world_landmarks) == 33
        assert pf.image_width == 1920
        assert pf.image_height == 1080
        assert pf.landmarks[0].visibility == pytest.approx(0.88)
        assert pf.landmarks[0].presence == pytest.approx(0.94)
        assert pf.world_landmarks[0].visibility == pytest.approx(0.91)
        assert pf.world_landmarks[0].presence == pytest.approx(0.96)

    def test_handles_none_empty_missing_world_and_partial_arrays(self) -> None:
        pf_none = runner.mediapipe_result_to_pose_frame(
            None, timestamp_ms=0, frame_id=0, image_width=1280, image_height=720
        )
        assert pf_none.landmarks == [] and pf_none.world_landmarks == []

        pf_empty = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[]),
            timestamp_ms=33,
            frame_id=1,
            image_width=1280,
            image_height=720,
        )
        assert pf_empty.landmarks == [] and pf_empty.world_landmarks == []

        pf_partial = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(pose_landmarks=[_make_fake_landmarks(12)], pose_world_landmarks=[]),
            timestamp_ms=66,
            frame_id=2,
            image_width=1280,
            image_height=720,
        )
        assert pf_partial.landmarks == []
        assert pf_partial.world_landmarks == []

        pf_null_conf = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(
                pose_landmarks=[_make_fake_landmarks(33, visibility=None, presence=None)],
                pose_world_landmarks=[],
            ),
            timestamp_ms=99,
            frame_id=3,
            image_width=1280,
            image_height=720,
        )
        assert pf_null_conf.landmarks[0].visibility == 0.0
        assert pf_null_conf.landmarks[0].presence == 0.0

        pf_explicit_zero = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(
                pose_landmarks=[_make_fake_landmarks(33, visibility=0.0, presence=0.0)],
                pose_world_landmarks=[],
            ),
            timestamp_ms=132,
            frame_id=4,
            image_width=1280,
            image_height=720,
        )
        assert pf_explicit_zero.landmarks[0].visibility == 0.0
        assert pf_explicit_zero.landmarks[0].presence == 0.0

    def test_missing_attr_defaults_to_one_and_nan_fails_closed(self) -> None:
        minimal = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(33)]
        pf = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(pose_landmarks=[minimal], pose_world_landmarks=[]),
            timestamp_ms=0,
            frame_id=0,
            image_width=640,
            image_height=480,
        )
        assert pf.landmarks[0].visibility == 1.0
        assert pf.landmarks[0].presence == 1.0

        nan_lms = [
            SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=math.nan, presence=math.inf)
            for _ in range(33)
        ]
        pf_nan = runner.mediapipe_result_to_pose_frame(
            SimpleNamespace(pose_landmarks=[nan_lms], pose_world_landmarks=[]),
            timestamp_ms=33,
            frame_id=1,
            image_width=640,
            image_height=480,
        )
        assert pf_nan.landmarks[0].visibility == 0.0
        assert pf_nan.landmarks[0].presence == 0.0

    def test_rejects_non_positive_image_dimensions(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            runner.mediapipe_result_to_pose_frame(
                None, timestamp_ms=0, frame_id=0, image_width=0, image_height=720
            )


class TestPathValidation:
    def test_missing_or_invalid_video_and_model_paths(self, tmp_path: Path) -> None:
        video = tmp_path / "clip.mp4"
        model = tmp_path / "pose.task"
        video.write_bytes(b"mp4-data")
        model.write_bytes(b"task-data")

        # Valid pair passes
        runner.validate_video_and_model_paths(video, model)

        with pytest.raises(FileNotFoundError, match="Video"):
            runner.validate_video_and_model_paths(tmp_path / "missing.mp4", model)

        bad_ext = tmp_path / "clip.txt"
        bad_ext.write_bytes(b"data")
        with pytest.raises(ValueError, match="Unsupported video format"):
            runner.validate_video_and_model_paths(bad_ext, model)

        empty_video = tmp_path / "empty.mov"
        empty_video.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            runner.validate_video_and_model_paths(empty_video, model)

        with pytest.raises(FileNotFoundError, match="model"):
            runner.validate_video_and_model_paths(video, tmp_path / "missing.task")

        bad_model = tmp_path / "model.onnx"
        bad_model.write_bytes(b"onnx")
        with pytest.raises(ValueError, match=".task"):
            runner.validate_video_and_model_paths(video, bad_model)

        empty_model = tmp_path / "empty.task"
        empty_model.write_bytes(b"")
        with pytest.raises(ValueError, match="empty"):
            runner.validate_video_and_model_paths(video, empty_model)


class TestExtractFramesWithBoundaryMocks:
    """Mocks ONLY external cv2/mediapipe I/O boundary; tests adapter logic directly."""

    def _build_mocks(self, reads, *, pos_msecs=None, fps: float = 30.0, is_opened: bool = True):
        cap = MagicMock()
        cap.isOpened.return_value = is_opened
        cap.read.side_effect = reads
        msec_iter = iter(pos_msecs if pos_msecs is not None else [0.0] * (len(reads) + 2))

        def _get(prop):
            if prop == 1:  # CAP_PROP_FPS
                return fps
            if prop == 2:  # CAP_PROP_POS_MSEC
                return next(msec_iter, 0.0)
            return 0.0

        cap.get.side_effect = _get

        cv2_mod = SimpleNamespace(
            CAP_PROP_FPS=1,
            CAP_PROP_POS_MSEC=2,
            COLOR_BGR2RGB=4,
            VideoCapture=MagicMock(return_value=cap),
            cvtColor=MagicMock(side_effect=lambda frame, code: frame[:, :, ::-1]),
        )

        landmarker = MagicMock()
        landmarker.detect_for_video.side_effect = [
            SimpleNamespace(
                pose_landmarks=[_make_fake_landmarks(33)],
                pose_world_landmarks=[_make_fake_landmarks(33)],
            ),
            SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[]),
            SimpleNamespace(
                pose_landmarks=[_make_fake_landmarks(33)],
                pose_world_landmarks=[],
            ),
        ]

        vision_mod = SimpleNamespace(
            RunningMode=SimpleNamespace(VIDEO="VIDEO"),
            PoseLandmarkerOptions=MagicMock(return_value="opts"),
            PoseLandmarker=SimpleNamespace(create_from_options=MagicMock(return_value=landmarker)),
        )
        mp_python_mod = SimpleNamespace(BaseOptions=MagicMock(return_value="base_opts"))
        mp_mod = SimpleNamespace(
            ImageFormat=SimpleNamespace(SRGB="SRGB"),
            Image=MagicMock(side_effect=lambda image_format, data: (image_format, data)),
        )
        return cv2_mod, mp_mod, mp_python_mod, vision_mod, cap, landmarker

    def test_video_mode_bgr_to_rgb_monotonic_timestamps_and_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "test.mov"
        model = tmp_path / "pose_landmarker_lite.task"
        video.write_bytes(b"mov-bytes")
        model.write_bytes(b"task-bytes")

        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255  # Blue channel in BGR -> should move to index 2 in RGB

        # Repeated container timestamp (50.0, 50.0) must become strictly monotonic.
        cv2_mod, mp_mod, mp_python_mod, vision_mod, cap, landmarker = self._build_mocks(
            [(True, bgr), (True, bgr), (True, bgr), (False, None)],
            pos_msecs=[0.0, 50.0, 50.0],
        )
        monkeypatch.setattr(
            runner,
            "_load_vision_dependencies",
            lambda: (cv2_mod, mp_mod, (mp_python_mod, vision_mod)),
        )

        frames = list(runner.extract_frames_from_video(video, model))
        assert len(frames) == 3
        assert [f.frame_id for f in frames] == [0, 1, 2]
        assert [f.timestamp_ms for f in frames] == [0, 50, 51]  # strictly monotonic!
        assert frames[0].image_width == 640 and frames[0].image_height == 480
        assert len(frames[0].landmarks) == 33 and len(frames[0].world_landmarks) == 33
        assert frames[1].landmarks == []  # empty detection handled
        assert len(frames[2].landmarks) == 33 and frames[2].world_landmarks == []

        # Verify local model path & VIDEO mode
        mp_python_mod.BaseOptions.assert_called_once_with(model_asset_path=str(model))
        assert vision_mod.PoseLandmarkerOptions.call_args.kwargs["running_mode"] == "VIDEO"
        # Verify BGR -> RGB swap occurred
        passed_rgb = mp_mod.Image.call_args_list[0].kwargs["data"]
        assert passed_rgb[0, 0, 2] == 255 and passed_rgb[0, 0, 0] == 0
        # Verify safe cleanup
        landmarker.close.assert_called_once()
        cap.release.assert_called_once()

        # Verify reproducible JSONL round-trip + PipelineManager compatibility
        out_path = tmp_path / "trace.jsonl"
        written = runner.save_frames_jsonl(iter(frames), out_path)
        assert written == 3
        loaded = runner.load_frames_jsonl(out_path)
        assert [f.timestamp_ms for f in loaded] == [0, 50, 51]
        pm = PipelineManager()
        outputs = [pm.process_frame(f) for f in loaded]
        assert len(outputs) == 3
        assert outputs[1].tracking_valid is False

    def test_unreadable_empty_and_corrupt_frame_errors_release_resources(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        video = tmp_path / "bad.mp4"
        model = tmp_path / "pose.task"
        video.write_bytes(b"bytes")
        model.write_bytes(b"bytes")

        # Unreadable video
        cv2_mod, mp_mod, mp_python_mod, vision_mod, cap, _ = self._build_mocks(
            [], is_opened=False
        )
        monkeypatch.setattr(
            runner,
            "_load_vision_dependencies",
            lambda: (cv2_mod, mp_mod, (mp_python_mod, vision_mod)),
        )
        with pytest.raises(RuntimeError, match="Failed to open video"):
            list(runner.extract_frames_from_video(video, model))
        cap.release.assert_called_once()

        # Empty video (first read False)
        cv2_mod, mp_mod, mp_python_mod, vision_mod, cap, landmarker = self._build_mocks(
            [(False, None)]
        )
        monkeypatch.setattr(
            runner,
            "_load_vision_dependencies",
            lambda: (cv2_mod, mp_mod, (mp_python_mod, vision_mod)),
        )
        with pytest.raises(ValueError, match="empty"):
            list(runner.extract_frames_from_video(video, model))
        landmarker.close.assert_called_once()
        cap.release.assert_called_once()

        # Corrupt frame buffer mid-stream
        cv2_mod, mp_mod, mp_python_mod, vision_mod, cap, landmarker = self._build_mocks(
            [(True, None)]
        )
        monkeypatch.setattr(
            runner,
            "_load_vision_dependencies",
            lambda: (cv2_mod, mp_mod, (mp_python_mod, vision_mod)),
        )
        with pytest.raises(RuntimeError, match="invalid image buffer"):
            list(runner.extract_frames_from_video(video, model))
        landmarker.close.assert_called_once()
        cap.release.assert_called_once()

    def test_malformed_jsonl_reports_line_number(self, tmp_path: Path) -> None:
        bad = tmp_path / "broken.jsonl"
        bad.write_text('{"timestamp_ms": 0, "frame_id": 0}\n{not-json}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="line 2"):
            runner.load_frames_jsonl(bad)

    def test_cli_returns_nonzero_on_invalid_input(self, tmp_path: Path, capsys) -> None:
        code = runner.main(
            [
                "--video",
                str(tmp_path / "nope.mp4"),
                "--model",
                str(tmp_path / "nope.task"),
                "--out",
                str(tmp_path / "out.jsonl"),
            ]
        )
        assert code == 1
        assert "Error:" in capsys.readouterr().err
