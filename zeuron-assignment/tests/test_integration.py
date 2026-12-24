from __future__ import annotations

import math
import tracemalloc

import pytest

from biomechanics.kinematics import GRAVITY_MPS2
from biomechanics.pipeline import PipelineManager
from tests.conftest import (
    build_jump_sequence,
    build_squat_sequence,
    make_articulated_frame,
)


class TestIntegration:
    def test_full_pipeline_standing_squats_and_countermovement_jump(self) -> None:
        """Proves end-to-end streaming accurately counts 2 squats + 1 countermovement jump from geometry."""
        pm = PipelineManager(coord_mode="pixel_2d")
        frames = []
        ts = 0
        fid = 0
        dt = 33

        # 15 standing baseline frames (~0.5 s)
        for _ in range(15):
            frames.append(make_articulated_frame(timestamp_ms=ts, frame_id=fid, knee_flexion_deg=5.0))
            ts += dt
            fid += 1

        # 2 controlled squats (half + deep) separated by brief standing
        for peak in (85.0, 120.0):
            sq = build_squat_sequence(
                start_ms=ts, start_frame=fid, dt_ms=dt, peak_flexion_deg=peak, num_frames=45
            )
            frames.extend(sq)
            ts = sq[-1].timestamp_ms + dt
            fid = sq[-1].frame_id + 1
            for _ in range(10):
                frames.append(
                    make_articulated_frame(timestamp_ms=ts, frame_id=fid, knee_flexion_deg=5.0)
                )
                ts += dt
                fid += 1

        # 1 countermovement vertical jump
        jmp = build_jump_sequence(
            start_ms=ts, start_frame=fid, dt_ms=dt, countermovement=True, peak_rise_norm=0.22
        )
        frames.extend(jmp)

        outputs = [pm.process_frame(f) for f in frames]
        final = outputs[-1]

        assert final.squat_count == 2
        assert final.jump_count == 1
        assert final.metrics.last_flight_time_ms >= 120.0
        assert final.metrics.last_jump_height_m == pytest.approx(
            0.125 * GRAVITY_MPS2 * (final.metrics.last_flight_time_ms / 1000.0) ** 2,
            rel=1e-9,
        )

        # Verify event timestamps match frame timestamps and stay monotonic.
        takeoffs = [e for o in outputs for e in o.events if e.event_type == "takeoff"]
        landings = [e for o in outputs for e in o.events if e.event_type == "landing"]
        assert len(takeoffs) == 1 and len(landings) == 1
        assert landings[0].timestamp_ms - takeoffs[0].timestamp_ms == pytest.approx(
            final.metrics.last_flight_time_ms
        )

        # Verify squat depth classification matches the physiotherapy chart.
        squats = [e for o in outputs for e in o.events if e.event_type == "squat_rep"]
        assert len(squats) == 2
        assert squats[0].metadata["depth_class"] in ("half_squat", "parallel_squat")
        assert squats[1].metadata["depth_class"] == "deep_squat"

    def test_long_streaming_session_bounded_memory_and_stability(self) -> None:
        """Proves 3,000 frames (~100s at 30 FPS) keep buffer and heap allocation strictly bounded."""
        max_hist = 120
        pm = PipelineManager(max_history=max_hist)

        # Warm up before measuring memory stability.
        for i in range(200):
            pm.process_frame(
                make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            )

        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        for i in range(200, 3200):
            phase = (i % 60) / 60.0
            flex = 95.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase))
            out = pm.process_frame(
                make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=flex)
            )
            assert math.isfinite(out.metrics.smoothed_knee_flexion_deg)
        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

        assert len(pm.get_recent_frames()) == max_hist
        assert pm.get_recent_frames()[-1].frame_id == 3199
        assert pm.get_recent_frames()[0].frame_id == 3200 - max_hist

        # Memory growth over 3,000 frames must stay tiny (bounded O(1) state).
        total_delta_bytes = sum(stat.size_diff for stat in snap_after.compare_to(snap_before, "lineno"))
        assert total_delta_bytes < 512 * 1024  # < 512 KiB

    def test_session_isolation_between_independent_pipelines(self) -> None:
        """Proves two interleaved PipelineManager sessions never share mutable state."""
        pm_a = PipelineManager()
        pm_b = PipelineManager()

        sq_a = build_squat_sequence(start_ms=0, start_frame=0, peak_flexion_deg=100.0)
        stand_b = [
            make_articulated_frame(timestamp_ms=i * 33, frame_id=i, knee_flexion_deg=5.0)
            for i in range(len(sq_a))
        ]
        # Prime session A standing
        for i in range(5):
            pm_a.process_frame(make_articulated_frame(timestamp_ms=i * 33, frame_id=i))
        offset = 5 * 33
        for idx, (fa, fb) in enumerate(zip(sq_a, stand_b)):
            fa_shifted = make_articulated_frame(
                timestamp_ms=offset + fa.timestamp_ms,
                frame_id=5 + idx,
                knee_flexion_deg=0.0,
            )
            fa.timestamp_ms = fa_shifted.timestamp_ms
            fa.frame_id = fa_shifted.frame_id
            pm_a.process_frame(fa)
            pm_b.process_frame(fb)

        assert pm_a.detector.squat_count == 1
        assert pm_b.detector.squat_count == 0

        # Resetting B must not affect A's counts or ring buffer.
        pm_b.reset()
        assert len(pm_b.get_recent_frames()) == 0
        assert pm_a.detector.squat_count == 1
        assert len(pm_a.get_recent_frames()) > 0
