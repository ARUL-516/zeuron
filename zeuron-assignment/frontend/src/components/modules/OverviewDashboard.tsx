import { Activity, ArrowRight, Gauge, Play } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StatTile } from "@/components/StatTile";
import { EmptyState } from "@/components/EmptyState";
import { fmtMs, fmtNum, fmtPct } from "@/lib/utils";
import type {
  BenchmarkReport,
  DiagnosticsDTO,
  FrameResultDTO,
  JumpAnalyticsDTO,
  SessionSummaryDTO,
} from "@/types/api";

interface OverviewDashboardProps {
  session: SessionSummaryDTO | null;
  metrics: FrameResultDTO | null;
  jumps: JumpAnalyticsDTO | null;
  benchmark: BenchmarkReport | null;
  diagnostics: DiagnosticsDTO | null;
  onNavigate: (tab: string) => void;
  onRunBenchmark: () => void;
  busy: boolean;
}

export function OverviewDashboard({
  session,
  metrics,
  jumps,
  benchmark,
  diagnostics,
  onNavigate,
  onRunBenchmark,
  busy,
}: OverviewDashboardProps) {
  const latestEval = benchmark?.evaluations?.[0] ?? null;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        <StatTile
          label="Processing Status"
          value={session?.frame_count ? (metrics?.tracking_valid ? "Tracking" : "Degraded") : "Idle"}
          sublabel={session ? `${session.frame_count} frames • ${session.source_type}` : "No session"}
          accent={metrics?.tracking_valid ? "teal" : session?.frame_count ? "amber" : "default"}
        />
        <StatTile
          label="Tracking Confidence"
          value={metrics ? fmtPct(metrics.confidence * 100, 1) : "—"}
          sublabel={metrics ? `Lower body: ${fmtPct(metrics.lower_body_confidence * 100, 1)}` : "Awaiting trace"}
          accent={metrics && metrics.confidence >= 0.7 ? "teal" : metrics ? "amber" : "default"}
        />
        <StatTile
          label="Squat Count"
          value={session ? String(session.squat_count) : "—"}
          sublabel={metrics ? `State: ${metrics.detector_state}` : "FSM ready"}
          accent="teal"
        />
        <StatTile
          label="Jump Count"
          value={session ? String(session.jump_count) : "—"}
          sublabel={
            metrics && metrics.metrics.last_flight_time_ms > 0
              ? `Last: ${fmtMs(metrics.metrics.last_flight_time_ms)} • ${fmtNum(metrics.metrics.last_jump_height_m, 2, " m")}`
              : "No landings yet"
          }
          accent="sky"
        />
        <StatTile
          label="Knee Flexion (L / R)"
          value={
            metrics
              ? `${fmtNum(metrics.flexion_angles.left_knee, 0, "°")} / ${fmtNum(metrics.flexion_angles.right_knee, 0, "°")}`
              : "—"
          }
          sublabel={metrics ? `Included L: ${fmtNum(metrics.angles.left_knee, 0, "°")}` : "0° = neutral"}
        />
        <StatTile
          label="Hip Flexion (L / R)"
          value={
            metrics
              ? `${fmtNum(metrics.flexion_angles.left_hip, 0, "°")} / ${fmtNum(metrics.flexion_angles.right_hip, 0, "°")}`
              : "—"
          }
          sublabel={metrics ? `Step: ${fmtNum(metrics.process_time_ms, 3, " ms")}` : "Budget: <2.0 ms p99"}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="lg:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Session Telemetry & Event Log</CardTitle>
              <CardDescription>
                Real events emitted by the Python biomechanics engine (no fabricated values)
              </CardDescription>
            </div>
            <Button variant="secondary" size="sm" onClick={() => onNavigate("live")}>
              Open Live Lab <ArrowRight className="h-3.5 w-3.5" />
            </Button>
          </CardHeader>
          <CardContent>
            {!jumps || jumps.timeline.length === 0 ? (
              <EmptyState
                title="No recording processed yet"
                description="Upload a real MediaPipe JSONL trace (or local MP4/MOV video once mediapipe & opencv-python are installed) in Live Motion Analysis to populate real joint telemetry and events."
                action={
                  <Button size="sm" onClick={() => onNavigate("live")}>
                    Go to Live Motion Analysis
                  </Button>
                }
              />
            ) : (
              <div className="max-h-64 overflow-y-auto divide-y divide-slate-800/80">
                {[...jumps.timeline].reverse().slice(0, 20).map((ev, idx) => (
                  <div key={`${ev.timestamp_ms}-${idx}`} className="flex items-center justify-between py-2 text-xs">
                    <div className="flex items-center gap-2.5">
                      <Badge
                        variant={
                          ev.event_type === "squat_rep"
                            ? "teal"
                            : ev.event_type === "landing" || ev.event_type === "takeoff"
                            ? "sky"
                            : ev.event_type === "tracking_lost" || ev.event_type.includes("aborted")
                            ? "amber"
                            : "neutral"
                        }
                      >
                        {ev.event_type}
                      </Badge>
                      <span className="font-mono text-slate-400 tabular-nums">
                        {ev.timestamp_ms} ms
                      </span>
                    </div>
                    <span className="font-mono text-[11px] text-slate-500 truncate max-w-[340px]">
                      {Object.entries(ev.metadata)
                        .map(([k, v]) => `${k}=${typeof v === "number" ? Number(v.toFixed(3)) : v}`)
                        .join("  ")}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Benchmark & Local Runtime</CardTitle>
              <CardDescription>Post-landmark engine status</CardDescription>
            </div>
            <Gauge className="h-4 w-4 text-teal-400" />
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Latest Benchmark</span>
              <Badge variant={benchmark ? (benchmark.source_type === "recorded_mediapipe_trace" ? "teal" : "amber") : "neutral"}>
                {benchmark ? benchmark.source_type : "not run"}
              </Badge>
            </div>
            {latestEval ? (
              <div className="rounded-md border border-slate-800/80 bg-[#080f1d] p-3 space-y-1.5 font-mono text-[11px]">
                <div className="flex justify-between">
                  <span className="text-slate-400">Filter</span>
                  <span className="text-slate-200">{latestEval.filter}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Latency p50 / p99</span>
                  <span className="text-teal-300 tabular-nums">
                    {latestEval.performance.post_landmark_latency_ms.p50.toFixed(3)} /{" "}
                    {latestEval.performance.post_landmark_latency_ms.p99.toFixed(3)} ms
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Throughput</span>
                  <span className="text-slate-200 tabular-nums">
                    {latestEval.performance.throughput_fps.toFixed(0)} fps
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Standing Jitter Red.</span>
                  <span className="text-slate-200 tabular-nums">
                    {fmtPct(latestEval.signal_quality.knee_jitter_reduction_pct)}
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-[11px] text-slate-500">
                No benchmark executed in this server session yet.
              </p>
            )}

            <div className="border-t border-slate-800/80 pt-3 space-y-1.5">
              <div className="flex justify-between">
                <span className="text-slate-400">Inference Mode</span>
                <Badge variant="teal">100% Local</Badge>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">MediaPipe / OpenCV</span>
                <span className="font-mono text-[11px] text-slate-300">
                  {diagnostics?.packages.mediapipe && diagnostics?.packages.cv2
                    ? "Installed"
                    : "Not installed"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Local .task Models</span>
                <span className="font-mono text-[11px] text-slate-300">
                  {diagnostics?.local_models_found.length ?? 0} found
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Recorded Trace</span>
                <span className="font-mono text-[11px] text-slate-300">
                  {diagnostics?.recorded_trace_exists ? "Present" : "Not present"}
                </span>
              </div>
            </div>

            <Button className="w-full" size="sm" onClick={onRunBenchmark} disabled={busy}>
              <Play className="h-3.5 w-3.5" />
              {busy ? "Running…" : "Run Benchmark"}
            </Button>
            <Button variant="outline" className="w-full" size="sm" onClick={() => onNavigate("benchmarks")}>
              <Activity className="h-3.5 w-3.5" /> View Full Report
            </Button>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
