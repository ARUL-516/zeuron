import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Play } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/EmptyState";
import { fmtMs, fmtNum, fmtPct } from "@/lib/utils";
import type { BenchmarkReport, DiagnosticsDTO } from "@/types/api";

interface EngineeringBenchmarksProps {
  benchmark: BenchmarkReport | null;
  diagnostics: DiagnosticsDTO | null;
  onRun: (mode: "synthetic" | "trace" | "fault") => Promise<void>;
  busy: boolean;
}

export function EngineeringBenchmarks({
  benchmark,
  diagnostics,
  onRun,
  busy,
}: EngineeringBenchmarksProps) {
  const latencyData = (benchmark?.evaluations ?? []).map((ev) => ({
    filter: ev.filter,
    p50: ev.performance.post_landmark_latency_ms.p50,
    p95: ev.performance.post_landmark_latency_ms.p95,
    p99: ev.performance.post_landmark_latency_ms.p99,
    max: ev.performance.post_landmark_latency_ms.max,
  }));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Engineering Benchmarks</h2>
          <p className="text-[11px] text-slate-400">
            Executes the real Python harness in benchmarks/run_benchmark.py. Post-landmark latency is strictly separated from MediaPipe inference latency.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button
            size="sm"
            variant="secondary"
            disabled={busy}
            onClick={() => onRun("synthetic")}
          >
            <Play className="h-3.5 w-3.5" /> Run Controlled Synthetic
          </Button>
          <Button
            size="sm"
            disabled={busy || !diagnostics?.recorded_trace_exists}
            onClick={() => onRun("trace")}
          >
            <Play className="h-3.5 w-3.5" /> Run Real Trace
          </Button>
          <Button
            size="sm"
            variant="outline"
            disabled={busy}
            onClick={() => onRun("fault")}
          >
            Run Fault Suite
          </Button>
        </div>
      </div>

      {!benchmark ? (
        <EmptyState
          title="No benchmark executed yet"
          description="Click 'Run Controlled Synthetic' to evaluate OneEuroFilter vs. MovingAverageFilter + fault injection, or 'Run Real Trace' once data/recorded_session.jsonl exists."
        />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2 rounded-md border border-slate-800 bg-[#0d1626] px-3 py-2 text-xs">
            <Badge
              variant={benchmark.source_type === "recorded_mediapipe_trace" ? "teal" : "amber"}
            >
              {benchmark.source_type}
            </Badge>
            <span className="font-mono text-[11px] text-slate-300">{benchmark.source_label}</span>
            <span className="ml-auto font-mono text-[11px] text-slate-500">
              tolerances: squat=+{benchmark.tolerances.squat_tol_ms}ms • jump=±
              {benchmark.tolerances.jump_tol_ms}ms
            </span>
          </div>

          {benchmark.evaluations.length > 0 && (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              <Card>
                <CardHeader>
                  <div>
                    <CardTitle>Post-Landmark Latency (ms/frame)</CardTitle>
                    <CardDescription>Dashed line = 2.0 ms p99 real-time budget</CardDescription>
                  </div>
                </CardHeader>
                <CardContent className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={latencyData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis dataKey="filter" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                      <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} unit="ms" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0d1626",
                          border: "1px solid #334155",
                          fontSize: 11,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <ReferenceLine y={2.0} stroke="#f59e0b" strokeDasharray="4 4" />
                      <Bar dataKey="p50" fill="#14b8a6" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="p95" fill="#38bdf8" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="p99" fill="#0ea5e9" radius={[2, 2, 0, 0]} />
                      <Bar dataKey="max" fill="#64748b" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </CardContent>
              </Card>

              <Card>
                <CardHeader>
                  <CardTitle>Accuracy & Signal Quality Comparison</CardTitle>
                </CardHeader>
                <CardContent className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
                        <th className="py-2 text-left">Metric</th>
                        {benchmark.evaluations.map((ev) => (
                          <th key={ev.filter} className="py-2 text-right">
                            {ev.filter}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Squat P / R / Err</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-teal-300">
                            {ev.squat_detection
                              ? `${ev.squat_detection.precision.toFixed(2)} / ${ev.squat_detection.recall.toFixed(2)} / ${ev.squat_detection.count_error}`
                              : "—"}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Jump P / R / Err</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-sky-300">
                            {ev.jump_detection
                              ? `${ev.jump_detection.precision.toFixed(2)} / ${ev.jump_detection.recall.toFixed(2)} / ${ev.jump_detection.count_error}`
                              : "—"}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Flight MAE (ms)</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-slate-200">
                            {fmtMs(ev.jump_detection?.flight_time_mae_ms, 1)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Standing Jitter Red.</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-teal-300">
                            {fmtPct(ev.signal_quality.knee_jitter_reduction_pct)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Phase Lag (ms)</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-slate-200">
                            {fmtMs(ev.signal_quality.estimated_phase_lag_ms, 1)}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Peak ROM Atten.</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-slate-200">
                            {fmtNum(ev.signal_quality.peak_rom_attenuation_deg, 2, "°")}
                          </td>
                        ))}
                      </tr>
                      <tr>
                        <td className="py-1.5 font-sans text-slate-400">Throughput (fps)</td>
                        {benchmark.evaluations.map((ev) => (
                          <td key={ev.filter} className="py-1.5 text-right text-slate-200">
                            {ev.performance.throughput_fps.toFixed(0)}
                          </td>
                        ))}
                      </tr>
                    </tbody>
                  </table>
                </CardContent>
              </Card>
            </div>
          )}

          {benchmark.fault_injection && (
            <Card>
              <CardHeader>
                <CardTitle>Fault-Injection Resilience Results</CardTitle>
                <CardDescription>Controlled synthetic verification suite</CardDescription>
              </CardHeader>
              <CardContent className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
                {Object.entries(benchmark.fault_injection).map(([name, info]) => (
                  <div
                    key={name}
                    className="rounded-md border border-slate-800 bg-[#080f1d] p-3 space-y-1.5"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs text-slate-200">{name}</span>
                      <Badge variant={info.passed ? "teal" : "red"}>
                        {info.passed ? "PASS" : "FAIL"}
                      </Badge>
                    </div>
                    <p className="font-mono text-[10px] text-slate-500 break-words">
                      {JSON.stringify(
                        Object.fromEntries(
                          Object.entries(info).filter(([k]) => k !== "passed")
                        )
                      )}
                    </p>
                  </div>
                ))}
              </CardContent>
            </Card>
          )}
        </>
      )}
    </div>
  );
}
