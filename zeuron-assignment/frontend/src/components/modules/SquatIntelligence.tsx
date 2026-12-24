import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { StatTile } from "@/components/StatTile";
import { EmptyState } from "@/components/EmptyState";
import { fmtMs, fmtNum } from "@/lib/utils";
import type { SquatAnalyticsDTO } from "@/types/api";

interface SquatIntelligenceProps {
  squats: SquatAnalyticsDTO | null;
}

export function SquatIntelligence({ squats }: SquatIntelligenceProps) {
  const depthData = Object.entries(squats?.depth_distribution ?? {}).map(([name, count]) => ({
    depth: name.replace("_", " "),
    count,
  }));

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <StatTile label="Total Reps" value={squats ? String(squats.rep_count) : "—"} accent="teal" />
        <StatTile
          label="Mean Peak Knee Flex"
          value={fmtNum(squats?.mean_max_knee_flexion_deg, 1, "°")}
          sublabel="0° = straight leg"
        />
        <StatTile
          label="Knee Consistency (Std)"
          value={fmtNum(squats?.consistency_knee_std_deg, 1, "°")}
          sublabel="Lower = more consistent"
        />
        <StatTile
          label="Mean Rep Duration"
          value={fmtMs(squats?.mean_duration_ms)}
        />
        <StatTile
          label="Duration Std"
          value={fmtMs(squats?.consistency_duration_std_ms)}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="lg:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Detected Squat Repetitions</CardTitle>
              <CardDescription>
                Hysteresis: enter ≥ 55° flexion, exit ≤ 35° flexion, min peak ≥ 60°, min duration ≥ 350 ms
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {!squats || squats.reps.length === 0 ? (
              <EmptyState
                title="No squat repetitions detected"
                description="Process a recorded MediaPipe JSONL trace containing controlled squats to inspect per-rep depth, descent/ascent timing, and consistency."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
                      <th className="py-2 text-left">Rep</th>
                      <th className="py-2 text-left">Depth Class</th>
                      <th className="py-2 text-right">Max Knee Flex</th>
                      <th className="py-2 text-right">Min Included</th>
                      <th className="py-2 text-right">Hip Flex</th>
                      <th className="py-2 text-right">Descent</th>
                      <th className="py-2 text-right">Ascent</th>
                      <th className="py-2 text-right">Total</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                    {squats.reps.map((r) => (
                      <tr key={r.rep} className="hover:bg-slate-800/30">
                        <td className="py-2 text-slate-200">#{r.rep}</td>
                        <td className="py-2 font-sans">
                          <Badge
                            variant={
                              r.depth_class === "deep_squat"
                                ? "teal"
                                : r.depth_class === "parallel_squat"
                                ? "sky"
                                : "neutral"
                            }
                          >
                            {r.depth_class.replace("_", " ")}
                          </Badge>
                        </td>
                        <td className="py-2 text-right text-teal-300">
                          {fmtNum(r.max_knee_flexion_deg, 1, "°")}
                        </td>
                        <td className="py-2 text-right text-slate-400">
                          {fmtNum(r.min_included_knee_deg, 1, "°")}
                        </td>
                        <td className="py-2 text-right text-slate-300">
                          {fmtNum(r.max_hip_flexion_deg, 1, "°")}
                        </td>
                        <td className="py-2 text-right text-slate-300">{fmtMs(r.descent_ms)}</td>
                        <td className="py-2 text-right text-slate-300">{fmtMs(r.ascent_ms)}</td>
                        <td className="py-2 text-right text-slate-200">{fmtMs(r.duration_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>Depth Distribution</CardTitle>
            </CardHeader>
            <CardContent className="h-48">
              {depthData.length === 0 ? (
                <div className="h-full flex items-center justify-center text-xs text-slate-500">
                  No rep distribution yet
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={depthData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                    <XAxis dataKey="depth" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <YAxis allowDecimals={false} tick={{ fill: "#94a3b8", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0d1626",
                        border: "1px solid #334155",
                        fontSize: 11,
                      }}
                    />
                    <Bar dataKey="count" fill="#14b8a6" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Physiotherapy Depth Reference</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2 text-[11px]">
              {(squats?.depth_reference ?? []).map((ref) => (
                <div
                  key={ref.label}
                  className="flex items-center justify-between border-b border-slate-800/70 pb-1.5 last:border-0 last:pb-0"
                >
                  <span className="text-slate-300 pr-2">{ref.label}</span>
                  <span className="font-mono text-teal-300 shrink-0 tabular-nums">
                    H {ref.hip_flexion_range} • K {ref.knee_flexion_range}
                  </span>
                </div>
              ))}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
