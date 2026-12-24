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
import type { JumpAnalyticsDTO } from "@/types/api";

interface JumpAnalyticsProps {
  jumps: JumpAnalyticsDTO | null;
}

export function JumpAnalytics({ jumps }: JumpAnalyticsProps) {
  const chartData = (jumps?.jumps ?? []).map((j) => ({
    label: `J${j.jump}`,
    heightCm: Number((j.jump_height_m * 100).toFixed(1)),
    flightMs: j.flight_time_ms,
  }));

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
        <StatTile label="Jump Count" value={jumps ? String(jumps.jump_count) : "—"} accent="sky" />
        <StatTile
          label="Mean Flight Time"
          value={fmtMs(jumps?.mean_flight_time_ms, 1)}
        />
        <StatTile
          label="Max Jump Height"
          value={fmtNum(jumps?.max_jump_height_m, 3, " m")}
          sublabel="h = (g · t_s²) / 8"
          accent="teal"
        />
        <StatTile
          label="Last Flight Time"
          value={jumps && jumps.last_flight_time_ms > 0 ? fmtMs(jumps.last_flight_time_ms, 1) : "—"}
        />
        <StatTile
          label="Last Jump Height"
          value={jumps && jumps.last_jump_height_m > 0 ? fmtNum(jumps.last_jump_height_m, 3, " m") : "—"}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="lg:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>Detected Jump Events</CardTitle>
              <CardDescription>
                Countermovement separated from takeoff via hip elevation above standing baseline + knee extension
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent>
            {!jumps || jumps.jumps.length === 0 ? (
              <EmptyState
                title="No valid jumps detected"
                description="Upload a recording with vertical jumps (takeoff → flight ≥ 120 ms → landing) to compute flight time and ballistic jump height in meters."
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[10px] uppercase tracking-wider text-slate-400">
                      <th className="py-2 text-left">Jump</th>
                      <th className="py-2 text-left">Takeoff Type</th>
                      <th className="py-2 text-right">Takeoff (ms)</th>
                      <th className="py-2 text-right">Landing (ms)</th>
                      <th className="py-2 text-right">Flight Time</th>
                      <th className="py-2 text-right">Jump Height</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono tabular-nums">
                    {jumps.jumps.map((j) => (
                      <tr key={j.jump} className="hover:bg-slate-800/30">
                        <td className="py-2 text-slate-200">#{j.jump}</td>
                        <td className="py-2 font-sans">
                          <Badge variant={j.from_countermovement ? "sky" : "teal"}>
                            {j.from_countermovement ? "Countermovement" : "Direct"}
                          </Badge>
                        </td>
                        <td className="py-2 text-right text-slate-300">{j.takeoff_ms}</td>
                        <td className="py-2 text-right text-slate-300">{j.landing_ms}</td>
                        <td className="py-2 text-right text-sky-300">{fmtMs(j.flight_time_ms, 1)}</td>
                        <td className="py-2 text-right text-teal-300">
                          {j.jump_height_m.toFixed(3)} m ({(j.jump_height_m * 100).toFixed(1)} cm)
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Jump Height (cm)</CardTitle>
          </CardHeader>
          <CardContent className="h-56">
            {chartData.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No jumps recorded
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis dataKey="label" tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1626",
                      border: "1px solid #334155",
                      fontSize: 11,
                    }}
                  />
                  <Bar dataKey="heightCm" name="Height (cm)" fill="#38bdf8" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
