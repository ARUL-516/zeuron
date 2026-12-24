import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { StatTile } from "@/components/StatTile";
import { EmptyState } from "@/components/EmptyState";
import { fmtMs, fmtNum, fmtPct } from "@/lib/utils";
import type { SignalLabDTO } from "@/types/api";

interface SignalProcessingLabProps {
  signals: SignalLabDTO | null;
}

export function SignalProcessingLab({ signals }: SignalProcessingLabProps) {
  const data = (signals?.points ?? []).map((p) => ({
    t: p.timestamp_ms,
    rawKnee: p.raw_knee_flexion_deg,
    filtKnee: p.filtered_knee_flexion_deg,
    rawVel: p.raw_hip_velocity,
    filtVel: p.filtered_hip_velocity,
  }));

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
        <StatTile
          label="Active Filter"
          value={signals ? signals.filter_profile : "—"}
          sublabel={signals ? `${signals.point_count} samples` : "No session"}
          accent="teal"
        />
        <StatTile
          label="Raw Knee Std"
          value={fmtNum(signals?.raw_jitter_std_deg, 2, "°")}
        />
        <StatTile
          label="Filtered Knee Std"
          value={fmtNum(signals?.filtered_jitter_std_deg, 2, "°")}
          accent="teal"
        />
        <StatTile
          label="Jitter Reduction"
          value={fmtPct(signals?.jitter_reduction_pct)}
          accent="sky"
        />
        <StatTile
          label="Estimated Lag"
          value={fmtMs(signals?.estimated_phase_lag_ms, 1)}
        />
        <StatTile
          label="Outlier Spikes"
          value={signals ? String(signals.outlier_frames_detected) : "—"}
          sublabel="Δ ≥ 35° / frame"
          accent={signals && signals.outlier_frames_detected > 0 ? "amber" : "default"}
        />
      </div>

      {!signals || !signals.has_data ? (
        <EmptyState
          title="No signal trace available"
          description="Upload a real MediaPipe JSONL trace to inspect raw vs. filtered knee flexion, hip vertical velocity, jitter reduction, cross-correlation phase lag, and outlier markers."
        />
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          <Card>
            <CardHeader>
              <div>
                <CardTitle>Raw vs. Filtered Knee Flexion (deg)</CardTitle>
                <CardDescription>
                  Peak ROM attenuation: {fmtNum(signals.peak_rom_attenuation_deg, 2, "°")}
                </CardDescription>
              </div>
              <Badge variant="teal">{signals.filter_profile}</Badge>
            </CardHeader>
            <CardContent className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="t" tick={{ fill: "#94a3b8", fontSize: 10 }} unit="ms" />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} unit="°" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1626",
                      border: "1px solid #334155",
                      fontSize: 11,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line
                    type="monotone"
                    dataKey="rawKnee"
                    name="Raw Knee Flex"
                    stroke="#38bdf8"
                    strokeWidth={1.2}
                    dot={false}
                    connectNulls={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="filtKnee"
                    name="Filtered Knee Flex"
                    stroke="#2dd4bf"
                    strokeWidth={2}
                    dot={false}
                    connectNulls={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <div>
                <CardTitle>Hip Vertical Velocity (units/s, + upward)</CardTitle>
                <CardDescription>
                  Position smoothed before differentiation to tame high-frequency derivative spikes
                </CardDescription>
              </div>
            </CardHeader>
            <CardContent className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                  <XAxis dataKey="t" tick={{ fill: "#94a3b8", fontSize: 10 }} unit="ms" />
                  <YAxis tick={{ fill: "#94a3b8", fontSize: 10 }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0d1626",
                      border: "1px solid #334155",
                      fontSize: 11,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line
                    type="monotone"
                    dataKey="rawVel"
                    name="Raw Velocity"
                    stroke="#64748b"
                    strokeWidth={1.1}
                    dot={false}
                    connectNulls={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="filtVel"
                    name="Filtered Velocity"
                    stroke="#14b8a6"
                    strokeWidth={2}
                    dot={false}
                    connectNulls={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </div>
      )}
    </div>
  );
}
