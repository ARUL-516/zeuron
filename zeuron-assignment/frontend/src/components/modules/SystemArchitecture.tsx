import { useState } from "react";
import { ArrowRight, CheckCircle2, ShieldAlert } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import type { DiagnosticsDTO } from "@/types/api";

interface StageInfo {
  id: string;
  title: string;
  module: string;
  role: string;
  guards: string[];
}

const PIPELINE_STAGES: StageInfo[] = [
  {
    id: "adapter",
    title: "MediaPipe Adapter",
    module: "adapters/mediapipe_video_runner.py",
    role: "Local VIDEO-mode PoseLandmarker extracting 33 normalized + 33 world landmarks (BGR→RGB).",
    guards: ["Local .task bundle only", "Strictly monotonic timestamp_ms", "Empty & <33 landmark guard"],
  },
  {
    id: "preprocess",
    title: "PoseProcessor",
    module: "biomechanics/pose_processor.py",
    role: "Maps 17 joints (incl. feet 29–32), visibility/presence gates, computes valid hip midpoint.",
    guards: ["Finite XYZ checks", "Lower-body confidence", "Single-hip & single-leg fallback"],
  },
  {
    id: "angles",
    title: "Angle Calculator",
    module: "biomechanics/angle_calculator.py",
    role: "Computes 3D world angles (preferred) or aspect-scaled 2D angles + clinical flexion mapping.",
    guards: ["cosine clamped [-1, 1]", "math.hypot degenerate check", "Included vs. flexion explicit"],
  },
  {
    id: "smooth",
    title: "One-Euro Filter",
    module: "biomechanics/smoothing.py",
    role: "Adaptive timestamp-aware smoothing of knee flexion and hip height BEFORE differentiation.",
    guards: ["NaN/Inf ignored safely", "Duplicate/backward dt rejected", "O(1) scalar state"],
  },
  {
    id: "kinematics",
    title: "Kinematics",
    module: "biomechanics/kinematics.py",
    role: "Upward-positive vertical velocity (u/s), angular velocity (deg/s), ballistic jump height (m).",
    guards: ["ms → s explicit conversion", "MIN_DELTA_MS=1e-3 guard", "flight_time <= 0 guard"],
  },
  {
    id: "fsm",
    title: "RepJumpDetector FSM",
    module: "biomechanics/rep_jump_detector.py",
    role: "Mutually-exclusive 5-state FSM separating squats, countermovement jumps, and tracking loss.",
    guards: ["20° squat hysteresis", "Hip-rise + knee-ext takeoff", "Timeouts, cooldown, reset()"],
  },
];

const FSM_STATES = [
  { name: "STANDING", desc: "Adapts baseline hip height; awaits squat entry (≥55°) or jump takeoff." },
  { name: "SQUATTING", desc: "Tracks peak flexion; exits to STANDING (≤35°) or cancels into AIRBORNE on push-off." },
  { name: "AIRBORNE", desc: "Validates flight time (120–1200 ms); detects landing or baseline touchdown." },
  { name: "LANDING_COOLDOWN", desc: "250 ms refractory window blocking landing-bounce double counts." },
  { name: "TRACKING_LOST", desc: "Clears pending timers without bogus events; resumes cleanly on next valid frame." },
];

interface SystemArchitectureProps {
  diagnostics: DiagnosticsDTO | null;
}

export function SystemArchitecture({ diagnostics }: SystemArchitectureProps) {
  const [selected, setSelected] = useState<StageInfo>(PIPELINE_STAGES[0]);

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Interactive Streaming Pipeline</CardTitle>
            <CardDescription>Click any stage to inspect module path, role, and safety guarantees</CardDescription>
          </div>
          <Badge variant="teal">O(1) Bounded Ring Buffer</Badge>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            {PIPELINE_STAGES.map((stage, idx) => (
              <div key={stage.id} className="flex items-center gap-2">
                <button
                  onClick={() => setSelected(stage)}
                  className={`rounded-md border px-3 py-2 text-left transition-colors ${
                    selected.id === stage.id
                      ? "border-teal-500/70 bg-teal-500/10 text-teal-200"
                      : "border-slate-800 bg-[#080f1d] text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="text-[11px] font-semibold">{stage.title}</div>
                  <div className="font-mono text-[9px] text-slate-500 mt-0.5">
                    {stage.module.split("/")[1]}
                  </div>
                </button>
                {idx < PIPELINE_STAGES.length - 1 && (
                  <ArrowRight className="h-3.5 w-3.5 text-slate-600 shrink-0" />
                )}
              </div>
            ))}
          </div>

          <div className="rounded-md border border-slate-800 bg-[#080f1d] p-4 grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <div className="text-xs font-semibold text-teal-300">{selected.title}</div>
              <div className="font-mono text-[11px] text-slate-400 mt-0.5">{selected.module}</div>
              <p className="text-xs text-slate-300 mt-2 leading-relaxed">{selected.role}</p>
            </div>
            <div>
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
                Correctness & Fault Guards
              </div>
              <ul className="space-y-1.5 text-xs text-slate-300">
                {selected.guards.map((g) => (
                  <li key={g} className="flex items-center gap-2">
                    <CheckCircle2 className="h-3.5 w-3.5 text-teal-400 shrink-0" />
                    {g}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <Card>
          <CardHeader>
            <div>
              <CardTitle>RepJumpDetector State Machine</CardTitle>
              <CardDescription>Mutually-exclusive transitions with tracking-loss recovery</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-2.5">
            {FSM_STATES.map((st) => (
              <div
                key={st.name}
                className="flex items-start gap-3 rounded-md border border-slate-800/90 bg-[#080f1d] px-3 py-2"
              >
                <Badge
                  variant={st.name === "TRACKING_LOST" ? "amber" : st.name === "AIRBORNE" ? "sky" : "teal"}
                  className="mt-0.5 shrink-0"
                >
                  {st.name}
                </Badge>
                <p className="text-xs text-slate-300">{st.desc}</p>
              </div>
            ))}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <div>
              <CardTitle>Class Contracts & Runtime Diagnostics</CardTitle>
              <CardDescription>Protocol-driven Python 3.10+ architecture</CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="rounded-md border border-slate-800 bg-[#080f1d] p-3 font-mono text-[11px] text-slate-300 leading-relaxed whitespace-pre-wrap">
{`PipelineManager
 ├── knee_filter: Smoother (OneEuroFilter | MovingAverageFilter | MedianFilter)
 ├── hip_filter:  Smoother (scale-matched beta=2.0)
 ├── velocity_filter: Smoother
 ├── detector:    DetectorProtocol (RepJumpDetector)
 └── frame_buffer: deque[PipelineOutput](maxlen=max_history)`}
            </div>

            {diagnostics && (
              <div className="grid grid-cols-2 gap-2 text-[11px]">
                <div className="rounded border border-slate-800 bg-[#080f1d] px-2.5 py-2">
                  <div className="text-slate-500">Python Runtime</div>
                  <div className="font-mono text-slate-200 mt-0.5">{diagnostics.python_version}</div>
                </div>
                <div className="rounded border border-slate-800 bg-[#080f1d] px-2.5 py-2">
                  <div className="text-slate-500">Latency Budget</div>
                  <div className="font-mono text-teal-300 mt-0.5">
                    &lt; {diagnostics.latency_budget_p99_ms} ms p99
                  </div>
                </div>
                <div className="rounded border border-slate-800 bg-[#080f1d] px-2.5 py-2 col-span-2 flex flex-wrap gap-1.5 items-center">
                  <span className="text-slate-500 mr-1">Packages:</span>
                  {Object.entries(diagnostics.packages).map(([pkg, ok]) => (
                    <Badge key={pkg} variant={ok ? "teal" : "amber"}>
                      {pkg}: {ok ? "ok" : "missing"}
                    </Badge>
                  ))}
                </div>
              </div>
            )}

            <div className="flex items-start gap-2 rounded border border-slate-800 bg-[#080f1d] p-2.5 text-[11px] text-slate-400">
              <ShieldAlert className="h-4 w-4 text-teal-400 shrink-0 mt-0.5" />
              Monocular pose limitation: depth (z), axial rotations (shoulder/hip), and wrist deviations cannot be reliably measured from a single 2D camera view and are explicitly marked unavailable.
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
