import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ArrowUpFromLine,
  BarChart3,
  Cpu,
  Dumbbell,
  LayoutDashboard,
  Menu,
  Plus,
  Ruler,
  Video,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { OverviewDashboard } from "@/components/modules/OverviewDashboard";
import { LiveMotionAnalysis } from "@/components/modules/LiveMotionAnalysis";
import { RomAssessment } from "@/components/modules/RomAssessment";
import { SquatIntelligence } from "@/components/modules/SquatIntelligence";
import { JumpAnalytics } from "@/components/modules/JumpAnalytics";
import { SignalProcessingLab } from "@/components/modules/SignalProcessingLab";
import { EngineeringBenchmarks } from "@/components/modules/EngineeringBenchmarks";
import { SystemArchitecture } from "@/components/modules/SystemArchitecture";
import type {
  BenchmarkReport,
  DiagnosticsDTO,
  FrameResultDTO,
  JumpAnalyticsDTO,
  RomAssessmentDTO,
  RomReferencesConfig,
  SessionSummaryDTO,
  SignalLabDTO,
  SquatAnalyticsDTO,
} from "@/types/api";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "live", label: "Live Motion", icon: Video },
  { id: "rom", label: "ROM Assessment", icon: Ruler },
  { id: "squats", label: "Squat Intelligence", icon: Dumbbell },
  { id: "jumps", label: "Jump Analytics", icon: ArrowUpFromLine },
  { id: "signals", label: "Signal Lab", icon: Activity },
  { id: "benchmarks", label: "Benchmarks", icon: BarChart3 },
  { id: "architecture", label: "Architecture", icon: Cpu },
] as const;

type TabId = (typeof NAV_ITEMS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  const [sessions, setSessions] = useState<SessionSummaryDTO[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [diagnostics, setDiagnostics] = useState<DiagnosticsDTO | null>(null);

  const [metrics, setMetrics] = useState<FrameResultDTO | null>(null);
  const [rom, setRom] = useState<RomAssessmentDTO | null>(null);
  const [references, setReferences] = useState<RomReferencesConfig | null>(null);
  const [squats, setSquats] = useState<SquatAnalyticsDTO | null>(null);
  const [jumps, setJumps] = useState<JumpAnalyticsDTO | null>(null);
  const [signals, setSignals] = useState<SignalLabDTO | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);

  const [busyBench, setBusyBench] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const activeSession = sessions.find((s) => s.session_id === activeSessionId) ?? null;

  const refreshSessionData = useCallback(async (sid: string) => {
    const [m, r, sq, j, sig] = await Promise.all([
      api.latestMetrics(sid),
      api.romAssessment(sid),
      api.squats(sid),
      api.jumps(sid),
      api.signals(sid),
    ]);
    setMetrics(m);
    setRom(r);
    setSquats(sq);
    setJumps(j);
    setSignals(sig);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [, diag, sessList, refs, bench] = await Promise.all([
        api.health(),
        api.diagnostics(),
        api.listSessions(),
        api.romReferences(),
        api.latestBenchmark(),
      ]);
      setBackendOnline(true);
      setErrorBanner(null);
      setDiagnostics(diag);
      setSessions(sessList);
      setReferences(refs);
      setBenchmark(bench.report);

      const targetId =
        activeSessionId && sessList.some((s) => s.session_id === activeSessionId)
          ? activeSessionId
          : sessList[0]?.session_id ?? null;

      if (targetId) {
        setActiveSessionId(targetId);
        await refreshSessionData(targetId);
      }
    } catch (err) {
      setBackendOnline(false);
      setErrorBanner(
        `Backend unreachable (${err instanceof Error ? err.message : String(err)}). Start FastAPI on port 8000.`
      );
    }
  }, [activeSessionId, refreshSessionData]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  async function handleSelectSession(sid: string) {
    setActiveSessionId(sid);
    await refreshSessionData(sid);
  }

  async function handleCreateSession() {
    try {
      const created = await api.createSession({
        name: `Session ${sessions.length + 1}`,
        filter_profile: "one_euro",
        coord_mode: "auto",
      });
      await refreshAll();
      setActiveSessionId(created.session_id);
      await refreshSessionData(created.session_id);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleRunBenchmark(mode: "synthetic" | "trace" | "fault" = "synthetic") {
    setBusyBench(true);
    setErrorBanner(null);
    try {
      const res = await api.runBenchmark({
        mode,
        filter_mode: "compare",
        include_faults: true,
        seed: 42,
      });
      setBenchmark(res.report);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyBench(false);
    }
  }

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="border-b border-slate-800/80 px-4 py-4">
        <div className="flex items-center gap-2">
          <div className="h-2.5 w-2.5 rounded-full bg-teal-400" />
          <span className="text-xs font-bold tracking-[0.14em] text-slate-100">
            ZEURON MOTION LAB
          </span>
        </div>
        <p className="mt-1 text-[10px] uppercase tracking-wider text-slate-500">
          Biomechanics Intelligence
        </p>
      </div>

      <nav className="flex-1 space-y-0.5 p-2 overflow-y-auto">
        {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
          const active = tab === id;
          return (
            <button
              key={id}
              onClick={() => {
                setTab(id);
                setMobileNavOpen(false);
              }}
              className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors ${
                active
                  ? "bg-teal-500/10 text-teal-300 border border-teal-500/25"
                  : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200 border border-transparent"
              }`}
            >
              <Icon className="h-3.5 w-3.5 shrink-0" />
              {label}
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-800/80 p-3 space-y-2 text-[10px]">
        <div className="flex items-center justify-between text-slate-400">
          <span>FastAPI Engine</span>
          <Badge variant={backendOnline ? "teal" : backendOnline === false ? "red" : "neutral"}>
            {backendOnline ? "online" : backendOnline === false ? "offline" : "checking"}
          </Badge>
        </div>
        <div className="flex items-center justify-between text-slate-500 font-mono">
          <span>Local Only</span>
          <span>Zero Cloud APIs</span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen surface-grid">
      {/* Desktop sidebar */}
      <aside className="hidden lg:block w-56 shrink-0 border-r border-slate-800/80 bg-[#080f1d]/95">
        {navContent}
      </aside>

      {/* Mobile drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div className="w-60 bg-[#080f1d] border-r border-slate-800">{navContent}</div>
          <div className="flex-1 bg-black/60" onClick={() => setMobileNavOpen(false)} />
        </div>
      )}

      {/* Main workspace */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="sticky top-0 z-30 flex items-center justify-between gap-3 border-b border-slate-800/80 bg-[#070d18]/90 backdrop-blur px-4 h-12">
          <div className="flex items-center gap-2.5 min-w-0">
            <Button
              variant="ghost"
              size="icon"
              className="lg:hidden"
              onClick={() => setMobileNavOpen((v) => !v)}
            >
              {mobileNavOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </Button>
            <h1 className="text-xs font-semibold uppercase tracking-wider text-slate-200 truncate">
              {NAV_ITEMS.find((i) => i.id === tab)?.label}
            </h1>
          </div>

          <div className="flex items-center gap-2">
            {sessions.length > 0 && (
              <select
                value={activeSessionId ?? ""}
                onChange={(e) => void handleSelectSession(e.target.value)}
                className="h-7 rounded border border-slate-700/80 bg-[#0d1626] px-2 text-[11px] text-slate-200"
              >
                {sessions.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.name} ({s.frame_count}f)
                  </option>
                ))}
              </select>
            )}
            <Button variant="secondary" size="sm" onClick={() => void handleCreateSession()}>
              <Plus className="h-3.5 w-3.5" /> New
            </Button>
          </div>
        </header>

        <main className="flex-1 p-4 md:p-5 max-w-[1440px] w-full mx-auto space-y-4">
          {errorBanner && (
            <div className="rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2 text-xs text-red-200">
              {errorBanner}
            </div>
          )}

          {tab === "overview" && (
            <OverviewDashboard
              session={activeSession}
              metrics={metrics}
              jumps={jumps}
              benchmark={benchmark}
              diagnostics={diagnostics}
              onNavigate={(t) => setTab(t as TabId)}
              onRunBenchmark={() => void handleRunBenchmark("synthetic")}
              busy={busyBench}
            />
          )}
          {tab === "live" && (
            <LiveMotionAnalysis
              session={activeSession}
              latestFrame={metrics}
              diagnostics={diagnostics}
              onLiveFrame={setMetrics}
              onSessionUpdated={refreshAll}
            />
          )}
          {tab === "rom" && (
            <RomAssessment
              rom={rom}
              references={references}
              onReferencesSaved={refreshAll}
            />
          )}
          {tab === "squats" && <SquatIntelligence squats={squats} />}
          {tab === "jumps" && <JumpAnalytics jumps={jumps} />}
          {tab === "signals" && <SignalProcessingLab signals={signals} />}
          {tab === "benchmarks" && (
            <EngineeringBenchmarks
              benchmark={benchmark}
              diagnostics={diagnostics}
              onRun={handleRunBenchmark}
              busy={busyBench}
            />
          )}
          {tab === "architecture" && <SystemArchitecture diagnostics={diagnostics} />}
        </main>
      </div>
    </div>
  );
}
