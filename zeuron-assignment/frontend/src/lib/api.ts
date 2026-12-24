import type {
  BenchmarkResponse,
  DiagnosticsDTO,
  FrameResultDTO,
  HealthDTO,
  JumpAnalyticsDTO,
  RomAssessmentDTO,
  RomReferencesConfig,
  SessionSummaryDTO,
  SignalLabDTO,
  SquatAnalyticsDTO,
} from "@/types/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  health: () => request<HealthDTO>("/api/health"),
  diagnostics: () => request<DiagnosticsDTO>("/api/diagnostics"),
  listSessions: () => request<SessionSummaryDTO[]>("/api/sessions"),
  createSession: (payload: {
    name: string;
    filter_profile: "one_euro" | "moving_average";
    coord_mode: "auto" | "world_3d" | "pixel_2d";
  }) =>
    request<SessionSummaryDTO>("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  resetSession: (sid: string) =>
    request<SessionSummaryDTO>(`/api/sessions/${sid}/reset`, { method: "POST" }),
  latestMetrics: (sid: string) =>
    request<FrameResultDTO | null>(`/api/sessions/${sid}/metrics`),
  romAssessment: (sid: string) =>
    request<RomAssessmentDTO>(`/api/sessions/${sid}/rom`),
  romReferences: () => request<RomReferencesConfig>("/api/rom/references"),
  updateRomReferences: (cfg: RomReferencesConfig) =>
    request<RomReferencesConfig>("/api/rom/references", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(cfg),
    }),
  squats: (sid: string) => request<SquatAnalyticsDTO>(`/api/sessions/${sid}/squats`),
  jumps: (sid: string) => request<JumpAnalyticsDTO>(`/api/sessions/${sid}/jumps`),
  signals: (sid: string) => request<SignalLabDTO>(`/api/sessions/${sid}/signals`),
  uploadJsonl: (sid: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<{ session: SessionSummaryDTO; frames_processed: number; latest: FrameResultDTO | null }>(
      `/api/sessions/${sid}/jsonl`,
      { method: "POST", body: fd }
    );
  },
  uploadVideo: (sid: string, file: File, modelPath?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (modelPath) fd.append("model_path", modelPath);
    return request<{ session: SessionSummaryDTO; frames_processed: number; latest: FrameResultDTO | null }>(
      `/api/sessions/${sid}/video`,
      { method: "POST", body: fd }
    );
  },
  loadLocalTrace: (sid: string, tracePath = "data/recorded_session.jsonl") =>
    request<{ session: SessionSummaryDTO; frames_processed: number; latest: FrameResultDTO | null }>(
      `/api/sessions/${sid}/load-trace`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ trace_path: tracePath }),
      }
    ),
  latestBenchmark: () => request<BenchmarkResponse>("/api/benchmarks/latest"),
  runBenchmark: (payload: {
    mode: "auto" | "trace" | "synthetic" | "fault";
    filter_mode: "one_euro" | "moving_average" | "compare";
    include_faults: boolean;
    seed?: number;
  }) =>
    request<BenchmarkResponse>("/api/benchmarks/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};
