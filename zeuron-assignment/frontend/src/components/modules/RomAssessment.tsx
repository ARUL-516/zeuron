import { useState } from "react";
import { Save, SlidersHorizontal } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import { fmtNum } from "@/lib/utils";
import type { RomAssessmentDTO, RomReferencesConfig } from "@/types/api";

interface RomAssessmentProps {
  rom: RomAssessmentDTO | null;
  references: RomReferencesConfig | null;
  onReferencesSaved: () => Promise<void>;
}

export function RomAssessment({
  rom,
  references,
  onReferencesSaved,
}: RomAssessmentProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<RomReferencesConfig | null>(null);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);

  function startEdit() {
    if (!references) return;
    setDraft(JSON.parse(JSON.stringify(references)) as RomReferencesConfig);
    setEditing(true);
    setMsg(null);
  }

  async function saveDraft() {
    if (!draft) return;
    setSaving(true);
    setMsg(null);
    try {
      await api.updateRomReferences(draft);
      setEditing(false);
      setMsg("Clinical ROM reference table updated on backend.");
      await onReferencesSaved();
    } catch (err) {
      setMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">
            Clinical Goniometry ROM Assessment
          </h2>
          <p className="text-[11px] text-slate-400">
            Reference ranges from supplied goniometry chart (0° = anatomical neutral). Unsupported rotations/wrist deviations are explicitly marked unavailable.
          </p>
        </div>
        <div className="flex gap-2">
          {!editing ? (
            <Button variant="secondary" size="sm" onClick={startEdit} disabled={!references}>
              <SlidersHorizontal className="h-3.5 w-3.5" /> Configure References
            </Button>
          ) : (
            <>
              <Button variant="outline" size="sm" onClick={() => setEditing(false)}>
                Cancel
              </Button>
              <Button size="sm" onClick={saveDraft} disabled={saving}>
                <Save className="h-3.5 w-3.5" /> {saving ? "Saving…" : "Save Table"}
              </Button>
            </>
          )}
        </div>
      </div>

      {msg && (
        <div className="rounded-md border border-teal-500/25 bg-teal-500/5 px-3 py-2 text-[11px] text-teal-200">
          {msg}
        </div>
      )}

      {editing && draft && (
        <Card>
          <CardHeader>
            <CardTitle>Editable Reference Ranges (degrees)</CardTitle>
            <CardDescription>Persisted via PUT /api/rom/references</CardDescription>
          </CardHeader>
          <CardContent className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
            {draft.joints.map((j, jIdx) => (
              <div key={j.joint} className="rounded-md border border-slate-800 bg-[#080f1d] p-3 space-y-2">
                <div className="text-xs font-semibold text-slate-200">{j.label}</div>
                {j.movements.map((m, mIdx) => (
                  <div key={m.movement} className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="text-slate-400 truncate">{m.movement}</span>
                    <div className="flex items-center gap-1 shrink-0 font-mono">
                      <input
                        type="number"
                        value={m.min_deg}
                        onChange={(e) => {
                          const next = structuredClone(draft);
                          next.joints[jIdx].movements[mIdx].min_deg = Number(e.target.value);
                          setDraft(next);
                        }}
                        className="w-12 rounded border border-slate-700 bg-[#070d18] px-1.5 py-0.5 text-slate-200"
                      />
                      <span className="text-slate-500">–</span>
                      <input
                        type="number"
                        value={m.max_deg}
                        onChange={(e) => {
                          const next = structuredClone(draft);
                          next.joints[jIdx].movements[mIdx].max_deg = Number(e.target.value);
                          setDraft(next);
                        }}
                        className="w-14 rounded border border-slate-700 bg-[#070d18] px-1.5 py-0.5 text-slate-200"
                      />
                    </div>
                  </div>
                ))}
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
        {(rom?.joints ?? []).map((joint) => (
          <Card key={joint.joint}>
            <CardHeader>
              <div>
                <CardTitle>{joint.label}</CardTitle>
                <CardDescription className="mt-0.5">{joint.axis_note}</CardDescription>
              </div>
              <Badge variant={joint.movements.some((m) => m.status !== "unavailable") ? "teal" : "neutral"}>
                {joint.movements.some((m) => m.status !== "unavailable") ? "Tracked" : "Limited"}
              </Badge>
            </CardHeader>
            <CardContent className="space-y-3">
              {joint.movements.map((m) => {
                const maxBar = Math.max(m.ref_max_deg, m.measured_max_deg ?? 0, 1);
                const refW = (m.ref_max_deg / maxBar) * 100;
                const measW =
                  m.measured_max_deg !== null
                    ? Math.min(100, (m.measured_max_deg / maxBar) * 100)
                    : 0;
                return (
                  <div key={m.movement} className="space-y-1">
                    <div className="flex items-center justify-between gap-2 text-xs">
                      <span className="text-slate-200">{m.movement}</span>
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                          {m.ref_min_deg}°–{m.ref_max_deg}°
                        </span>
                        <Badge
                          variant={
                            m.status === "within_range"
                              ? "teal"
                              : m.status === "above_range"
                              ? "amber"
                              : m.status === "below_range"
                              ? "sky"
                              : "neutral"
                          }
                        >
                          {m.status === "unavailable"
                            ? m.supported_by_engine
                              ? "No Data"
                              : "N/A"
                            : m.status.replace("_", " ")}
                        </Badge>
                      </div>
                    </div>
                    <div className="relative h-2 rounded bg-slate-800/90 overflow-hidden">
                      <div
                        className="absolute inset-y-0 left-0 bg-slate-700/60"
                        style={{ width: `${refW}%` }}
                      />
                      {m.measured_max_deg !== null && (
                        <div
                          className="absolute inset-y-0 left-0 bg-teal-500/80"
                          style={{ width: `${measW}%` }}
                        />
                      )}
                    </div>
                    <div className="flex items-center justify-between text-[10px] text-slate-500">
                      <span className="truncate pr-2">{m.note}</span>
                      <span className="font-mono text-slate-300 shrink-0 tabular-nums">
                        {m.measured_max_deg !== null
                          ? `${fmtNum(m.measured_min_deg, 1, "°")} → ${fmtNum(m.measured_max_deg, 1, "°")}`
                          : "—"}
                      </span>
                    </div>
                  </div>
                );
              })}
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
