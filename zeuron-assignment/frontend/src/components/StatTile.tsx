import { cn } from "@/lib/utils";

interface StatTileProps {
  label: string;
  value: string;
  sublabel?: string;
  accent?: "default" | "teal" | "amber" | "red" | "sky";
  className?: string;
}

export function StatTile({
  label,
  value,
  sublabel,
  accent = "default",
  className,
}: StatTileProps) {
  const color =
    accent === "teal"
      ? "text-teal-300"
      : accent === "amber"
      ? "text-amber-300"
      : accent === "red"
      ? "text-red-300"
      : accent === "sky"
      ? "text-sky-300"
      : "text-slate-100";

  return (
    <div
      className={cn(
        "rounded-lg border border-slate-800/90 bg-[#0d1626]/95 px-3.5 py-2.5",
        className
      )}
    >
      <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
        {label}
      </div>
      <div className={cn("mt-1 font-mono text-xl font-semibold tabular-nums", color)}>
        {value}
      </div>
      {sublabel && (
        <div className="mt-0.5 text-[11px] text-slate-500 truncate">{sublabel}</div>
      )}
    </div>
  );
}
