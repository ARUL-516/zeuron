import type { ReactNode } from "react";
import { Info } from "lucide-react";

interface EmptyStateProps {
  title: string;
  description: string;
  action?: ReactNode;
}

export function EmptyState({ title, description, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-800 bg-[#0a1220]/70 px-6 py-10 text-center">
      <Info className="h-5 w-5 text-slate-500 mb-2" />
      <p className="text-sm font-medium text-slate-200">{title}</p>
      <p className="mt-1 max-w-md text-xs text-slate-400 leading-relaxed">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
