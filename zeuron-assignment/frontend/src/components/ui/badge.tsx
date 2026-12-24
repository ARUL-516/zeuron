import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide border",
  {
    variants: {
      variant: {
        neutral: "bg-slate-800/80 text-slate-300 border-slate-700/70",
        teal: "bg-teal-500/10 text-teal-300 border-teal-500/25",
        amber: "bg-amber-500/10 text-amber-300 border-amber-500/25",
        red: "bg-red-500/10 text-red-300 border-red-500/25",
        sky: "bg-sky-500/10 text-sky-300 border-sky-500/25",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
