import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function fmtNum(value: number | null | undefined, digits = 1, unit = ""): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${value.toFixed(digits)}${unit}`;
}

export function fmtMs(value: number | null | undefined, digits = 0): string {
  return fmtNum(value, digits, " ms");
}

export function fmtPct(value: number | null | undefined, digits = 1): string {
  return fmtNum(value, digits, "%");
}
