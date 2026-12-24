import { useEffect, useRef } from "react";
import type { FrameResultDTO } from "@/types/api";

// Standard MediaPipe 33-point BlazePose anatomical skeleton connections
const POSE_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10],
  [11, 12],
  [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  [11, 23], [12, 24], [23, 24],
  [23, 25], [25, 27], [27, 29], [27, 31], [29, 31],
  [24, 26], [26, 28], [28, 30], [28, 32], [30, 32],
];

const LANDMARK_NAMES: Record<number, string> = {
  0: "nose",
  11: "left_shoulder",
  12: "right_shoulder",
  13: "left_elbow",
  14: "right_elbow",
  15: "left_wrist",
  16: "right_wrist",
  23: "left_hip",
  24: "right_hip",
  25: "left_knee",
  26: "right_knee",
  27: "left_ankle",
  28: "right_ankle",
  29: "left_heel",
  30: "right_heel",
  31: "left_foot_index",
  32: "right_foot_index",
};

interface SkeletonCanvasProps {
  frame: FrameResultDTO | null;
  width?: number;
  height?: number;
}

export function SkeletonCanvas({ frame, width = 640, height = 380 }: SkeletonCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, width, height);

    // Subtle engineering coordinate grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.06)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= width; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 0; y <= height; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    if (!frame || frame.landmarks.length === 0) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.65)";
      ctx.font = "12px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("No real MediaPipe landmarks loaded yet", width / 2, height / 2 - 8);
      ctx.fillStyle = "rgba(100, 116, 139, 0.7)";
      ctx.font = "11px Inter, system-ui, sans-serif";
      ctx.fillText("Upload a recorded JSONL trace or run local MP4/MOV extraction", width / 2, height / 2 + 12);
      return;
    }

    const lms = frame.landmarks;
    const invalidSet = new Set(frame.invalid_landmarks);

    // Draw bones
    ctx.lineWidth = 2;
    for (const [a, b] of POSE_CONNECTIONS) {
      if (a >= lms.length || b >= lms.length) continue;
      const la = lms[a];
      const lb = lms[b];
      if (!Number.isFinite(la.x) || !Number.isFinite(la.y) || !Number.isFinite(lb.x) || !Number.isFinite(lb.y)) {
        continue;
      }
      const bad =
        (LANDMARK_NAMES[a] && invalidSet.has(LANDMARK_NAMES[a])) ||
        (LANDMARK_NAMES[b] && invalidSet.has(LANDMARK_NAMES[b])) ||
        la.visibility < 0.5 ||
        lb.visibility < 0.5;
      ctx.strokeStyle = bad ? "rgba(239, 68, 68, 0.45)" : "rgba(45, 212, 191, 0.78)";
      ctx.beginPath();
      ctx.moveTo(la.x * width, la.y * height);
      ctx.lineTo(lb.x * width, lb.y * height);
      ctx.stroke();
    }

    // Draw all 33 landmarks
    for (let i = 0; i < lms.length; i++) {
      const lm = lms[i];
      if (!Number.isFinite(lm.x) || !Number.isFinite(lm.y)) continue;
      const x = lm.x * width;
      const y = lm.y * height;
      const name = LANDMARK_NAMES[i];
      const isInvalid = (name && invalidSet.has(name)) || lm.visibility < 0.5 || lm.presence < 0.5;

      ctx.beginPath();
      ctx.arc(x, y, name ? 4 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = isInvalid ? "#ef4444" : name ? "#2dd4bf" : "rgba(148,163,184,0.6)";
      ctx.fill();
    }

    // Draw angle labels near knees and hips
    const labels: Array<[number, string, number | null]> = [
      [25, "L-K", frame.flexion_angles.left_knee],
      [26, "R-K", frame.flexion_angles.right_knee],
      [23, "L-H", frame.flexion_angles.left_hip],
      [24, "R-H", frame.flexion_angles.right_hip],
      [13, "L-E", frame.flexion_angles.left_elbow],
      [14, "R-E", frame.flexion_angles.right_elbow],
    ];
    ctx.font = "10px 'JetBrains Mono', monospace";
    ctx.textAlign = "left";
    for (const [idx, tag, val] of labels) {
      if (idx >= lms.length || val === null || !Number.isFinite(val)) continue;
      const x = lms[idx].x * width + 8;
      const y = lms[idx].y * height + 3;
      const text = `${tag} ${val.toFixed(0)}°`;
      ctx.fillStyle = "rgba(7, 13, 24, 0.85)";
      ctx.fillRect(x - 2, y - 9, ctx.measureText(text).width + 4, 12);
      ctx.fillStyle = "#5eead4";
      ctx.fillText(text, x, y);
    }
  }, [frame, width, height]);

  return (
    <canvas
      ref={canvasRef}
      width={width}
      height={height}
      className="w-full h-auto rounded-md border border-slate-800/90 bg-[#070d18]"
    />
  );
}
