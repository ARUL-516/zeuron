import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  CameraOff,
  CheckCircle2,
  FileJson,
  RefreshCw,
  RotateCcw,
  Upload,
  X,
} from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { SkeletonCanvas } from "@/components/SkeletonCanvas";
import { api } from "@/lib/api";
import {
  checkWebcamSupport,
  classifyCameraError,
  stopMediaStream,
  type CameraDeviceOption,
  type CameraErrorInfo,
  type CameraStatus,
} from "@/lib/camera";
import { fmtNum, fmtPct } from "@/lib/utils";
import type { DiagnosticsDTO, FrameResultDTO, SessionSummaryDTO } from "@/types/api";

interface LiveMotionAnalysisProps {
  session: SessionSummaryDTO | null;
  latestFrame: FrameResultDTO | null;
  diagnostics: DiagnosticsDTO | null;
  onLiveFrame?: (frame: FrameResultDTO) => void;
  onSessionUpdated: () => Promise<void>;
}

const CAMERA_BADGE_MAP: Record<
  CameraStatus,
  { label: string; variant: "teal" | "amber" | "red" | "neutral" | "sky" }
> = {
  idle: { label: "Camera idle", variant: "neutral" },
  requesting: { label: "Requesting permission", variant: "sky" },
  camera_detected: { label: "Camera detected", variant: "sky" },
  permission_granted: { label: "Permission granted", variant: "teal" },
  camera_unavailable: { label: "Camera unavailable", variant: "amber" },
  camera_disconnected: { label: "Camera disconnected", variant: "red" },
  permission_denied: { label: "Permission denied", variant: "red" },
  camera_occupied: { label: "Camera occupied", variant: "amber" },
  overconstrained: { label: "Constraints error", variant: "amber" },
  unsupported: { label: "Browser unsupported", variant: "red" },
};

export function LiveMotionAnalysis({
  session,
  latestFrame,
  diagnostics,
  onLiveFrame,
  onSessionUpdated,
}: LiveMotionAnalysisProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);
  const jsonlInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  const [cameraStatus, setCameraStatus] = useState<CameraStatus>("idle");
  const [cameraError, setCameraError] = useState<CameraErrorInfo | null>(null);
  const [cameras, setCameras] = useState<CameraDeviceOption[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>("");

  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [modelPath, setModelPath] = useState("");

  const stopCamera = useCallback((nextStatus: CameraStatus = "idle") => {
    stopMediaStream(streamRef.current);
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraStatus(nextStatus);
  }, []);

  const refreshCameraList = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices
        .filter((d) => d.kind === "videoinput")
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${idx + 1}`,
        }));
      setCameras(videoInputs);
      if (videoInputs.length > 0 && !videoInputs.some((d) => d.deviceId === selectedDeviceId)) {
        setSelectedDeviceId(videoInputs[0].deviceId);
      }
      if (videoInputs.length === 0 && streamRef.current) {
        stopCamera("camera_disconnected");
        setCameraError({
          status: "camera_disconnected",
          title: "Camera disconnected",
          reason: "No video input devices remain connected.",
          troubleshooting: [
            "Reconnect your camera and click 'Retry Camera'.",
            "Or upload a recorded MP4/MOV video or JSONL trace.",
          ],
        });
      }
    } catch {
      // enumerateDevices is best-effort
    }
  }, [selectedDeviceId, stopCamera]);

  useEffect(() => {
    void refreshCameraList();
    const md = navigator.mediaDevices;
    if (!md?.addEventListener) return;
    const onDeviceChange = () => {
      void refreshCameraList();
    };
    md.addEventListener("devicechange", onDeviceChange);
    return () => {
      md.removeEventListener("devicechange", onDeviceChange);
      stopMediaStream(streamRef.current);
      streamRef.current = null;
    };
  }, [refreshCameraList]);

  async function startCamera(deviceIdOverride?: string) {
    if (inFlightRef.current) return;

    const supportErr = checkWebcamSupport(
      typeof window !== "undefined" ? window : undefined,
      typeof navigator !== "undefined" ? navigator : undefined
    );
    if (supportErr) {
      setCameraStatus(supportErr.status);
      setCameraError(supportErr);
      return;
    }

    inFlightRef.current = true;
    setCameraError(null);
    setCameraStatus("requesting");

    // Ensure no simultaneous camera streams remain open
    stopMediaStream(streamRef.current);
    streamRef.current = null;

    const targetId = deviceIdOverride ?? selectedDeviceId;
    const constraints: MediaStreamConstraints = {
      video: targetId ? { deviceId: { exact: targetId } } : true,
      audio: false,
    };

    try {
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      streamRef.current = stream;

      for (const track of stream.getVideoTracks()) {
        track.addEventListener("ended", () => {
          stopCamera("camera_disconnected");
          setCameraError({
            status: "camera_disconnected",
            title: "Camera disconnected",
            reason: "The active video track ended unexpectedly.",
            troubleshooting: [
              "Check the camera cable or USB connection.",
              "Click 'Retry Camera' once the device is available again.",
            ],
          });
        });
      }

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }

      setCameraStatus("permission_granted");
      await refreshCameraList();
      setStatusMsg(
        "Live webcam pose inference active (100% local MediaPipe). Joint angles & 33-point skeleton update in real time."
      );
    } catch (err) {
      const info = classifyCameraError(err);
      setCameraStatus(info.status);
      setCameraError(info);
    } finally {
      inFlightRef.current = false;
    }
  }

  function handleCameraToggle() {
    if (streamRef.current) {
      stopCamera(cameras.length > 0 ? "camera_detected" : "idle");
      setStatusMsg(null);
    } else {
      void startCamera();
    }
  }

  async function handleJsonlUpload(file: File | undefined) {
    if (!file || !session) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.uploadJsonl(session.session_id, file);
      setStatusMsg(`Processed ${res.frames_processed} real PoseFrame records from ${file.name}.`);
      await onSessionUpdated();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("Unknown session_id")) {
        await onSessionUpdated();
        setErrorMsg("Previous session expired after a backend restart. Sessions were refreshed — please retry your upload.");
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setBusy(false);
      if (jsonlInputRef.current) jsonlInputRef.current.value = "";
    }
  }

  async function handleVideoUpload(file: File | undefined) {
    if (!file || !session) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.uploadVideo(session.session_id, file, modelPath.trim() || undefined);
      setStatusMsg(
        `Processed ${res.frames_processed} video frames locally via MediaPipe from ${file.name}.`
      );
      await onSessionUpdated();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("Unknown session_id")) {
        await onSessionUpdated();
        setErrorMsg("Previous session expired after a backend restart. Sessions were refreshed — please retry your upload.");
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setBusy(false);
      if (videoInputRef.current) videoInputRef.current.value = "";
    }
  }

  async function handleLoadLocalTrace() {
    if (!session) return;
    setBusy(true);
    setErrorMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.loadLocalTrace(session.session_id);
      setStatusMsg(`Loaded ${res.frames_processed} frames from data/recorded_session.jsonl.`);
      await onSessionUpdated();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("Unknown session_id")) {
        await onSessionUpdated();
        setErrorMsg("Previous session expired after a backend restart. Sessions were refreshed — please retry loading the trace.");
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setBusy(false);
    }
  }

  async function handleReset() {
    if (!session) return;
    setBusy(true);
    setErrorMsg(null);
    try {
      await api.resetSession(session.session_id);
      setStatusMsg("Session reset: ring buffer, filters, and detector cleared.");
      await onSessionUpdated();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (msg.includes("Unknown session_id")) {
        await onSessionUpdated();
        setStatusMsg("Previous session expired after a backend restart. Switched to the active session.");
      } else {
        setErrorMsg(msg);
      }
    } finally {
      setBusy(false);
    }
  }

  const mp = diagnostics?.mediapipe;
  const webcamActive = cameraStatus === "permission_granted";
  const camBadge = CAMERA_BADGE_MAP[cameraStatus];

  useEffect(() => {
    const videoEl = videoRef.current;
    if (webcamActive && videoEl && streamRef.current) {
      if (videoEl.srcObject !== streamRef.current) {
        videoEl.srcObject = streamRef.current;
      }
      void videoEl.play().catch(() => {
        // Ignore autoplay promise rejections if browser blocks before user gesture
      });
    }
  }, [webcamActive]);

  useEffect(() => {
    if (!webcamActive || !session?.session_id) return;

    const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${wsProto}//${window.location.host}/api/sessions/${session.session_id}/live-webcam`;
    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";

    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    let cancelled = false;
    let rafId = 0;
    let inFlight = false;
    let lastSentAt = 0;
    let processedCount = 0;

    ws.onmessage = (event) => {
      inFlight = false;
      try {
        const data = JSON.parse(event.data) as FrameResultDTO & { error?: string };
        if (data.error) {
          setErrorMsg(data.error);
          return;
        }
        onLiveFrame?.(data);
        processedCount += 1;
        if (processedCount % 15 === 0) {
          void onSessionUpdated();
        }
      } catch {
        // ignore malformed message
      }
    };

    ws.onerror = () => {
      inFlight = false;
      if (!cancelled) {
        setErrorMsg("Live webcam WebSocket connection failed. Restart the backend server and refresh the page.");
      }
    };

    const tick = (now: number) => {
      if (cancelled) return;
      rafId = requestAnimationFrame(tick);

      const videoEl = videoRef.current;
      if (
        !videoEl ||
        !captureCtx ||
        ws.readyState !== WebSocket.OPEN ||
        inFlight ||
        now - lastSentAt < 66 ||
        videoEl.readyState < 2 ||
        videoEl.videoWidth === 0 ||
        videoEl.videoHeight === 0
      ) {
        return;
      }

      const targetW = Math.min(480, videoEl.videoWidth);
      const targetH = Math.round((targetW / videoEl.videoWidth) * videoEl.videoHeight);
      if (captureCanvas.width !== targetW || captureCanvas.height !== targetH) {
        captureCanvas.width = targetW;
        captureCanvas.height = targetH;
      }

      captureCtx.drawImage(videoEl, 0, 0, targetW, targetH);
      inFlight = true;
      lastSentAt = now;

      captureCanvas.toBlob(
        (blob) => {
          if (!blob || cancelled || ws.readyState !== WebSocket.OPEN) {
            inFlight = false;
            return;
          }
          void blob
            .arrayBuffer()
            .then((buf) => {
              if (!cancelled && ws.readyState === WebSocket.OPEN) {
                ws.send(buf);
              } else {
                inFlight = false;
              }
            })
            .catch(() => {
              inFlight = false;
            });
        },
        "image/jpeg",
        0.75
      );
    };

    rafId = requestAnimationFrame(tick);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafId);
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
      if (processedCount > 0) {
        void onSessionUpdated();
      }
    };
  }, [webcamActive, session?.session_id, onLiveFrame, onSessionUpdated]);

  const mpBadgeLabel = !mp
    ? "Checking MediaPipe"
    : mp.model_status === "model_loaded"
    ? "Model loaded"
    : mp.model_status === "model_found"
    ? "Model found"
    : mp.model_status === "dependencies_missing"
    ? "Python deps missing"
    : "Model unavailable";

  const mpBadgeVariant = !mp
    ? "neutral"
    : mp.model_status === "model_loaded" || mp.model_status === "model_found"
    ? "teal"
    : "amber";

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Input Source — 100% Local Processing</CardTitle>
            <CardDescription>
              Webcam preview and uploaded video/JSONL processing are handled separately with zero cloud APIs
            </CardDescription>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              ref={jsonlInputRef}
              type="file"
              accept=".jsonl,.ndjson"
              className="hidden"
              onChange={(e) => handleJsonlUpload(e.target.files?.[0])}
            />
            <input
              ref={videoInputRef}
              type="file"
              accept=".mp4,.mov"
              className="hidden"
              onChange={(e) => handleVideoUpload(e.target.files?.[0])}
            />
            {cameras.length > 0 && (
              <select
                value={selectedDeviceId}
                onChange={(e) => {
                  const id = e.target.value;
                  setSelectedDeviceId(id);
                  if (webcamActive) void startCamera(id);
                }}
                className="h-8 rounded border border-slate-700/80 bg-[#070d18] px-2 text-[11px] text-slate-200 max-w-[180px]"
              >
                {cameras.map((cam) => (
                  <option key={cam.deviceId} value={cam.deviceId}>
                    {cam.label}
                  </option>
                ))}
              </select>
            )}
            <Button variant="secondary" size="sm" onClick={handleCameraToggle}>
              {webcamActive ? <CameraOff className="h-3.5 w-3.5" /> : <Camera className="h-3.5 w-3.5" />}
              {webcamActive ? "Stop Webcam" : "Local Webcam"}
            </Button>
            <Button size="sm" disabled={busy || !session} onClick={() => jsonlInputRef.current?.click()}>
              <FileJson className="h-3.5 w-3.5" /> Upload JSONL Trace
            </Button>
            <Button variant="secondary" size="sm" disabled={busy || !session} onClick={() => videoInputRef.current?.click()}>
              <Upload className="h-3.5 w-3.5" /> Upload MP4/MOV
            </Button>
            {diagnostics?.recorded_trace_exists && (
              <Button variant="outline" size="sm" disabled={busy || !session} onClick={handleLoadLocalTrace}>
                Load data/recorded_session.jsonl
              </Button>
            )}
            <Button variant="destructive" size="sm" disabled={busy || !session} onClick={handleReset}>
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </Button>
          </div>
        </CardHeader>

        <CardContent className="space-y-3 py-3">
          {/* Structured Camera & MediaPipe Status Row */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-[11px]">
            <div className="rounded-md border border-slate-800 bg-[#080f1d] p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold uppercase tracking-wider text-slate-400">Camera</span>
                <Badge variant={camBadge.variant}>{camBadge.label}</Badge>
              </div>
              <div className="text-slate-400">
                {cameras.length > 0
                  ? `${cameras.length} video device(s) enumerated.`
                  : "No camera device enumerated in this browser session."}
              </div>
            </div>

            <div className="rounded-md border border-slate-800 bg-[#080f1d] p-2.5 space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold uppercase tracking-wider text-slate-400">MediaPipe</span>
                <Badge variant={mpBadgeVariant}>{mpBadgeLabel}</Badge>
              </div>
              {mp && (
                <div className="flex flex-wrap items-center gap-2 text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    {mp.dependencies_installed ? (
                      <CheckCircle2 className="h-3 w-3 text-teal-400" />
                    ) : (
                      <AlertTriangle className="h-3 w-3 text-amber-400" />
                    )}
                    {mp.dependencies_installed
                      ? "Python dependencies installed"
                      : `Missing: ${[
                          !mp.mediapipe_installed ? "mediapipe" : null,
                          !mp.opencv_installed ? "opencv-python" : null,
                        ]
                          .filter(Boolean)
                          .join(", ")}`}
                  </span>
                  <span className="text-slate-600">•</span>
                  <span>{mp.model_found ? "Model found" : "Model unavailable"}</span>
                </div>
              )}
            </div>
          </div>

          {/* Detailed Camera Error Panel */}
          {cameraError && (
            <div className="rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2.5 text-[11px] text-red-100 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 text-red-400" />
                  {cameraError.title}: {cameraError.reason}
                </span>
                <div className="flex items-center gap-1.5 shrink-0">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() => void startCamera()}
                  >
                    <RefreshCw className="h-3 w-3" /> Retry Camera
                  </Button>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setCameraError(null)}
                  >
                    <X className="h-3 w-3" /> Clear Camera Error
                  </Button>
                </div>
              </div>
              <ul className="list-disc pl-5 text-red-200/90 space-y-0.5">
                {cameraError.troubleshooting.map((step) => (
                  <li key={step}>{step}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Detailed MediaPipe Diagnostics & Recovery Panel */}
          {mp && (!mp.dependencies_installed || !mp.model_valid) && (
            <div className="rounded-md border border-amber-500/25 bg-amber-500/5 px-3 py-2.5 text-[11px] text-amber-100 space-y-1.5">
              <div className="flex items-start gap-2">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-400" />
                <div className="space-y-1 min-w-0 flex-1">
                  <div className="font-medium">
                    {mp.model_error ?? "Local video inference is not yet ready."}
                  </div>
                  <div className="font-mono text-[10px] text-amber-200/80 break-all">
                    Configured path ({mp.model_path_source}): {mp.configured_model_path}
                  </div>
                  {mp.recovery_steps.length > 0 && (
                    <ul className="list-disc pl-4 text-amber-200/90 space-y-0.5">
                      {mp.recovery_steps.map((step) => (
                        <li key={step}>{step}</li>
                      ))}
                    </ul>
                  )}
                  <div className="pt-1 flex flex-wrap items-center gap-2">
                    <span className="text-amber-200/80">Optional upload override path:</span>
                    <input
                      value={modelPath}
                      onChange={(e) => setModelPath(e.target.value)}
                      placeholder="/absolute/path/to/pose_landmarker_lite.task"
                      className="min-w-[260px] flex-1 rounded border border-slate-700 bg-[#070d18] px-2 py-0.5 font-mono text-[11px] text-slate-200 placeholder:text-slate-600"
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          {statusMsg && (
            <div className="rounded-md border border-teal-500/25 bg-teal-500/5 px-3 py-2 text-[11px] text-teal-200">
              {statusMsg}
            </div>
          )}
          {errorMsg && (
            <div className="rounded-md border border-red-500/30 bg-red-500/10 px-3 py-2 text-[11px] text-red-200">
              {errorMsg}
            </div>
          )}
        </CardContent>
      </Card>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <Card className="xl:col-span-2">
          <CardHeader>
            <div>
              <CardTitle>33-Point Skeleton Overlay</CardTitle>
              <CardDescription>
                Teal = valid landmark (vis/pres ≥ 0.5) • Red = occluded or invalid landmark
              </CardDescription>
            </div>
            <div className="flex items-center gap-2">
              <Badge variant={latestFrame?.tracking_valid ? "teal" : latestFrame ? "red" : "neutral"}>
                {latestFrame ? (latestFrame.tracking_valid ? "Tracking Valid" : "Tracking Lost") : "No Frame"}
              </Badge>
              {latestFrame && <Badge variant="sky">{latestFrame.coord_mode}</Badge>}
            </div>
          </CardHeader>
          <CardContent className="space-y-3">
            {webcamActive && (
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full max-h-[420px] object-contain rounded-md border border-slate-800 bg-black"
              />
            )}
            <SkeletonCanvas frame={latestFrame} width={720} height={420} />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Live Joint Diagnostics</CardTitle>
            <CardDescription>Anatomical flexion (0° = neutral)</CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
              {[
                ["L Knee Flex", latestFrame?.flexion_angles.left_knee],
                ["R Knee Flex", latestFrame?.flexion_angles.right_knee],
                ["L Hip Flex", latestFrame?.flexion_angles.left_hip],
                ["R Hip Flex", latestFrame?.flexion_angles.right_hip],
                ["L Elbow Flex", latestFrame?.flexion_angles.left_elbow],
                ["R Elbow Flex", latestFrame?.flexion_angles.right_elbow],
              ].map(([label, val]) => (
                <div
                  key={label as string}
                  className="rounded border border-slate-800/90 bg-[#080f1d] px-2.5 py-2"
                >
                  <div className="text-[10px] font-sans uppercase text-slate-500">{label}</div>
                  <div className="mt-0.5 text-sm font-semibold text-teal-300 tabular-nums">
                    {fmtNum(val as number | null, 1, "°")}
                  </div>
                </div>
              ))}
            </div>

            <div className="space-y-1.5 border-t border-slate-800/80 pt-3">
              <div className="flex justify-between">
                <span className="text-slate-400">Overall Confidence</span>
                <span className="font-mono text-slate-200 tabular-nums">
                  {latestFrame ? fmtPct(latestFrame.confidence * 100) : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Lower-Body Confidence</span>
                <span className="font-mono text-slate-200 tabular-nums">
                  {latestFrame ? fmtPct(latestFrame.lower_body_confidence * 100) : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Detector State</span>
                <Badge variant="teal">{latestFrame?.detector_state ?? "idle"}</Badge>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Step Latency</span>
                <span className="font-mono text-slate-200 tabular-nums">
                  {latestFrame ? `${latestFrame.process_time_ms.toFixed(3)} ms` : "—"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Vertical Velocity</span>
                <span className="font-mono text-slate-200 tabular-nums">
                  {latestFrame ? `${latestFrame.metrics.vertical_velocity.toFixed(3)} u/s` : "—"}
                </span>
              </div>
            </div>

            <div className="border-t border-slate-800/80 pt-3">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
                Invalid / Occluded Landmarks
              </div>
              {!latestFrame ? (
                <p className="text-[11px] text-slate-500">No frame processed.</p>
              ) : latestFrame.invalid_landmarks.length === 0 ? (
                <Badge variant="teal">All tracked joints valid</Badge>
              ) : (
                <div className="space-y-2">
                  {!latestFrame.tracking_valid && (
                    <p className="text-[11px] text-amber-300/90">
                      Lower body out of frame — step back so hips, knees, and ankles are visible for Knee/Hip angles. Visible upper-body angles (e.g. Elbows) still update.
                    </p>
                  )}
                  <div className="flex flex-wrap gap-1">
                    {latestFrame.invalid_landmarks.map((name) => (
                      <Badge key={name} variant="red">
                        {name}
                      </Badge>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
