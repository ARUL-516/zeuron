export type CameraStatus =
  | "idle"
  | "requesting"
  | "camera_detected"
  | "permission_granted"
  | "camera_unavailable"
  | "camera_disconnected"
  | "permission_denied"
  | "camera_occupied"
  | "overconstrained"
  | "unsupported";

export interface CameraErrorInfo {
  status: CameraStatus;
  title: string;
  reason: string;
  troubleshooting: string[];
}

export interface CameraDeviceOption {
  deviceId: string;
  label: string;
}

export function checkWebcamSupport(
  win: { isSecureContext?: boolean } | undefined,
  nav: { mediaDevices?: { getUserMedia?: unknown } } | undefined
): CameraErrorInfo | null {
  if (!win?.isSecureContext) {
    return {
      status: "unsupported",
      title: "Insecure browser context",
      reason: "Webcam access requires HTTPS or http://localhost / http://127.0.0.1.",
      troubleshooting: [
        "Open the app at http://127.0.0.1:8001 or http://localhost:5173 (not a plain HTTP LAN IP).",
      ],
    };
  }
  if (!nav?.mediaDevices || typeof nav.mediaDevices.getUserMedia !== "function") {
    return {
      status: "unsupported",
      title: "Webcam API unavailable",
      reason: "This browser does not expose navigator.mediaDevices.getUserMedia.",
      troubleshooting: [
        "Use a modern Chromium, Firefox, or Safari browser.",
        "Alternatively, upload a recorded MP4/MOV video or exported JSONL trace.",
      ],
    };
  }
  return null;
}

export function classifyCameraError(err: unknown): CameraErrorInfo {
  const name = err instanceof Error ? err.name : typeof err === "object" && err && "name" in err ? String((err as { name: unknown }).name) : "";
  const message = err instanceof Error ? err.message : String(err);

  switch (name) {
    case "NotFoundError":
    case "DevicesNotFoundError":
      return {
        status: "camera_unavailable",
        title: "Camera unavailable",
        reason: message || "No video capture device was found on this system.",
        troubleshooting: [
          "Verify a physical or virtual webcam is connected (Linux: check `ls /dev/video*`).",
          "If running in WSL, Docker, or a VM, enable USB/camera passthrough.",
          "You can still analyze recorded MP4/MOV videos or MediaPipe JSONL traces below.",
        ],
      };
    case "NotAllowedError":
    case "PermissionDeniedError":
      return {
        status: "permission_denied",
        title: "Camera permission denied",
        reason: message || "Browser blocked access to the camera.",
        troubleshooting: [
          "Click the camera/lock icon in your browser address bar and allow Camera access.",
          "Check OS privacy settings to ensure your browser is allowed to use the camera.",
          "Click 'Retry Camera' after updating permissions.",
        ],
      };
    case "NotReadableError":
    case "TrackStartError":
      return {
        status: "camera_occupied",
        title: "Camera occupied or unreadable",
        reason: message || "The camera is already in use by another application or hardware error occurred.",
        troubleshooting: [
          "Close other apps/tabs using the webcam (Zoom, Meet, Teams, OBS, or another browser tab).",
          "Reconnect the USB camera and click 'Retry Camera'.",
        ],
      };
    case "OverconstrainedError":
    case "ConstraintNotSatisfiedError":
      return {
        status: "overconstrained",
        title: "Camera constraints unsupported",
        reason: message || "The selected camera could not satisfy the requested video constraints.",
        troubleshooting: [
          "Switch to the default camera selection and click 'Retry Camera'.",
          "Another device may have been unplugged; re-enumerate cameras after granting permission.",
        ],
      };
    default:
      return {
        status: "camera_unavailable",
        title: "Camera initialization failed",
        reason: message || "Unknown webcam error.",
        troubleshooting: [
          "Confirm camera hardware is connected and not blocked by browser or OS policies.",
          "Try refreshing the page or uploading a recorded JSONL/video file instead.",
        ],
      };
  }
}

export function stopMediaStream(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // ignore already-stopped tracks
    }
  }
}
