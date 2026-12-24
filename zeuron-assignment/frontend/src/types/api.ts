export interface LandmarkDTO {
  x: number;
  y: number;
  z: number;
  visibility: number;
  presence: number;
}

export interface JointAnglesDTO {
  left_knee: number | null;
  right_knee: number | null;
  left_elbow: number | null;
  right_elbow: number | null;
  left_hip: number | null;
  right_hip: number | null;
}

export interface BiomechEventDTO {
  event_type: string;
  timestamp_ms: number;
  metadata: Record<string, number | string>;
}

export interface FrameMetricsDTO {
  leg_extension: number | null;
  vertical_velocity: number;
  knee_angular_velocity: number;
  smoothed_knee_angle: number | null;
  smoothed_knee_flexion_deg: number | null;
  hip_height: number | null;
  last_flight_time_ms: number;
  last_jump_height_m: number;
}

export interface FrameResultDTO {
  timestamp_ms: number;
  frame_id: number;
  confidence: number;
  lower_body_confidence: number;
  tracking_valid: boolean;
  coord_mode: string;
  angle_convention: string;
  detector_state: string;
  in_air: boolean;
  squat_count: number;
  jump_count: number;
  angles: JointAnglesDTO;
  flexion_angles: JointAnglesDTO;
  metrics: FrameMetricsDTO;
  events: BiomechEventDTO[];
  invalid_landmarks: string[];
  process_time_ms: number;
  landmarks: LandmarkDTO[];
}

export interface SessionSummaryDTO {
  session_id: string;
  name: string;
  filter_profile: "one_euro" | "moving_average";
  coord_mode: "auto" | "world_3d" | "pixel_2d";
  source_type: string;
  frame_count: number;
  valid_frame_count: number;
  squat_count: number;
  jump_count: number;
  detector_state: string;
  created_at_iso: string;
  last_timestamp_ms: number | null;
}

export interface RomReferenceMovement {
  movement: string;
  min_deg: number;
  max_deg: number;
  measurement_note: string;
  supported_by_engine: boolean;
}

export interface RomJointReference {
  joint: "shoulder" | "elbow" | "wrist" | "hip" | "knee" | "ankle";
  label: string;
  axis_note: string;
  movements: RomReferenceMovement[];
}

export interface SquatDepthReference {
  label: string;
  hip_flexion_range: string;
  knee_flexion_range: string;
  knee_min_deg: number;
  knee_max_deg: number;
}

export interface RomReferencesConfig {
  joints: RomJointReference[];
  squat_depth_table: SquatDepthReference[];
}

export interface MeasuredRomMovementDTO {
  movement: string;
  ref_min_deg: number;
  ref_max_deg: number;
  measured_min_deg: number | null;
  measured_max_deg: number | null;
  current_deg: number | null;
  status: "within_range" | "below_range" | "above_range" | "unavailable";
  note: string;
  supported_by_engine: boolean;
}

export interface MeasuredRomJointDTO {
  joint: string;
  label: string;
  axis_note: string;
  movements: MeasuredRomMovementDTO[];
}

export interface RomAssessmentDTO {
  session_id: string;
  has_data: boolean;
  coord_mode: string;
  angle_convention: string;
  joints: MeasuredRomJointDTO[];
}

export interface SquatRepDTO {
  rep: number;
  start_ms: number;
  bottom_ms: number | null;
  end_ms: number;
  duration_ms: number;
  descent_ms: number | null;
  ascent_ms: number | null;
  max_knee_flexion_deg: number;
  min_included_knee_deg: number;
  max_hip_flexion_deg: number | null;
  depth_class: string;
}

export interface SquatAnalyticsDTO {
  session_id: string;
  has_data: boolean;
  rep_count: number;
  consistency_knee_std_deg: number | null;
  consistency_duration_std_ms: number | null;
  mean_duration_ms: number | null;
  mean_max_knee_flexion_deg: number | null;
  depth_distribution: Record<string, number>;
  reps: SquatRepDTO[];
  depth_reference: SquatDepthReference[];
}

export interface JumpRecordDTO {
  jump: number;
  takeoff_ms: number;
  landing_ms: number;
  flight_time_ms: number;
  jump_height_m: number;
  from_countermovement: boolean;
}

export interface JumpAnalyticsDTO {
  session_id: string;
  has_data: boolean;
  jump_count: number;
  mean_flight_time_ms: number | null;
  max_jump_height_m: number | null;
  last_flight_time_ms: number;
  last_jump_height_m: number;
  jumps: JumpRecordDTO[];
  timeline: BiomechEventDTO[];
}

export interface SignalPointDTO {
  frame_id: number;
  timestamp_ms: number;
  raw_knee_flexion_deg: number | null;
  filtered_knee_flexion_deg: number | null;
  raw_hip_velocity: number | null;
  filtered_hip_velocity: number | null;
  hip_height: number | null;
  tracking_valid: boolean;
  outlier_flag: boolean;
}

export interface SignalLabDTO {
  session_id: string;
  has_data: boolean;
  filter_profile: string;
  point_count: number;
  raw_jitter_std_deg: number | null;
  filtered_jitter_std_deg: number | null;
  jitter_reduction_pct: number | null;
  estimated_phase_lag_ms: number | null;
  peak_rom_attenuation_deg: number | null;
  outlier_frames_detected: number;
  points: SignalPointDTO[];
}

export interface DetectionMetrics {
  gt_count: number;
  pred_count: number;
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  count_error: number;
  abs_count_error: number;
  matching_rule: string;
  flight_time_mae_ms?: number | null;
  flight_time_bias_ms?: number | null;
  jump_height_mae_m?: number | null;
  jump_height_bias_m?: number | null;
  jump_height_reference?: string | null;
}

export interface BenchmarkEvaluation {
  filter: string;
  squat_count: number;
  jump_count: number;
  signal_quality: {
    standing_window_ms: [number, number] | null;
    raw_standing_knee_std_deg: number | null;
    filtered_standing_knee_std_deg: number | null;
    knee_jitter_reduction_pct: number | null;
    raw_standing_hip_vel_std: number | null;
    filtered_standing_hip_vel_std: number | null;
    hip_vel_jitter_reduction_pct: number | null;
    estimated_phase_lag_ms: number | null;
    peak_rom_attenuation_deg: number | null;
  };
  performance: {
    num_frames: number;
    warmup_frames_excluded: number;
    post_landmark_latency_ms: {
      p50: number;
      p95: number;
      p99: number;
      max: number;
      mean: number;
      total: number;
    };
    throughput_fps: number;
    mediapipe_inference_latency_ms: number | null;
    mediapipe_inference_note: string;
  };
  squat_detection: DetectionMetrics | null;
  jump_detection: DetectionMetrics | null;
  messy_window_false_events: number | null;
}

export interface BenchmarkReport {
  schema_version: string;
  source_type: string;
  source_label: string;
  ground_truth_path: string | null;
  tolerances: {
    squat_tol_ms: number;
    jump_tol_ms: number;
  };
  evaluations: BenchmarkEvaluation[];
  fault_injection: Record<string, { passed: boolean; [k: string]: unknown }> | null;
}

export interface BenchmarkResponse {
  available: boolean;
  report: BenchmarkReport | null;
}

export interface MediaPipeStatusDTO {
  mediapipe_installed: boolean;
  opencv_installed: boolean;
  dependencies_installed: boolean;
  configured_model_path: string;
  model_path_source: "env:POSE_MODEL_PATH" | "default" | "override";
  model_found: boolean;
  model_valid: boolean;
  model_loaded: boolean;
  model_status:
    | "model_loaded"
    | "model_found"
    | "model_unavailable"
    | "dependencies_missing";
  model_error: string | null;
  recovery_steps: string[];
}

export interface HealthDTO {
  status: "ok";
  service: string;
  version: string;
  timestamp_iso: string;
  active_sessions: number;
  engine_ready: boolean;
  local_video_inference_ready: boolean;
  mediapipe: MediaPipeStatusDTO;
  details: {
    local_models_found: string[];
    recorded_trace_exists: boolean;
  };
}

export interface DiagnosticsDTO {
  status: "ok";
  python_version: string;
  packages: Record<string, boolean>;
  local_models_found: string[];
  mediapipe: MediaPipeStatusDTO;
  recorded_trace_exists: boolean;
  recorded_trace_path: string;
  ground_truth_exists: boolean;
  active_sessions: number;
  latency_budget_p99_ms: number;
  frame_budget_60fps_ms: number;
  latest_benchmark_available: boolean;
  local_inference_only: boolean;
}
