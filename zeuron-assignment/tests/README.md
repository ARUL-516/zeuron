# Tests

This folder intentionally contains minimal smoke coverage only.

Candidates are expected to add comprehensive `pytest` suites covering:
- White-box unit tests (`angle_calculator`, `pose_processor`, `kinematics`, `smoothing`, `rep_jump_detector`, `pipeline`)
- Temporal & streaming state tests (variable `dt`, bounded buffers, `reset()`, tracking-loss recovery)
- Fault-injection / adversarial tests (occlusion, `NaN`, outlier spikes, countermovement squat-vs-jump separation)
- MediaPipe adapter conversion tests (`mediapipe_result_to_pose_frame` with empty/partial/world landmarks)
