"""
feature_extraction.py — Implements all mathematical formulas:
  - EAR (Eye Aspect Ratio)
  - ECR (Eye Characteristic Ratio)
  - MAR (Mouth Aspect Ratio)
  - Blink Detection
  - Yawn Detection
  - Euclidean Distance
"""

import time
import math
import numpy as np
from collections import deque

from config import (
    ECR_DEFAULT_THRESHOLD, EAR_DEFAULT_THRESHOLD, EAR_SMOOTHING_WINDOW,
    CLOSED_EYES_DURATION_SEC, CLOSED_EYES_TRIGGER_SEC, CLOSED_EYES_CONFIRM_SEC, MAR_THRESHOLD,
    BLINK_CONSEC_FRAMES, SLEEP_FRAME_THRESHOLD,
    FATIGUE_BLINK_RATE, YAWN_CONSEC_FRAMES, YAWN_DROWSY_COUNT,
    YAWN_TIME_THRESH
)
import cv2

def euclidean_distance(p1: tuple, p2: tuple) -> float:
    """
    Euclidean distance between two 2D points.
    d(p1, p2) = sqrt((x1-x2)^2 + (y1-y2)^2)
    """
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def compute_ear(eye_points: list) -> float:
    """
    Compute Eye Aspect Ratio (EAR).
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)

    eye_points: list of 6 tuples [(x,y), ...] in order p1..p6
      p1 = outer corner, p4 = inner corner (horizontal axis)
      p2, p3 = upper lid points
      p5, p6 = lower lid points
    """
    p1, p2, p3, p4, p5, p6 = eye_points

    # Vertical distances
    v1 = euclidean_distance(p2, p6)
    v2 = euclidean_distance(p3, p5)

    # Horizontal distance
    h = euclidean_distance(p1, p4)

    if h == 0:
        return 0.0

    ear = (v1 + v2) / (2.0 * h)
    return ear


def compute_ecr(eye_points: list) -> float:
    """
    Compute Eye Characteristic Ratio (ECR) — from base paper.
    ECR = (|p2-p5| + |p3-p6|) / (2 * |p1-p4|)

    Same landmark ordering as EAR but different pairing:
      Vertical: p2-p5, p3-p6
      Horizontal: p1-p4
    """
    p1, p2, p3, p4, p5, p6 = eye_points

    v1 = euclidean_distance(p2, p5)
    v2 = euclidean_distance(p3, p6)
    h = euclidean_distance(p1, p4)

    if h == 0:
        return 0.0

    ecr = (v1 + v2) / (2.0 * h)
    return ecr


def compute_average_ecr(left_eye: list, right_eye: list) -> float:
    """
    Compute average ECR from both eyes.
    ECR = (ECR_L + ECR_R) / 2
    """
    ecr_l = compute_ecr(left_eye)
    ecr_r = compute_ecr(right_eye)
    return (ecr_l + ecr_r) / 2.0


def compute_average_ear(left_eye: list, right_eye: list) -> float:
    """
    Compute average EAR from both eyes.
    EAR = (EAR_L + EAR_R) / 2
    """
    ear_l = compute_ear(left_eye)
    ear_r = compute_ear(right_eye)
    return (ear_l + ear_r) / 2.0


def compute_mar(mouth_top: list, mouth_bottom: list,
                mouth_left: tuple, mouth_right: tuple) -> float:
    """
    Compute Mouth Aspect Ratio (MAR).
    MAR = (||p3-p9|| + ||p4-p8||) / (2 * ||p1-p5||)

    mouth_top: [p3, p4]   — top lip points
    mouth_bottom: [p9, p8] — bottom lip points
    mouth_left: p1          — left corner
    mouth_right: p5         — right corner
    """
    p3, p4 = mouth_top[0], mouth_top[1]
    p9, p8 = mouth_bottom[0], mouth_bottom[1]
    p1 = mouth_left
    p5 = mouth_right

    v1 = euclidean_distance(p3, p9)
    v2 = euclidean_distance(p4, p8)
    h = euclidean_distance(p1, p5)

    if h == 0:
        return 0.0

    mar = (v1 + v2) / (2.0 * h)
    return mar


class FeatureTracker:
    """
    Tracks temporal features using the paper's core algorithms:

    Algorithm 2  — ECR calculation (Eye Characteristic Ratio)
    Algorithm 3  — Adaptive threshold = (mean_top50 + mean_bottom50) / 2
    Algorithm 4  — Blink detection (3–69 frames below threshold = blink)
    Algorithm 5  — Drowsiness detection (≥ SLEEP_FRAME_THRESHOLD frames = drowsy)

    Core principle:
        ECR_smoothed = mean(last 5 ECR values)
        if ECR_smoothed < ecr_threshold:
            closed_frame_count += 1
            if closed_frame_count >= SLEEP_FRAME_THRESHOLD:  # 120 frames = 4s @ 30fps
                → DROWSY (alarm)
        else:
            if 3 <= closed_frame_count < 70:   # blink
                blink_count += 1
            closed_frame_count = 0
    """

    # Paper parameter: smoothing window for ECR (mean of last 5 raw values)
    ECR_SMOOTH_WINDOW = 5
    # Paper parameter: max frames for a blink (< 70 → blink, not sleep)
    BLINK_MAX_FRAMES = 70
    # Paper parameter: min frames to register a blink (filters noise < 3 frames)
    BLINK_MIN_FRAMES = 3

    def __init__(self, ecr_threshold: float = ECR_DEFAULT_THRESHOLD, fps: float = 30.0):
        # ── Thresholds ──
        self.ecr_threshold = ecr_threshold          # Adaptive ECR threshold (from calibration)
        self.ear_threshold = EAR_DEFAULT_THRESHOLD  # EAR kept for display/telemetry only
        self.fps = max(float(fps), 1.0)
        
        # Paper parameter: min frames to register a blink (filters noise). 
        # A normal blink is ~0.15s, so we scale it by our actual FPS
        self.BLINK_MIN_FRAMES = max(1, int(self.fps * 0.1))
        
        # Drowsy frame threshold: max(config, computed from FPS×seconds)
        self.sleep_frame_threshold = max(SLEEP_FRAME_THRESHOLD, int(self.fps * CLOSED_EYES_TRIGGER_SEC))

        # ── Blink tracking ──
        self.closed_frame_count = 0     # Frames ECR has been below threshold continuously
        self.total_blinks = 0
        self.blink_timestamps = deque(maxlen=300)

        # ── Yawn tracking ──
        self.mouth_open_frames = 0
        self.total_yawns = 0
        self.yawn_timestamps = deque(maxlen=100)
        self.continuous_yawn_start = 0.0
        self.is_yawning = False

        # ── Signal history ──
        self.ecr_history  = deque(maxlen=1800)               # All ECR values (~60s @ 30fps)
        self.ecr_smooth_buf = deque(maxlen=self.ECR_SMOOTH_WINDOW)  # Last-5 ECR smoothing buffer
        self.ear_history  = deque(maxlen=EAR_SMOOTHING_WINDOW)
        self.ear_baseline_history = deque(maxlen=120)

        # ── Timing ──
        self.start_time = time.time()
        self.closed_start_time = None   # monotonic time when sustained closure started
        self.open_start_time = None     # monotonic time when eyes opened
        self._open_frames_streak = 0    # Tracks consecutive frames where eyes are open

        # ── Per-frame metrics ──
        self.current_ecr    = 0.0
        self.smoothed_ecr   = 0.0       # Paper's ECR_smooth = mean(last 5)
        self.current_ear    = 0.0
        self.smoothed_ear   = 0.0
        self.adaptive_ear_threshold = self.ear_threshold
        self.current_mar    = 0.0
        self.eyes_closed    = False
        self._last_face_time = time.time()

    def update(self, landmarks_dict: dict) -> dict:
        """
        Process a single frame's landmarks and update all trackers.
        Returns dict of current metrics.

        Implements the paper's ECR-based algorithm:
          1. Compute ECR (Algorithm 2)
          2. Smooth: ECR_smooth = mean(last 5 raw ECR values)
          3. if ECR_smooth < ecr_threshold → eye closed frame
          4. Blink:  3 ≤ closed_frame_count <  70 → blink_count += 1
          5. Drowsy:     closed_frame_count ≥ 120 → SLEEP alarm
        """
        left_eye  = landmarks_dict['left_eye']
        right_eye = landmarks_dict['right_eye']

        # ── Algorithm 2: Compute ECR & EAR ──
        self.current_ecr = compute_average_ecr(left_eye, right_eye)
        self.current_ear = compute_average_ear(left_eye, right_eye)

        # ── Paper smoothing: ECR_smooth = mean(last 5 ECR frames) ──
        self.ecr_smooth_buf.append(self.current_ecr)
        self.smoothed_ecr = float(np.mean(self.ecr_smooth_buf))

        # EAR history (for display / fallback telemetry only)
        self.ear_history.append(self.current_ear)
        self.smoothed_ear = float(np.mean(self.ear_history)) if self.ear_history else self.current_ear
        self.ear_baseline_history.append(self.smoothed_ear)
        self.adaptive_ear_threshold = self._compute_adaptive_ear_threshold()

        self.ecr_history.append(self.current_ecr)
        self._last_face_time = time.time()

        # ── Compute MAR ──
        self.current_mar = compute_mar(
            landmarks_dict['mouth_top'],
            landmarks_dict['mouth_bottom'],
            landmarks_dict['mouth_left'],
            landmarks_dict['mouth_right']
        )

        # ── Algorithm 4 & 5: Blink / Drowsiness Detection (ECR-only, frame-based) ──
        #
        #   Paper logic:
        #     if ECR_smooth < threshold:
        #         counter += 1
        #         if counter >= 120:   # 4s @ 30fps → DROWSY alarm
        #             trigger_alarm()
        #     else:
        #         if 3 <= counter < 70:  # valid blink (not noise, not sleep)
        #             blink_count += 1
        #         counter = 0
        #
        now      = time.time()
        now_mono = time.monotonic()

        # PRIMARY signal: smoothed ECR below the adaptive threshold
        # FALLBACK signal: smoothed EAR below its threshold (robust across uncalibrated faces)
        ecr_closed = self.smoothed_ecr < self.ecr_threshold
        ear_closed = self.smoothed_ear < self.adaptive_ear_threshold
        is_closed_now = ecr_closed or ear_closed

        if is_closed_now:
            self.closed_frame_count += 1
            if self.closed_start_time is None:
                self.closed_start_time = now_mono
            self.eyes_closed = True
            self._open_frames_streak = 0
            self.open_start_time = None
        else:
            self._open_frames_streak += 1
            if self.open_start_time is None:
                self.open_start_time = now_mono
                
            open_duration = now_mono - self.open_start_time
            
            # Reset closure timer ONLY if eyes have remained confidently OPEN for >= 0.15 seconds.
            # This time-based lock prevents normal blinks from endlessly adding up if the camera FPS drops.
            if open_duration >= 0.15:
                # Classify the preceding closure if it was a valid blink
                if self.eyes_closed:
                    frames = self.closed_frame_count
                    if self.BLINK_MIN_FRAMES <= frames < self.BLINK_MAX_FRAMES:
                        # Valid blink (3–69 frames ≈ 0.1–2.3s)
                        self.total_blinks += 1
                        self.blink_timestamps.append(now)
                
                # Full reset of closure states
                self.closed_frame_count = 0
                self.closed_start_time  = None
                self.eyes_closed        = False

        # ─── Yawn Detection (Upgraded to handle Continuous Duration) ───
        if self.current_mar > MAR_THRESHOLD:
            self.mouth_open_frames += 1
            if not self.is_yawning and self.mouth_open_frames >= YAWN_CONSEC_FRAMES:
                self.is_yawning = True
                self.continuous_yawn_start = now
        else:
            if self.is_yawning:
                self.total_yawns += 1
                self.yawn_timestamps.append(now)
            self.is_yawning = False
            self.mouth_open_frames = 0
            self.continuous_yawn_start = 0.0

        yawn_duration = now - self.continuous_yawn_start if self.is_yawning else 0.0

        # ─── Head Pose Estimation (Yaw, Pitch, Roll) ───
        head_pose = {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}
        if 'all_landmarks' in landmarks_dict:
            head_pose = self._estimate_head_pose(landmarks_dict['all_landmarks'])

        # ─── Compute blink rate (blinks per minute) ───
        blink_rate = self._compute_blink_rate(now)

        # ─── Compute recent yawn count (last 2 minutes) ───
        recent_yawns = self._compute_recent_yawns(now, window=120)

        closed_seconds = (now_mono - self.closed_start_time) if self.closed_start_time is not None else 0.0
        return {
            # ── ECR (primary signal — paper Algorithm 2) ──
            'ecr': self.current_ecr,
            'ecr_smoothed': self.smoothed_ecr,       # mean(last 5) — primary closure signal
            'ecr_threshold': self.ecr_threshold,     # adaptive threshold from calibration
            # ── EAR (display / telemetry only) ──
            'ear': self.current_ear,
            'ear_smoothed': self.smoothed_ear,
            'ear_threshold': self.adaptive_ear_threshold,
            # ── MAR ──
            'mar': self.current_mar,
            # ── Closure frame counters (Algorithm 4 & 5) ──
            'closed_frame_count': self.closed_frame_count,
            'sleep_frame_threshold': self.sleep_frame_threshold,
            'closed_seconds': closed_seconds,
            'sleep_seconds_threshold': CLOSED_EYES_TRIGGER_SEC,
            'eyes_closed': self.eyes_closed,
            'face_detected': True,
            # ── Blink / Yawn ──
            'total_blinks': self.total_blinks,
            'blink_rate': blink_rate,
            'total_yawns': self.total_yawns,
            'recent_yawns': recent_yawns,
            'is_yawning': self.is_yawning,
            'yawn_duration': yawn_duration,
            # ── Misc ──
            'elapsed_time': now - self.start_time,
            'head_pose': head_pose,
        }

    def handle_no_face(self) -> dict:
        """
        Safe fallback when no face is detected.
        Resets all closure progression to prevent false alarms.
        Paper: if face_not_detected → do_not_trigger_alarm()
        """
        now = time.time()
        # Hard reset — losing the face resets the entire closure counter
        self.closed_frame_count  = 0
        self.closed_start_time   = None
        self.eyes_closed         = False
        self.current_ear         = 0.0
        self.smoothed_ear        = 0.0
        self.current_ecr         = 0.0
        self.smoothed_ecr        = 0.0
        self.ecr_smooth_buf.clear()   # flush smoothing buffer so stale ECR can't linger
        blink_rate   = self._compute_blink_rate(now)
        recent_yawns = self._compute_recent_yawns(now, window=120)
        return {
            'ecr': self.current_ecr,
            'ecr_smoothed': self.smoothed_ecr,
            'ecr_threshold': self.ecr_threshold,
            'ear': self.current_ear,
            'ear_smoothed': self.smoothed_ear,
            'ear_threshold': self.adaptive_ear_threshold,
            'mar': self.current_mar,
            'closed_frame_count': self.closed_frame_count,
            'sleep_frame_threshold': self.sleep_frame_threshold,
            'closed_seconds': 0.0,
            'sleep_seconds_threshold': CLOSED_EYES_TRIGGER_SEC,
            'eyes_closed': self.eyes_closed,
            'face_detected': False,
            'total_blinks': self.total_blinks,
            'blink_rate': blink_rate,
            'total_yawns': self.total_yawns,
            'recent_yawns': recent_yawns,
            'is_yawning': False,
            'yawn_duration': 0.0,
            'elapsed_time': now - self.start_time,
            'head_pose': {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0},
        }

    def _compute_adaptive_ear_threshold(self) -> float:
        """
        Estimate an open-eye baseline from recent EAR and derive a conservative
        closed-eye threshold. Clamped to avoid unstable extremes.

        The 90th-percentile of recent EAR history approximates the open-eye
        baseline. We set the closed-eye threshold at 75% of that baseline.
        Clamp range [0.18, 0.24] keeps the threshold in a realistic zone:
          - 0.18 prevents threshold from dropping so low that open eyes are
            misclassified as closed (false alarm prevention).
          - 0.24 prevents threshold from rising so high that light blinks are
            counted as sustained closure.
        """
        if len(self.ear_baseline_history) < 20:
            return self.ear_threshold

        # Use 90th percentile as open-eye EAR baseline
        baseline = float(np.percentile(np.array(self.ear_baseline_history), 90))
        # Threshold = 75% of open-eye baseline
        dynamic = baseline * 0.75
        # Tightened clamp: floor raised to 0.18 to stop open-eye misclassification
        return float(np.clip(dynamic, 0.18, 0.24))

    def _compute_blink_rate(self, now: float) -> float:
        """Compute blinks per minute using a 60-second sliding window."""
        cutoff = now - 60.0
        # Count blinks in the last 60 seconds
        recent = sum(1 for t in self.blink_timestamps if t > cutoff)
        elapsed = min(now - self.start_time, 60.0)
        if elapsed < 5.0:
            # Not enough data yet; extrapolate
            return (recent / max(elapsed, 1.0)) * 60.0
        return recent  # Already per-minute since window is 60s

    def _estimate_head_pose(self, all_landmarks: list) -> dict:
        """
        Estimate 3D head pose using cv2.solvePnP.
        Uses 6 points: Nose tip, Chin, Left/Right Eye left/right corners, Left/Right Mouth corners.
        """
        # Note: all_landmarks contains 468 points.
        # Key landmarks index (MediaPipe Face Mesh):
        # 1: Nose tip
        # 152: Chin
        # 33: Left eye outer corner (subject's right)
        # 263: Right eye outer corner (subject's left)
        # 61: Left mouth corner
        # 291: Right mouth corner
        
        try:
            image_pts = np.array([
                all_landmarks[1],    # Nose tip
                all_landmarks[152],  # Chin
                all_landmarks[263],  # Left eye left corner
                all_landmarks[33],   # Right eye right corner
                all_landmarks[291],  # Left Mouth corner
                all_landmarks[61]    # Right mouth corner
            ], dtype="double")
            
            # Generic 3D model points
            model_pts = np.array([
                (0.0, 0.0, 0.0),             # Nose tip
                (0.0, -330.0, -65.0),        # Chin
                (-225.0, 170.0, -135.0),     # Left eye left corner
                (225.0, 170.0, -135.0),      # Right eye right corner
                (-150.0, -150.0, -125.0),    # Left Mouth corner
                (150.0, -150.0, -125.0)      # Right mouth corner
            ])
            
            focal_length = 640 # Approximate focal length for webcam
            center = (320, 240)
            camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype="double")
            
            dist_coeffs = np.zeros((4,1))
            
            success, rotation_vec, translation_vec = cv2.solvePnP(
                model_pts, image_pts, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )
            
            if not success:
                return {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}
            
            rotation_mat, _ = cv2.Rodrigues(rotation_vec)
            pose_mat = cv2.hconcat((rotation_mat, translation_vec))
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
            
            pitch, yaw, roll = [math.degrees(a) for a in euler_angles.flatten()]
            
            # Normalize to reasonable range
            pitch = np.clip(pitch, -90, 90)
            yaw = np.clip(yaw, -90, 90)
            roll = np.clip(roll, -90, 90)
            
            return {'yaw': float(yaw), 'pitch': float(pitch), 'roll': float(roll)}
        except Exception as e:
            # print(f"Pose error: {e}")
            return {'yaw': 0.0, 'pitch': 0.0, 'roll': 0.0}

    def _compute_recent_yawns(self, now: float, window: float = 120) -> int:
        """Count yawns in the last `window` seconds."""
        cutoff = now - window
        return sum(1 for t in self.yawn_timestamps if t > cutoff)

    def set_threshold(self, threshold: float):
        """Update the ECR threshold (from calibration)."""
        self.ecr_threshold = threshold
        print(f"[FeatureTracker] ECR threshold updated to {threshold:.4f}")

    def reset_yawns(self):
        """Clear yawn history after an alarm has triggered for it."""
        self.total_yawns = 0
        self.yawn_timestamps.clear()
        self.mouth_open_frames = 0
        self.is_yawning = False
        self.continuous_yawn_start = 0.0

    def reset(self):
        """Reset all counters."""
        self.closed_frame_count = 0
        self.total_blinks = 0
        self.blink_timestamps.clear()
        self.mouth_open_frames = 0
        self.total_yawns = 0
        self.yawn_timestamps.clear()
        self.continuous_yawn_start = 0.0
        self.is_yawning = False
        self.ecr_history.clear()
        self.ear_history.clear()
        self.ear_baseline_history.clear()
        self.start_time = time.time()
        self.current_ecr = 0.0
        self.current_ear = 0.0
        self.smoothed_ear = 0.0
        self.adaptive_ear_threshold = self.ear_threshold
        self.current_mar    = 0.0
        self.eyes_closed    = False
        self.closed_start_time = None
        self.smoothed_ecr   = 0.0
        self.ecr_smooth_buf.clear()

    def get_feature_vector(self) -> list:
        """Get current feature vector for LSTM input: [ECR, Blink_Rate, Yawn_Count]."""
        blink_rate = self._compute_blink_rate(time.time())
        recent_yawns = self._compute_recent_yawns(time.time())
        return [self.current_ecr, blink_rate, float(recent_yawns)]
