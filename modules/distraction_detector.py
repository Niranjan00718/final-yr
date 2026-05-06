"""
distraction_detector.py — Tracks driver attention based on head pose.
Triggers warnings if the driver looks away (left, right, down) for too long.
"""

import time
from config import HEAD_PITCH_THRESH, HEAD_YAW_THRESH, DISTRACTION_TIME_THRESH

class DistractionDetector:
    def __init__(self):
        self.is_distracted = False
        self.distraction_start_time = 0.0
        self.distraction_duration = 0.0
        self.distraction_type = "FORWARD"  # FORWARD, LEFT, RIGHT, DOWN

    def update(self, head_pose: dict) -> dict:
        """
        Evaluate head pose to determine distraction.
        head_pose should contain 'pitch', 'yaw', 'roll' in degrees.
        """
        now = time.time()
        pitch = head_pose.get('pitch', 0.0)
        yaw = head_pose.get('yaw', 0.0)

        # Detect direction
        distracted_now = False
        current_direction = "FORWARD"

        if pitch < -HEAD_PITCH_THRESH:  # Looking down (negative pitch usually down, depending on axes)
            # Actually, depending on the cv2.solvePnP axis, pitch might be positive down.
            # Let's assume absolute magnitude for generic look-away, but we can refine.
            # Usually looking down is pitch > 20 or < -20. We'll use absolute sum for safety.
            pass

        # We trigger distraction if magnitude exceeds threshold
        if abs(yaw) > HEAD_YAW_THRESH:
            distracted_now = True
            current_direction = "RIGHT" if yaw > 0 else "LEFT"
        elif abs(pitch) > HEAD_PITCH_THRESH:
            distracted_now = True
            current_direction = "DOWN" if pitch > 0 else "UP"  # Convention varies

        if distracted_now:
            if not self.is_distracted:
                self.is_distracted = True
                self.distraction_start_time = now
                self.distraction_duration = 0.0
            else:
                self.distraction_duration = now - self.distraction_start_time
            self.distraction_type = current_direction
        else:
            self.is_distracted = False
            self.distraction_start_time = 0.0
            self.distraction_duration = 0.0
            self.distraction_type = "FORWARD"

        # Check if duration exceeds threshold
        alert_triggered = self.distraction_duration >= DISTRACTION_TIME_THRESH

        return {
            'is_distracted': self.is_distracted,
            'distraction_duration': self.distraction_duration,
            'direction': self.distraction_type,
            'alert_triggered': alert_triggered
        }

    def reset(self):
        self.is_distracted = False
        self.distraction_start_time = 0.0
        self.distraction_duration = 0.0
        self.distraction_type = "FORWARD"
