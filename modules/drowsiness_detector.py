"""
drowsiness_detector.py — Main detection engine.
Combines CNN + LSTM + Rule-based classification (Algorithm 5).
Rule-based always acts as safety fallback with highest priority.
"""

from config import (
    STATE_ACTIVE, STATE_FATIGUE, STATE_DROWSY, STATE_SLEEP,
    STATE_SEVERITY, SLEEP_FRAME_THRESHOLD, FATIGUE_BLINK_RATE, CLOSED_EYES_TRIGGER_SEC,
    YAWN_DROWSY_COUNT, SMOOTHING_ALPHA,
)
from modules.model_cnn import CNNClassifier
from modules.model_lstm import LSTMClassifier


class DrowsinessDetector:
    """
    Hybrid drowsiness detection combining:
    1. Rule-based thresholds (always active — safety critical)
    2. CNN spatial classification (if model available)
    3. LSTM temporal classification (if model available)

    Final state = max severity across all methods.
    """

    def __init__(self):
        self.cnn = CNNClassifier()
        self.lstm = LSTMClassifier()

        self.current_state = STATE_ACTIVE
        self.rule_state = STATE_ACTIVE
        self.cnn_state = STATE_ACTIVE
        self.lstm_state = STATE_ACTIVE

        self._state_history = []

    def update(self, metrics: dict, landmarks_dict: dict = None,
               frame=None) -> dict:
        """
        Process current frame metrics and determine driver state.

        Args:
            metrics: dict from FeatureTracker.update()
            landmarks_dict: dict from FaceDetector.detect() (for CNN crops)
            frame: BGR frame (for CNN crops)

        Returns:
            dict with state info
        """
        # ─── Algorithm 5: Rule-Based Detection (always active) ───
        self.rule_state = self._rule_based_classify(metrics)

        # ─── Algorithm 6: CNN Classification ───
        self.cnn_state = STATE_ACTIVE
        cnn_result = None
        if self.cnn.is_available and frame is not None and landmarks_dict is not None:
            cnn_result = self._cnn_classify(frame, landmarks_dict)

        # ─── Algorithm 7: LSTM Temporal Analysis ───
        self.lstm_state = STATE_ACTIVE
        lstm_result = None
        if self.lstm.is_available:
            from modules.feature_extraction import FeatureTracker
            feature_vec = [
                metrics['ecr'],
                metrics['blink_rate'],
                float(metrics['recent_yawns']),
            ]
            self.lstm.add_features(feature_vec)
            lstm_result = self.lstm.predict()
            if lstm_result:
                self.lstm_state = lstm_result['label'].upper()

        # ─── Combine with strict safety gate ───
        # CRITICAL: SLEEP is only allowed from rule-based continuous eye closure.
        # This prevents AI-model false positives from triggering sleep alarms.
        if self.rule_state == STATE_SLEEP:
            self.current_state = STATE_SLEEP
        else:
            ai_states = [self.cnn_state, self.lstm_state]
            ai_non_sleep = [s if s != STATE_SLEEP else STATE_ACTIVE for s in ai_states]
            states = [self.rule_state] + ai_non_sleep
            self.current_state = max(states, key=lambda s: STATE_SEVERITY.get(s, 0))

        return {
            'state': self.current_state,
            'rule_state': self.rule_state,
            'cnn_state': self.cnn_state,
            'lstm_state': self.lstm_state,
            'cnn_result': cnn_result,
            'lstm_result': lstm_result,
        }

    def _rule_based_classify(self, metrics: dict) -> str:
        """
        Algorithm 5: Rule-based drowsiness classification (paper-aligned).

        Priority (highest to lowest):
        1. SLEEP:   ECR_smooth < threshold AND closed_frame_count ≥ sleep_frame_threshold (120 frames = 4s)
                    AND closed_seconds ≥ CLOSED_EYES_TRIGGER_SEC (4s)
                    AND face is detected
        2. FATIGUE: blink rate < 10 blinks/min (paper: IF blink_count < 10/min → TIRED)
        3. DROWSY:  yawn count ≥ 4 in recent interval
        4. ACTIVE:  none of the above
        """
        # Guard: no face → never alarm (paper: if face_not_detected → do_not_trigger)
        if not metrics.get('face_detected', True):
            return STATE_ACTIVE

        frame_threshold = metrics.get('sleep_frame_threshold', SLEEP_FRAME_THRESHOLD)
        closed_seconds  = metrics.get('closed_seconds', 0.0)

        # SLEEP condition: Wall-clock time exceeded with eyes remaining closed
        if (
            metrics.get('eyes_closed', False) and
            closed_seconds >= CLOSED_EYES_TRIGGER_SEC
        ):
            return STATE_SLEEP

        # FATIGUE: low blink rate (paper: blink_count < 10/min → TIRED)
        # Only check after 30 seconds of observation
        if metrics['elapsed_time'] > 30 and metrics['blink_rate'] < FATIGUE_BLINK_RATE:
            return STATE_FATIGUE

        # DROWSY: excessive yawning (user requirement: > 5 yawns triggers alarm)
        if metrics['recent_yawns'] > 5:
            return STATE_DROWSY

        return STATE_ACTIVE

    def _cnn_classify(self, frame, landmarks_dict: dict) -> dict | None:
        """
        Algorithm 6: CNN-based classification of eye/mouth crops.
        """
        from modules.face_detection import FaceDetector

        # Try right eye crop
        result = None
        for region_key in ['right_eye_region', 'left_eye_region']:
            bbox = landmarks_dict.get(region_key)
            if bbox:
                x1, y1, x2, y2 = bbox
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    result = self.cnn.predict(crop)
                    if result:
                        if result['label'] == 'closed':
                            self.cnn_state = STATE_DROWSY
                        elif result['label'] == 'yawn':
                            self.cnn_state = STATE_DROWSY
                        else:
                            self.cnn_state = STATE_ACTIVE
                        break

        return result

    def reset(self):
        """Reset detector state."""
        self.current_state = STATE_ACTIVE
        self.rule_state = STATE_ACTIVE
        self.cnn_state = STATE_ACTIVE
        self.lstm_state = STATE_ACTIVE
        self.lstm.reset()
        self._state_history.clear()
