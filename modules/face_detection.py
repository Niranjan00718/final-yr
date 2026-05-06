"""
face_detection.py — Face detection and landmark extraction using MediaPipe Face Mesh.
Extracts 468 facial landmarks and maps them to eye/mouth regions.
"""

import cv2
import numpy as np
import mediapipe as mp

from config import (
    LEFT_EYE_INDICES, RIGHT_EYE_INDICES,
    MOUTH_TOP_INDICES, MOUTH_BOTTOM_INDICES,
    MOUTH_LEFT_INDEX, MOUTH_RIGHT_INDEX,
    MOUTH_OUTER_INDICES
)


class FaceDetector:
    """MediaPipe Face Mesh wrapper for facial landmark detection."""

    def __init__(self, max_faces: int = 1, min_detection_conf: float = 0.5,
                 min_tracking_conf: float = 0.5):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=min_detection_conf,
            min_tracking_confidence=min_tracking_conf,
        )

    def detect(self, frame: np.ndarray) -> dict | None:
        """
        Detect face and extract landmarks from a BGR frame.

        Returns:
            dict with keys: 'left_eye', 'right_eye', 'mouth', 'mouth_top',
            'mouth_bottom', 'mouth_left', 'mouth_right', 'all_landmarks',
            'face_bbox', 'left_eye_region', 'right_eye_region', 'mouth_region'
            or None if no face detected.
        """
        h, w = frame.shape[:2]

        # MediaPipe requires RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if not results.multi_face_landmarks:
            return None

        face_landmarks = results.multi_face_landmarks[0]

        # Convert all landmarks to pixel coordinates
        all_landmarks = []
        for lm in face_landmarks.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            all_landmarks.append((x, y))

        # Extract eye landmarks (6 points each)
        left_eye = [all_landmarks[i] for i in LEFT_EYE_INDICES]
        right_eye = [all_landmarks[i] for i in RIGHT_EYE_INDICES]

        # Extract mouth landmarks
        mouth_top = [all_landmarks[i] for i in MOUTH_TOP_INDICES]
        mouth_bottom = [all_landmarks[i] for i in MOUTH_BOTTOM_INDICES]
        mouth_left = all_landmarks[MOUTH_LEFT_INDEX]
        mouth_right = all_landmarks[MOUTH_RIGHT_INDEX]
        mouth_outer = [all_landmarks[i] for i in MOUTH_OUTER_INDICES]

        # Compute bounding boxes for eye/mouth regions (for CNN crops)
        left_eye_region = self._get_region_bbox(left_eye, w, h, padding=10)
        right_eye_region = self._get_region_bbox(right_eye, w, h, padding=10)
        mouth_region = self._get_region_bbox(mouth_outer, w, h, padding=10)

        # Compute face bounding box
        xs = [lm[0] for lm in all_landmarks]
        ys = [lm[1] for lm in all_landmarks]
        face_bbox = (min(xs), min(ys), max(xs), max(ys))

        return {
            'left_eye': left_eye,
            'right_eye': right_eye,
            'mouth_top': mouth_top,
            'mouth_bottom': mouth_bottom,
            'mouth_left': mouth_left,
            'mouth_right': mouth_right,
            'mouth_outer': mouth_outer,
            'all_landmarks': all_landmarks,
            'face_bbox': face_bbox,
            'left_eye_region': left_eye_region,
            'right_eye_region': right_eye_region,
            'mouth_region': mouth_region,
            'raw_landmarks': face_landmarks,
        }

    def _get_region_bbox(self, points: list, img_w: int, img_h: int,
                         padding: int = 5) -> tuple:
        """Get bounding box (x1, y1, x2, y2) for a set of landmark points."""
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1 = max(0, min(xs) - padding)
        y1 = max(0, min(ys) - padding)
        x2 = min(img_w, max(xs) + padding)
        y2 = min(img_h, max(ys) + padding)
        return (x1, y1, x2, y2)

    def draw_landmarks(self, frame: np.ndarray, landmarks_dict: dict) -> np.ndarray:
        """Draw eye and mouth landmarks on the frame."""
        overlay = frame.copy()

        # Draw eye points
        for eye_points in [landmarks_dict['left_eye'], landmarks_dict['right_eye']]:
            pts = np.array(eye_points, dtype=np.int32)
            cv2.polylines(overlay, [pts], True, (0, 255, 128), 1, cv2.LINE_AA)
            for pt in eye_points:
                cv2.circle(overlay, pt, 2, (0, 255, 255), -1, cv2.LINE_AA)

        # Draw mouth points
        mouth_pts = np.array(landmarks_dict['mouth_outer'], dtype=np.int32)
        cv2.polylines(overlay, [mouth_pts], True, (255, 128, 0), 1, cv2.LINE_AA)
        for pt in landmarks_dict['mouth_outer']:
            cv2.circle(overlay, pt, 2, (255, 200, 0), -1, cv2.LINE_AA)

        return overlay

    def crop_region(self, frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
        """Crop a region from the frame given a bounding box."""
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2].copy()

    def close(self):
        """Release MediaPipe resources."""
        self.face_mesh.close()
