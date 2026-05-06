"""
object_detection.py — Uses YOLOv8 to detect mobile phones to complement distraction metrics.
"""

import cv2
from config import YOLO_MODEL_PATH, CONFIDENCE_YOLO

class ObjectDetector:
    def __init__(self):
        self.is_available = False
        self.model = None
        self._init_model()

    def _init_model(self):
        try:
            from ultralytics import YOLO
            # Load nano model (will download automatically if not present)
            self.model = YOLO(YOLO_MODEL_PATH)
            self.is_available = True
            print(f"[ObjectDetection] YOLOv8 model loaded: {YOLO_MODEL_PATH}")
        except Exception as e:
            print(f"[ObjectDetection] Failed to load YOLO: {e}")
            self.is_available = False

    def detect(self, frame) -> dict:
        """
        Detect objects in frame.
        We specifically look for 'cell phone'.
        """
        if not self.is_available or frame is None:
            return {'phone_detected': False, 'bboxes': []}

        # For performance, could resize or crop frame to lower half
        # However, ultralytics YOLO resizes internally (default imgsz=640)
        
        # We use predict with verbose=False to prevent terminal spam
        results = self.model.predict(source=frame, conf=CONFIDENCE_YOLO, classes=[67], verbose=False)
        
        phone_detected = False
        bboxes = []
        
        if len(results) > 0:
            for box in results[0].boxes:
                # Class 67 in COCO dataset is 'cell phone'
                if int(box.cls[0]) == 67:
                    phone_detected = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    bboxes.append((x1, y1, x2, y2))

        return {
            'phone_detected': phone_detected,
            'bboxes': bboxes
        }
