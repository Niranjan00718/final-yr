"""
camera.py — Webcam capture thread using standard Python threading.
Captures frames from the webcam in a background thread and triggers a callback.
"""

import cv2
import time
import threading
import numpy as np

class CameraThread(threading.Thread):
    """Background thread for webcam frame capture."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480,
                 fps: int = 30):
        super().__init__()
        self.daemon = True          # Never block process exit
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self._frame_interval = 1.0 / max(fps, 1)   # Target interval between callbacks
        self._running = False
        self._cap = None
        self._last_error = ""
        self.on_frame_ready = None  # Assign a callback function here

    def run(self):
        """Main capture loop — runs in background thread."""
        candidate_indices = [self.camera_index]
        for i in range(5):
            if i != self.camera_index:
                candidate_indices.append(i)

        self._cap = None
        selected_index = None
        for idx in candidate_indices:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                self._cap = cap
                selected_index = idx
                break
            cap.release()

        if self._cap:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self._cap or not self._cap.isOpened():
            tried = ", ".join(str(i) for i in candidate_indices)
            self._last_error = f"Cannot open camera index(es): {tried}"
            print(f"[CameraThread] ERROR: {self._last_error}")
            return

        self._running = True
        self.camera_index = selected_index if selected_index is not None else self.camera_index
        print(f"[CameraThread] Started — camera {self.camera_index} "
              f"({self.width}x{self.height} @ {self.fps}fps)")

        _last_cb_time = 0.0
        while self._running:
            t0 = time.time()
            ret, frame = self._cap.read()
            if ret:
                # ── Pace callbacks to exactly self.fps ──
                elapsed = time.time() - _last_cb_time
                if elapsed >= self._frame_interval:
                    _last_cb_time = time.time()
                    if self.on_frame_ready:
                        self.on_frame_ready(frame)
            else:
                # Brief sleep to prevent busy-waiting on failure
                time.sleep(0.01)

            # Yield remaining time in the frame slot so CPU isn’t pinned
            remaining = self._frame_interval - (time.time() - t0)
            if remaining > 0:
                time.sleep(remaining)

        self._cleanup()

    def stop(self):
        """Signal the thread to stop."""
        self._running = False
        self.join(timeout=3.0)

    def _cleanup(self):
        """Release camera resources."""
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._cap = None
        print("[CameraThread] Stopped and resources released.")

    def is_running(self) -> bool:
        return self._running

    def get_last_error(self) -> str:
        return self._last_error

    def set_camera(self, index: int):
        """Change camera index (requires restart)."""
        self.camera_index = index
