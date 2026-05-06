"""
night_vision.py — Low-light enhancement using CLAHE, Gamma Correction, Gaussian Blur.
Auto-detects low-light conditions and enhances frames for better landmark detection.
"""

import cv2
import numpy as np

from config import (
    NIGHT_VISION_BRIGHTNESS_THRESHOLD,
    GAMMA_CORRECTION_VALUE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_SIZE,
)


class NightVisionEnhancer:
    """Enhances frames captured in low-light conditions."""

    def __init__(self):
        self._clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_SIZE,
        )
        self._gamma = GAMMA_CORRECTION_VALUE
        self._auto_mode = True
        self._enabled = False

        # Build gamma lookup table
        self._gamma_table = self._build_gamma_table(self._gamma)

    def _build_gamma_table(self, gamma: float) -> np.ndarray:
        """Pre-compute gamma correction lookup table."""
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in range(256)
        ]).astype("uint8")
        return table

    def is_low_light(self, frame: np.ndarray) -> bool:
        """Check if frame is in low-light conditions based on mean brightness."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        return mean_brightness < NIGHT_VISION_BRIGHTNESS_THRESHOLD

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply full night vision enhancement pipeline:
        1. Histogram Equalization (CLAHE)
        2. Gamma Correction
        3. Gaussian Blur (noise reduction)
        """
        if self._auto_mode and not self.is_low_light(frame):
            return frame

        if not self._auto_mode and not self._enabled:
            return frame

        enhanced = frame.copy()

        # Step 1: CLAHE — Contrast Limited Adaptive Histogram Equalization
        # Convert to LAB color space, equalize L channel
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_channel = self._clahe.apply(l_channel)
        lab = cv2.merge([l_channel, a_channel, b_channel])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # Step 2: Gamma Correction
        enhanced = cv2.LUT(enhanced, self._gamma_table)

        # Step 3: Gaussian Blur — reduce noise (light blur, kernel=3)
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

        return enhanced

    def set_auto_mode(self, enabled: bool):
        """Enable/disable auto-detection of low-light conditions."""
        self._auto_mode = enabled

    def set_enabled(self, enabled: bool):
        """Manually enable/disable night vision (when auto is off)."""
        self._enabled = enabled

    def set_gamma(self, gamma: float):
        """Update gamma correction value."""
        self._gamma = gamma
        self._gamma_table = self._build_gamma_table(gamma)
