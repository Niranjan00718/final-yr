"""
calibration.py — Adaptive threshold calibration (Algorithm 3).
Collects ECR values during eyes-open and eyes-closed phases,
then computes an optimal threshold.
"""

import time
import numpy as np
from collections import deque


class CalibrationManager:
    """
    Manages the 30-second calibration process:
    - Phase 1 (15s): Eyes OPEN — collect high ECR values
    - Phase 2 (15s): Eyes CLOSED — collect low ECR values
    - Compute adaptive threshold from top 50 and bottom 50 values
    """

    def __init__(self, duration_open: float = 15.0, duration_close: float = 15.0,
                 top_n: int = 50, bottom_n: int = 50):
        self.duration_open = duration_open
        self.duration_close = duration_close
        self.top_n = top_n
        self.bottom_n = bottom_n

        self._is_calibrating = False
        self._phase = None  # 'open' or 'closed'
        self._start_time = 0.0
        self._phase_start_time = 0.0
        self._ecr_values = []
        self._threshold = None
        
        # Callbacks
        self.on_calibration_started = None
        self.on_phase_changed = None
        self.on_calibration_progress = None
        self.on_calibration_completed = None
        self.on_calibration_failed = None

    @property
    def is_calibrating(self) -> bool:
        return self._is_calibrating

    @property
    def current_phase(self) -> str | None:
        return self._phase

    @property
    def threshold(self) -> float | None:
        return self._threshold

    def start(self):
        """Begin the calibration process."""
        self._is_calibrating = True
        self._phase = 'open'
        self._start_time = time.time()
        self._phase_start_time = time.time()
        self._ecr_values = []
        if self.on_calibration_started:
            self.on_calibration_started()
        if self.on_phase_changed:
            self.on_phase_changed("EYES OPEN — Look forward naturally", self.duration_open)

    def feed_ecr(self, ecr_value: float):
        """Feed an ECR value from the current frame during calibration."""
        if not self._is_calibrating:
            return

        now = time.time()
        elapsed_total = now - self._start_time
        elapsed_phase = now - self._phase_start_time

        # Store value
        self._ecr_values.append(ecr_value)

        # Compute progress
        total_duration = self.duration_open + self.duration_close
        progress = min(elapsed_total / total_duration, 1.0)
        if self.on_calibration_progress:
            self.on_calibration_progress(progress)

        # Check phase transitions
        if self._phase == 'open' and elapsed_phase >= self.duration_open:
            # Transition to closed phase
            self._phase = 'closed'
            self._phase_start_time = now
            remaining = self.duration_close
            if self.on_phase_changed:
                self.on_phase_changed("EYES CLOSED — Close your eyes gently", remaining)

        elif self._phase == 'closed' and elapsed_phase >= self.duration_close:
            # Calibration complete
            self._compute_threshold()
            return

        # Emit remaining time
        if self._phase == 'open':
            remaining = max(0, self.duration_open - elapsed_phase)
            if self.on_phase_changed:
                self.on_phase_changed("EYES OPEN — Look forward naturally", remaining)
        else:
            remaining = max(0, self.duration_close - elapsed_phase)
            if self.on_phase_changed:
                self.on_phase_changed("EYES CLOSED — Close your eyes gently", remaining)

    def _compute_threshold(self):
        """
        Algorithm 3: Adaptive Threshold Computation.
        Threshold = (Mean of Top 50 ECR + Mean of Bottom 50 ECR) / 2
        """
        if len(self._ecr_values) < (self.top_n + self.bottom_n):
            self._is_calibrating = False
            self._phase = None
            if self.on_calibration_failed:
                self.on_calibration_failed(
                    f"Not enough data: got {len(self._ecr_values)} values, "
                    f"need at least {self.top_n + self.bottom_n}"
                )
            return

        sorted_values = sorted(self._ecr_values)

        # Bottom N values (eyes closed — low ECR)
        bottom_values = sorted_values[:self.bottom_n]
        # Top N values (eyes open — high ECR)
        top_values = sorted_values[-self.top_n:]

        mean_top = np.mean(top_values)
        mean_bottom = np.mean(bottom_values)
        self._threshold = (mean_top + mean_bottom) / 2.0

        self._is_calibrating = False
        self._phase = None

        print(f"[Calibration] Completed:")
        print(f"  Mean Top {self.top_n}: {mean_top:.4f}")
        print(f"  Mean Bottom {self.bottom_n}: {mean_bottom:.4f}")
        print(f"  Threshold: {self._threshold:.4f}")
        print(f"  Total samples: {len(self._ecr_values)}")

        if self.on_calibration_completed:
            self.on_calibration_completed(self._threshold)

    def cancel(self):
        """Cancel ongoing calibration."""
        self._is_calibrating = False
        self._phase = None
        self._ecr_values = []
