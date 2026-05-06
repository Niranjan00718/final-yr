"""
model_lstm.py — LSTM architecture for temporal drowsiness state classification.
Input: Sequence of [ECR, Blink_Rate, Yawn_Count] over N frames.
Output: State classification — Active, Fatigue, Drowsy, Sleep.
"""

import os
import numpy as np
from collections import deque

from config import (
    SEQUENCE_LENGTH, LSTM_FEATURE_DIM, LSTM_NUM_CLASSES,
    LSTM_MODEL_PATH, SMOOTHING_ALPHA,
)

# State labels
LSTM_LABELS = ['active', 'fatigue', 'drowsy', 'sleep']


def build_lstm_model():
    """
    Build the LSTM model architecture.

    Architecture:
        Input: (SEQUENCE_LENGTH, 3) — [ECR, Blink_Rate, Yawn_Count]
        → LSTM(64, return_sequences=True)
        → LSTM(32)
        → Dense(64) + ReLU + Dropout(0.3)
        → Dense(4, softmax) — [Active, Fatigue, Drowsy, Sleep]

    Returns:
        Compiled Keras model
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        print("[LSTM] TensorFlow not available. LSTM model disabled.")
        return None

    model = keras.Sequential([
        layers.Input(shape=(SEQUENCE_LENGTH, LSTM_FEATURE_DIM)),

        # LSTM layers
        layers.LSTM(64, return_sequences=True),
        layers.LSTM(32),

        # Classifier head
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(LSTM_NUM_CLASSES, activation='softmax'),
    ], name='drowsiness_lstm')

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    return model


class LSTMClassifier:
    """Wrapper for LSTM temporal state classification."""

    def __init__(self):
        self.model = None
        self._available = False
        self._sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
        self._smoothed_probs = np.array([1.0, 0.0, 0.0, 0.0])  # Start as Active
        self._load_model()

    def _load_model(self):
        """Attempt to load a pre-trained LSTM model."""
        if os.path.exists(LSTM_MODEL_PATH):
            try:
                from tensorflow import keras
                self.model = keras.models.load_model(LSTM_MODEL_PATH)
                self._available = True
                print(f"[LSTM] Model loaded from {LSTM_MODEL_PATH}")
            except Exception as e:
                print(f"[LSTM] Failed to load model: {e}")
                self._available = False
        else:
            print(f"[LSTM] No trained model found at {LSTM_MODEL_PATH}. "
                  "Using rule-based detection only.")
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def add_features(self, feature_vector: list):
        """
        Add a feature vector [ECR, Blink_Rate, Yawn_Count] to the sequence buffer.
        """
        self._sequence_buffer.append(feature_vector)

    def predict(self) -> dict | None:
        """
        Predict the current driver state from the temporal sequence.
        Requires at least SEQUENCE_LENGTH frames in the buffer.

        Returns: {'label': str, 'confidence': float, 'probabilities': dict}
        """
        if not self._available or self.model is None:
            return None

        if len(self._sequence_buffer) < SEQUENCE_LENGTH:
            return None

        try:
            # Shape: (1, SEQUENCE_LENGTH, LSTM_FEATURE_DIM)
            sequence = np.array(list(self._sequence_buffer), dtype=np.float32)
            sequence = sequence.reshape(1, SEQUENCE_LENGTH, LSTM_FEATURE_DIM)

            probs = self.model.predict(sequence, verbose=0)[0]

            # Exponential moving average smoothing
            self._smoothed_probs = (
                SMOOTHING_ALPHA * probs + (1 - SMOOTHING_ALPHA) * self._smoothed_probs
            )

            label_idx = np.argmax(self._smoothed_probs)
            return {
                'label': LSTM_LABELS[label_idx],
                'confidence': float(self._smoothed_probs[label_idx]),
                'probabilities': {
                    LSTM_LABELS[i]: float(self._smoothed_probs[i])
                    for i in range(len(LSTM_LABELS))
                },
            }
        except Exception as e:
            print(f"[LSTM] Prediction error: {e}")
            return None

    def reset(self):
        """Clear sequence buffer and reset smoothed predictions."""
        self._sequence_buffer.clear()
        self._smoothed_probs = np.array([1.0, 0.0, 0.0, 0.0])
