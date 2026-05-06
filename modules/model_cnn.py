"""
model_cnn.py — CNN architecture for eye/mouth image classification.
Classifies cropped eye/mouth images as: Open, Closed, Yawn.
Loss: Categorical Cross-Entropy  L = -Σ yi·log(ŷi)
"""

import os
import numpy as np
import cv2

from config import CNN_INPUT_SIZE, CNN_NUM_CLASSES, CNN_MODEL_PATH


# Class labels
CNN_LABELS = ['open', 'closed', 'yawn']


def build_cnn_model():
    """
    Build the CNN model architecture.

    Architecture:
        Input: 64×64×1 grayscale
        → Conv2D(32, 3×3) + ReLU + MaxPool(2×2)
        → Conv2D(64, 3×3) + ReLU + MaxPool(2×2)
        → Conv2D(128, 3×3) + ReLU + MaxPool(2×2)
        → Flatten → Dense(256) + ReLU + Dropout(0.5)
        → Dense(3, softmax)

    Returns:
        Compiled Keras model
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        print("[CNN] TensorFlow not available. CNN model disabled.")
        return None

    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(CNN_INPUT_SIZE[0], CNN_INPUT_SIZE[1], 1)),

        # Conv Block 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Conv Block 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Conv Block 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classifier head
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(CNN_NUM_CLASSES, activation='softmax'),
    ], name='drowsiness_cnn')

    # Compile with categorical cross-entropy: L = -Σ yi·log(ŷi)
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    return model


class CNNClassifier:
    """Wrapper for CNN inference on eye/mouth crops."""

    def __init__(self):
        self.model = None
        self._available = False
        self._load_model()

    def _load_model(self):
        """Attempt to load a pre-trained CNN model."""
        if os.path.exists(CNN_MODEL_PATH):
            try:
                from tensorflow import keras
                self.model = keras.models.load_model(CNN_MODEL_PATH)
                self._available = True
                print(f"[CNN] Model loaded from {CNN_MODEL_PATH}")
            except Exception as e:
                print(f"[CNN] Failed to load model: {e}")
                self._available = False
        else:
            print(f"[CNN] No trained model found at {CNN_MODEL_PATH}. "
                  "Using rule-based detection only.")
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess an eye/mouth crop for CNN input.
        - Convert to grayscale
        - Resize to 64×64
        - Normalize to [0, 1]
        - Add batch and channel dimensions
        """
        if image is None or image.size == 0:
            return None

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        resized = cv2.resize(gray, CNN_INPUT_SIZE, interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        # Shape: (1, 64, 64, 1)
        return normalized.reshape(1, CNN_INPUT_SIZE[0], CNN_INPUT_SIZE[1], 1)

    def predict(self, image: np.ndarray) -> dict | None:
        """
        Classify an eye/mouth crop.
        Returns: {'label': str, 'confidence': float, 'probabilities': dict}
        """
        if not self._available or self.model is None:
            return None

        preprocessed = self.preprocess(image)
        if preprocessed is None:
            return None

        try:
            probs = self.model.predict(preprocessed, verbose=0)[0]
            label_idx = np.argmax(probs)
            return {
                'label': CNN_LABELS[label_idx],
                'confidence': float(probs[label_idx]),
                'probabilities': {
                    CNN_LABELS[i]: float(probs[i]) for i in range(len(CNN_LABELS))
                },
            }
        except Exception as e:
            print(f"[CNN] Prediction error: {e}")
            return None
