# 🚗 Driver Drowsiness Detection System

Real-time driver drowsiness detection using a hybrid **CNN + LSTM + Rule-Based** approach with a modern dark-themed PyQt5 dashboard UI.

---

## ✨ Features

- **Real-time webcam monitoring** with face landmark overlay
- **Eye Aspect Ratio (EAR)** and **Eye Characteristic Ratio (ECR)** computation
- **Mouth Aspect Ratio (MAR)** for yawn detection
- **Blink rate tracking** with sliding window analysis
- **Adaptive threshold calibration** (30-second personalization)
- **Night vision enhancement** (CLAHE, gamma correction, Gaussian blur)
- **CNN model** for eye/mouth image classification (Open/Closed/Yawn)
- **LSTM model** for temporal state sequence learning
- **Rule-based safety fallback** (highest priority)
- **Escalating alert system** with audio alarms
- **Real-time ECR chart** with threshold visualization
- **4-state classification**: Active → Fatigue → Drowsy → Sleep

---

## 📋 Requirements

- Python 3.12+
- Webcam
- Windows / macOS / Linux

---

## 🚀 Quick Start

### 1. Create Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python main.py
```

### 4. Use the Dashboard
1. Click **▶ Start** to begin webcam detection
2. Click **🎯 Calibrate** for personalized ECR threshold:
   - Keep eyes **open** for 15 seconds
   - Keep eyes **closed** for 15 seconds
3. Monitor the dashboard:
   - **Video Feed**: Live camera with face landmarks
   - **Status LED**: Green/Yellow/Red state indicator
   - **Metrics**: ECR, EAR, Blink Rate, Yawn Count, MAR, FPS
   - **Chart**: ECR vs Time with threshold line
4. Click **⏹ Stop** to end detection

---

## 🧠 Detection States

| State       | Color  | Trigger                          | Alert          |
|-------------|--------|----------------------------------|----------------|
| **ACTIVE**  | 🟢 Green  | Normal behavior                  | None           |
| **FATIGUE** | 🟡 Yellow | Blink rate < 10/min              | Warning beep   |
| **DROWSY**  | 🟠 Orange | ≥ 4 yawns in recent interval     | Alert sound    |
| **SLEEP**   | 🔴 Red    | Eyes closed > 70 frames (~2.3s)  | Continuous alarm|

---

## 📐 Mathematical Formulas

### Eye Characteristic Ratio (ECR)
```
ECR = (ECR_L + ECR_R) / 2
ECR_eye = (|p2-p5| + |p3-p6|) / (2 × |p1-p4|)
```

### Adaptive Threshold
```
Threshold = (Mean(Top 50 ECR) + Mean(Bottom 50 ECR)) / 2
```

### Mouth Aspect Ratio (MAR)
```
MAR = (||p3-p9|| + ||p4-p8||) / (2 × ||p1-p5||)
```

---

## 🏗️ Architecture

```
main.py
├── modules/
│   ├── camera.py              # QThread webcam capture
│   ├── face_detection.py      # MediaPipe Face Mesh (468 landmarks)
│   ├── feature_extraction.py  # EAR, ECR, MAR, blink/yawn tracking
│   ├── night_vision.py        # CLAHE + gamma + Gaussian blur
│   ├── model_cnn.py           # Conv2D classifier (Open/Closed/Yawn)
│   ├── model_lstm.py          # LSTM temporal classifier
│   ├── drowsiness_detector.py # Hybrid detection engine
│   ├── calibration.py         # Adaptive threshold calibration
│   └── alert.py               # Audio/visual alert system
├── ui/
│   ├── main_window.py         # Dashboard layout
│   ├── video_widget.py        # Video feed display
│   ├── metrics_panel.py       # Metric cards
│   ├── chart_widget.py        # Real-time ECR chart
│   ├── status_indicator.py    # Pulsating LED indicator
│   └── styles.py              # Dark theme stylesheet
├── training/
│   ├── train_cnn.py           # CNN training script
│   └── train_lstm.py          # LSTM training script
└── models/                    # Saved model weights
```

---

## 🎓 Training Models (Optional)

The system works **out-of-the-box** with rule-based detection. To train the ML models:

### Train CNN
```bash
python training/train_cnn.py --data_dir <path_to_dataset>
```
Dataset structure: `open/`, `closed/`, `yawn/` folders with images.

### Train LSTM
```bash
python training/train_lstm.py --synthetic --epochs 50
```
Use `--data_file` for real recorded feature sequences.

---

## ⚡ Performance Targets

| Metric    | Target  |
|-----------|---------|
| Accuracy  | > 90%   |
| FPS       | ≥ 15    |
| Latency   | < 1 sec |

---

## 📄 License

MIT License — Free for educational and research use.
