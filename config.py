"""
config.py — Central configuration for the Driver Drowsiness Detection System.
All thresholds, constants, landmark indices, and model parameters.
"""

# ─── Camera ───────────────────────────────────────────────
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FPS_TARGET = 30                       # Reset back to optimal 30 FPS

# ─── EAR / ECR Thresholds ────────────────────────────────
EAR_DEFAULT_THRESHOLD = 0.25          # Default EAR threshold (overridden by calibration)
ECR_DEFAULT_THRESHOLD = 0.25          # Default ECR threshold (overridden by calibration)
EAR_SMOOTHING_WINDOW = 10             # Moving average window (10 frames = better noise rejection)

# ─── Blink Detection ─────────────────────────────────────
BLINK_CONSEC_FRAMES = 3              # Min consecutive frames for a blink
CLOSED_EYES_DURATION_SEC = 3.5       # Lowered (was 5.5) for easier testing!
CLOSED_EYES_TRIGGER_SEC = 3.5        # Trigger sleep at > 3.5 seconds continuous closure
SLEEP_FRAME_THRESHOLD = int(FPS_TARGET * CLOSED_EYES_TRIGGER_SEC)   # Scale dynamically with FPS
CLOSED_EYES_CONFIRM_SEC = 0.40       # Require 0.4s sustained closure before timer starts (filters blinks ≤0.4s)
FATIGUE_BLINK_RATE = 10              # Blinks/min below this → FATIGUE

# ─── MAR / Yawn Detection ────────────────────────────────
MAR_THRESHOLD = 0.5                  # Mouth aspect ratio threshold for yawn (lowered for better sensitivity)
YAWN_CONSEC_FRAMES = int(FPS_TARGET * 0.33)  # Min frames mouth open to count as yawn (~0.33s)
YAWN_DROWSY_COUNT = 3                # ≥3 yawns in interval → DROWSY

# ─── Calibration ─────────────────────────────────────────
CALIBRATION_DURATION = 30            # Total calibration time (seconds)
CALIBRATION_OPEN_DURATION = 15       # Eyes-open phase (seconds)
CALIBRATION_CLOSE_DURATION = 15      # Eyes-closed phase (seconds)
CALIBRATION_TOP_N = 50               # Top N ECR values for threshold
CALIBRATION_BOTTOM_N = 50            # Bottom N ECR values for threshold

# ─── LSTM Temporal ────────────────────────────────────────
SEQUENCE_LENGTH = 30                 # Number of frames for LSTM input window
SMOOTHING_ALPHA = 0.3                # EMA smoothing factor for predictions

# ─── CNN Model ────────────────────────────────────────────
CNN_INPUT_SIZE = (64, 64)            # Eye/mouth crop size for CNN
CNN_NUM_CLASSES = 3                  # Open, Closed, Yawn
CNN_MODEL_PATH = "models/cnn_model.keras"

# ─── LSTM Model ───────────────────────────────────────────
LSTM_NUM_CLASSES = 4                 # Active, Fatigue, Drowsy, Sleep
LSTM_FEATURE_DIM = 3                 # [ECR, Blink_Rate, Yawn_Count]
LSTM_MODEL_PATH = "models/lstm_model.keras"

# ─── Alert System ────────────────────────────────────────
ALERT_COOLDOWN = 3.0                 # Seconds between repeated alerts
ALARM_MAX_DURATION_SEC = 8.0         # Auto-stop alarm after this many seconds
ALARM_SOUND_PATH = "assets/alarm.wav"

# ─── Night Vision ────────────────────────────────────────
NIGHT_VISION_BRIGHTNESS_THRESHOLD = 60   # Mean brightness below this triggers enhancement
GAMMA_CORRECTION_VALUE = 1.5             # Gamma correction factor
CLAHE_CLIP_LIMIT = 3.0                   # CLAHE clip limit
CLAHE_TILE_SIZE = (8, 8)                 # CLAHE tile grid size

# ─── Drowsiness States ───────────────────────────────────
STATE_ACTIVE = "ACTIVE"
STATE_FATIGUE = "FATIGUE"
STATE_DROWSY = "DROWSY"
STATE_SLEEP = "SLEEP"

STATE_COLORS = {
    STATE_ACTIVE: "#00E676",           # Green
    STATE_FATIGUE: "#FFD600",          # Yellow
    STATE_DROWSY: "#FF6D00",           # Orange
    STATE_SLEEP: "#FF1744",            # Red
}

STATE_SEVERITY = {
    STATE_ACTIVE: 0,
    STATE_FATIGUE: 1,
    STATE_DROWSY: 2,
    STATE_SLEEP: 3,
}

# ─── MediaPipe Face Mesh Landmark Indices ─────────────────
# Right eye (from viewer's perspective, subject's left eye)
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
# Mapping: p1=33, p2=160, p3=158, p4=133, p5=153, p6=144

# Left eye (from viewer's perspective, subject's right eye)
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
# Mapping: p1=362, p2=385, p3=387, p4=263, p5=373, p6=380

# Mouth landmarks for MAR calculation
# Outer lips: horizontal p1(left)=61, p5(right)=291
# Vertical pairs: p3(top)=13, p9(bottom)=14, p4(top-inner)=312, p8(bottom-inner)=317
MOUTH_OUTER_INDICES = [61, 185, 13, 312, 291, 375, 14, 317]
# p1=61 (left), p2=185, p3=13 (top), p4=312, p5=291 (right), p6=375, p7=14 (bottom), p8=317

# For the MAR formula: MAR = (||p3-p9|| + ||p4-p8||) / (2 * ||p1-p5||)
# We use: p1=61(left), p5=291(right), p3=13(top-center), p9=14(bottom-center),
#          p4=312(top-right), p8=317(bottom-right)
MOUTH_TOP_INDICES = [13, 312]         # Top lip points
MOUTH_BOTTOM_INDICES = [14, 317]      # Bottom lip points
MOUTH_LEFT_INDEX = 61                 # Left corner
MOUTH_RIGHT_INDEX = 291               # Right corner

# ─── Distraction & Head Pose ──────────────────────────────
HEAD_PITCH_THRESH = 20.0             # Degree pitch (down) to count as distracted
HEAD_YAW_THRESH = 25.0               # Degree yaw (left/right) to count as distracted
DISTRACTION_TIME_THRESH = 5.0        # Seconds driver is looking away before alert
YAWN_TIME_THRESH = 3.0               # Seconds continuous yawn to trigger alert

# ─── Object Detection (YOLO) ──────────────────────────────
YOLO_MODEL_PATH = "yolov8n.pt"       # Path to YOLOv8 nano model
CONFIDENCE_YOLO = 0.45               # Confidence score threshold for YOLO

# ─── AI Fatigue Score Elements ────────────────────────────
WT_ECR = 40.0
WT_BLINK = 20.0
WT_YAWN = 20.0
WT_DISTRACTION = 20.0

# ─── Email Alert Configuration ────────────────────────────
EMAIL_ENABLED = True
EMAIL_SENDER = "YOUR_GMAIL_HERE"            # Your Gmail address
EMAIL_APP_PASSWORD = "YOUR_APP_PASSWORD"    # 16-character App Password
EMAIL_RECIPIENT = "RECIPIENT_EMAIL_HERE"   # Emergency contact email
EMAIL_SMTP_SERVER = "smtp.gmail.com"
EMAIL_SMTP_PORT = 465
