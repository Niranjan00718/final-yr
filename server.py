import os
import sys
import time
import cv2
import threading

# (Removed gevent monkey patching to allow real threading)
from flask import Flask, Response, jsonify
from flask_socketio import SocketIO
from flask_cors import CORS

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, FPS_TARGET,
    ECR_DEFAULT_THRESHOLD, STATE_ACTIVE, STATE_DROWSY, STATE_SLEEP, CLOSED_EYES_TRIGGER_SEC
)
from modules.camera import CameraThread
from modules.face_detection import FaceDetector
from modules.feature_extraction import FeatureTracker
from modules.night_vision import NightVisionEnhancer
from modules.drowsiness_detector import DrowsinessDetector
from modules.calibration import CalibrationManager
from modules.alert import AlertManager
from modules.distraction_detector import DistractionDetector
from modules.object_detection import ObjectDetector
from modules.fatigue_scorer import FatigueScorer
from modules.identity import DriverIdentityManager
from modules.emergency import EmergencyManager

# Global processing modules
face_detector = FaceDetector()
feature_tracker = FeatureTracker(ecr_threshold=ECR_DEFAULT_THRESHOLD, fps=FPS_TARGET)
night_vision = NightVisionEnhancer()
drowsiness_detector = DrowsinessDetector()
calibration = CalibrationManager()
alert_manager = AlertManager()
distraction_detector = DistractionDetector()
class DummyYOLO:
    is_available = False

object_detector = None # Initialize lazily to avoid locking main thread
fatigue_scorer = FatigueScorer()
identity_manager = DriverIdentityManager()
emergency_manager = EmergencyManager()

import atexit

app = Flask(__name__)
CORS(app)
# Use 'threading' so OpenCV doesn't block the async loop
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

def cleanup_hardware():
    global camera, is_running
    print("[Server] Cleaning up hardware resources...")
    is_running = False
    if camera:
        camera.stop()
    alert_manager.cleanup()

atexit.register(cleanup_hardware)

# Camera state
camera = None
is_running = False
last_frame_encoded = None
fps_tracker = {'count': 0, 'start': time.time(), 'fps': 0.0}
_last_process_time = 0.0          # For frame-rate throttling in process_frame
_PROCESS_INTERVAL = 1.0 / FPS_TARGET  # Target interval between processed frames
last_phone_detected = False       # Persist YOLO state across frames to avoid flicker
last_bboxes = []
phone_memory_frames = 0           # Smoothing buffer to prevent YOLO dropping detections

def get_overlay_color(state, alert_mgr):
    """Fallback color getter if alert_manager needs GUI thread normally"""
    return alert_mgr.get_overlay_color()

def process_frame(frame):
    """Process a single frame and emit metrics via websocket."""
    global last_frame_encoded, is_running, _last_process_time
    global last_phone_detected, last_bboxes, phone_memory_frames

    if not is_running:
        return

    # ── FPS throttle: drop frames that arrive faster than FPS_TARGET ──
    now_gate = time.time()
    if now_gate - _last_process_time < _PROCESS_INTERVAL:
        return
    _last_process_time = now_gate

    # Safe default for distract_res in case no face is detected
    distract_res = {'alert_triggered': False, 'is_distracted': False, 'distraction_duration': 0.0}

    # Track FPS
    fps_tracker['count'] += 1
    now = time.time()
    if now - fps_tracker['start'] >= 1.0:
        fps_tracker['fps'] = fps_tracker['count'] / (now - fps_tracker['start'])
        fps_tracker['count'] = 0
        fps_tracker['start'] = now

    display = frame.copy()
    
    enhanced = night_vision.enhance(frame)
    landmarks = face_detector.detect(enhanced)

    metrics = {}
    state_info = {
        'state': STATE_ACTIVE,
        'rule_state': STATE_ACTIVE,
        'cnn_state': STATE_ACTIVE,
        'lstm_state': STATE_ACTIVE
    }

    if landmarks is not None:
        display = face_detector.draw_landmarks(enhanced, landmarks)
        metrics = feature_tracker.update(landmarks)
        
        if calibration.is_calibrating:
            calibration.feed_ecr(metrics['ecr'])
            
        state_info = drowsiness_detector.update(metrics, landmarks_dict=landmarks, frame=enhanced)
        state = state_info['state']
        
        # YOLO Object detection (run occasionally to save CPU)
        global object_detector
        if object_detector is None:
            # Delay object detector init to avoid blocking startup
            object_detector = DummyYOLO()  # Prevent multiple threads from spawning
            import threading
            def load_yolo():
                global object_detector
                object_detector = ObjectDetector()
            threading.Thread(target=load_yolo).start()
            
        elif object_detector.is_available and (fps_tracker['count'] % 5 == 0):
            # Run YOLO every 5 frames
            yolo_res = object_detector.detect(enhanced)
            if yolo_res['phone_detected']:
                last_phone_detected = True
                last_bboxes = yolo_res['bboxes']
                phone_memory_frames = 30  # Keep detection alive for 30 frames (~1 second) to bridge YOLO misses
            
        # Smooth the detection: only clear if memory expires
        if phone_memory_frames > 0:
            phone_memory_frames -= 1
        else:
            last_phone_detected = False
            last_bboxes = []
            
        phone_detected = last_phone_detected
        bboxes = last_bboxes
            
        # Distraction detection (head pose — tracked separately, does NOT override drowsiness state)
        head_pose = metrics.get('head_pose', {})
        distract_res = distraction_detector.update(head_pose)
        distract_res['phone_detected'] = phone_detected  # Add phone status to distraction payload

        # Final drowsiness state — distraction/mobile does NOT escalate this
        final_state = state

        # Fatigue Score (uses raw drowsiness state, not distraction)
        score = fatigue_scorer.compute_score(metrics, distract_res['distraction_duration'], state)
        metrics['fatigue_score'] = score

        # Final hard safety gate (double-lock):
        #   1. eyes must be continuously closed for ≥ CLOSED_EYES_TRIGGER_SEC (5.5s)
        #   2. a valid face must be detected — no face → no alarm
        face_ok = metrics.get('face_detected', True)
        time_ok = metrics.get('closed_seconds', 0.0) >= CLOSED_EYES_TRIGGER_SEC
        if final_state == STATE_SLEEP and not time_ok:
            final_state = STATE_ACTIVE

        # Alarm policy (Double-Lock & Mute others):
        # - "otherwise it must not give sound" -> Only allow SLEEP and DROWSY to reach audio system.
        # - EXCEPT: "give warning for mobile phone" -> Allow PHONE state
        if final_state in [STATE_SLEEP, STATE_DROWSY]:
            alarm_state = final_state
        elif phone_detected:
            alarm_state = "PHONE"
        else:
            alarm_state = STATE_ACTIVE
        
        alert_manager.update_state(alarm_state)

        # User requirement: If yawns > 5, alarm MUST sound continuously.
        # So we do NOT reset yawns here. They will stay in memory and
        # keep the state in DROWSY, keeping the continuous alarm playing.
        # if alarm_state == STATE_DROWSY:
        #     feature_tracker.reset_yawns()

        # REAL-TIME DEBUG: Very visible in terminal to track the internal timer
        print(f"DEBUG: [Core State: {final_state}] [Current Closure: {metrics.get('closed_seconds', 0.0):.2f}s] [Alarm: {alarm_state}]")

        # Emergency check
        # Trigger help when the alarm is actively sounding (SLEEP or DROWSY) or score is critical.
        if alarm_state in [STATE_SLEEP, STATE_DROWSY] or score >= 95:
            emergency_manager.trigger_emergency_alert(alarm_state or final_state)

        # Draw overlay from alarm state to avoid "alarm-like" visuals for FATIGUE.
        overlay_color = alert_manager.get_overlay_color()
        if overlay_color is not None:
            b, g, r, alpha = overlay_color
            overlay = display.copy()
            overlay[:] = (b, g, r)
            cv2.addWeighted(overlay, alpha, display, 1.0, 0, display)
            h, w = display.shape[:2]
            cv2.rectangle(display, (0,0), (w-1, h-1), (b,g,r), 6)
            
        # Draw Phone bboxes on video
        for (bx1, by1, bx2, by2) in bboxes:
            cv2.rectangle(display, (bx1, by1), (bx2, by2), (0, 0, 255), 2)
            cv2.putText(display, "PHONE DETECTED", (bx1, by1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

        # Draw state label
        font = cv2.FONT_HERSHEY_SIMPLEX
        label = f"{final_state}"
        text_size = cv2.getTextSize(label, font, 0.9, 2)[0]
        text_x = display.shape[1] - text_size[0] - 16
        text_y = 36
        cv2.rectangle(display, (text_x-8, text_y-text_size[1]-8), (text_x+text_size[0]+8, text_y+8), (0,0,0), -1)
        cv2.putText(display, label, (text_x, text_y), font, 0.9, (255,255,255), 2, cv2.LINE_AA)

        # Draw yawn count on frame
        yawn_label = f"Yawns: {int(metrics.get('total_yawns', 0))}"
        cv2.putText(display, yawn_label, (12, 36), font, 0.7, (0, 255, 200), 2, cv2.LINE_AA)
        # Debug line for closure timing stability
        closed_s = metrics.get('closed_seconds', 0.0)
        close_label = (
            f"EAR {metrics.get('ear_smoothed', 0.0):.3f}"
            f" (th {metrics.get('ear_threshold', 0.0):.3f})"
            f" | Closed {closed_s:.1f}s"
        )
        cv2.putText(display, close_label, (12, 64), font, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        # No valid face -> force safe reset for closure logic (prevents false alarms)
        metrics = feature_tracker.handle_no_face()
        alert_manager.update_state(STATE_ACTIVE)

    # Encode frame to JPEG
    ret, jpeg = cv2.imencode('.jpg', display)
    if ret:
        last_frame_encoded = jpeg.tobytes()

    # Emit data to frontend (distraction/phone tracked separately)
    socketio.emit('telemetry', {
        'metrics': metrics,
        'states': state_info,
        'distraction': distract_res,  # includes phone_detected, direction, distraction_duration
        'driver': identity_manager.current_driver,
        'fps': fps_tracker['fps'],
        'models': {
            'cnn': drowsiness_detector.cnn.is_available,
            'lstm': drowsiness_detector.lstm.is_available,
            'yolo': object_detector.is_available if object_detector else False
        }
    })

# Cache blank image to save memory and CPU
BLANK_FRAME = cv2.imencode('.jpg', __import__('numpy').zeros((480, 640, 3), dtype=__import__('numpy').uint8))[1].tobytes()

def frame_generator():
    """Generator for MJPEG stream."""
    global last_frame_encoded, is_running
    while True:
        try:
            if not is_running or last_frame_encoded is None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + BLANK_FRAME + b'\r\n')
                time.sleep(0.1)
                continue
            
            # Send the actual encoded frame
            frame_to_send = last_frame_encoded
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_to_send + b'\r\n')
            
            # Rate limit the generator
            time.sleep(1/FPS_TARGET)
        except Exception:
            time.sleep(0.1)
            continue

@app.route('/video_feed')
def video_feed():
    """Route for the MJPEG video stream."""
    return Response(frame_generator(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start', methods=['POST'])
def start_detection():
    global camera, is_running
    if not is_running:
        feature_tracker.reset()
        drowsiness_detector.reset()
        distraction_detector.reset()
        
        # Trigger Identity scan
        def scan_identity():
            # Simply update UI. Identity is meant to run here
            socketio.emit('telemetry', {'driver': identity_manager.current_driver})
                    
        camera = CameraThread(CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, FPS_TARGET)
        camera.on_frame_ready = process_frame
        camera.start()
        
        # Wait up to 6 seconds for camera to initialize (searching indices takes time)
        timeout = 60
        while timeout > 0:
            if camera.is_running():
                break
            if camera.get_last_error():
                break
            time.sleep(0.1)
            timeout -= 1
            
        if not camera.is_running():
            err = camera.get_last_error() or "Camera failed to start (timeout)"
            camera = None
            is_running = False
            return jsonify({"status": "error", "error": err}), 500
        is_running = True
        
        # small delay to grab frame
        import threading
        threading.Timer(1.0, scan_identity).start()
        
        return jsonify({"status": "started"}), 200
    return jsonify({"status": "already running"}), 200

@app.route('/api/stop', methods=['POST'])
def stop_detection():
    global camera, is_running, last_frame_encoded
    global last_phone_detected, last_bboxes, phone_memory_frames
    if is_running:
        last_phone_detected = False
        last_bboxes = []
        phone_memory_frames = 0
        is_running = False
        if camera:
            camera.stop()
            camera = None
        alert_manager.update_state(STATE_ACTIVE)
        last_frame_encoded = None
        return jsonify({"status": "stopped"}), 200
    return jsonify({"status": "already stopped"}), 200

@app.route('/api/shutdown', methods=['POST'])
def shutdown_server():
    global camera, is_running
    print("[Server] System shutdown requested from UI")
    is_running = False
    if camera:
        camera.stop()
        camera = None
    alert_manager.cleanup()
    
    def kill():
        import time, os
        time.sleep(1)
        os._exit(0)
    import threading
    threading.Thread(target=kill).start()
    return jsonify({"status": "shutting down"}), 200

# Calibration Callbacks
def on_cal_progress(progress):
    socketio.emit('calibration_update', {'type': 'progress', 'value': progress})
def on_cal_phase(text, remain):
    socketio.emit('calibration_update', {'type': 'phase', 'text': text, 'remaining': remain})
def on_cal_completed(threshold):
    feature_tracker.set_threshold(threshold)
    socketio.emit('calibration_update', {'type': 'completed', 'threshold': threshold})
def on_cal_failed(err):
    socketio.emit('calibration_update', {'type': 'failed', 'error': err})

calibration.on_calibration_progress = on_cal_progress
calibration.on_phase_changed = on_cal_phase
calibration.on_calibration_completed = on_cal_completed
calibration.on_calibration_failed = on_cal_failed

@app.route('/api/calibrate', methods=['POST'])
def toggle_calibration():
    if not is_running:
        return jsonify({"error": "Camera must be running to calibrate"}), 400
        
    if calibration.is_calibrating:
        calibration.cancel()
        socketio.emit('calibration_update', {'type': 'cancelled'})
        return jsonify({"status": "cancelled"}), 200
    else:
        calibration.start()
        socketio.emit('calibration_update', {'type': 'started'})
        return jsonify({"status": "started"}), 200

@app.route('/health', methods=['GET'])
def health_check():
    """Health probe — used by frontend to confirm backend is alive."""
    return jsonify({'status': 'ok', 'running': is_running}), 200


@app.route('/api/status', methods=['GET'])
def api_status():
    """Returns current detection state so the UI can restore itself after a page reload."""
    return jsonify({
        'running': is_running,
        'fps': fps_tracker['fps'],
        'models': {
            'cnn': drowsiness_detector.cnn.is_available,
            'lstm': drowsiness_detector.lstm.is_available,
            'yolo': object_detector.is_available if object_detector else False
        }
    }), 200


if __name__ == '__main__':
    print("==================================================")
    print("Backend Server Started on http://localhost:5005")
    print("  /health          -> GET  (liveness probe)")
    print("  /api/status      -> GET  (current detection state)")
    print("  /api/start       -> POST (start camera)")
    print("  /api/stop        -> POST (stop camera)")
    print("  /api/calibrate   -> POST (toggle calibration)")
    print("  /video_feed      -> GET  (MJPEG stream)")
    print("==================================================")
    socketio.run(app, host='0.0.0.0', port=5005, debug=False, allow_unsafe_werkzeug=True)
