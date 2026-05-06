"""
alert.py — Audio and visual alert system (Algorithm 8).
Triggers warnings and alarms based on drowsiness state.
"""

import os
import time
import threading
import numpy as np

from config import (
    STATE_ACTIVE, STATE_FATIGUE, STATE_DROWSY, STATE_SLEEP,
    ALERT_COOLDOWN, ALARM_SOUND_PATH, ALARM_MAX_DURATION_SEC,
)


class AlertManager:
    """
    Alert system with escalating severity:
      FATIGUE → Yellow warning + gentle beep (Level 1)
      DROWSY  → Red alert + alarm sound (Level 2)
      SLEEP   → Continuous alarm + full-screen red flash + Voice Alert (Level 3)
      DISTRACTED → Yellow/Orange alert + Voice Alert ("Please focus on the road")
    """

    def __init__(self):
        self._pygame_available = False
        self._mixer_initialized = False
        self._last_alert_time = 0.0
        self._current_state = STATE_ACTIVE
        self._alarm_playing = False
        self._alarm_thread = None
        self._alarm_stop_timer = None

        # TTS stop flag: set this Event before calling _stop_alarm() so that
        # any in-flight _speak() thread sees it and aborts before uttering a word.
        self._tts_stop_event = threading.Event()

        self.engine = None
        self._init_tts()

        # Initialize pygame mixer for audio
        self._init_audio()

        # Generate alarm sound if not present
        if not os.path.exists(ALARM_SOUND_PATH):
            self._generate_alarm_sound()

    def _init_audio(self):
        """Initialize pygame mixer for audio playback."""
        try:
            import pygame
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._pygame_available = True
            self._mixer_initialized = True
            print("[Alert] Audio system initialized (pygame)")
        except Exception as e:
            print(f"[Alert] pygame not available: {e}. Audio alerts disabled.")
            self._pygame_available = False

    def _init_tts(self):
        """Initialize Text-To-Speech engine."""
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            print("[Alert] TTS system initialized (pyttsx3)")
        except Exception as e:
            print(f"[Alert] pyttsx3 not available: {e}. Voice alerts disabled.")
            self.engine = None
            
    def _speak(self, text: str):
        """Speak out text asynchronously.
        Checks _tts_stop_event before starting so that if the alarm is
        cancelled quickly (driver opens eyes) the voice never fires.
        """
        if not self.engine:
            return

        # Capture the current generation of the stop event so the thread
        # can detect a stop that happens after it starts but before speech begins.
        stop_event = self._tts_stop_event

        def run_tts():
            # Bail out immediately if stop was requested before we could start
            if stop_event.is_set():
                return
            try:
                import pythoncom
                pythoncom.CoInitialize()
                local_engine = __import__('pyttsx3').init()
                # Check again — stop may have been set while we were initialising
                if stop_event.is_set():
                    return
                local_engine.say(text)
                local_engine.runAndWait()
            except Exception:
                pass

        t = threading.Thread(target=run_tts, daemon=True)
        t.start()
        
    def _generate_alarm_sound(self):
        """Generate a simple alarm WAV file programmatically."""
        try:
            import wave
            import struct

            os.makedirs(os.path.dirname(ALARM_SOUND_PATH), exist_ok=True)

            sample_rate = 44100
            duration = 1.0  # seconds
            frequency = 880  # Hz (A5 note — urgent tone)

            samples = []
            for i in range(int(sample_rate * duration)):
                t = i / sample_rate
                # Alternating frequency for urgency effect
                freq = frequency if (t * 4) % 2 < 1 else frequency * 1.5
                sample = int(32767 * 0.7 * np.sin(2 * np.pi * freq * t))
                # Apply fade in/out
                envelope = min(t * 20, 1.0) * min((duration - t) * 20, 1.0)
                sample = int(sample * envelope)
                samples.append(sample)

            with wave.open(ALARM_SOUND_PATH, 'w') as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(sample_rate)
                wav.writeframes(struct.pack(f'<{len(samples)}h', *samples))

            print(f"[Alert] Generated alarm sound: {ALARM_SOUND_PATH}")
        except Exception as e:
            print(f"[Alert] Failed to generate alarm: {e}")

    def update_state(self, state: str):
        """
        Update the alert based on current drowsiness state.
        Called every frame from process_frame().

        Fast-stop guarantee:
          When state == ACTIVE (eyes open), _stop_alarm() is called unconditionally
          every frame. This means the siren stops within 1 frame of the ECR
          smoothing buffer confirming eyes are open (~3 frames = 0.1s at 30fps).

        Alert logic:
          SLEEP      → Continuous siren + voice ("Wake up!") — ONLY state with loud alarm
          DROWSY     → Voice warning only
          FATIGUE    → Voice warning only
          DISTRACTED → Visual only
          ACTIVE     → Stop all alerts immediately
        """
        prev_state = self._current_state
        self._current_state = state

        now = time.time()

        if state == STATE_ACTIVE:
            # ── Fast stop: signal TTS to abort, then kill siren ──
            # Setting the stop event before _stop_alarm() means any TTS thread
            # that is still starting up will see the flag and exit without speaking.
            self._tts_stop_event.set()
            self._stop_alarm()
            return

        # Cooldown check — prevent alert spam
        if now - self._last_alert_time < ALERT_COOLDOWN and prev_state == state:
            return

        if state == STATE_FATIGUE:
            # User requirement: NO sound for fatigue
            self._last_alert_time = now

        elif state == STATE_DROWSY:
            # User requirement: if yawns > 5, alarm MUST make sound continuously. 
            self._tts_stop_event.clear()
            self._speak("Warning! Excessive yawning.")
            self._play_continuous_alarm()
            self._last_alert_time = now

        elif state == STATE_SLEEP:
            # ONLY state that triggers the loud continuous siren
            self._tts_stop_event.clear()
            self._speak("Wake up! Driver sleeping!")
            self._play_continuous_alarm()
            self._last_alert_time = now

        elif state == "PHONE":
            # Direct audio warning for phone detection
            self._tts_stop_event.clear()
            self._play_tone(frequency=800, duration=0.5)
            self._speak("Please put down your mobile phone. Eyes on the road.")
            self._last_alert_time = now

        elif state == "DISTRACTED":
            # User requirement: NO sound
            self._last_alert_time = now


    def _play_warning(self):
        """Play a gentle warning beep for FATIGUE state."""
        if not self._pygame_available:
            return
        self._stop_alarm()
        self._play_tone(frequency=440, duration=0.3)

    def _play_alert(self):
        """Play an alert sound for DROWSY state."""
        if not self._pygame_available:
            return
        self._stop_alarm()
        try:
            import pygame
            if os.path.exists(ALARM_SOUND_PATH):
                pygame.mixer.music.load(ALARM_SOUND_PATH)
                pygame.mixer.music.play(1)
        except Exception as e:
            print(f"[Alert] Playback error: {e}")

    def _play_continuous_alarm(self):
        """Play continuous alarm for SLEEP state."""
        if not self._pygame_available:
            return
        try:
            import pygame
            if os.path.exists(ALARM_SOUND_PATH):
                pygame.mixer.music.load(ALARM_SOUND_PATH)
                pygame.mixer.music.play(-1)  # Loop indefinitely
                self._alarm_playing = True
                self._schedule_alarm_auto_stop()
        except Exception as e:
            print(f"[Alert] Continuous alarm error: {e}")

    def _schedule_alarm_auto_stop(self):
        """Ensure alarm goes silent after a fixed timeout."""
        if self._alarm_stop_timer is not None:
            try:
                self._alarm_stop_timer.cancel()
            except Exception:
                pass
        self._alarm_stop_timer = threading.Timer(ALARM_MAX_DURATION_SEC, self._stop_alarm)
        self._alarm_stop_timer.daemon = True
        self._alarm_stop_timer.start()

    def _play_tone(self, frequency: float = 440, duration: float = 0.3):
        """Generate and play a simple tone."""
        try:
            import pygame
            sample_rate = 44100
            n_samples = int(sample_rate * duration)

            buf = np.zeros(n_samples, dtype=np.int16)
            for i in range(n_samples):
                t = i / sample_rate
                envelope = min(t * 50, 1.0) * min((duration - t) * 50, 1.0)
                buf[i] = int(32767 * 0.5 * envelope * np.sin(2 * np.pi * frequency * t))

            sound = pygame.sndarray.make_sound(buf)
            sound.play()
        except Exception as e:
            print(f"[Alert] Tone error: {e}")

    def _stop_alarm(self):
        """
        Stop the siren immediately.
        Called every frame when state == ACTIVE so this MUST be fast and
        unconditional — do NOT gate on _alarm_playing or any other flag.
        """
        # Cancel the auto-stop timer (harmless if already None)
        if self._alarm_stop_timer is not None:
            try:
                self._alarm_stop_timer.cancel()
            except Exception:
                pass
            self._alarm_stop_timer = None
        # Always call music.stop() — this is instant and idempotent
        if self._pygame_available:
            try:
                import pygame
                pygame.mixer.music.stop()
            except Exception:
                pass
        self._alarm_playing = False

    def get_overlay_color(self) -> tuple | None:
        """
        Get the overlay color for the current state.
        Returns (B, G, R, alpha) tuple or None for ACTIVE.
        """
        if self._current_state == STATE_FATIGUE:
            return (0, 215, 255, 0.15)           # Yellow overlay
        elif self._current_state == STATE_DROWSY:
            return (0, 100, 255, 0.2)             # Orange overlay
        elif self._current_state == "DISTRACTED":
            return (0, 150, 255, 0.2)             # Orange/Yellow overlay
        elif self._current_state == STATE_SLEEP:
            # Flashing red
            flash = abs(np.sin(time.time() * 4))  # Pulsing effect
            return (0, 0, 255, 0.3 * flash)       # Red overlay
        return None

    def cleanup(self):
        """Release audio resources."""
        self._stop_alarm()
        if self._pygame_available:
            try:
                import pygame
                pygame.mixer.quit()
            except Exception:
                pass
