"""
emergency.py — Mock integrations for SMS and GPS notifications.
"""

import time
import requests
import smtplib
import ssl
from email.message import EmailMessage
from config import (
    EMAIL_ENABLED, EMAIL_SENDER, EMAIL_APP_PASSWORD, 
    EMAIL_RECIPIENT, EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT
)

class EmergencyManager:
    def __init__(self):
        self.last_sms_time = 0.0

    def _get_real_location(self):
        """Fetch laptop's current Latitude and Longitude using IP Geolocation."""
        try:
            # Using ipapi.co which is reliable and requires no API key for basic usage
            response = requests.get('https://ipapi.co/json/', timeout=5)
            if response.status_code == 200:
                data = response.json()
                lat = data.get('latitude')
                lon = data.get('longitude')
                city = data.get('city')
                region = data.get('region')
                return f"Lat {lat}, Lon {lon} ({city}, {region})"
        except Exception as e:
            print(f"[Emergency] Location fetch error: {e}")
            
        # Fallback if network fails
        return "Location Unavailable (Network Error)"

    def _send_email_notification(self, state: str, location: str):
        """Send an automated alert email to the emergency contact."""
        if not EMAIL_ENABLED or not EMAIL_SENDER or "YOUR" in EMAIL_SENDER:
            return

        print(f"[Emergency] Attempting to send alert email to {EMAIL_RECIPIENT}...")
        
        msg = EmailMessage()
        msg['Subject'] = f"🚨 ALERT: Driver Emergency Detected ({state})"
        msg['From'] = EMAIL_SENDER
        msg['To'] = EMAIL_RECIPIENT
        
        email_content = (
            f"URGENT ALERT: Driver Drowsiness System has detected an emergency.\n\n"
            f"Event Mode: {state}\n"
            f"Current Location: {location}\n"
            f"Time: {time.ctime()}\n\n"
            f"Action Required: Please attempt to call the driver immediately."
        )
        msg.set_content(email_content)

        try:
            # Create a secure SSL context and send the email
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT, context=context) as server:
                server.login(EMAIL_SENDER, EMAIL_APP_PASSWORD)
                server.send_message(msg)
            print(f"[Emergency] ✅ SUCCESS: Alert email delivered to {EMAIL_RECIPIENT}.")
        except Exception as e:
            print(f"[Emergency] ❌ EMAIL FAILED: {e}")

    def trigger_emergency_alert(self, state: str, location_fallback: str = "Lat 13.089, Lon 80.274"):
        """
        Send a REAL-TIME push notification via ntfy.sh (Free & Instant).
        """
        now = time.time()
        # Cooldown to avoid alert spam (Lowered to 5s for easier testing!)
        if now - self.last_sms_time < 5.0:
            return False
            
        self.last_sms_time = now
        
        # Get REAL-TIME system location
        real_location = self._get_real_location()
        if "Unavailable" in real_location:
            real_location = f"{location_fallback} (Fallback)"
        
        # 🟢 PARALLEL 1: NTFY.SH PUSH NOTIFICATION
        topic = "drowsy_alert_7810010832"
        message_title = f"⚠️ EMERGENCY: {state} DETECTED"
        message_body = (
            f"URGENT ALERT! Driver is in {state} state. Help needed.\n"
            f"Location: {real_location}"
        )

        print(f"[Emergency] Attempting to send live alert to ntfy.sh/{topic}...")
        try:
            r = requests.post(
                f"https://ntfy.sh/{topic}",
                data=message_body.encode('utf-8'),
                headers={"Title": message_title, "Priority": "urgent", "Tags": "warning,rotating_light"},
                timeout=10
            )
            if r.status_code == 200:
                print(f"[Emergency] ✅ SUCCESS: Push alert delivered.")
        except Exception as e:
            print(f"[Emergency] ❌ PUSH FAILED: {e}")

        # 🟢 PARALLEL 2: EMAIL ALERT
        self._send_email_notification(state, real_location)
        
        return True
