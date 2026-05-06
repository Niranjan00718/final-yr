import smtplib
import ssl
from email.message import EmailMessage
import sys
import os

# Import config from project root
sys.path.append(os.getcwd())
try:
    from config import (
        EMAIL_SENDER, EMAIL_APP_PASSWORD, 
        EMAIL_RECIPIENT, EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT
    )
except ImportError:
    print("Error: Could not find config.py in the current directory.")
    sys.exit(1)

def test_smtp_connection():
    print("="*50)
    print(" 📧  SMTP CONNECTION TESTER  📧")
    print("="*50)
    print(f"From: {EMAIL_SENDER}")
    print(f"To:   {EMAIL_RECIPIENT}")
    print(f"Srv:  {EMAIL_SMTP_SERVER}:{EMAIL_SMTP_PORT}")
    print("-" * 50)

    if not EMAIL_SENDER or "YOUR" in EMAIL_SENDER:
        print("[ERROR] You must update 'EMAIL_SENDER' in config.py first.")
        return

    if not EMAIL_APP_PASSWORD or "YOUR" in EMAIL_APP_PASSWORD:
        print("[ERROR] You must update 'EMAIL_APP_PASSWORD' in config.py.")
        print("Note: Use a 16-character Google App Password, not your login password.")
        return

    msg = EmailMessage()
    msg['Subject'] = "🧪 TEST: Driver Drowsiness Email System"
    msg['From'] = EMAIL_SENDER
    msg['To'] = EMAIL_RECIPIENT
    msg.set_content("This is a test email to verify your SMTP configuration is correct. If you are reading this, your Email Alert system is officially working!")

    print("Connecting to server...")
    try:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(EMAIL_SMTP_SERVER, EMAIL_SMTP_PORT, context=context) as server:
            print("Logging in...")
            server.login(EMAIL_SENDER, EMAIL_APP_PASSWORD)
            print("Sending test email...")
            server.send_message(msg)
        
        print("\n" + "*"*50)
        print(" 🎉 SUCCESS! Your email configuration is CORRECT.")
        print(f" Check the inbox of: {EMAIL_RECIPIENT}")
        print("*"*50)

    except smtplib.SMTPAuthenticationError:
        print("\n[FAILED] Authentication Error.")
        print("Possible causes:")
        print("1. Incorrect email address.")
        print("2. You used your regular password instead of an 'App Password'.")
        print("3. 2rd-Step Verification is not enabled on your Google account.")
    except Exception as e:
        print(f"\n[FAILED] Unexpected Error: {e}")

if __name__ == "__main__":
    test_smtp_connection()
