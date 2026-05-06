"""
identity.py — Driver Face Recognition logic (using DeepFace)
"""

import os
import cv2

class DriverIdentityManager:
    def __init__(self):
        self.is_available = False
        self.current_driver = "Unknown Driver"
        self._init_deepface()

    def _init_deepface(self):
        try:
            import deepface
            self.is_available = True
            # We would normally pre-load embeddings here
        except ImportError:
            print("[Identity] DeepFace not installed. Identity features mocked.")
            pass

    def identify_driver(self, frame) -> str:
        """
        Attempt to identify the driver from a frame.
        For demonstration, we mock this if no database is present.
        """
        # Save frame temporarily
        temp_path = "assets/temp_face.jpg"
        db_path = "assets/drivers"
        
        # Ensure db exists
        os.makedirs(db_path, exist_ok=True)
        
        # If no registered drivers, return generic
        if not os.path.exists(db_path) or len(os.listdir(db_path)) == 0:
            return "Guest Driver"

        if not self.is_available:
            return "Driver 1 (Mock)"

        # DeepFace usage
        try:
            from deepface import DeepFace
            if not os.path.exists("assets"):
                os.makedirs("assets")
            cv2.imwrite(temp_path, frame)
            
            # Find in db
            dfs = DeepFace.find(img_path=temp_path, db_path=db_path, enforce_detection=False, silent=True)
            if len(dfs) > 0 and not dfs[0].empty:
                # Get identity path
                match = dfs[0].iloc[0]['identity']
                driver_name = os.path.basename(match).split('.')[0]
                self.current_driver = driver_name
                return driver_name
        except Exception as e:
            print(f"[Identity] Error identifying driver: {e}")
            
        return "Unknown Driver"
