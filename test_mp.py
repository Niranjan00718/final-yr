import sys
import traceback

try:
    import mediapipe.python.solutions
    print("MEDIAPIPE LOADED")
except Exception as e:
    print("ERROR:")
    traceback.print_exc()
