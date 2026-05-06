# How to Install and Run the Web Application

This project utilizes a modern Client-Server Architecture consisting of:
- **Python Backend:** Handles logic, AI processing, and WebSockets (Flask + SocketIO).
- **Web Frontend:** Provides the user interface (React + Vite + Modern CSS).

---

## 1. Initial Installation

If you are setting up this project for the first time, you need to install the dependencies for both the backend and the frontend.

### Python (Backend) Dependencies
Open a terminal and run the following commands to set up the virtual environment and install the required Python packages:

```powershell
# Navigate to the project root directory
cd "C:\Users\steve\OneDrive\Desktop\fresh start"

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
.\venv\Scripts\activate

# Install the Python dependencies
pip install -r requirements.txt
```

### Node.js (Frontend) Dependencies
Open a terminal and install the UI dependencies:

```powershell
# Navigate to the frontend directory
cd "C:\Users\steve\OneDrive\Desktop\fresh start\frontend"

# Install Node modules
npm install
```

---

## 2. How to Run Manually (Separate Terminals)

To run the application manually, you should open **TWO separate terminal windows** so that you can monitor the logs of both the server and the client independently.

### Terminal 1: Starting the Backend

1. Open your first command prompt or PowerShell window.
2. Navigate to the main project folder.
3. Activate the virtual environment.
4. Run the Python server.

```powershell
cd "C:\Users\steve\OneDrive\Desktop\fresh start"
.\venv\Scripts\activate
python server.py
```
*(Keep this terminal running in the background. The server usually starts on Port 5000 or 5005.)*

### Terminal 2: Starting the Frontend

1. Open a **new** second command prompt or PowerShell window.
2. Navigate to the `frontend` folder inside the project.
3. Start the React development server.

```powershell
cd "C:\Users\steve\OneDrive\Desktop\fresh start\frontend"
npm run dev
```

*(Keep this terminal running. Once started, the output will provide a local URL.)*

### 3. Open the Application
Once both terminals are running, open your web browser and navigate to the frontend URL (typically `http://localhost:5173`).

---

## Architecture Wiring Summary
- The **Backend (`server.py`)** captures frames from the webcam, processes them through our AI modules (YOLOv8, MediaPipe, DeepFace), calculates the fatigue index, and streams MJPEG video.
- All telemetry metrics (like ECR, pitch/yaw, distress states) are emitted over Socket.IO.
- The **Frontend (React)** connects to the WebSocket over the network, listens for continuous updates, and rapidly updates the rich user interface elements (gauges, graphs, warning borders) in real-time.
