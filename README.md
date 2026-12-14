# Driver Drowsiness Alert

A hackathon-ready prototype that monitors a person's eyes through a webcam and detects prolonged eye closure.

## Technologies

- Python
- OpenCV
- MediaPipe Face Mesh
- NumPy
- Eye Aspect Ratio (EAR)

## Features

1. Webcam-based face monitoring
2. Facial landmark detection
3. Left and right eye landmark tracking
4. Eye Aspect Ratio calculation
5. Prolonged eye-closure detection
6. Visual drowsiness warning
7. Audio/terminal alert
8. FPS and EAR display
9. Reset control

## Project structure

```text
driver_drowsiness_alert/
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Recommended: Python 3.10 or 3.11.

Create a virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

Allow webcam access if your operating system asks.

## Controls

- `Q` or `ESC` - quit
- `R` - reset the drowsiness counter

## How detection works

The system uses MediaPipe Face Mesh to locate facial landmarks around both eyes.

For each eye, the Eye Aspect Ratio is calculated:

EAR = (vertical eye distances) / (2 × horizontal eye distance)

When the eye is open, EAR is relatively higher.

When the eye closes, EAR decreases.

If the average EAR stays below the configured threshold for enough consecutive frames, the application declares:

DROWSINESS DETECTED

and starts the warning.

## Tuning

In `main.py`:

```python
EAR_THRESHOLD = 0.21
CLOSED_FRAMES_REQUIRED = 45
```

If false alarms happen, try:

```python
EAR_THRESHOLD = 0.19
CLOSED_FRAMES_REQUIRED = 55
```

If the system is not sensitive enough, try:

```python
EAR_THRESHOLD = 0.22
CLOSED_FRAMES_REQUIRED = 35
```

Tune these values using your webcam and lighting.

## Hackathon demo

1. Start the application.
2. Show your face to the camera.
3. Keep your eyes open -> status is ALERT.
4. Close your eyes for around 1-2 seconds -> drowsiness warning appears.
5. The alarm is triggered.
6. Open your eyes -> warning clears after the closed-eye condition ends.

## Important

This is a hackathon prototype, not a certified automotive safety system. A real vehicle product would require extensive validation across lighting, camera positions, different faces, glasses, head pose, vibration, occlusion, and vehicle environments.

## Possible future upgrades

- Yawning detection
- Head-pose detection
- Mobile/IoT notification
- GPS emergency location
- Driver-specific calibration
- Night/IR camera support
- CNN-based drowsiness classifier
- Dashboard UI
- Event logging
- Cloud analytics
