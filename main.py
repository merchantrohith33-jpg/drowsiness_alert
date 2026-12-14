import cv2
import mediapipe as mp
import numpy as np
import time
import threading
import platform

# ============================================================
# DRIVER DROWSINESS ALERT
# Technologies: Python + OpenCV + MediaPipe Face Landmarks
#
# Features:
#   - Webcam face detection
#   - Eye landmark monitoring
#   - Eye Aspect Ratio (EAR)
#   - Consecutive closed-eye frame detection
#   - Visual warning
#   - Audio alarm
#   - On-screen status, EAR and confidence-style timer
#
# Controls:
#   Q / ESC : Quit
#   R       : Reset drowsiness counter
# ============================================================

# -------------------- Configuration --------------------

CAMERA_INDEX = 0

# EAR below this value means the eye is probably closed.
# Typical values are around 0.18 - 0.25 depending on camera/person.
EAR_THRESHOLD = 0.21

# Number of consecutive frames with closed eyes before warning.
# At ~30 FPS, 45 frames is about 1.5 seconds.
CLOSED_FRAMES_REQUIRED = 45

# If face is lost for this long, the system resets the eye counter.
FACE_LOST_RESET_SECONDS = 2.0

# Display window size
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# Alarm repeat interval in seconds
ALARM_INTERVAL = 2.0

# -------------------- MediaPipe setup --------------------

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# MediaPipe Face Mesh landmark indexes.
# Six points per eye are used for EAR.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# A few points for drawing a small face box.
FACE_BOX_POINTS = [
    10,   # forehead
    152,  # chin
    234,  # left side
    454   # right side
]


def distance(p1, p2):
    """Euclidean distance between two 2D points."""
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_indices, width, height):
    """
    Calculate Eye Aspect Ratio (EAR).

    EAR = (vertical_distance_1 + vertical_distance_2)
          / (2 * horizontal_distance)

    When an eye closes, vertical distances become smaller,
    so EAR decreases.
    """
    points = []

    for idx in eye_indices:
        lm = landmarks[idx]
        points.append((int(lm.x * width), int(lm.y * height)))

    p1, p2, p3, p4, p5, p6 = points

    vertical_1 = distance(p2, p6)
    vertical_2 = distance(p3, p5)
    horizontal = distance(p1, p4)

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return float(ear)


def get_face_box(landmarks, width, height):
    """Create an approximate face bounding rectangle."""
    points = []

    for idx in FACE_BOX_POINTS:
        lm = landmarks[idx]
        points.append((int(lm.x * width), int(lm.y * height)))

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x1 = max(0, min(xs) - 40)
    y1 = max(0, min(ys) - 30)
    x2 = min(width - 1, max(xs) + 40)
    y2 = min(height - 1, max(ys) + 30)

    return x1, y1, x2, y2
 

# -------------------- Alarm --------------------

last_alarm_time = 0


def play_alarm():
    """
    Cross-platform-ish alarm:
      Windows -> winsound.Beep
      Other OS -> terminal bell + OpenCV visual warning

    The alarm runs in a separate thread so the camera doesn't freeze.
    """
    def alarm_thread():
        try:
            if platform.system().lower() == "windows":
                import winsound
                for _ in range(3):
                    winsound.Beep(1800, 300)
                    time.sleep(0.08)
            else:
                # Terminal bell. The visual warning is the primary alert.
                print("\a\a\a", end="", flush=True)
        except Exception as e:
            print("Alarm error:", e)

    threading.Thread(target=alarm_thread, daemon=True).start()


def trigger_alarm():
    global last_alarm_time

    now = time.time()

    if now - last_alarm_time >= ALARM_INTERVAL:
        play_alarm()
        last_alarm_time = now


# -------------------- Main application --------------------

def main():
    global last_alarm_time

    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        print("Try changing CAMERA_INDEX from 0 to 1 in main.py.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

    closed_frames = 0
    face_lost_since = None
    drowsy = False

    # FPS measurement
    previous_time = time.time()
    fps = 0.0

    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        while True:
            success, frame = cap.read()

            if not success:
                print("ERROR: Could not read frame from webcam.")
                break

            # Mirror view for natural webcam interaction.
            frame = cv2.flip(frame, 1)

            height, width = frame.shape[:2]

            # Convert BGR -> RGB for MediaPipe.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            results = face_mesh.process(rgb)

            rgb.flags.writeable = True

            face_detected = False
            left_ear = 0.0
            right_ear = 0.0
            avg_ear = 0.0

            if results.multi_face_landmarks:
                face_detected = True

                face_landmarks = results.multi_face_landmarks[0].landmark

                left_ear = eye_aspect_ratio(
                    face_landmarks, LEFT_EYE, width, height
                )

                right_ear = eye_aspect_ratio(
                    face_landmarks, RIGHT_EYE, width, height
                )

                avg_ear = (left_ear + right_ear) / 2.0

                x1, y1, x2, y2 = get_face_box(
                    face_landmarks, width, height
                )

                # Determine eye status.
                eyes_closed = avg_ear < EAR_THRESHOLD

                if eyes_closed:
                    closed_frames += 1
                else:
                    closed_frames = max(0, closed_frames - 2)

                # Drowsiness decision.
                if closed_frames >= CLOSED_FRAMES_REQUIRED:
                    drowsy = True
                    trigger_alarm()
                else:
                    drowsy = False

                # Face rectangle
                box_color = (0, 0, 255) if drowsy else (0, 200, 0)
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2
                )

                # Draw eye landmark points.
                for idx in LEFT_EYE + RIGHT_EYE:
                    lm = face_landmarks[idx]
                    px = int(lm.x * width)
                    py = int(lm.y * height)
                    cv2.circle(frame, (px, py), 3, (255, 255, 0), -1)

                # Eye status text.
                eye_status = "CLOSED" if eyes_closed else "OPEN"
                eye_color = (0, 0, 255) if eyes_closed else (0, 255, 0)

                cv2.putText(
                    frame,
                    f"Eyes: {eye_status}",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    eye_color,
                    2,
                    cv2.LINE_AA
                )

                cv2.putText(
                    frame,
                    f"EAR: {avg_ear:.3f}",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # Closed-eye duration estimate.
                estimated_seconds = closed_frames / max(fps, 1.0)

                cv2.putText(
                    frame,
                    f"Closed frames: {closed_frames}/{CLOSED_FRAMES_REQUIRED}",
                    (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

                # Status bar.
                if drowsy:
                    cv2.rectangle(
                        frame,
                        (0, height - 110),
                        (width, height),
                        (0, 0, 180),
                        -1
                    )

                    cv2.putText(
                        frame,
                        "DROWSINESS DETECTED!",
                        (30, height - 65),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.25,
                        (255, 255, 255),
                        3,
                        cv2.LINE_AA
                    )

                    cv2.putText(
                        frame,
                        "PLEASE STAY ALERT / TAKE A BREAK",
                        (30, height - 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                else:
                    cv2.rectangle(
                        frame,
                        (0, height - 70),
                        (width, height),
                        (30, 30, 30),
                        -1
                    )

                    cv2.putText(
                        frame,
                        "STATUS: ALERT",
                        (30, height - 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )

            else:
                # No face found.
                if face_lost_since is None:
                    face_lost_since = time.time()

                if time.time() - face_lost_since > FACE_LOST_RESET_SECONDS:
                    closed_frames = 0
                    drowsy = False

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA
                )

                cv2.rectangle(
                    frame,
                    (0, height - 70),
                    (width, height),
                    (30, 30, 30),
                    -1
                )

                cv2.putText(
                    frame,
                    "Position your face in front of the camera",
                    (30, height - 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 165, 255),
                    2,
                    cv2.LINE_AA
                )

            if face_detected:
                face_lost_since = None

            # FPS calculation.
            current_time = time.time()
            delta = current_time - previous_time

            if delta > 0:
                current_fps = 1.0 / delta
                fps = 0.9 * fps + 0.1 * current_fps if fps > 0 else current_fps

            previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (width - 140, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Header.
            cv2.putText(
                frame,
                "DRIVER DROWSINESS ALERT",
                (width // 2 - 240, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow("Driver Drowsiness Alert", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            if key == ord("r"):
                closed_frames = 0
                drowsy = False
                last_alarm_time = 0
                print("Drowsiness counter reset.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
