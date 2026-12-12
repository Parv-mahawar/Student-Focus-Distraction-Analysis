
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path
from datetime import datetime

# ==================== MODEL FILE ====================

FACE_MODEL = "face_landmarker.task"

if not Path(FACE_MODEL).exists():
    raise FileNotFoundError(f"Missing model file: {FACE_MODEL}")

# ==================== MEDIAPIPE ====================

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

face_options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(
    face_options
)

# ==================== CAMERA ====================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    landmarker.close()
    raise RuntimeError("Webcam could not start")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ==================== VARIABLES ====================

start_time = time.time()
last_frame_time = start_time

focus_score = 90.0
distraction_score = 10.0

direction = "Calibrating..."
reason = "Keep your head straight"

nod_count = 0
eye_closure_count = 0

eye_closed = False
eye_closed_start = None

nod_down_start = None
last_nod_time = 0.0

pitch_samples = []
baseline_pitch = None

smooth_yaw = 0.0
smooth_pitch = 0.0

events = []
last_event_text = ""
last_direction_event = ""

# ==================== EVENT LOG ====================

def add_event(message):
    global last_event_text

    if message and message != last_event_text:
        timestamp = datetime.now().strftime("%H:%M:%S")
        events.insert(0, f"{timestamp} - {message}")
        del events[8:]
        last_event_text = message


# ==================== EYE DETECTION ====================

def get_ear(landmarks, indices, width, height):
    points = []

    for index in indices:
        p = landmarks[index]
        points.append(
            np.array([p.x * width, p.y * height])
        )

    v1 = np.linalg.norm(points[1] - points[5])
    v2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 0.0

    return (v1 + v2) / (2.0 * horizontal)


# ==================== HEAD POSE ====================

def get_head_pose(landmarks, width, height):
    image_points = np.array([
        [landmarks[1].x * width, landmarks[1].y * height],
        [landmarks[152].x * width, landmarks[152].y * height],
        [landmarks[33].x * width, landmarks[33].y * height],
        [landmarks[263].x * width, landmarks[263].y * height],
        [landmarks[61].x * width, landmarks[61].y * height],
        [landmarks[291].x * width, landmarks[291].y * height]
    ], dtype=np.float64)

    model_points = np.array([
        [0, 0, 0],
        [0, -330, -65],
        [-225, 170, -135],
        [225, 170, -135],
        [-150, -150, -125],
        [150, -150, -125]
    ], dtype=np.float64)

    focal = float(width)

    camera_matrix = np.array([
        [focal, 0, width / 2],
        [0, focal, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    sy = np.sqrt(
        rotation_matrix[0, 0] ** 2 +
        rotation_matrix[1, 0] ** 2
    )

    if sy < 1e-6:
        pitch = np.arctan2(
            -rotation_matrix[1, 2],
            rotation_matrix[1, 1]
        )
        yaw = np.arctan2(
            -rotation_matrix[2, 0], sy
        )
    else:
        pitch = np.arctan2(
            rotation_matrix[2, 1],
            rotation_matrix[2, 2]
        )
        yaw = np.arctan2(
            -rotation_matrix[2, 0], sy
        )

    return np.degrees(yaw), np.degrees(pitch)


# ==================== DRAWING HELPERS ====================

def draw_text(image, text, position, scale=0.55,
              color=(235, 240, 248), thickness=1):
    cv2.putText(
        image, str(text), position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thickness, cv2.LINE_AA
    )


def draw_panel(image, x1, y1, x2, y2, color=(28, 34, 45)):
    cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(
        image, (x1, y1), (x2, y2), (65, 76, 92), 1
    )


# ==================== DASHBOARD ====================

def draw_dashboard(frame):
    dashboard = np.zeros((760, 1400, 3), dtype=np.uint8)
    dashboard[:] = (15, 19, 27)

    # Header
    cv2.rectangle(
        dashboard, (0, 0), (1400, 78), (22, 29, 41), -1
    )

    draw_text(
        dashboard, "FOCUSONE", (28, 45),
        0.95, (245, 248, 255), 2
    )

    draw_text(
        dashboard, "STUDENT FOCUS & DISTRACTION ANALYSIS",
        (250, 43), 0.58, (160, 178, 202)
    )

    draw_text(
        dashboard, "LIVE SESSION", (1190, 43),
        0.55, (70, 220, 150), 2
    )

    # Camera panel
    draw_panel(dashboard, 20, 96, 900, 720)

    draw_text(
        dashboard, "LIVE CAMERA", (42, 130),
        0.62, (210, 222, 240), 2
    )

    area_x, area_y = 40, 150
    area_w, area_h = 840, 500

    fh, fw = frame.shape[:2]
    scale = min(area_w / fw, area_h / fh)

    rw = int(fw * scale)
    rh = int(fh * scale)

    camera_view = cv2.resize(frame, (rw, rh))

    ox = area_x + (area_w - rw) // 2
    oy = area_y + (area_h - rh) // 2

    dashboard[oy:oy + rh, ox:ox + rw] = camera_view

    status_color = (
        (60, 210, 130)
        if direction == "Looking Forward"
        else (30, 175, 245)
    )

    draw_text(
        dashboard, f"STATUS: {direction}",
        (50, 690), 0.5, status_color, 2
    )

    # Overview
    draw_panel(dashboard, 920, 96, 1380, 265)

    draw_text(
        dashboard, "SESSION OVERVIEW",
        (944, 130), 0.62, (210, 222, 240), 2
    )

    draw_panel(
        dashboard, 940, 150, 1150, 238, (27, 43, 37)
    )

    draw_text(
        dashboard, "FOCUS", (958, 180),
        0.48, (175, 195, 180)
    )

    draw_text(
        dashboard, f"{round(focus_score)}/100",
        (958, 220), 0.95, (60, 235, 110), 2
    )

    draw_panel(
        dashboard, 1160, 150, 1360, 238, (48, 36, 27)
    )

    draw_text(
        dashboard, "DISTRACTION", (1177, 180),
        0.43, (205, 185, 160)
    )

    draw_text(
        dashboard, f"{round(distraction_score)}/100",
        (1177, 220), 0.85, (30, 165, 255), 2
    )

    # Behaviour
    draw_panel(dashboard, 920, 280, 1380, 515)

    draw_text(
        dashboard, "BEHAVIOUR ANALYSIS",
        (944, 315), 0.62, (210, 222, 240), 2
    )

    draw_text(
        dashboard, f"Direction: {direction}",
        (944, 360), 0.53
    )

    draw_text(
        dashboard, f"Reason: {reason}",
        (944, 400), 0.53, (80, 225, 235)
    )

    draw_text(
        dashboard, f"Head nods: {nod_count}",
        (944, 440), 0.53
    )

    draw_text(
        dashboard, f"Eye closures: {eye_closure_count}",
        (944, 480), 0.53
    )

    # Activity
    draw_panel(dashboard, 920, 530, 1380, 720)

    draw_text(
        dashboard, "RECENT ACTIVITY",
        (944, 565), 0.62, (210, 222, 240), 2
    )

    if not events:
        draw_text(
            dashboard, "No events recorded yet",
            (944, 610), 0.5, (145, 160, 180)
        )
    else:
        for i, event in enumerate(events[:5]):
            draw_text(
                dashboard, event[:48],
                (944, 610 + i * 23),
                0.43, (65, 220, 225)
            )

    # Footer
    elapsed = int(time.time() - start_time)
    minutes, seconds = divmod(elapsed, 60)

    draw_text(
        dashboard, f"SESSION TIME  {minutes:02d}:{seconds:02d}",
        (40, 744), 0.48, (170, 185, 205)
    )

    draw_text(
        dashboard, "Q  QUIT & SAVE CSV",
        (1160, 744), 0.46, (170, 185, 205)
    )

    return dashboard


# ==================== CSV REPORT ====================

def save_report():
    filename = (
        f"FocusOne_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    elapsed = int(time.time() - start_time)

    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Timestamp", "Duration_Seconds",
            "Focus", "Distraction", "Direction",
            "Reason", "Nods", "Eye_Closures", "Events"
        ])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            elapsed, round(focus_score, 1),
            round(distraction_score, 1), direction,
            reason, nod_count, eye_closure_count,
            " | ".join(events)
        ])

    print("CSV saved:", Path(filename).resolve())


# ==================== MAIN LOOP ====================

try:
    while True:

        success, frame = camera.read()

        if not success:
            print("Camera read failed")
            break

        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]

        now = time.time()
        dt = max(0.001, min(now - last_frame_time, 0.1))
        last_frame_time = now

        timestamp_ms = int((now - start_time) * 1000)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        # -------- FACE DETECTION --------

        face_result = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        face_visible = bool(face_result.face_landmarks)

        direction = "Face Not Visible"
        reason = "Face not visible"

        if face_visible:

            landmarks = face_result.face_landmarks[0]

            yaw, pitch = get_head_pose(
                landmarks, frame_w, frame_h
            )

            smooth_yaw = 0.70 * smooth_yaw + 0.30 * yaw
            smooth_pitch = 0.70 * smooth_pitch + 0.30 * pitch

            # Calibration
            if baseline_pitch is None:

                if now - start_time <= 3:
                    pitch_samples.append(smooth_pitch)
                    direction = "Calibrating..."
                    reason = "Keep your head straight"

                elif pitch_samples:
                    baseline_pitch = float(np.median(pitch_samples))

                else:
                    baseline_pitch = smooth_pitch

            # Head direction
            if baseline_pitch is not None:

                pitch_delta = smooth_pitch - baseline_pitch

                if smooth_yaw < -20:
                    direction = "Looking Left"
                elif smooth_yaw > 20:
                    direction = "Looking Right"
                elif pitch_delta < -15:
                    direction = "Looking Down"
                elif pitch_delta > 15:
                    direction = "Looking Up"
                else:
                    direction = "Looking Forward"

                reason = (
                    direction if direction != "Looking Forward"
                    else "Face directed toward screen"
                )

                # Nodding
                if pitch_delta < -13:

                    if nod_down_start is None:
                        nod_down_start = now

                elif (
                    nod_down_start is not None
                    and pitch_delta > -6
                ):

                    duration = now - nod_down_start

                    if (
                        0.15 <= duration <= 2.5
                        and now - last_nod_time > 0.6
                    ):
                        nod_count += 1
                        last_nod_time = now
                        add_event("Head nod detected")

                    nod_down_start = None

            # Eye closure
            left_ear = get_ear(
                landmarks,
                [362, 385, 387, 263, 373, 380],
                frame_w, frame_h
            )

            right_ear = get_ear(
                landmarks,
                [33, 160, 158, 133, 153, 144],
                frame_w, frame_h
            )

            ear = (left_ear + right_ear) / 2
            eyes_closed = ear < 0.20

            if eyes_closed and not eye_closed:
                eye_closed = True
                eye_closed_start = now
                eye_closure_count += 1
                add_event("Eye closure detected")

            elif not eyes_closed and eye_closed:
                eye_closed = False
                eye_closed_start = None

            prolonged = (
                eye_closed
                and eye_closed_start is not None
                and now - eye_closed_start >= 1.5
            )

            if prolonged:
                reason = "Prolonged eye closure"
            elif eye_closed and reason == "Face directed toward screen":
                reason = "Eyes appear closed"

            cv2.putText(
                frame, direction, (22, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75, (50, 230, 130), 2
            )

        else:
            eye_closed = False
            eye_closed_start = None
            nod_down_start = None

        # -------- DIRECTION EVENTS --------

        if (
            face_visible
            and direction not in (
                "Calibrating...", "Looking Forward"
            )
        ):
            if direction != last_direction_event:
                add_event(direction)
                last_direction_event = direction

        elif direction == "Looking Forward":
            last_direction_event = ""

        # -------- FOCUS SCORE --------

        prolonged = (
            eye_closed
            and eye_closed_start is not None
            and now - eye_closed_start >= 1.5
        )

        if not face_visible:
            target_score = 40
        elif prolonged:
            target_score = 25
        elif eye_closed:
            target_score = 65
        elif direction in (
            "Looking Left", "Looking Right",
            "Looking Up", "Looking Down"
        ):
            target_score = 55
        elif nod_count >= 3:
            target_score = 65
        else:
            target_score = 90

        focus_score += (
            target_score - focus_score
        ) * min(1.0, 2.0 * dt)

        focus_score = max(0, min(100, focus_score))
        distraction_score = 100 - focus_score

        # -------- DISPLAY --------

        dashboard = draw_dashboard(frame)

        cv2.imshow("FocusOne Dashboard", dashboard)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

finally:
    try:
        save_report()
    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()
