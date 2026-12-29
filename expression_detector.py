
import cv2
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from deepface import DeepFace
from collections import deque
import threading
import time
import os

# ================= SETTINGS =================

CAMERA_INDEX = 0
CAMERA_REFRESH_MS = 25
ANALYSIS_INTERVAL = 0.5
SMOOTHING_FRAMES = 4

EMOTIONS = [
    "happy", "sad", "angry", "neutral",
    "surprise", "fear", "disgust"
]

EMOJIS = {
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "neutral": "😐",
    "surprise": "😲",
    "fear": "😨",
    "disgust": "🤢"
}

BG = "#10131c"
PANEL = "#1b2230"
ACCENT = "#00d4c7"
WHITE = "#f5f7fa"
MUTED = "#aab4c3"

# ================= CAMERA =================

camera = cv2.VideoCapture(CAMERA_INDEX)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError(
        "Webcam unavailable. Check permissions or CAMERA_INDEX."
    )

# ================= SMILE DETECTOR =================

# The smile XML file is optional.
# The program will continue if it is missing.

smile_path = os.path.join(
    cv2.data.haarcascades,
    "haarcascade_smile.xml"
)

if os.path.isfile(smile_path):
    smile_detector = cv2.CascadeClassifier(smile_path)

    if smile_detector.empty():
        smile_detector = None
else:
    smile_detector = None
    print("Smile detector XML missing. Smile detection disabled.")

# Improve contrast in dark areas
clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

# ================= SHARED DATA =================

lock = threading.Lock()
history = deque(maxlen=SMOOTHING_FRAMES)

latest_scores = None
face_box = None
latest_label = "Waiting for face"
error_message = ""

analysis_busy = False
running = True
last_analysis = 0.0

# ================= GUI =================

root = tk.Tk()
root.title("Advanced AI Facial Expression Detector")
root.geometry("1100x760")
root.minsize(900, 650)
root.configure(bg=BG)

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "Emotion.Horizontal.TProgressbar",
    troughcolor="#30394a",
    background=ACCENT,
    bordercolor="#30394a",
    lightcolor=ACCENT,
    darkcolor=ACCENT
)

tk.Label(
    root,
    text="AI FACIAL EXPRESSION ANALYZER",
    font=("Segoe UI", 23, "bold"),
    bg=BG,
    fg=ACCENT
).pack(pady=(15, 4))

tk.Label(
    root,
    text="Live Camera | Expression Analysis | Smile Detection",
    font=("Segoe UI", 10),
    bg=BG,
    fg=MUTED
).pack(pady=(0, 15))

main = tk.Frame(root, bg=BG)
main.pack(fill="both", expand=True, padx=16, pady=5)

left = tk.Frame(main, bg=PANEL, padx=10, pady=10)
left.pack(side="left", fill="both", expand=True, padx=(0, 12))

right = tk.Frame(main, bg=PANEL, width=325, padx=14, pady=14)
right.pack(side="right", fill="y")
right.pack_propagate(False)

video_label = tk.Label(left, bg="#080a10")
video_label.pack(fill="both", expand=True)

status_label = tk.Label(
    left,
    text="Starting camera...",
    bg=PANEL,
    fg=MUTED,
    font=("Segoe UI", 10)
)
status_label.pack(pady=10)

expression_label = tk.Label(
    right,
    text="Waiting for face",
    bg=PANEL,
    fg=WHITE,
    font=("Segoe UI", 19, "bold"),
    wraplength=285
)
expression_label.pack(pady=(10, 5))

confidence_label = tk.Label(
    right,
    text="",
    bg=PANEL,
    fg=ACCENT,
    font=("Segoe UI", 12, "bold")
)
confidence_label.pack(pady=(0, 20))

tk.Label(
    right,
    text="EXPRESSION SCORES",
    bg=PANEL,
    fg=ACCENT,
    font=("Segoe UI", 12, "bold")
).pack(anchor="w", pady=(0, 12))

bars = {}

for emotion in EMOTIONS:
    row = tk.Frame(right, bg=PANEL)
    row.pack(fill="x", pady=5)

    tk.Label(
        row,
        text=emotion.capitalize(),
        width=10,
        anchor="w",
        bg=PANEL,
        fg=WHITE,
        font=("Segoe UI", 10)
    ).pack(side="left")

    bar = ttk.Progressbar(
        row,
        length=110,
        maximum=100,
        mode="determinate",
        style="Emotion.Horizontal.TProgressbar"
    )
    bar.pack(side="left", padx=4)

    value = tk.Label(
        row,
        text="--%",
        width=5,
        bg=PANEL,
        fg=MUTED,
        font=("Segoe UI", 9)
    )
    value.pack(side="left")

    bars[emotion] = (bar, value)

tk.Label(
    right,
    text=(
        "AI scores estimate visible expression patterns. "
        "They cannot confirm someone's actual feelings."
    ),
    wraplength=285,
    justify="left",
    bg=PANEL,
    fg=MUTED,
    font=("Segoe UI", 9)
).pack(anchor="w", pady=(24, 12))


# ================= EXPRESSION ANALYSIS =================

def analyze_worker(frame):
    global analysis_busy, latest_scores
    global face_box, latest_label, error_message

    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        enhanced_gray = clahe.apply(gray)

        enhanced_frame = cv2.cvtColor(
            enhanced_gray, cv2.COLOR_GRAY2BGR
        )

        result = DeepFace.analyze(
            img_path=enhanced_frame,
            actions=["emotion"],
            detector_backend="opencv",
            enforce_detection=True,
            align=True,
            silent=True
        )

        item = result[0]

        raw_scores = item.get("emotion", {})

        scores = {
            emotion: float(raw_scores.get(emotion, 0.0))
            for emotion in EMOTIONS
        }

        region = item.get("region", {})

        x = int(region.get("x", 0))
        y = int(region.get("y", 0))
        w = int(region.get("w", 0))
        h = int(region.get("h", 0))

        # Optional smile detection
        smile_found = False

        if smile_detector is not None and w > 0 and h > 0:

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(enhanced_gray.shape[1], x + w)
            y2 = min(enhanced_gray.shape[0], y + h)

            face_gray = enhanced_gray[y1:y2, x1:x2]

            if face_gray.size > 0:
                lower_face = face_gray[
                    int(face_gray.shape[0] * 0.40):
                ]

                if lower_face.size > 0:
                    smiles = smile_detector.detectMultiScale(
                        lower_face,
                        scaleFactor=1.5,
                        minNeighbors=18,
                        minSize=(20, 10)
                    )

                    smile_found = len(smiles) > 0

        with lock:
            history.append(scores)

            averaged = {
                emotion: sum(entry[emotion] for entry in history)
                / len(history)
                for emotion in EMOTIONS
            }

            latest_scores = averaged
            face_box = (x, y, w, h)

            best = max(averaged, key=averaged.get)

            if smile_found:
                latest_label = "Happy / Smiling"
            else:
                latest_label = best.capitalize()

            error_message = ""

    except Exception as exc:
        with lock:
            face_box = None
            latest_label = "Face not detected"
            error_message = str(exc)

    finally:
        analysis_busy = False


# ================= CAMERA DISPLAY =================

def update_ui():
    global analysis_busy, last_analysis

    if not running:
        return

    success, frame = camera.read()

    if not success:
        status_label.config(text="Cannot read webcam frame")
        root.after(200, update_ui)
        return

    frame = cv2.flip(frame, 1)
    now = time.monotonic()

    # Run AI separately so camera display remains responsive
    if (
        not analysis_busy
        and now - last_analysis >= ANALYSIS_INTERVAL
    ):
        analysis_busy = True
        last_analysis = now

        threading.Thread(
            target=analyze_worker,
            args=(frame.copy(),),
            daemon=True
        ).start()

    with lock:
        scores = latest_scores.copy() if latest_scores else None
        box = face_box
        label = latest_label
        error = error_message

    # Draw face rectangle
    if box is not None:
        x, y, w, h = box

        if w > 0 and h > 0:
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 212, 199),
                2
            )

    if scores:
        best = max(scores, key=scores.get)
        score = scores[best]

        cv2.putText(
            frame,
            label.upper(),
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 212, 199),
            2,
            cv2.LINE_AA
        )

        emoji = "😊" if "Smiling" in label else EMOJIS[best]

        expression_label.config(
            text=f"{emoji}  {label}"
        )

        confidence_label.config(
            text=f"Top emotion score: {score:.1f}%"
        )

        for emotion in EMOTIONS:
            bar, value = bars[emotion]
            bar["value"] = scores[emotion]
            value.config(text=f"{scores[emotion]:.0f}%")

        status_label.config(text="Live camera | Analysis active")

    elif error:
        expression_label.config(text="Face not detected")
        confidence_label.config(text="Check lighting and position")
        status_label.config(text="Waiting for a clear face")

    else:
        status_label.config(text="Analyzing expression...")

    # Convert frame for Tkinter
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    image.thumbnail((750, 540))

    photo = ImageTk.PhotoImage(image=image)

    video_label.configure(image=photo)
    video_label.image = photo

    root.after(CAMERA_REFRESH_MS, update_ui)


# ================= EXIT =================

def close_app():
    global running

    running = False

    if camera.isOpened():
        camera.release()

    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_app)

update_ui()
root.mainloop()
