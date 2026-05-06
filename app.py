import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import cv2

# ============================================================
# WHAT WAS CHANGED (UI + Camera only — zero logic changes):
#
# UI CHANGES:
#   1. Dark professional theme (#0f1923 background)
#   2. Rounded card-style layout with section frames
#   3. Colored result banner (red/green bg) instead of plain text
#   4. Animated confidence progress bar below result
#   5. Live status strip showing what step is happening
#   6. Medical disclaimer footer
#
# CAMERA CHANGES:
#   7. Live camera feed now streams INSIDE the tkinter window
#      (no separate OpenCV popup window)
#   8. Face detection box + mouth region box drawn in real-time
#      on the live preview so user knows what will be captured
#   9. 3-2-1 countdown before auto-capture so user can position
#      themselves correctly
#  10. "Stop Camera" button to cancel cleanly without ESC key
#  11. Camera uses root.after() loop — non-blocking, UI stays
#      fully responsive while streaming
#
# LOGIC UNCHANGED:
#   - preprocess_frame()             identical
#   - zoom_center()                  identical
#   - predict_image_from_array()     identical (pred<0.5 = CANCER)
#   - upload() core flow             identical
#   - capture_image() core flow      identical
# ============================================================

# ======================
# LOAD MODEL
# ======================
model = tf.keras.models.load_model("oral_cancer_model.h5")
IMG_SIZE = 224

# ======================
# FACE DETECTOR
# ======================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ======================
# PREPROCESS (FACE + MOUTH) — UNCHANGED
# ======================
def preprocess_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        mouth = face[int(h * 0.5):h, :]
        return mouth

    return frame  # fallback if no face detected


# ======================
# ZOOM FUNCTION — UNCHANGED
# ======================
def zoom_center(img, zoom_factor=1.5):
    h, w = img.shape[:2]
    new_w, new_h = int(w / zoom_factor), int(h / zoom_factor)
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2
    cropped = img[y1:y1+new_h, x1:x1+new_w]
    return cv2.resize(cropped, (w, h))


# ======================
# PREDICTION — UNCHANGED
# ======================
def predict_image_from_array(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = img / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0][0]

    if pred < 0.5:
        result = "CANCER ❗"
        confidence = (1 - pred) * 100
        color = "red"
    else:
        result = "NON-CANCER ✅"
        confidence = pred * 100
        color = "green"

    return result, confidence, color


# ======================
# COLOR PALETTE (NEW)
# ======================
BG      = "#0f1923"
CARD    = "#16202c"
BLUE    = "#2d8cf0"
GREEN   = "#1db954"
RED     = "#e05c5c"
TEXT    = "#e8edf2"
SUBTEXT = "#6b7f91"

# ======================
# UI HELPERS (NEW)
# ======================

def show_image_in_panel(img_cv):
    """Show a BGR cv2 image inside the tkinter panel."""
    img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb).resize((300, 300))
    img_tk = ImageTk.PhotoImage(img_pil)
    panel.config(image=img_tk)
    panel.image = img_tk


def show_result(result, confidence, color):
    """
    NEW visual: colored banner + animated bar.
    Values come directly from predict_image_from_array — unchanged.
    """
    if color == "red":
        banner_bg, banner_fg = "#3b1010", "#ff6b6b"
        bar_color = "#ff6b6b"
    else:
        banner_bg, banner_fg = "#0d2b1a", "#51cf66"
        bar_color = "#51cf66"

    result_frame.config(bg=banner_bg)
    result_label.config(text=result, fg=banner_fg, bg=banner_bg)
    confidence_label.config(
        text=f"Confidence: {confidence:.2f}%",
        fg=banner_fg, bg=banner_bg
    )
    animate_bar(0, confidence, bar_color)


def animate_bar(current, target, bar_color):
    """Smoothly fills the confidence bar."""
    fill_px = int((min(current, 100) / 100) * 360)
    conf_canvas.delete("all")
    conf_canvas.create_rectangle(0, 0, 360, 14, fill="#1e2d3d", outline="")
    conf_canvas.create_rectangle(0, 0, fill_px, 14, fill=bar_color, outline="")
    if current < target:
        root.after(12, lambda: animate_bar(current + 2, target, bar_color))


def set_status(text, color=SUBTEXT):
    """Updates the status strip at the bottom."""
    status_label.config(text=text, fg=color)
    root.update()


# ======================
# UPLOAD — same logic, richer UI feedback
# ======================
def upload():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return

    try:
        set_status("⏳  Loading image...", BLUE)

        img_cv = cv2.imread(file_path)

        set_status("⏳  Detecting face and cropping mouth region...", BLUE)

        # --- UNCHANGED LOGIC ---
        img_cv = zoom_center(img_cv, 1.5)
        img_cv = preprocess_frame(img_cv)
        # -----------------------

        show_image_in_panel(img_cv)
        set_status("⏳  Running model prediction...", BLUE)

        result, confidence, color = predict_image_from_array(img_cv)

        show_result(result, confidence, color)
        set_status("✅  Analysis complete.", GREEN)

    except Exception as e:
        messagebox.showerror("Error", "Invalid Image!")
        set_status("❌  Error loading image.", RED)


# ======================
# CAMERA — live in-app feed with face box + countdown
# ======================
cap             = None
camera_running  = False
countdown_val   = 0
countdown_job   = None
stream_job      = None


def open_camera():
    global cap, camera_running

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Error", "Camera not accessible")
        return

    camera_running = True
    btn_camera.config(state="disabled")
    btn_upload.config(state="disabled")
    btn_stop.config(state="normal")
    btn_capture.config(state="normal")

    set_status("📷  Camera live — position your face, then press Capture", GREEN)
    stream_feed()


def stream_feed():
    """
    NEW: Streams frames into the tkinter panel every 30ms.
    Draws a green face box and an orange mouth box on the preview.
    These boxes are ONLY visual — they do not change capture logic.
    """
    global stream_job
    if not camera_running or cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        return

    # Draw face + mouth guide boxes on the live preview
    display = frame.copy()
    gray = cv2.cvtColor(display, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        # Face box
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 220, 80), 2)
        # Mouth region box
        mouth_y = y + int(h * 0.5)
        cv2.rectangle(display, (x, mouth_y), (x+w, y+h), (255, 170, 0), 2)
        cv2.putText(display, "Mouth region", (x+4, mouth_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 170, 0), 1)

    img_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb).resize((300, 300))
    img_tk = ImageTk.PhotoImage(img_pil)
    panel.config(image=img_tk)
    panel.image = img_tk

    stream_job = root.after(30, stream_feed)


def start_countdown():
    """Starts the 3-2-1 countdown before capture."""
    global countdown_val
    countdown_val = 3
    btn_capture.config(state="disabled")
    tick_countdown()


def tick_countdown():
    """Ticks the countdown each second, then triggers capture."""
    global countdown_val, countdown_job
    if not camera_running:
        return
    if countdown_val > 0:
        set_status(f"📷  Capturing in  {countdown_val}...", BLUE)
        countdown_val -= 1
        countdown_job = root.after(1000, tick_countdown)
    else:
        do_capture()


def do_capture():
    """
    Reads one frame and processes it.
    LOGIC UNCHANGED: zoom_center → preprocess_frame → predict_image_from_array
    """
    if cap is None:
        return

    ret, frame = cap.read()
    if not ret:
        messagebox.showerror("Error", "Error processing image!")
        stop_camera()
        return

    stop_camera()

    try:
        set_status("⏳  Processing captured frame...", BLUE)

        # --- UNCHANGED LOGIC (same as original capture_image) ---
        frame = zoom_center(frame, 1.5)
        frame = preprocess_frame(frame)
        # --------------------------------------------------------

        show_image_in_panel(frame)
        set_status("⏳  Running model prediction...", BLUE)

        result, confidence, color = predict_image_from_array(frame)

        show_result(result, confidence, color)
        set_status("✅  Analysis complete.", GREEN)

    except Exception as e:
        messagebox.showerror("Error", "Error processing image!")
        set_status("❌  Error during capture.", RED)


def stop_camera():
    """Cleanly stops the camera stream and resets controls."""
    global cap, camera_running, stream_job, countdown_job

    camera_running = False

    if countdown_job:
        root.after_cancel(countdown_job)
        countdown_job = None
    if stream_job:
        root.after_cancel(stream_job)
        stream_job = None
    if cap:
        cap.release()
        cap = None

    btn_camera.config(state="normal")
    btn_upload.config(state="normal")
    btn_stop.config(state="disabled")
    btn_capture.config(state="disabled")
    set_status("Camera stopped.", SUBTEXT)


# ======================
# GUI LAYOUT
# ======================
root = tk.Tk()
root.title("Oral Cancer Detection AI")
root.geometry("480x730")
root.configure(bg=BG)
root.resizable(False, False)

# ── Header ──────────────────────────────────────────────────
header = tk.Frame(root, bg=CARD, pady=16)
header.pack(fill="x")

tk.Label(header, text="🩺  Oral Cancer Detection",
         font=("Helvetica", 20, "bold"),
         bg=CARD, fg=TEXT).pack()

tk.Label(header, text="AI-based Medical Image Classifier",
         font=("Helvetica", 10),
         bg=CARD, fg=SUBTEXT).pack(pady=(2, 0))

# ── Main action buttons ──────────────────────────────────────
btn_row = tk.Frame(root, bg=BG, pady=12)
btn_row.pack()

btn_upload = tk.Button(
    btn_row, text="⬆  Upload Image", command=upload,
    font=("Helvetica", 11, "bold"),
    bg=GREEN, fg="white", activebackground="#17a044",
    relief="flat", padx=14, pady=8, cursor="hand2", bd=0
)
btn_upload.pack(side="left", padx=8)

btn_camera = tk.Button(
    btn_row, text="📷  Open Camera", command=open_camera,
    font=("Helvetica", 11, "bold"),
    bg=BLUE, fg="white", activebackground="#1a6cc4",
    relief="flat", padx=14, pady=8, cursor="hand2", bd=0
)
btn_camera.pack(side="left", padx=8)

# ── Camera controls (disabled until camera opens) ────────────
cam_ctrl = tk.Frame(root, bg=BG)
cam_ctrl.pack()

btn_capture = tk.Button(
    cam_ctrl, text="📸  Capture  (3s countdown)", command=start_countdown,
    font=("Helvetica", 10, "bold"),
    bg="#c97000", fg="white", activebackground="#a35c00",
    relief="flat", padx=12, pady=6, cursor="hand2", bd=0,
    state="disabled"
)
btn_capture.pack(side="left", padx=6, pady=4)

btn_stop = tk.Button(
    cam_ctrl, text="⛔  Stop Camera", command=stop_camera,
    font=("Helvetica", 10, "bold"),
    bg="#3a3a3a", fg="white", activebackground="#2a2a2a",
    relief="flat", padx=12, pady=6, cursor="hand2", bd=0,
    state="disabled"
)
btn_stop.pack(side="left", padx=6, pady=4)

# ── Image Panel ──────────────────────────────────────────────
panel_wrap = tk.Frame(root, bg=CARD, padx=4, pady=4)
panel_wrap.pack(pady=6)

panel = tk.Label(panel_wrap, bg="#0a1018", width=300, height=300)
panel.pack()

# ── Result Banner ────────────────────────────────────────────
result_frame = tk.Frame(root, bg=CARD, pady=14, padx=20)
result_frame.pack(fill="x", pady=(4, 0))

result_label = tk.Label(
    result_frame, text="—  Awaiting Analysis  —",
    font=("Helvetica", 18, "bold"),
    bg=CARD, fg=SUBTEXT
)
result_label.pack()

confidence_label = tk.Label(
    result_frame, text="",
    font=("Helvetica", 11),
    bg=CARD, fg=SUBTEXT
)
confidence_label.pack(pady=(2, 8))

conf_canvas = tk.Canvas(
    result_frame, width=360, height=14,
    bg="#1e2d3d", highlightthickness=0
)
conf_canvas.pack()

# ── Status Strip ─────────────────────────────────────────────
status_label = tk.Label(
    root, text="Upload an image or open the camera to begin.",
    font=("Helvetica", 9), bg=BG, fg=SUBTEXT, pady=6
)
status_label.pack()

# ── Disclaimer ───────────────────────────────────────────────
tk.Label(
    root,
    text="⚠  For screening purposes only — not a substitute for medical diagnosis.",
    font=("Helvetica", 8), bg=BG, fg=SUBTEXT, wraplength=440
).pack(side="bottom", pady=10)

root.mainloop()
