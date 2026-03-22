import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np

# ======================
# LOAD MODEL
# ======================
model = tf.keras.models.load_model("oral_cancer_model.h5")

IMG_SIZE = 224

# ======================
# PREDICTION FUNCTION
# ======================
def predict_image(path):
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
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
# UPLOAD FUNCTION
# ======================
def upload():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    if not file_path:
        return

    try:
        # Show loading
        result_label.config(text="Processing...", fg="blue")
        root.update()

        # Show image
        img = Image.open(file_path).resize((250, 250))
        img_tk = ImageTk.PhotoImage(img)
        panel.config(image=img_tk)
        panel.image = img_tk

        # Predict
        result, confidence, color = predict_image(file_path)

        result_label.config(
            text=f"{result}\nConfidence: {confidence:.2f}%",
            fg=color
        )

    except Exception as e:
        messagebox.showerror("Error", "Invalid Image File!")


# ======================
# GUI DESIGN
# ======================
root = tk.Tk()
root.title("Oral Cancer Detection AI")
root.geometry("500x600")
root.configure(bg="#f5f7fa")

# Title
title = tk.Label(
    root,
    text="Oral Cancer Detection System",
    font=("Arial", 18, "bold"),
    bg="#f5f7fa"
)
title.pack(pady=20)

# Button
btn = tk.Button(
    root,
    text="Upload Image",
    command=upload,
    font=("Arial", 12, "bold"),
    bg="#4CAF50",
    fg="white",
    padx=10,
    pady=5
)
btn.pack(pady=10)

# Image panel
panel = tk.Label(root, bg="#f5f7fa")
panel.pack(pady=10)

# Result label
result_label = tk.Label(
    root,
    text="",
    font=("Arial", 14, "bold"),
    bg="#f5f7fa"
)
result_label.pack(pady=20)

# Footer (extra polish)
footer = tk.Label(
    root,
    text="AI-based Medical Image Classifier",
    font=("Arial", 10),
    bg="#f5f7fa",
    fg="gray"
)
footer.pack(side="bottom", pady=10)

root.mainloop()
