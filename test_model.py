import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("oral_cancer_model.h5")

def predict(path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)[0][0]

    if pred > 0.5:
        print("CANCER ❗")
    else:
        print("NON-CANCER ✅")

# Test with your dataset image
predict("dataset/train/CANCER/cancer_0.jpg")
