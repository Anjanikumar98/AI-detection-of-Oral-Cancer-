from PIL import Image
import os

def clean_folder(folder):
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        
        try:
            img = Image.open(file_path)
            img.verify()  # check if image is valid
        except:
            print(f"❌ Removing bad file: {file_path}")
            os.remove(file_path)

# Paths
clean_folder("dataset/train/CANCER")
clean_folder("dataset/train/NON_CANCER")

print("✅ Dataset cleaned!")
