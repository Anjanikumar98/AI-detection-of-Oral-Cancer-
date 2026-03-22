import os
import shutil

# Source folders
folders = [
    "CANCER",
    "CANCER (1)",
    "NON CANCER",
    "NON CANCER (1)"
]

# Destination folders
os.makedirs("dataset/train/CANCER", exist_ok=True)
os.makedirs("dataset/train/NON_CANCER", exist_ok=True)

cancer_count = 0
non_cancer_count = 0

for folder in folders:
    for file in os.listdir(folder):
        if file.endswith(('.jpg', '.png', '.jpeg')):
            
            src = os.path.join(folder, file)
            
            if "CANCER" in folder and "NON" not in folder:
                dst = f"dataset/train/CANCER/cancer_{cancer_count}.jpg"
                cancer_count += 1
            else:
                dst = f"dataset/train/NON_CANCER/non_cancer_{non_cancer_count}.jpg"
                non_cancer_count += 1

            shutil.copy(src, dst)

print("✅ Dataset merged successfully!")
