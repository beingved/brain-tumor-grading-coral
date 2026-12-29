import os
import pandas as pd
import shutil
from tqdm import tqdm

# Paths
CSV_PATH = "archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/name_mapping.csv"
IMAGE_DIR = "./processed_dataset"

def organize_images():

    df = pd.read_csv(CSV_PATH)

    # Create grade folders
    os.makedirs(os.path.join(IMAGE_DIR, "LGG"), exist_ok=True)
    os.makedirs(os.path.join(IMAGE_DIR, "HGG"), exist_ok=True)

    images = [f for f in os.listdir(IMAGE_DIR) if f.endswith(".jpg")]

    print(f"Found {len(images)} images")

    moved = 0

    for img in tqdm(images):

        patient_id = img.split("_slice")[0]

        row = df[df["BraTS_2020_subject_ID"] == patient_id]

        if row.empty:
            continue

        grade = row.iloc[0]["Grade"]

        src = os.path.join(IMAGE_DIR, img)
        dest = os.path.join(IMAGE_DIR, grade, img)

        shutil.move(src, dest)
        moved += 1

    print(f"\nMoved {moved} images into LGG/HGG folders")

if __name__ == "__main__":
    organize_images()