import os
import glob
import numpy as np
import nibabel as nib
import cv2
from tqdm import tqdm

# Path to the extracted BraTS 2020 training data
BRATS_ROOT = "./archive/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"

OUTPUT_DIR = "./processed_dataset"
SLICES_TO_SAVE = 0.3  # Save middle 30%

def normalize_image(img):
    img = img.astype(np.float32)
    img = (img - np.min(img)) / (np.max(img) - np.min(img) + 1e-8)
    return (img * 255).astype(np.uint8)

def process_data():

    print(f"Searching in: {BRATS_ROOT}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    patient_paths = glob.glob(os.path.join(BRATS_ROOT, "BraTS20_Training_*"))

    count = 0

    for path in tqdm(patient_paths, desc="Processing Patients"):

        t1ce_files = glob.glob(os.path.join(path, "*t1ce.nii"))

        if not t1ce_files:
            continue

        nii_path = t1ce_files[0]

        try:
            vol = nib.load(nii_path).get_fdata()
        except:
            print(f"Error loading {nii_path}")
            continue

        depth = vol.shape[2]

        start_slice = int(depth * (0.5 - SLICES_TO_SAVE/2))
        end_slice = int(depth * (0.5 + SLICES_TO_SAVE/2))

        patient_id = os.path.basename(path)

        for i in range(start_slice, end_slice):

            slice_img = vol[:, :, i]

            if np.count_nonzero(slice_img) < 1000:
                continue

            slice_img = np.rot90(slice_img)

            final_img = normalize_image(slice_img)

            save_name = f"{patient_id}_slice{i}.jpg"
            save_path = os.path.join(OUTPUT_DIR, save_name)

            cv2.imwrite(save_path, final_img)
            count += 1

    print(f"\nDone! Processed {count} slices.")
    print(f"Saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_data()
