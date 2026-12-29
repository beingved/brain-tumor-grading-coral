import os
import glob
import shutil
import random
from tqdm import tqdm

PROCESSED_DIR = "./processed_dataset"
TRAIN_RATIO = 0.75
VAL_RATIO = 0.15
TEST_RATIO = 0.10

def split_dataset():
    grades = ["LGG", "HGG"]
    
    for grade in grades:
        print(f"\nProcessing {grade}...")
        grade_dir = os.path.join(PROCESSED_DIR, grade)
        if not os.path.exists(grade_dir): 
            print(f"Could not find {grade_dir}, skipping.")
            continue

        all_images = glob.glob(os.path.join(grade_dir, "*.jpg"))
        
        patient_ids = list(set([os.path.basename(img).split("_slice")[0] for img in all_images]))
        random.shuffle(patient_ids)
        
        total_patients = len(patient_ids)
        train_end = int(total_patients * TRAIN_RATIO)
        val_end = train_end + int(total_patients * VAL_RATIO)
        
        train_patients = set(patient_ids[:train_end])
        val_patients = set(patient_ids[train_end:val_end])
        test_patients = set(patient_ids[val_end:])
        
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(PROCESSED_DIR, split, grade), exist_ok=True)
            
        for img_path in tqdm(all_images, desc=f"Moving {grade} images"):
            filename = os.path.basename(img_path)
            pid = filename.split("_slice")[0]
            
            if pid in train_patients:
                dest = os.path.join(PROCESSED_DIR, 'train', grade, filename)
            elif pid in val_patients:
                dest = os.path.join(PROCESSED_DIR, 'val', grade, filename)
            else:
                dest = os.path.join(PROCESSED_DIR, 'test', grade, filename)
                
            shutil.move(img_path, dest)
            
    for grade in grades:
        old_dir = os.path.join(PROCESSED_DIR, grade)
        if os.path.exists(old_dir) and not os.listdir(old_dir):
            os.rmdir(old_dir)
            
    print("\nPatient-Level Split Complete!")

if __name__ == "__main__":
    random.seed(42)
    split_dataset()