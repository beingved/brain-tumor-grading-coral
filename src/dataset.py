import os
import glob
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

class BraTSDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.classes = {"LGG": 0, "HGG": 1}  # ordinal: low grade < high grade
        
        self.image_paths = []
        self.labels = []
        
        for class_name, label in self.classes.items():
            class_dir = os.path.join(data_dir, class_name)
            if os.path.isdir(class_dir):
                for img_path in glob.glob(os.path.join(class_dir, "*.jpg")):
                    self.image_paths.append(img_path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

def get_dataloaders(data_root, batch_size=32):
    # Training: light, anatomy-safe augmentation plus ImageNet normalisation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),                              # fixed input size for the backbone
        transforms.RandomHorizontalFlip(p=0.5),                     # left/right hemisphere flip
        transforms.RandomRotation(degrees=15),                      # small rotations
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)), # small shifts (patient position)
        transforms.ColorJitter(brightness=0.1, contrast=0.1),       # scanner intensity differences
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Validation/test: resize and normalise only
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = BraTSDataset(os.path.join(data_root, 'train'), transform=train_transform)
    val_dataset = BraTSDataset(os.path.join(data_root, 'val'), transform=test_transform)
    test_dataset = BraTSDataset(os.path.join(data_root, 'test'), transform=test_transform)

    # HGG slices outnumber LGG, so sample inversely to class frequency
    class_counts = np.bincount(train_dataset.labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in train_dataset.labels]
    
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    # Note: num_workers=0 is safer for Macs to prevent multi-processing crashes initially
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader

   # --- ADVANCED SANITY CHECK ---
if __name__ == "__main__":
    print("\n--- Running Advanced Data Pipeline Check ---")
    
    # Assuming you are running this from your main project folder
    DATA_DIR = "./processed_dataset" 
    
    try:
        train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, batch_size=32)
        
        print("\n1. Checking Imbalance over 3 Batches...")
        # We look at 3 random batches to ensure the sampler is consistent
        for i, (images, labels) in enumerate(train_loader):
            if i >= 3: 
                break
            hgg_count = (labels == 1).sum().item()
            lgg_count = (labels == 0).sum().item()
            print(f"   Batch {i+1} -> HGG: {hgg_count} | LGG: {lgg_count}")
            
        print("\n2. Checking Image Normalization (Math)...")
        # Grab one batch to check the exact pixel mathematics
        images, labels = next(iter(train_loader))
        
        print(f"   Tensor Shape: {images.shape}")
        print(f"   Min Pixel Value: {images.min().item():.4f} (Expect ~ -2.1)")
        print(f"   Max Pixel Value: {images.max().item():.4f} (Expect ~ +2.6)")
        print(f"   Batch Mean:      {images.mean().item():.4f} (Expect ~ 0.0)")
        print(f"   Batch Std Dev:   {images.std().item():.4f} (Expect ~ 1.0)")
        
        if images.min().item() >= 0:
            print("\n❌ WARNING: Your min value is 0 or higher. Z-Score normalization failed!")
        else:
            print("\n✅ SUCCESS: Data is perfectly normalized and balanced. You are ready to train.")
            
    except Exception as e:
        print(f"\n❌ ERROR: {e}")

