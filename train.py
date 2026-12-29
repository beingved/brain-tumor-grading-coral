import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, cohen_kappa_score
from tqdm import tqdm
import os

from src.dataset import get_dataloaders
from src.model import OrdinalConvNeXt
from coral_pytorch.dataset import levels_from_labelbatch 
from coral_pytorch.losses import coral_loss

# Settings sized for a 4 GB GPU
DATA_DIR = "./processed_dataset"
MICRO_BATCH = 8           # fits in 4 GB of VRAM
ACCUMULATION_STEPS = 4    # 8 x 4 = effective batch size of 32
EPOCHS = 20
LEARNING_RATE = 1e-4
NUM_CLASSES = 2 

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining on: {device}")
    
    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, batch_size=MICRO_BATCH)
    model = OrdinalConvNeXt(num_classes=NUM_CLASSES).to(device)
    
    # Strong weight decay to curb overfitting
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-1)
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda') # mixed precision
    best_qwk = -1.0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        model.train()
        train_loss = 0.0
        optimizer.zero_grad() 

        for i, (images, labels) in enumerate(tqdm(train_loader, desc="Training")):
            images, labels = images.to(device), labels.to(device)
            
            levels = levels_from_labelbatch(labels, num_classes=NUM_CLASSES).to(device)

            with torch.amp.autocast('cuda'):
                logits = model(images)
                loss = coral_loss(logits, levels) / ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            train_loss += (loss.item() * ACCUMULATION_STEPS)

            if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        scheduler.step()
        
        # --- VALIDATION ---
        model.eval()
        val_preds, val_truths = [], []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validating"):
                images, labels = images.to(device), labels.to(device)
                
                with torch.amp.autocast('cuda'):
                    logits = model(images)
                    probas = torch.sigmoid(logits)
                
                predicts = torch.sum(probas > 0.5, dim=1)
                val_preds.extend(predicts.cpu().numpy())
                val_truths.extend(labels.cpu().numpy())

        val_acc = accuracy_score(val_truths, val_preds)
        val_qwk = cohen_kappa_score(val_truths, val_preds, weights='quadratic')

        print(f"Train Loss: {train_loss/len(train_loader):.4f} | Val Acc: {val_acc*100:.2f}% | Val QWK: {val_qwk:.4f}")

        if val_qwk > best_qwk:
            best_qwk = val_qwk
            torch.save(model.state_dict(), "best_ordinal_model.pth")
            print("Saved new best model (by validation QWK).")

if __name__ == "__main__":
    train()