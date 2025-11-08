# src/train.py
import os
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm
from dataset import OilSpillDataset, get_train_transform, get_val_transform
from model import UNetLite
from utils import load_config, set_seed, save_checkpoint

def train(config_path='config.yaml'):
    cfg = load_config(config_path)
    set_seed(cfg.get('seed', 42))
    device = torch.device(cfg['device'] if torch.cuda.is_available() and cfg.get('device','cpu')=='cuda' else 'cpu')

    # Data dirs (change these as needed)
    train_images = 'data/raw'
    train_masks = 'data/annotations'

    train_ds = OilSpillDataset(train_images, train_masks, transform=get_train_transform(cfg['img_size']))
    val_ds = OilSpillDataset(train_images, train_masks, transform=get_val_transform(cfg['img_size']))  # placeholder - replace with real val split

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg['num_workers'])
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=cfg['num_workers'])

    model = UNetLite(n_channels=3, n_classes=1).to(device)
    criterion = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=cfg['learning_rate'])

    best_loss = float('inf')
    for epoch in range(cfg['num_epochs']):
        model.train()
        loop = tqdm(train_loader, desc=f"Train Epoch {epoch}")
        running_loss = 0.0
        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)
            preds = model(images)
            loss = criterion(preds, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = running_loss / max(1, len(train_loader))

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                preds = model(images)
                val_loss += criterion(preds, masks).item()
        val_loss /= max(1, len(val_loader))

        print(f"Epoch {epoch} Train Loss: {avg_loss:.4f} Val Loss: {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs(cfg['save_dir'], exist_ok=True)
            save_path = os.path.join(cfg['save_dir'], f"best_epoch_{epoch}.pth")
            save_checkpoint(model, optimizer, epoch, save_path)
            print(f"Saved best model to {save_path}")

if __name__ == '__main__':
    train()
