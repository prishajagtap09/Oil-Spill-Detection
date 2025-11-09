# src/evaluate.py
import os
import numpy as np
import torch
import cv2
from glob import glob
from utils import load_config, load_checkpoint
from model import UNetLite

def iou_score(pred, target, eps=1e-7):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = (pred & target).sum()
    union = (pred | target).sum()
    return (inter + eps) / (union + eps)

def dice_score(pred, target, eps=1e-7):
    pred = pred.astype(bool)
    target = target.astype(bool)
    inter = (pred & target).sum()
    return (2 * inter + eps) / (pred.sum() + target.sum() + eps)

def evaluate(model_path, img_dir='data/raw', mask_dir='data/annotations', cfg_path='config.yaml'):
    cfg = load_config(cfg_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = UNetLite().to(device)
    load_checkpoint(model_path, model, map_location=device)
    model.eval()

    img_files = sorted(glob(os.path.join(img_dir, '*.jpg')))
    iou_list, dice_list = [], []


    for img_path in img_files:
        name = os.path.basename(img_path)
        mask_path = os.path.join(mask_dir, os.path.splitext(name)[0] + '.png')

        if not os.path.exists(mask_path):
            print(f"⚠️  Mask not found for {name}, skipping...")
            continue

        # Read and preprocess image
        img = cv2.imread(img_path)
        img_resized = cv2.resize(img, (cfg['img_size'], cfg['img_size']))
        img_rgb = img_resized[:, :, ::-1] / 255.0
        img_tensor = torch.tensor(np.transpose(img_rgb, (2, 0, 1))).float().unsqueeze(0).to(device)

        # Ground truth mask
        mask = cv2.imread(mask_path, 0)
        mask = cv2.resize(mask, (cfg['img_size'], cfg['img_size']))
        mask = (mask > 128).astype('uint8')

        # Predict
        with torch.no_grad():
            pred = model(img_tensor)[0, 0].cpu().numpy()
        pred_mask = (pred > cfg.get('threshold', 0.2)).astype('uint8')

        # Compute metrics
        iou = iou_score(pred_mask, mask)
        dice = dice_score(pred_mask, mask)

        iou_list.append(iou)
        dice_list.append(dice)
        print(f"{name}  IoU: {iou:.4f}  Dice: {dice:.4f}")

        if len(iou_list) > 0:
           print("\n📊 Final Evaluation Results")
           print(f"Average IoU:  {np.mean(iou_list):.4f}")
           print(f"Average Dice: {np.mean(dice_list):.4f}")

        # Save evaluation results
        import pandas as pd
        df = pd.DataFrame({
            'Image': [os.path.basename(f) for f in img_files],
            'IoU': iou_list,
            'Dice': dice_list
        })
        df.to_csv('evaluation_results.csv', index=False)
        print("💾 Saved results to evaluation_results.csv")

        with open('evaluation_summary.txt', 'w') as f:
            f.write("=== Oil Spill Detection Model Evaluation ===\n")
            f.write(f"Total images: {len(iou_list)}\n")
            f.write(f"Mean IoU:  {np.mean(iou_list):.4f}\n")
            f.write(f"Mean Dice: {np.mean(dice_list):.4f}\n")
            f.write("\nPer-Image Metrics:\n")
            for i, (iou, dice) in enumerate(zip(iou_list, dice_list)):
                f.write(f"{i+1:02d}. IoU: {iou:.4f}, Dice: {dice:.4f}\n")
        print("📝 Summary saved to evaluation_summary.txt")

    else:
        print("No matching images and masks found!")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: py src\\evaluate.py models\\checkpoints\\best_epoch_0.pth")
    else:
        evaluate(sys.argv[1])
