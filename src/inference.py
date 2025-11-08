# src/inference.py
import cv2
import torch
import numpy as np
from model import UNetLite
from utils import load_config, load_checkpoint
import os

def predict_image(img_path, model_path, cfg_path='config.yaml'):
    cfg = load_config(cfg_path)
    device = torch.device('cpu') if not (torch.cuda.is_available() and cfg.get('device','cpu')=='cuda') else torch.device('cuda')
    model = UNetLite().to(device)
    load_checkpoint(model_path, model, map_location=device)
    model.eval()

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    ori = img.copy()
    img_resized = cv2.resize(img, (cfg['img_size'], cfg['img_size']))
    img_rgb = img_resized[:, :, ::-1] / 255.0
    img_tensor = np.transpose(img_rgb, (2,0,1)).astype('float32')
    img_tensor = torch.tensor(img_tensor).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_tensor)[0,0].cpu().numpy()
    pred_mask = (pred > cfg.get('threshold', 0.2)).astype('uint8') * 255
    pred_mask = cv2.resize(pred_mask, (ori.shape[1], ori.shape[0]))
    overlay = ori.copy()
    overlay[pred_mask==255] = (0,0,255)  # red overlay
    out = cv2.addWeighted(ori, 0.7, overlay, 0.3, 0)
    out_path = 'out_overlay.png'
    cv2.imwrite(out_path, out)
    print('Saved', out_path)

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 3:
        print("Usage: python src/inference.py <image_path> <model_path>")
    else:
        predict_image(sys.argv[1], sys.argv[2])
