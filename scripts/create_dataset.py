# scripts/create_dataset.py
# Converts polygon JSON annotations (labelme style) to binary masks
import os
from PIL import Image, ImageDraw
import json
import argparse

def json_to_mask(img_path, annot_json, out_mask_path):
    img = Image.open(img_path)
    w,h = img.size
    mask = Image.new('L', (w,h), 0)
    with open(annot_json) as f:
        data = json.load(f)
    # labelme-like shapes
    for shape in data.get('shapes', []):
        pts = [(int(x), int(y)) for x,y in shape.get('points', [])]
        if pts:
            ImageDraw.Draw(mask).polygon(pts, outline=1, fill=1)
    mask.save(out_mask_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img', required=True)
    parser.add_argument('--json', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    json_to_mask(args.img, args.json, args.out)
    print('Saved mask to', args.out)
