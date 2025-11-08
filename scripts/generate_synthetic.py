# scripts/generate_synthetic.py
# Creates simple synthetic "oil spill" images and binary masks for quick testing.
# Usage: py scripts\generate_synthetic.py

from PIL import Image, ImageDraw, ImageFilter
import random
import os

OUT_IM_DIR = "data/raw"
OUT_MASK_DIR = "data/annotations"
NUM_IMAGES = 20
IMG_SIZE = (512, 512)

os.makedirs(OUT_IM_DIR, exist_ok=True)
os.makedirs(OUT_MASK_DIR, exist_ok=True)

def random_blob(draw, w, h, fill_color, jitter=60):
    # draw several overlapping ellipses to create an irregular blob
    for _ in range(random.randint(3, 7)):
        rw = random.randint(w//6, w//2)
        rh = random.randint(h//12, h//3)
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        bbox = [cx-rw//2, cy-rh//2, cx+rw//2, cy+rh//2]
        draw.ellipse(bbox, fill=fill_color)

for i in range(NUM_IMAGES):
    # create base water-like background (bluish)
    img = Image.new("RGB", IMG_SIZE, (20, 80, 150))
    draw_img = ImageDraw.Draw(img)

    # slightly vary background by drawing light waves
    for _ in range(15):
        x0 = random.randint(0, IMG_SIZE[0])
        y0 = random.randint(0, IMG_SIZE[1])
        x1 = x0 + random.randint(50, 200)
        y1 = y0 + random.randint(2, 8)
        draw_img.line((x0,y0,x1,y1), fill=(30,100,170), width=random.randint(1,2))

    # create mask with blob(s)
    mask = Image.new("L", IMG_SIZE, 0)
    draw_mask = ImageDraw.Draw(mask)
    random_blob(draw_mask, IMG_SIZE[0], IMG_SIZE[1], fill_color=255)

    # blur and erode mask a bit for realistic edges
    mask = mask.filter(ImageFilter.GaussianBlur(radius=4))

    # create an oil appearance overlay by darkening + rainbow tint where mask>0
    overlay = Image.new("RGB", IMG_SIZE, (0,0,0))
    draw_ov = ImageDraw.Draw(overlay)
    # draw some colored bands to simulate thin film iridescence
    for t in range(3):
        tint = (random.randint(0,80), random.randint(50,200), random.randint(100,255))
        temp = Image.new("RGBA", IMG_SIZE, (0,0,0,0))
        dtemp = ImageDraw.Draw(temp)
        # draw several translucent ellipses inside mask bounds
        for _ in range(random.randint(1,3)):
            rw = random.randint(80, 250)
            rh = random.randint(20, 120)
            cx = random.randint(0, IMG_SIZE[0])
            cy = random.randint(0, IMG_SIZE[1])
            bbox = [cx-rw//2, cy-rh//2, cx+rw//2, cy+rh//2]
            dtemp.ellipse(bbox, fill=tint+(60,))
        overlay = Image.alpha_composite(overlay.convert("RGBA"), temp).convert("RGB")

    # composite overlay only where mask is present
    mask_norm = mask.point(lambda p: 255 if p>50 else 0)
    img.paste(overlay, (0,0), mask_norm)

    # add a little sheen (bright thin region) by pasting a blurred white patch
    sheen = Image.new("RGBA", IMG_SIZE, (255,255,255,0))
    d = ImageDraw.Draw(sheen)
    for _ in range(random.randint(0,2)):
        rw = random.randint(80, 220)
        rh = random.randint(8, 40)
        cx = random.randint(0, IMG_SIZE[0])
        cy = random.randint(0, IMG_SIZE[1])
        bbox = [cx-rw//2, cy-rh//2, cx+rw//2, cy+rh//2]
        d.ellipse(bbox, fill=(255,255,255,100))
    sheen = sheen.filter(ImageFilter.GaussianBlur(radius=6))
    img = Image.alpha_composite(img.convert("RGBA"), sheen).convert("RGB")

    # final gentle blur to simulate camera
    img = img.filter(ImageFilter.GaussianBlur(radius=1))

    # save image and mask (mask as PNG)
    fname = f"sample_{i:03d}.jpg"
    maskname = f"sample_{i:03d}.png"
    img.save(os.path.join(OUT_IM_DIR, fname), quality=90)
    # threshold mask and save
    thresh_mask = mask.point(lambda p: 255 if p>80 else 0)
    thresh_mask.save(os.path.join(OUT_MASK_DIR, maskname))

    print(f"Saved {fname} and {maskname}")

print("Synthetic dataset generation complete. Files in data/raw and data/annotations")
