"""
Script to generate all synthetic test images for the QA test suite.
Run this once before running pytest.
"""
import os
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "test_images")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save(img, name):
    path = os.path.join(OUTPUT_DIR, name)
    img.save(path)
    print(f"  Created: {name}")
    return path

# 1. Normal cyclist scene
def make_cyclist():
    img = Image.new("RGB", (640, 480), color=(135, 206, 235))  # sky blue
    d = ImageDraw.Draw(img)
    # ground
    d.rectangle([0, 380, 640, 480], fill=(76, 153, 0))
    # bicycle wheels
    d.ellipse([200, 300, 290, 390], outline=(30, 30, 30), width=8)
    d.ellipse([350, 300, 440, 390], outline=(30, 30, 30), width=8)
    # frame
    d.line([245, 345, 320, 280, 395, 345], fill=(30, 30, 30), width=6)
    d.line([320, 280, 245, 345], fill=(30, 30, 30), width=6)
    # rider body
    d.ellipse([305, 240, 335, 275], fill=(255, 200, 150))  # head
    d.rectangle([308, 275, 330, 330], fill=(255, 0, 0))    # torso (red shirt)
    d.line([319, 330, 310, 370], fill=(30, 30, 30), width=4)  # legs
    d.line([319, 330, 330, 370], fill=(30, 30, 30), width=4)
    d.text((20, 20), "Cycling Scene", fill=(0, 0, 0))
    return save(img, "cyclist.jpg")

# 2. Brand logo image
def make_brand():
    img = Image.new("RGB", (400, 300), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([50, 80, 350, 220], fill=(234, 67, 53))   # red box
    d.text((120, 130), "BRAND LOGO", fill=(255, 255, 255))
    d.text((140, 160), "MODEL XYZ", fill=(255, 255, 0))
    return save(img, "brand_logo.jpg")

# 3. Blurry image
def make_blurry():
    img = make_base_scene()
    blurry = img.filter(ImageFilter.GaussianBlur(radius=8))
    return save(blurry, "blurry.jpg")

# 4. Crowded scene
def make_crowded():
    img = Image.new("RGB", (640, 480), color=(200, 200, 200))
    d = ImageDraw.Draw(img)
    for i in range(15):
        x = (i % 5) * 120 + 20
        y = (i // 5) * 140 + 30
        # person silhouette
        d.ellipse([x+30, y, x+60, y+30], fill=(255, 200, 150))
        d.rectangle([x+32, y+30, x+58, y+100], fill=(random_color(i)))
    d.text((10, 10), "Crowd Scene", fill=(0, 0, 0))
    return save(img, "crowded.jpg")

def random_color(seed):
    colors = [(255,0,0),(0,0,255),(0,200,0),(200,0,200),(255,165,0),(0,200,200)]
    return colors[seed % len(colors)]

# 5. OCR / Text image
def make_text_image():
    img = Image.new("RGB", (500, 300), color=(245, 245, 220))
    d = ImageDraw.Draw(img)
    d.text((50, 50),  "STOP",        fill=(200, 0, 0))
    d.text((50, 110), "Speed: 60 km/h", fill=(0, 0, 0))
    d.text((50, 170), "EXIT ->",      fill=(0, 100, 0))
    return save(img, "text_scene.jpg")

# 6. Small objects scene
def make_small_objects():
    img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    # tiny dots scattered
    for i in range(20):
        x = i * 30 + 10
        y = (i % 4) * 80 + 60
        d.ellipse([x, y, x+4, y+4], fill=(255, 0, 0))
    d.text((10, 10), "Small Objects", fill=(0, 0, 0))
    return save(img, "small_objects.jpg")

# 7. Oversized dummy (will be > 5MB via white image uncompressed — but JPEG compresses well)
# Instead we'll write a large PNG
def make_large_image():
    img = Image.new("RGB", (4000, 4000), color=(128, 0, 128))
    path = os.path.join(OUTPUT_DIR, "large_image.png")
    img.save(path, format="PNG")
    print("  Created: large_image.png")
    return path

def make_base_scene():
    img = Image.new("RGB", (640, 480), color=(100, 149, 237))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 380, 640, 480], fill=(34, 139, 34))
    d.ellipse([200, 280, 440, 380], fill=(255, 200, 100))
    return img

if __name__ == "__main__":
    print("Generating test images...")
    make_cyclist()
    make_brand()
    make_blurry()
    make_crowded()
    make_text_image()
    make_small_objects()
    make_large_image()
    print(f"\nDone. All images saved to: {OUTPUT_DIR}")
