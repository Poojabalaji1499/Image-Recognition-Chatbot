from PIL import Image

def load_and_preprocess_image(image_path):
    """Loads an image and converts it to RGB format required by Transformers."""
    try:
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        return image
    except Exception as e:
        print(f"Error loading image: {e}")
        return None
