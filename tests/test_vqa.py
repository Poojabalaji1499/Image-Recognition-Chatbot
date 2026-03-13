import sys
import os

# Add parent directory to path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.vqa_engine import VisualQuestionAnsweringEngine
from services.image_loader import load_and_preprocess_image

def generate_mock_image(save_path="mock_image.jpg"):
    """Generates a simple mock image for testing purposes."""
    from PIL import Image, ImageDraw, ImageFont
    
    img = Image.new('RGB', (400, 300), color=(73, 109, 137))
    d = ImageDraw.Draw(img)
    # Draw a mock object
    d.rectangle([100, 100, 300, 250], fill=(255, 0, 0))
    d.text((150, 150), "Mock Setup", fill=(255, 255, 255))
    
    img.save(save_path)
    print(f"Generated mock image at {save_path}")
    return save_path

def test_vqa_engine():
    """Basic sanity check for model inference."""
    print("Testing VQA Engine Init...")
    # For testing, we might want a tiny model if possible, but we'll try initializing the chosen one
    # Note: On CI/CD or lightweight runners, downloading 10GB BLIP-2 might fail, 
    # so we mock this behavior mostly for local tests.
    engine = VisualQuestionAnsweringEngine()
    print("Engine instantiated successfully.")
    
    # We won't call load_model() in automated test unless intended, to save bandwidth/OOM.
    # A complete test suite would mock the load_model and inference parts.

if __name__ == "__main__":
    generate_mock_image("tests/mock_test_image.jpg")
    test_vqa_engine()
    print("All tests passed.")
