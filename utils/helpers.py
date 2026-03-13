import os

def check_image_size(image_path, max_size_mb=5):
    """Check if the image exceeds the maximum allowed size."""
    size_mb = os.path.getsize(image_path) / (1024 * 1024)
    return size_mb <= max_size_mb

def get_allowed_extensions():
    """Return allowed image extensions."""
    return ["png", "jpg", "jpeg", "webp"]
