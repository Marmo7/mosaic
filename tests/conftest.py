"""
Shared fixtures for Photo Mosaic Generator tests.
"""
import pytest
import tempfile
import shutil
import os
import sys
from PIL import Image
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from photo_mosaic_generator import PhotoMosaicGenerator


@pytest.fixture
def solid_red_image():
    """Create a 50x50 solid red image."""
    img = Image.new('RGB', (50, 50), color=(255, 0, 0))
    return img


@pytest.fixture
def solid_green_image():
    """Create a 50x50 solid green image."""
    img = Image.new('RGB', (50, 50), color=(0, 255, 0))
    return img


@pytest.fixture
def solid_blue_image():
    """Create a 50x50 solid blue image."""
    img = Image.new('RGB', (50, 50), color=(0, 0, 255))
    return img


@pytest.fixture
def solid_white_image():
    """Create a 50x50 solid white image."""
    img = Image.new('RGB', (50, 50), color=(255, 255, 255))
    return img


@pytest.fixture
def solid_black_image():
    """Create a 50x50 solid black image."""
    img = Image.new('RGB', (50, 50), color=(0, 0, 0))
    return img


@pytest.fixture
def gradient_image():
    """Create a 50x50 horizontal gradient image (black to white)."""
    img = Image.new('RGB', (50, 50))
    pixels = img.load()
    for x in range(50):
        gray_value = int(x * 255 / 49)
        for y in range(50):
            pixels[x, y] = (gray_value, gray_value, gray_value)
    return img


@pytest.fixture
def checkerboard_image():
    """Create a 50x50 checkerboard pattern (high edge content)."""
    img = Image.new('RGB', (50, 50))
    pixels = img.load()
    for x in range(50):
        for y in range(50):
            if (x // 5 + y // 5) % 2 == 0:
                pixels[x, y] = (255, 255, 255)
            else:
                pixels[x, y] = (0, 0, 0)
    return img


@pytest.fixture
def temp_image_folder(solid_red_image, solid_green_image, solid_blue_image):
    """Create a temporary folder with test images."""
    temp_dir = tempfile.mkdtemp()

    # Save test images to the temp folder
    solid_red_image.save(os.path.join(temp_dir, 'red.png'))
    solid_green_image.save(os.path.join(temp_dir, 'green.png'))
    solid_blue_image.save(os.path.join(temp_dir, 'blue.png'))

    yield temp_dir

    # Cleanup after test
    shutil.rmtree(temp_dir)


@pytest.fixture
def temp_image_folder_large():
    """Create a temporary folder with many test images for mosaic generation."""
    temp_dir = tempfile.mkdtemp()

    # Create 20 images with various colors
    colors = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
        (128, 0, 0), (0, 128, 0), (0, 0, 128),
        (128, 128, 0), (128, 0, 128), (0, 128, 128),
        (255, 128, 0), (255, 0, 128), (128, 255, 0),
        (0, 255, 128), (128, 0, 255), (0, 128, 255),
        (255, 255, 255), (0, 0, 0)
    ]

    for i, color in enumerate(colors):
        img = Image.new('RGB', (50, 50), color=color)
        img.save(os.path.join(temp_dir, f'color_{i:02d}.png'))

    yield temp_dir

    # Cleanup after test
    shutil.rmtree(temp_dir)


@pytest.fixture
def temp_cache_folder():
    """Create a temporary folder for cache testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def generator():
    """Create a basic PhotoMosaicGenerator instance."""
    return PhotoMosaicGenerator(
        tile_size=50,
        reuse_images=True,
        use_edge_detection=False,
        avoid_repetition=False,
        use_parallel=False,
        use_variations=False
    )


@pytest.fixture
def generator_with_edge_detection():
    """Create a PhotoMosaicGenerator with edge detection enabled."""
    return PhotoMosaicGenerator(
        tile_size=50,
        reuse_images=True,
        use_edge_detection=True,
        avoid_repetition=False,
        use_parallel=False
    )


@pytest.fixture
def generator_no_reuse():
    """Create a PhotoMosaicGenerator that doesn't reuse images."""
    return PhotoMosaicGenerator(
        tile_size=50,
        reuse_images=False,
        use_edge_detection=False,
        avoid_repetition=False,
        use_parallel=False
    )


@pytest.fixture
def loaded_generator(generator, temp_image_folder):
    """Create a generator with photos already loaded."""
    generator.load_input_photos(temp_image_folder, use_cache=False)
    return generator
