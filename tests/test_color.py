"""
Tests for color calculation functionality.
"""
import pytest
from PIL import Image
import numpy as np


class TestCalculateAverageColor:
    """Tests for _calculate_average_color method."""

    def test_solid_red_image(self, generator, solid_red_image):
        """Test that a solid red image returns (255, 0, 0)."""
        color = generator._calculate_average_color(solid_red_image)
        assert color == (255, 0, 0)

    def test_solid_green_image(self, generator, solid_green_image):
        """Test that a solid green image returns (0, 255, 0)."""
        color = generator._calculate_average_color(solid_green_image)
        assert color == (0, 255, 0)

    def test_solid_blue_image(self, generator, solid_blue_image):
        """Test that a solid blue image returns (0, 0, 255)."""
        color = generator._calculate_average_color(solid_blue_image)
        assert color == (0, 0, 255)

    def test_solid_white_image(self, generator, solid_white_image):
        """Test that a solid white image returns (255, 255, 255)."""
        color = generator._calculate_average_color(solid_white_image)
        assert color == (255, 255, 255)

    def test_solid_black_image(self, generator, solid_black_image):
        """Test that a solid black image returns (0, 0, 0)."""
        color = generator._calculate_average_color(solid_black_image)
        assert color == (0, 0, 0)

    def test_gradient_image(self, generator, gradient_image):
        """Test that a gradient image returns middle gray value."""
        color = generator._calculate_average_color(gradient_image)
        # Gradient from 0 to 255, average should be around 127
        assert 120 <= color[0] <= 135
        assert 120 <= color[1] <= 135
        assert 120 <= color[2] <= 135

    def test_returns_tuple(self, generator, solid_red_image):
        """Test that the result is a tuple."""
        color = generator._calculate_average_color(solid_red_image)
        assert isinstance(color, tuple)
        assert len(color) == 3

    def test_returns_integers(self, generator, solid_red_image):
        """Test that all color values are integers."""
        color = generator._calculate_average_color(solid_red_image)
        assert all(isinstance(c, (int, np.integer)) for c in color)

    def test_half_red_half_green(self, generator):
        """Test image that is half red, half green."""
        img = Image.new('RGB', (50, 50))
        pixels = img.load()
        for x in range(50):
            for y in range(50):
                if x < 25:
                    pixels[x, y] = (255, 0, 0)
                else:
                    pixels[x, y] = (0, 255, 0)

        color = generator._calculate_average_color(img)
        # Should be approximately (127, 127, 0)
        assert 120 <= color[0] <= 135
        assert 120 <= color[1] <= 135
        assert color[2] == 0

    def test_custom_color(self, generator):
        """Test with a custom specific color."""
        custom_color = (100, 150, 200)
        img = Image.new('RGB', (50, 50), color=custom_color)
        color = generator._calculate_average_color(img)
        assert color == custom_color


class TestColorDistance:
    """Tests for color distance calculations (implicit in matching)."""

    def test_same_colors_zero_distance(self):
        """Verify that identical colors have zero distance."""
        color1 = np.array([100, 150, 200], dtype=np.float32)
        color2 = np.array([100, 150, 200], dtype=np.float32)
        distance = np.sqrt(np.sum((color1 - color2) ** 2))
        assert distance == 0.0

    def test_max_distance_black_white(self):
        """Verify maximum distance between black and white."""
        black = np.array([0, 0, 0], dtype=np.float32)
        white = np.array([255, 255, 255], dtype=np.float32)
        distance = np.sqrt(np.sum((black - white) ** 2))
        # Max distance is sqrt(255^2 + 255^2 + 255^2) = 441.67
        assert 441 <= distance <= 442

    def test_single_channel_distance(self):
        """Test distance when only one channel differs."""
        color1 = np.array([0, 0, 0], dtype=np.float32)
        color2 = np.array([255, 0, 0], dtype=np.float32)
        distance = np.sqrt(np.sum((color1 - color2) ** 2))
        assert distance == 255.0
