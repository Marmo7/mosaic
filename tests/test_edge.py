"""
Tests for edge detection functionality.
"""
import pytest
from PIL import Image


class TestCalculateEdgeScore:
    """Tests for _calculate_edge_score method."""

    def test_solid_color_low_edge_score(self, generator_with_edge_detection, solid_red_image):
        """Test that a solid color image has very low edge score."""
        score = generator_with_edge_detection._calculate_edge_score(solid_red_image)
        # Solid color should have almost no edges
        assert score < 0.05

    def test_solid_white_low_edge_score(self, generator_with_edge_detection, solid_white_image):
        """Test that a solid white image has very low edge score."""
        score = generator_with_edge_detection._calculate_edge_score(solid_white_image)
        assert score < 0.05

    def test_solid_black_low_edge_score(self, generator_with_edge_detection, solid_black_image):
        """Test that a solid black image has very low edge score."""
        score = generator_with_edge_detection._calculate_edge_score(solid_black_image)
        assert score < 0.05

    def test_checkerboard_high_edge_score(self, generator_with_edge_detection, checkerboard_image):
        """Test that a checkerboard pattern has high edge score."""
        score = generator_with_edge_detection._calculate_edge_score(checkerboard_image)
        # Checkerboard should have many edges
        assert score > 0.1

    def test_gradient_medium_edge_score(self, generator_with_edge_detection, gradient_image):
        """Test that a gradient has low to medium edge score."""
        score = generator_with_edge_detection._calculate_edge_score(gradient_image)
        # Gradient has smooth transitions, should have low edges
        assert score < 0.15

    def test_returns_float(self, generator_with_edge_detection, solid_red_image):
        """Test that edge score is a float."""
        score = generator_with_edge_detection._calculate_edge_score(solid_red_image)
        assert isinstance(score, float)

    def test_score_in_valid_range(self, generator_with_edge_detection, checkerboard_image):
        """Test that edge score is between 0 and 1."""
        score = generator_with_edge_detection._calculate_edge_score(checkerboard_image)
        assert 0.0 <= score <= 1.0

    def test_vertical_lines_have_edges(self, generator_with_edge_detection):
        """Test that vertical lines pattern has edges."""
        img = Image.new('RGB', (50, 50))
        pixels = img.load()
        for x in range(50):
            for y in range(50):
                if x % 5 == 0:
                    pixels[x, y] = (255, 255, 255)
                else:
                    pixels[x, y] = (0, 0, 0)

        score = generator_with_edge_detection._calculate_edge_score(img)
        assert score > 0.05

    def test_horizontal_lines_have_edges(self, generator_with_edge_detection):
        """Test that horizontal lines pattern has edges."""
        img = Image.new('RGB', (50, 50))
        pixels = img.load()
        for x in range(50):
            for y in range(50):
                if y % 5 == 0:
                    pixels[x, y] = (255, 255, 255)
                else:
                    pixels[x, y] = (0, 0, 0)

        score = generator_with_edge_detection._calculate_edge_score(img)
        assert score > 0.05

    def test_diagonal_pattern(self, generator_with_edge_detection):
        """Test diagonal pattern edge detection."""
        img = Image.new('RGB', (50, 50))
        pixels = img.load()
        for x in range(50):
            for y in range(50):
                if (x + y) % 10 < 5:
                    pixels[x, y] = (255, 255, 255)
                else:
                    pixels[x, y] = (0, 0, 0)

        score = generator_with_edge_detection._calculate_edge_score(img)
        assert score > 0.05


class TestEdgeDetectionToggle:
    """Tests for edge detection enable/disable."""

    def test_edge_detection_disabled_by_default_in_fast_mode(self):
        """Test that fast mode disables edge detection."""
        from photo_mosaic_generator import PhotoMosaicGenerator
        gen = PhotoMosaicGenerator(fast_mode=True, use_edge_detection=True)
        assert gen.use_edge_detection is False

    def test_edge_detection_enabled_when_requested(self):
        """Test that edge detection can be enabled."""
        from photo_mosaic_generator import PhotoMosaicGenerator
        gen = PhotoMosaicGenerator(use_edge_detection=True, fast_mode=False)
        assert gen.use_edge_detection is True

    def test_edge_detection_disabled_when_requested(self):
        """Test that edge detection can be disabled."""
        from photo_mosaic_generator import PhotoMosaicGenerator
        gen = PhotoMosaicGenerator(use_edge_detection=False)
        assert gen.use_edge_detection is False
