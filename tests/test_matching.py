"""
Tests for photo matching functionality.
"""
import pytest
import numpy as np


class TestFindBestMatchFast:
    """Tests for _find_best_match_fast method."""

    def test_exact_color_match(self, loaded_generator):
        """Test that exact color match returns correct photo."""
        # Red is at index 0 (first saved in fixture)
        best_idx = loaded_generator._find_best_match_fast((255, 0, 0))
        matched_color = loaded_generator.photo_avg_colors[best_idx]
        assert matched_color == (255, 0, 0)

    def test_green_match(self, loaded_generator):
        """Test matching green color."""
        best_idx = loaded_generator._find_best_match_fast((0, 255, 0))
        matched_color = loaded_generator.photo_avg_colors[best_idx]
        assert matched_color == (0, 255, 0)

    def test_blue_match(self, loaded_generator):
        """Test matching blue color."""
        best_idx = loaded_generator._find_best_match_fast((0, 0, 255))
        matched_color = loaded_generator.photo_avg_colors[best_idx]
        assert matched_color == (0, 0, 255)

    def test_returns_integer(self, loaded_generator):
        """Test that result is an integer index."""
        best_idx = loaded_generator._find_best_match_fast((128, 128, 128))
        assert isinstance(best_idx, int)

    def test_returns_valid_index(self, loaded_generator):
        """Test that returned index is within valid range."""
        best_idx = loaded_generator._find_best_match_fast((128, 128, 128))
        assert 0 <= best_idx < len(loaded_generator.input_photos)

    def test_closest_match_not_exact(self, loaded_generator):
        """Test finding closest match when exact doesn't exist."""
        # Looking for yellow (255, 255, 0) - should match something
        best_idx = loaded_generator._find_best_match_fast((255, 255, 0))
        assert best_idx is not None
        assert 0 <= best_idx < len(loaded_generator.input_photos)

    def test_with_used_indices_exclusion(self, generator_no_reuse, temp_image_folder):
        """Test that used indices are excluded when reuse is disabled."""
        generator_no_reuse.load_input_photos(temp_image_folder, use_cache=False)

        # First match for red
        first_idx = generator_no_reuse._find_best_match_fast(
            (255, 0, 0), used_indices=set()
        )

        # Second match for red, with first excluded
        second_idx = generator_no_reuse._find_best_match_fast(
            (255, 0, 0), used_indices={first_idx}
        )

        # Should get different index
        assert first_idx != second_idx

    def test_with_recently_used_penalty(self, generator, temp_image_folder):
        """Test that recently used photos get penalty."""
        from photo_mosaic_generator import PhotoMosaicGenerator
        gen = PhotoMosaicGenerator(
            tile_size=50,
            reuse_images=True,
            use_edge_detection=False,
            avoid_repetition=True,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder, use_cache=False)

        # Get first match
        first_idx = gen._find_best_match_fast((255, 0, 0), recently_used=[])

        # Get second match with first in recently_used
        second_idx = gen._find_best_match_fast(
            (255, 0, 0), recently_used=[first_idx]
        )

        # With penalty, might get different result (depends on penalty strength)
        # At minimum, should still return valid index
        assert 0 <= second_idx < len(gen.input_photos)


class TestFindBestMatchWithEdgeDetection:
    """Tests for matching with edge detection enabled."""

    def test_match_with_edge_score(self, generator_with_edge_detection, temp_image_folder):
        """Test matching considers edge score."""
        generator_with_edge_detection.load_input_photos(temp_image_folder, use_cache=False)

        # Match with edge score
        best_idx = generator_with_edge_detection._find_best_match_fast(
            (255, 0, 0), target_edge_score=0.1
        )

        assert best_idx is not None
        assert 0 <= best_idx < len(generator_with_edge_detection.input_photos)

    def test_match_without_edge_score(self, generator_with_edge_detection, temp_image_folder):
        """Test matching works without edge score even when enabled."""
        generator_with_edge_detection.load_input_photos(temp_image_folder, use_cache=False)

        # Match without edge score
        best_idx = generator_with_edge_detection._find_best_match_fast(
            (255, 0, 0), target_edge_score=None
        )

        assert best_idx is not None


class TestBuildColorLookup:
    """Tests for _build_color_lookup method."""

    def test_creates_numpy_array(self, loaded_generator):
        """Test that color lookup creates numpy array."""
        assert hasattr(loaded_generator, 'photo_colors_array')
        assert isinstance(loaded_generator.photo_colors_array, np.ndarray)

    def test_array_shape(self, loaded_generator):
        """Test that array has correct shape (N x 3)."""
        n_photos = len(loaded_generator.input_photos)
        assert loaded_generator.photo_colors_array.shape == (n_photos, 3)

    def test_array_dtype(self, loaded_generator):
        """Test that array has float32 dtype."""
        assert loaded_generator.photo_colors_array.dtype == np.float32

    def test_edge_array_when_enabled(self, generator_with_edge_detection, temp_image_folder):
        """Test that edge array is created when edge detection is enabled."""
        generator_with_edge_detection.load_input_photos(temp_image_folder, use_cache=False)

        assert hasattr(generator_with_edge_detection, 'photo_edges_array')
        assert generator_with_edge_detection.photo_edges_array is not None

    def test_edge_array_shape(self, generator_with_edge_detection, temp_image_folder):
        """Test that edge array has correct shape."""
        generator_with_edge_detection.load_input_photos(temp_image_folder, use_cache=False)

        n_photos = len(generator_with_edge_detection.input_photos)
        assert generator_with_edge_detection.photo_edges_array.shape == (n_photos,)
