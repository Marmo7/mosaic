"""
Tests for caching functionality.
"""
import pytest
import os


class TestGetCacheKey:
    """Tests for _get_cache_key method."""

    def test_returns_string(self, generator):
        """Test that cache key is a string."""
        key = generator._get_cache_key("/some/path")
        assert isinstance(key, str)

    def test_starts_with_cache_prefix(self, generator):
        """Test that cache key starts with 'cache_'."""
        key = generator._get_cache_key("/some/path")
        assert key.startswith("cache_")

    def test_ends_with_pkl(self, generator):
        """Test that cache key ends with .pkl extension."""
        key = generator._get_cache_key("/some/path")
        assert key.endswith(".pkl")

    def test_same_path_same_key(self, generator):
        """Test that same path produces same key."""
        key1 = generator._get_cache_key("/some/path")
        key2 = generator._get_cache_key("/some/path")
        assert key1 == key2

    def test_different_paths_different_keys(self, generator):
        """Test that different paths produce different keys."""
        key1 = generator._get_cache_key("/path/one")
        key2 = generator._get_cache_key("/path/two")
        assert key1 != key2

    def test_different_tile_sizes_different_keys(self):
        """Test that different tile sizes produce different keys."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        gen1 = PhotoMosaicGenerator(tile_size=50)
        gen2 = PhotoMosaicGenerator(tile_size=100)

        key1 = gen1._get_cache_key("/same/path")
        key2 = gen2._get_cache_key("/same/path")

        assert key1 != key2

    def test_edge_detection_affects_key(self):
        """Test that edge detection setting affects cache key."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        gen1 = PhotoMosaicGenerator(use_edge_detection=True, fast_mode=False)
        gen2 = PhotoMosaicGenerator(use_edge_detection=False)

        key1 = gen1._get_cache_key("/same/path")
        key2 = gen2._get_cache_key("/same/path")

        assert key1 != key2


class TestSaveAndLoadCache:
    """Tests for cache save and load functionality."""

    def test_save_cache_creates_file(self, generator, temp_image_folder, temp_cache_folder):
        """Test that saving cache creates a file."""
        generator.cache_folder = temp_cache_folder
        generator.load_input_photos(temp_image_folder, use_cache=False)

        cache_key = generator._get_cache_key(temp_image_folder)
        generator._save_cache(cache_key)

        cache_path = os.path.join(temp_cache_folder, cache_key)
        assert os.path.exists(cache_path)

    def test_load_cache_restores_data(self, generator, temp_image_folder, temp_cache_folder):
        """Test that loading cache restores photo data."""
        generator.cache_folder = temp_cache_folder
        generator.load_input_photos(temp_image_folder, use_cache=False)

        # Save original data
        original_count = len(generator.input_photos)
        original_colors = generator.photo_avg_colors.copy()

        cache_key = generator._get_cache_key(temp_image_folder)
        generator._save_cache(cache_key)

        # Clear data
        generator.input_photos = []
        generator.photo_avg_colors = []
        generator.photo_edge_scores = []

        # Load from cache
        result = generator._load_cache(cache_key)

        assert result is True
        assert len(generator.input_photos) == original_count
        assert generator.photo_avg_colors == original_colors

    def test_load_nonexistent_cache_returns_false(self, generator, temp_cache_folder):
        """Test that loading nonexistent cache returns False."""
        generator.cache_folder = temp_cache_folder
        result = generator._load_cache("nonexistent_cache.pkl")
        assert result is False

    def test_cache_invalidation_on_tile_size_change(self, temp_image_folder, temp_cache_folder):
        """Test that cache is invalidated when tile size changes."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        # Create and save cache with tile_size=50
        gen1 = PhotoMosaicGenerator(tile_size=50, use_edge_detection=False)
        gen1.cache_folder = temp_cache_folder
        gen1.load_input_photos(temp_image_folder, use_cache=False)
        cache_key = gen1._get_cache_key(temp_image_folder)
        gen1._save_cache(cache_key)

        # Try to load with different tile_size
        gen2 = PhotoMosaicGenerator(tile_size=100, use_edge_detection=False)
        gen2.cache_folder = temp_cache_folder

        # Should get different cache key, so load should fail
        cache_key2 = gen2._get_cache_key(temp_image_folder)
        result = gen2._load_cache(cache_key2)

        assert result is False  # Different key = no cache found

    def test_cache_stores_edge_scores(self, temp_image_folder, temp_cache_folder):
        """Test that cache stores edge scores when edge detection is enabled."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        gen = PhotoMosaicGenerator(
            tile_size=50,
            use_edge_detection=True,
            fast_mode=False
        )
        gen.cache_folder = temp_cache_folder
        gen.load_input_photos(temp_image_folder, use_cache=False)

        original_edge_scores = gen.photo_edge_scores.copy()
        cache_key = gen._get_cache_key(temp_image_folder)
        gen._save_cache(cache_key)

        # Clear and reload
        gen.input_photos = []
        gen.photo_avg_colors = []
        gen.photo_edge_scores = []

        result = gen._load_cache(cache_key)

        assert result is True
        assert gen.photo_edge_scores == original_edge_scores


class TestCacheIntegration:
    """Integration tests for caching during photo loading."""

    def test_load_uses_cache_when_available(self, generator, temp_image_folder, temp_cache_folder):
        """Test that load_input_photos uses cache when available."""
        generator.cache_folder = temp_cache_folder

        # First load - creates cache
        generator.load_input_photos(temp_image_folder, use_cache=True)
        first_load_count = len(generator.input_photos)

        # Clear data
        generator.input_photos = []
        generator.photo_avg_colors = []
        generator.photo_edge_scores = []

        # Second load - should use cache
        generator.load_input_photos(temp_image_folder, use_cache=True)

        assert len(generator.input_photos) == first_load_count

    def test_load_without_cache(self, generator, temp_image_folder, temp_cache_folder):
        """Test that load_input_photos works without cache."""
        generator.cache_folder = temp_cache_folder
        generator.load_input_photos(temp_image_folder, use_cache=False)

        assert len(generator.input_photos) == 3  # red, green, blue from fixture
