"""
Integration tests for end-to-end mosaic generation.
"""
import pytest
import os
import tempfile
from PIL import Image


class TestMosaicGeneration:
    """End-to-end tests for mosaic generation."""

    def test_generate_small_mosaic(self, temp_image_folder_large):
        """Test generating a small mosaic."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        # Create a simple target image
        target = Image.new('RGB', (100, 100), color=(255, 0, 0))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        # Create output path
        output_path = os.path.join(temp_image_folder_large, 'output.png')

        # Generate mosaic
        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(2, 2),
            reuse_images=True,
            use_edge_detection=False,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        mosaic = gen.generate_mosaic(target_path, output_path, auto_name=False)

        # Verify output
        assert mosaic is not None
        assert os.path.exists(output_path)
        assert mosaic.size == (100, 100)  # 2x2 grid * 50px tiles

    def test_mosaic_dimensions_match_grid(self, temp_image_folder_large):
        """Test that mosaic dimensions match grid size * tile size."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (200, 150), color=(0, 255, 0))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        output_path = os.path.join(temp_image_folder_large, 'output.png')

        gen = PhotoMosaicGenerator(
            tile_size=25,
            grid_size=(4, 3),  # 4 wide, 3 tall
            reuse_images=True,
            use_edge_detection=False,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        mosaic = gen.generate_mosaic(target_path, output_path, auto_name=False)

        # 4 * 25 = 100 width, 3 * 25 = 75 height
        assert mosaic.size == (100, 75)

    def test_mosaic_with_edge_detection(self, temp_image_folder_large):
        """Test mosaic generation with edge detection enabled."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (100, 100), color=(128, 128, 128))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        output_path = os.path.join(temp_image_folder_large, 'output.png')

        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(2, 2),
            reuse_images=True,
            use_edge_detection=True,
            fast_mode=False,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        mosaic = gen.generate_mosaic(target_path, output_path, auto_name=False)

        assert mosaic is not None
        assert os.path.exists(output_path)

    def test_mosaic_no_reuse(self, temp_image_folder_large):
        """Test mosaic generation without image reuse."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (100, 100), color=(200, 100, 50))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        output_path = os.path.join(temp_image_folder_large, 'output.png')

        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(2, 2),  # Only 4 tiles needed
            reuse_images=False,
            use_edge_detection=False,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        mosaic = gen.generate_mosaic(target_path, output_path, auto_name=False)

        assert mosaic is not None

    def test_auto_naming_creates_unique_file(self, temp_image_folder_large):
        """Test that auto_name creates unique filenames."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (50, 50), color=(100, 100, 100))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(1, 1),
            reuse_images=True,
            use_edge_detection=False,
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)

        # Generate first mosaic with auto naming
        output_base = os.path.join(temp_image_folder_large, 'mosaic.png')
        mosaic1 = gen.generate_mosaic(target_path, output_base, auto_name=True)

        # Generate second mosaic
        mosaic2 = gen.generate_mosaic(target_path, output_base, auto_name=True)

        # Both should exist with different names
        assert mosaic1 is not None
        assert mosaic2 is not None

        # Check that at least one numbered file exists
        files = os.listdir(temp_image_folder_large)
        mosaic_files = [f for f in files if f.startswith('mosaic_') and f.endswith('.png')]
        assert len(mosaic_files) >= 1


class TestMosaicOutput:
    """Tests for mosaic output characteristics."""

    def test_output_is_rgb_image(self, temp_image_folder_large):
        """Test that output mosaic is RGB mode."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (50, 50), color=(50, 100, 150))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        output_path = os.path.join(temp_image_folder_large, 'output.png')

        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(1, 1),
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        mosaic = gen.generate_mosaic(target_path, output_path, auto_name=False)

        assert mosaic.mode == 'RGB'

    def test_saved_file_is_valid_image(self, temp_image_folder_large):
        """Test that saved file can be opened as valid image."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        target = Image.new('RGB', (50, 50), color=(75, 125, 175))
        target_path = os.path.join(temp_image_folder_large, 'target.png')
        target.save(target_path)

        output_path = os.path.join(temp_image_folder_large, 'output.png')

        gen = PhotoMosaicGenerator(
            tile_size=50,
            grid_size=(1, 1),
            use_parallel=False
        )
        gen.load_input_photos(temp_image_folder_large, use_cache=False)
        gen.generate_mosaic(target_path, output_path, auto_name=False)

        # Try to open the saved file
        loaded = Image.open(output_path)
        assert loaded.size == (50, 50)
        loaded.close()


class TestErrorHandling:
    """Tests for error handling in mosaic generation."""

    def test_missing_target_image_raises_error(self, temp_image_folder_large):
        """Test that missing target image raises FileNotFoundError."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        gen = PhotoMosaicGenerator(tile_size=50, use_parallel=False)
        gen.load_input_photos(temp_image_folder_large, use_cache=False)

        with pytest.raises(FileNotFoundError):
            gen.generate_mosaic("nonexistent_image.png", "output.png")

    def test_empty_input_folder_raises_error(self):
        """Test that empty input folder raises ValueError."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        with tempfile.TemporaryDirectory() as empty_dir:
            gen = PhotoMosaicGenerator(tile_size=50)

            with pytest.raises(ValueError, match="No valid photos"):
                gen.load_input_photos(empty_dir, use_cache=False)

    def test_nonexistent_input_folder_raises_error(self):
        """Test that nonexistent input folder raises error."""
        from photo_mosaic_generator import PhotoMosaicGenerator

        gen = PhotoMosaicGenerator(tile_size=50)

        with pytest.raises((FileNotFoundError, OSError)):
            gen.load_input_photos("/nonexistent/path/to/photos", use_cache=False)
