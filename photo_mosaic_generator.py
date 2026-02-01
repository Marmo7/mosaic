"""
PHOTO MOSAIC GENERATOR
======================
This program takes a target image and recreates it using multiple smaller photos.
Each section of the target image is replaced with a photo that has a similar average color.

Required libraries: pillow, numpy
Install with: pip install pillow numpy
"""

# Import necessary libraries
from PIL import Image  # For loading and manipulating images
import numpy as np  # For mathematical operations on image data
import os  # For file and folder operations
from collections import defaultdict  # For organizing photos by color
import cv2  # For edge detection (OpenCV)
from multiprocessing import Pool, cpu_count  # For parallel processing
from tqdm import tqdm  # For progress bars
import pickle  # For saving/loading cached photo data
import hashlib  # For creating cache identifiers
from datetime import datetime  # For generating unique filenames with timestamps

# GPU acceleration support (cross-platform via OpenCL)
GPU_AVAILABLE = False
GPU_BACKEND = None
cl = None
cl_array = None

try:
    import pyopencl as cl
    import pyopencl.array as cl_array
    # Find available GPU devices
    platforms = cl.get_platforms()
    for platform in platforms:
        try:
            devices = platform.get_devices(device_type=cl.device_type.GPU)
            if devices:
                GPU_AVAILABLE = True
                GPU_BACKEND = f"OpenCL ({devices[0].name})"
                break
        except cl.RuntimeError:
            continue
except ImportError:
    pass
except Exception:
    pass


class PhotoMosaicGenerator:
    """
    Main class that handles the entire photo mosaic generation process.
    """
    
    def __init__(self, tile_size=50, grid_size=None, reuse_images=True,
                 use_edge_detection=True, avoid_repetition=True, use_parallel=True,
                 cache_folder=".mosaic_cache", fast_mode=False, use_gpu=True,
                 use_variations=True, variation_types=None):
        """
        Initialize the mosaic generator with configuration options.

        Parameters:
        - tile_size: Size of each tile in pixels (default: 50x50)
        - grid_size: Tuple (width, height) for number of tiles. If None, calculated automatically
        - reuse_images: If True, same photo can be used multiple times in the mosaic
        - use_edge_detection: If True, match photos based on edges AND color (better quality)
        - avoid_repetition: If True, penalize recently used photos to add variety
        - use_parallel: If True, use multiprocessing for faster generation
        - cache_folder: Folder to store cached photo data (default: .mosaic_cache)
        - fast_mode: If True, optimize for speed over quality (skip edge detection, use simpler matching)
        - use_gpu: If True, use GPU acceleration via OpenCL when available
        - use_variations: If True, generate variations of each source image (rotations, flips, color adjustments)
        - variation_types: List of variation types to use. Options: 'rotate', 'flip', 'brightness', 'saturation'
                          If None, uses all variation types
        """
        self.tile_size = tile_size
        self.grid_size = grid_size
        self.reuse_images = reuse_images
        self.use_edge_detection = use_edge_detection and not fast_mode  # Disable edge detection in fast mode
        self.avoid_repetition = avoid_repetition
        self.use_parallel = use_parallel
        self.cache_folder = cache_folder
        self.fast_mode = fast_mode
        self.use_variations = use_variations
        # Default variation types if not specified
        if variation_types is None:
            self.variation_types = ['rotate', 'flip', 'brightness']
        else:
            self.variation_types = variation_types
        # GPU and parallel processing are mutually exclusive
        # OpenCL contexts can't be pickled for multiprocessing
        if use_parallel and use_gpu and GPU_AVAILABLE:
            print("Note: GPU acceleration disabled when using parallel processing")
            self.use_gpu = False
        else:
            self.use_gpu = use_gpu and GPU_AVAILABLE

        self.input_photos = []  # Will store all loaded input photos
        self.photo_avg_colors = []  # Will store average color for each input photo
        self.photo_edge_scores = []  # Will store edge intensity for each input photo

        # GPU-related attributes
        self.cl_ctx = None
        self.cl_queue = None
        self.cl_program = None
        self.cl_kernel_distances = None
        self.cl_kernel_distances_edges = None
        self.photo_colors_buf = None
        self.photo_edges_buf = None

        # Initialize GPU if enabled
        if self.use_gpu:
            self._init_gpu()

        # Create cache folder if it doesn't exist
        if not os.path.exists(self.cache_folder):
            os.makedirs(self.cache_folder)

    def __getstate__(self):
        """Custom pickle support - exclude unpicklable GPU objects."""
        state = self.__dict__.copy()
        # Remove GPU objects that can't be pickled
        state['cl_ctx'] = None
        state['cl_queue'] = None
        state['cl_program'] = None
        state['cl_kernel_distances'] = None
        state['cl_kernel_distances_edges'] = None
        state['photo_colors_buf'] = None
        state['photo_edges_buf'] = None
        state['use_gpu'] = False  # Disable GPU in pickled copies
        return state

    def __setstate__(self, state):
        """Restore from pickle."""
        self.__dict__.update(state)

    def load_input_photos(self, folder_path, use_cache=True):
        """
        Load all photos from a specified folder.
        These are the photos that will be used to create the mosaic.
        
        Parameters:
        - folder_path: Path to folder containing input images
        - use_cache: If True, try to load from cache first (much faster!)
        """
        print(f"Loading input photos from: {folder_path}")
        
        # Try to load from cache first
        if use_cache:
            cache_key = self._get_cache_key(folder_path)
            if self._load_cache(cache_key):
                return  # Cache loaded successfully, we're done!
        
        # Cache not found or disabled, load photos normally
        print("📁 Reading photos from disk...")
        
        # Supported image file extensions
        valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
        
        # Get list of all valid image files first
        image_files = [f for f in os.listdir(folder_path) 
                      if f.lower().endswith(valid_extensions)]
        
        if not image_files:
            raise ValueError("No valid photos found in the input folder!")
        
        print(f"Found {len(image_files)} image files")
        
        # Counter for loaded photos
        photo_count = 0
        
        # Loop through all files with progress bar
        for filename in tqdm(image_files, desc="Loading photos", unit="photo"):
            try:
                # Create full path to the image file
                img_path = os.path.join(folder_path, filename)
                
                # Open and load the image
                img = Image.open(img_path)
                
                # Convert to RGB mode (in case image is in different format)
                img = img.convert('RGB')
                
                # Resize the image to tile_size for consistency
                img_resized = img.resize((self.tile_size, self.tile_size), Image.Resampling.LANCZOS)
                
                # Store the resized image
                self.input_photos.append(img_resized)

                # Calculate and store the average color of this photo
                avg_color = self._calculate_average_color(img_resized)
                self.photo_avg_colors.append(avg_color)

                # Calculate and store edge intensity if edge detection is enabled
                if self.use_edge_detection:
                    edge_score = self._calculate_edge_score(img_resized)
                    self.photo_edge_scores.append(edge_score)

                photo_count += 1

                # Generate and store variations if enabled
                if self.use_variations:
                    variations = self._generate_variations(img_resized)
                    for var_img in variations:
                        self.input_photos.append(var_img)
                        var_color = self._calculate_average_color(var_img)
                        self.photo_avg_colors.append(var_color)

                        if self.use_edge_detection:
                            var_edge = self._calculate_edge_score(var_img)
                            self.photo_edge_scores.append(var_edge)

                        photo_count += 1
                
            except Exception as e:
                # If there's an error loading an image, print warning and continue
                tqdm.write(f"Warning: Could not load {filename}: {e}")
        
        print(f"✓ Successfully loaded {photo_count} photos")
        
        if photo_count == 0:
            raise ValueError("Failed to load any photos!")
        
        # Save to cache for next time
        if use_cache:
            cache_key = self._get_cache_key(folder_path)
            self._save_cache(cache_key)
        
        # Build fast lookup arrays for matching
        print("🚀 Building optimization arrays...")
        self._build_color_lookup()
    
    
    def _calculate_average_color(self, image):
        """
        Calculate the average RGB color of an image.
        This is used to match tiles to sections of the target image.
        
        Parameters:
        - image: PIL Image object
        
        Returns:
        - Tuple of (R, G, B) representing average color
        """
        # Convert image to numpy array for efficient calculation
        img_array = np.array(image)
        
        # Calculate mean along width and height axes, leaving RGB channels
        # Result is average R, G, B values
        avg_color = img_array.mean(axis=0).mean(axis=0)
        
        return tuple(avg_color.astype(int))

    def _init_gpu(self):
        """Initialize OpenCL context and compile kernels."""
        try:
            platforms = cl.get_platforms()
            for platform in platforms:
                try:
                    devices = platform.get_devices(device_type=cl.device_type.GPU)
                    if devices:
                        self.cl_ctx = cl.Context(devices=[devices[0]])
                        self.cl_queue = cl.CommandQueue(self.cl_ctx)
                        self._compile_kernels()
                        return
                except cl.RuntimeError:
                    continue
            # No GPU found, disable
            self.use_gpu = False
        except Exception as e:
            print(f"GPU initialization failed: {e}")
            self.use_gpu = False

    def _compile_kernels(self):
        """Compile OpenCL kernels for GPU-accelerated distance calculation."""
        kernel_code = """
        __kernel void calculate_distances(
            __global const float *photo_colors,
            __global const float *target_color,
            __global float *distances,
            const int num_photos
        ) {
            int i = get_global_id(0);
            if (i < num_photos) {
                float dr = photo_colors[i*3] - target_color[0];
                float dg = photo_colors[i*3+1] - target_color[1];
                float db = photo_colors[i*3+2] - target_color[2];
                distances[i] = sqrt(dr*dr + dg*dg + db*db);
            }
        }

        __kernel void calculate_distances_with_edges(
            __global const float *photo_colors,
            __global const float *photo_edges,
            __global const float *target_color,
            const float target_edge,
            __global float *distances,
            const int num_photos
        ) {
            int i = get_global_id(0);
            if (i < num_photos) {
                float dr = photo_colors[i*3] - target_color[0];
                float dg = photo_colors[i*3+1] - target_color[1];
                float db = photo_colors[i*3+2] - target_color[2];
                float color_dist = sqrt(dr*dr + dg*dg + db*db);
                float edge_dist = fabs(photo_edges[i] - target_edge);
                distances[i] = (0.7f * color_dist) + (0.3f * edge_dist * 255.0f);
            }
        }
        """
        self.cl_program = cl.Program(self.cl_ctx, kernel_code).build()
        # Cache kernel references to avoid repeated retrieval overhead
        self.cl_kernel_distances = cl.Kernel(self.cl_program, "calculate_distances")
        self.cl_kernel_distances_edges = cl.Kernel(self.cl_program, "calculate_distances_with_edges")

    def _upload_to_gpu(self):
        """Upload photo color data to GPU memory."""
        if not self.use_gpu or self.cl_ctx is None:
            return

        try:
            # Flatten colors array for GPU (N x 3 -> N*3)
            colors_flat = self.photo_colors_array.flatten().astype(np.float32)
            mf = cl.mem_flags
            self.photo_colors_buf = cl.Buffer(
                self.cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=colors_flat
            )

            if self.use_edge_detection and self.photo_edges_array is not None:
                edges = self.photo_edges_array.astype(np.float32)
                self.photo_edges_buf = cl.Buffer(
                    self.cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=edges
                )
        except Exception as e:
            print(f"GPU upload failed: {e}")
            self.use_gpu = False

    def _find_best_match_gpu(self, target_color, target_edge_score=None, used_indices=None, recently_used=None):
        """
        GPU-accelerated version of find_best_match using OpenCL.

        Parameters:
        - target_color: RGB tuple to match
        - target_edge_score: Edge intensity of target region (if edge detection enabled)
        - used_indices: Set of already-used photo indices (if reuse_images=False)
        - recently_used: List of recently used indices (for repetition avoidance)

        Returns:
        - Index of the best matching photo
        """
        if used_indices is None:
            used_indices = set()
        if recently_used is None:
            recently_used = []

        num_photos = len(self.photo_avg_colors)
        mf = cl.mem_flags

        # Prepare target color buffer
        target_array = np.array(target_color, dtype=np.float32)
        target_buf = cl.Buffer(
            self.cl_ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=target_array
        )

        # Output buffer for distances
        distances_out = np.empty(num_photos, dtype=np.float32)
        distances_buf = cl.Buffer(
            self.cl_ctx, mf.WRITE_ONLY, distances_out.nbytes
        )

        # Choose kernel based on edge detection (using cached kernel objects)
        if self.use_edge_detection and target_edge_score is not None and self.photo_edges_buf is not None:
            self.cl_kernel_distances_edges.set_args(
                self.photo_colors_buf, self.photo_edges_buf,
                target_buf, np.float32(target_edge_score),
                distances_buf, np.int32(num_photos)
            )
            cl.enqueue_nd_range_kernel(self.cl_queue, self.cl_kernel_distances_edges, (num_photos,), None)
        else:
            self.cl_kernel_distances.set_args(
                self.photo_colors_buf, target_buf,
                distances_buf, np.int32(num_photos)
            )
            cl.enqueue_nd_range_kernel(self.cl_queue, self.cl_kernel_distances, (num_photos,), None)

        # Read results back from GPU
        cl.enqueue_copy(self.cl_queue, distances_out, distances_buf)
        total_distances = distances_out

        # Apply repetition penalty (on CPU - small operation)
        if self.avoid_repetition and recently_used:
            for i, idx in enumerate(recently_used):
                penalty_factor = 1.0 + (0.3 * (len(recently_used) - i))
                total_distances[idx] *= penalty_factor

        # Mark used indices as infinite distance if not reusing
        if not self.reuse_images and used_indices:
            for idx in used_indices:
                total_distances[idx] = float('inf')

        # Check if all distances are infinite (no available photos)
        if np.all(np.isinf(total_distances)):
            raise ValueError(
                f"No available photos remaining. "
                f"All {len(self.input_photos)} photos have been used."
            )

        # Find minimum distance
        best_match_idx = np.argmin(total_distances)
        return int(best_match_idx)

    def _get_cache_key(self, folder_path):
        """
        Generate a unique cache key based on folder path, tile size, edge detection, and variation settings.

        Parameters:
        - folder_path: Path to input photos folder

        Returns:
        - String cache key
        """
        # Create a hash based on folder path, tile size, edge detection, and variations
        var_string = f"{self.use_variations}_{sorted(self.variation_types)}" if self.use_variations else "no_var"
        cache_string = f"{folder_path}_{self.tile_size}_{self.use_edge_detection}_{var_string}"
        cache_hash = hashlib.md5(cache_string.encode()).hexdigest()[:16]
        return f"cache_{cache_hash}.pkl"
    
    
    def _save_cache(self, cache_key):
        """
        Save loaded photos and their data to cache file.
        
        Parameters:
        - cache_key: Filename for cache
        """
        cache_path = os.path.join(self.cache_folder, cache_key)
        cache_data = {
            'input_photos': self.input_photos,
            'photo_avg_colors': self.photo_avg_colors,
            'photo_edge_scores': self.photo_edge_scores,
            'tile_size': self.tile_size,
            'use_edge_detection': self.use_edge_detection,
            'use_variations': self.use_variations,
            'variation_types': self.variation_types
        }
        
        with open(cache_path, 'wb') as f:
            pickle.dump(cache_data, f)
        
        print(f"💾 Cached {len(self.input_photos)} photos for future use")
    
    
    def _load_cache(self, cache_key):
        """
        Load photos and their data from cache file.
        
        Parameters:
        - cache_key: Filename for cache
        
        Returns:
        - True if cache loaded successfully, False otherwise
        """
        cache_path = os.path.join(self.cache_folder, cache_key)
        
        if not os.path.exists(cache_path):
            return False
        
        try:
            with open(cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Verify cache matches current settings
            if (cache_data['tile_size'] != self.tile_size or
                cache_data['use_edge_detection'] != self.use_edge_detection or
                cache_data.get('use_variations', False) != self.use_variations or
                cache_data.get('variation_types', []) != self.variation_types):
                print("⚠️  Cache found but settings changed, reloading photos...")
                return False
            
            self.input_photos = cache_data['input_photos']
            self.photo_avg_colors = cache_data['photo_avg_colors']
            self.photo_edge_scores = cache_data['photo_edge_scores']
            
            print(f"📦 Loaded {len(self.input_photos)} photos from cache (super fast!)")
            
            # Build fast lookup arrays
            self._build_color_lookup()
            
            return True
            
        except Exception as e:
            print(f"⚠️  Cache load failed: {e}, reloading photos...")
            return False
    
    
    def _calculate_edge_score(self, image):
        """
        Calculate edge intensity of an image using Canny edge detection.
        This helps match photos with similar patterns and details.
        
        Parameters:
        - image: PIL Image object
        
        Returns:
        - Float representing edge intensity (0-1)
        """
        # Convert PIL image to numpy array for OpenCV
        img_array = np.array(image)
        
        # Convert to grayscale for edge detection
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        
        # Apply Canny edge detection
        # Lower threshold = 50, Upper threshold = 150
        edges = cv2.Canny(gray, 50, 150)
        
        # Calculate what percentage of pixels are edges
        edge_intensity = np.sum(edges > 0) / edges.size

        return edge_intensity


    def _generate_variations(self, image):
        """
        Generate variations of an image for more diverse mosaic tiles.
        Creates rotated, flipped, and color-adjusted versions of the input image.

        Parameters:
        - image: PIL Image object (already resized to tile_size)

        Returns:
        - List of PIL Image objects (variations of the original)
        """
        variations = []

        # ROTATION VARIATIONS: 90°, 180°, 270° rotations
        if 'rotate' in self.variation_types:
            variations.append(image.rotate(90, expand=False))
            variations.append(image.rotate(180, expand=False))
            variations.append(image.rotate(270, expand=False))

        # FLIP VARIATIONS: Horizontal and vertical flips
        if 'flip' in self.variation_types:
            from PIL import ImageOps
            variations.append(ImageOps.mirror(image))  # Horizontal flip
            variations.append(ImageOps.flip(image))    # Vertical flip

        # BRIGHTNESS VARIATIONS: Lighter and darker versions
        if 'brightness' in self.variation_types:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Brightness(image)
            variations.append(enhancer.enhance(0.7))   # 30% darker
            variations.append(enhancer.enhance(1.3))   # 30% brighter

        # SATURATION VARIATIONS: More vivid and less vivid versions
        if 'saturation' in self.variation_types:
            from PIL import ImageEnhance
            enhancer = ImageEnhance.Color(image)
            variations.append(enhancer.enhance(0.5))   # 50% less saturated
            variations.append(enhancer.enhance(1.5))   # 50% more saturated

        return variations


    def _find_best_match(self, target_color, target_edge_score=None, used_indices=None, recently_used=None):
        """
        Find the input photo that best matches a target color and edge pattern.
        Uses Euclidean distance in RGB color space and edge similarity.
        
        Parameters:
        - target_color: RGB tuple to match
        - target_edge_score: Edge intensity of target region (if edge detection enabled)
        - used_indices: Set of already-used photo indices (if reuse_images=False)
        - recently_used: List of recently used indices (for repetition avoidance)
        
        Returns:
        - Index of the best matching photo
        """
        if used_indices is None:
            used_indices = set()
        if recently_used is None:
            recently_used = []
        
        best_match_index = None
        best_distance = float('inf')  # Start with infinite distance
        
        # Loop through all input photos
        for i, photo_color in enumerate(self.photo_avg_colors):
            # Skip if this photo was already used and reuse is disabled
            if not self.reuse_images and i in used_indices:
                continue
            
            # Calculate color distance using Euclidean distance formula
            # Distance = sqrt((R1-R2)² + (G1-G2)² + (B1-B2)²)
            color_distance = np.sqrt(
                (target_color[0] - photo_color[0]) ** 2 +
                (target_color[1] - photo_color[1]) ** 2 +
                (target_color[2] - photo_color[2]) ** 2
            )
            
            # If edge detection is enabled, also consider edge similarity
            if self.use_edge_detection and target_edge_score is not None:
                photo_edge_score = self.photo_edge_scores[i]
                # Edge difference (0 to 1 scale)
                edge_distance = abs(target_edge_score - photo_edge_score)
                
                # Combine color and edge distances
                # Weight: 70% color, 30% edges (you can adjust this)
                total_distance = (0.7 * color_distance) + (0.3 * edge_distance * 255)
            else:
                total_distance = color_distance
            
            # REPETITION AVOIDANCE: Penalize recently used photos
            if self.avoid_repetition and i in recently_used:
                # Calculate penalty based on how recently it was used
                # Most recent = highest penalty
                recency_index = recently_used.index(i)
                penalty_factor = 1.0 + (0.3 * (len(recently_used) - recency_index))
                total_distance *= penalty_factor
            
            # If this is the closest match so far, remember it
            if total_distance < best_distance:
                best_distance = total_distance
                best_match_index = i
        
        return best_match_index
    
    
    def _build_color_lookup(self):
        """
        Build a numpy array of all photo colors for faster vectorized matching.
        This is MUCH faster than looping through photos one by one.
        Also uploads data to GPU if GPU acceleration is enabled.
        """
        # Convert photo colors to numpy array for vectorized operations
        self.photo_colors_array = np.array(self.photo_avg_colors, dtype=np.float32)

        if self.use_edge_detection and self.photo_edge_scores:
            self.photo_edges_array = np.array(self.photo_edge_scores, dtype=np.float32)
        else:
            self.photo_edges_array = None

        # Pre-convert input photos to numpy arrays for fast mosaic assembly
        self.input_photos_array = np.array([np.array(img) for img in self.input_photos], dtype=np.uint8)

        # Upload to GPU if enabled
        if self.use_gpu:
            self._upload_to_gpu()
    
    
    def _find_best_match_fast(self, target_color, target_edge_score=None, used_indices=None, recently_used=None):
        """
        FAST version of find_best_match using numpy vectorization or GPU.
        Up to 100x faster than the original loop-based version!
        Uses GPU acceleration when available for even faster matching.

        Parameters:
        - target_color: RGB tuple to match
        - target_edge_score: Edge intensity of target region (if edge detection enabled)
        - used_indices: Set of already-used photo indices (if reuse_images=False)
        - recently_used: List of recently used indices (for repetition avoidance)

        Returns:
        - Index of the best matching photo
        """
        # Use GPU if available
        if self.use_gpu and self.photo_colors_buf is not None:
            return self._find_best_match_gpu(target_color, target_edge_score, used_indices, recently_used)

        if used_indices is None:
            used_indices = set()
        if recently_used is None:
            recently_used = []

        # Calculate ALL distances at once using numpy (FAST!)
        target_array = np.array(target_color, dtype=np.float32)
        color_distances = np.sqrt(np.sum((self.photo_colors_array - target_array) ** 2, axis=1))
        
        # Add edge detection if enabled
        if self.use_edge_detection and target_edge_score is not None and self.photo_edges_array is not None:
            edge_distances = np.abs(self.photo_edges_array - target_edge_score)
            total_distances = (0.7 * color_distances) + (0.3 * edge_distances * 255)
        else:
            total_distances = color_distances
        
        # Apply repetition penalty if enabled
        if self.avoid_repetition and recently_used:
            for i, idx in enumerate(recently_used):
                penalty_factor = 1.0 + (0.3 * (len(recently_used) - i))
                total_distances[idx] *= penalty_factor
        
        # Mark used indices as infinite distance if not reusing
        if not self.reuse_images and used_indices:
            for idx in used_indices:
                total_distances[idx] = float('inf')

        # Check if all distances are infinite (no available photos)
        if np.all(np.isinf(total_distances)):
            raise ValueError(
                f"No available photos remaining. "
                f"All {len(self.input_photos)} photos have been used."
            )

        # Find minimum distance (argmin is SUPER fast)
        best_match_idx = np.argmin(total_distances)

        return int(best_match_idx)

    def _extract_all_tile_data(self, target_array, grid_width, grid_height):
        """
        OPTIMIZED: Extract all tile colors and edge scores in one batch operation.
        This is MUCH faster than extracting tiles one by one with PIL crop.

        Parameters:
        - target_array: NumPy array of target image (H, W, 3)
        - grid_width: Number of tiles horizontally
        - grid_height: Number of tiles vertically

        Returns:
        - tile_colors: NumPy array of shape (grid_height, grid_width, 3) with average RGB colors
        - tile_edges: NumPy array of shape (grid_height, grid_width) with edge scores (or None)
        """
        tile_size = self.tile_size

        # Reshape target image into grid of tiles for vectorized operations
        # Shape: (grid_height, tile_size, grid_width, tile_size, 3)
        tiles = target_array.reshape(grid_height, tile_size, grid_width, tile_size, 3)

        # Calculate average color for all tiles at once (SUPER FAST!)
        # Mean over tile height and width dimensions
        tile_colors = tiles.mean(axis=(1, 3)).astype(np.float32)  # Shape: (grid_height, grid_width, 3)

        # Calculate edge scores if enabled
        tile_edges = None
        if self.use_edge_detection:
            # Convert to grayscale for edge detection
            gray_array = cv2.cvtColor(target_array, cv2.COLOR_RGB2GRAY)

            # Reshape grayscale into tiles
            gray_tiles = gray_array.reshape(grid_height, tile_size, grid_width, tile_size)

            # Calculate edge scores for all tiles
            tile_edges = np.zeros((grid_height, grid_width), dtype=np.float32)

            # Process each tile (edge detection still needs per-tile but we minimize overhead)
            for row in range(grid_height):
                for col in range(grid_width):
                    tile_gray = gray_tiles[row, :, col, :]
                    edges = cv2.Canny(tile_gray, 50, 150)
                    tile_edges[row, col] = np.sum(edges > 0) / edges.size

        return tile_colors, tile_edges

    def _find_all_matches_batch(self, tile_colors, tile_edges, grid_width, grid_height):
        """
        OPTIMIZED: Find best matches for ALL tiles in a highly vectorized way.
        This processes the entire grid at once instead of tile by tile.

        Parameters:
        - tile_colors: Array of shape (grid_height, grid_width, 3)
        - tile_edges: Array of shape (grid_height, grid_width) or None
        - grid_width, grid_height: Grid dimensions

        Returns:
        - matches: 2D array of shape (grid_height, grid_width) with best match indices
        """
        total_tiles = grid_width * grid_height
        num_photos = len(self.photo_avg_colors)

        # Flatten tile colors for batch processing: (total_tiles, 3)
        flat_colors = tile_colors.reshape(-1, 3)

        # Calculate all distances at once using broadcasting
        # photo_colors_array: (num_photos, 3)
        # flat_colors: (total_tiles, 3)
        # Result: (total_tiles, num_photos)
        color_diff = flat_colors[:, np.newaxis, :] - self.photo_colors_array[np.newaxis, :, :]
        color_distances = np.sqrt(np.sum(color_diff ** 2, axis=2))

        if self.use_edge_detection and tile_edges is not None and self.photo_edges_array is not None:
            flat_edges = tile_edges.reshape(-1)
            edge_diff = np.abs(flat_edges[:, np.newaxis] - self.photo_edges_array[np.newaxis, :])
            total_distances = (0.7 * color_distances) + (0.3 * edge_diff * 255)
        else:
            total_distances = color_distances

        # Apply repetition avoidance if enabled
        if self.avoid_repetition:
            matches = np.zeros(total_tiles, dtype=np.int32)
            recently_used = []
            max_recent = 20

            for i in range(total_tiles):
                tile_distances = total_distances[i].copy()

                # Apply penalty to recently used
                for j, idx in enumerate(recently_used):
                    penalty = 1.0 + (0.3 * (len(recently_used) - j))
                    tile_distances[idx] *= penalty

                # Handle no-reuse case
                if not self.reuse_images:
                    for used_idx in set(matches[:i]):
                        tile_distances[used_idx] = float('inf')

                # Check if all distances are infinite (no available photos)
                if np.all(np.isinf(tile_distances)):
                    raise ValueError(
                        f"No available photos for tile {i+1}/{total_tiles}. "
                        f"All {len(self.input_photos)} photos have been used."
                    )

                best_idx = np.argmin(tile_distances)
                matches[i] = best_idx

                recently_used.append(best_idx)
                if len(recently_used) > max_recent:
                    recently_used.pop(0)
        else:
            if not self.reuse_images:
                # Sequential selection without reuse
                matches = np.zeros(total_tiles, dtype=np.int32)
                used = set()
                for i in range(total_tiles):
                    tile_distances = total_distances[i].copy()
                    for idx in used:
                        tile_distances[idx] = float('inf')

                    # Check if all distances are infinite (no available photos)
                    if np.all(np.isinf(tile_distances)):
                        raise ValueError(
                            f"No available photos for tile {i+1}/{total_tiles}. "
                            f"All {len(self.input_photos)} photos have been used."
                        )

                    best_idx = np.argmin(tile_distances)
                    matches[i] = best_idx
                    used.add(best_idx)
            else:
                # Pure vectorized - find all best matches at once (FASTEST!)
                matches = np.argmin(total_distances, axis=1)

        return matches.reshape(grid_height, grid_width)

    def _assemble_mosaic_fast(self, matches, grid_width, grid_height):
        """
        OPTIMIZED: Assemble the mosaic using NumPy advanced indexing.
        This is MUCH faster than calling paste() for each tile.

        Parameters:
        - matches: 2D array of shape (grid_height, grid_width) with match indices
        - grid_width, grid_height: Grid dimensions

        Returns:
        - mosaic_array: NumPy array of the final mosaic
        """
        tile_size = self.tile_size

        # Get all the matched photos using advanced indexing (FAST!)
        # matches is (grid_height, grid_width), flatten to get indices
        flat_matches = matches.flatten()

        # Get all tiles at once: shape (total_tiles, tile_size, tile_size, 3)
        selected_tiles = self.input_photos_array[flat_matches]

        # Reshape to grid: (grid_height, grid_width, tile_size, tile_size, 3)
        grid_tiles = selected_tiles.reshape(grid_height, grid_width, tile_size, tile_size, 3)

        # Transpose and reshape to final image
        # From (grid_height, grid_width, tile_size, tile_size, 3)
        # To (grid_height, tile_size, grid_width, tile_size, 3)
        # Then reshape to (grid_height * tile_size, grid_width * tile_size, 3)
        mosaic_array = grid_tiles.transpose(0, 2, 1, 3, 4).reshape(
            grid_height * tile_size, grid_width * tile_size, 3
        )

        return mosaic_array


    def _process_row(self, row_data):
        """
        Process a single row of tiles (used for parallel processing).
        
        Parameters:
        - row_data: Tuple containing (row_index, grid_width, target_img_resized, used_indices, recently_used)
        
        Returns:
        - List of (column, best_match_idx) tuples for this row
        """
        row, grid_width, target_img_resized, used_indices, recently_used = row_data
        
        row_results = []
        
        for col in range(grid_width):
            # Calculate pixel coordinates for this tile
            x = col * self.tile_size
            y = row * self.tile_size
            
            # Extract the corresponding section from target image
            tile_region = target_img_resized.crop((
                x, 
                y, 
                x + self.tile_size, 
                y + self.tile_size
            ))
            
            # Calculate average color of this section
            target_color = self._calculate_average_color(tile_region)
            
            # Calculate edge score if enabled
            target_edge_score = None
            if self.use_edge_detection:
                target_edge_score = self._calculate_edge_score(tile_region)
            
            # Find the best matching input photo (using FAST vectorized method)
            best_match_idx = self._find_best_match_fast(
                target_color, 
                target_edge_score,
                used_indices,
                recently_used
            )
            
            row_results.append((col, best_match_idx))
        
        return row_results
    
    
    def generate_mosaic(self, target_image_path, output_path="mosaic_output.png", auto_name=True):
        """
        Generate the photo mosaic from a target image.
        This is the main function that creates the final mosaic.
        
        Parameters:
        - target_image_path: Path to the target image
        - output_path: Base name for output file (default: "mosaic_output.png")
        - auto_name: If True, adds timestamp to filename so each mosaic is unique
        
        Returns:
        - PIL Image object of the final mosaic
        """
        
        # Generate unique filename if auto_name is enabled
        if auto_name:
            # Get base name and extension
            base_name, ext = os.path.splitext(output_path)
            
            # Check if user wants simple numbering or timestamps
            # Look for existing numbered files
            counter = 1
            temp_path = f"{base_name}_{counter:04d}{ext}"
            
            while os.path.exists(temp_path):
                counter += 1
                temp_path = f"{base_name}_{counter:04d}{ext}"
            
            output_path = temp_path
            print(f"📝 Output filename: {output_path}")
        
        print(f"Loading target image: {target_image_path}")
        
        # Load the target image
        target_img = Image.open(target_image_path)
        target_img = target_img.convert('RGB')
        
        # Get dimensions of target image
        target_width, target_height = target_img.size
        
        # Calculate grid dimensions if not specified
        if self.grid_size is None:
            # Calculate how many tiles fit in the image
            grid_width = target_width // self.tile_size
            grid_height = target_height // self.tile_size
        else:
            grid_width, grid_height = self.grid_size
        
        # Calculate exact dimensions BEFORE printing
        target_width_exact = grid_width * self.tile_size
        target_height_exact = grid_height * self.tile_size
        
        # Calculate total pixels and warn if too large
        total_pixels = target_width_exact * target_height_exact
        total_tiles = grid_width * grid_height
        
        # Size warnings and automatic adjustments
        if total_pixels > 500_000_000:  # 500 million pixels
            print("\n⚠️  WARNING: Mosaic is EXTREMELY large!")
            print(f"   Total pixels: {total_pixels:,}")
            print(f"   This will use a LOT of memory and may crash!")
            print(f"   Recommended: Reduce grid size to max 500x400")
            
            response = input("\n   Continue anyway? (yes/no): ").strip().lower()
            if response != 'yes':
                raise ValueError("Mosaic generation cancelled - size too large")
        
        elif total_pixels > 100_000_000:  # 100 million pixels  
            print(f"\n⚠️  Large mosaic detected ({total_pixels:,} pixels)")
            print(f"   This may take significant time and memory")
        
        # Auto-disable parallel processing for massive mosaics on Windows
        # With optimizations, we can handle much larger sizes now!
        if total_tiles > 200_000 and self.use_parallel and os.name == 'nt':
            print("\n⚠️  Auto-disabling parallel processing for huge mosaic on Windows")
            print("   (Parallel processing has data size limits on Windows)")
            self.use_parallel = False

        # Validate that we have enough photos when reuse is disabled
        num_photos = len(self.input_photos)
        if not self.reuse_images and total_tiles > num_photos:
            raise ValueError(
                f"Not enough photos for mosaic without reuse!\n"
                f"   Grid requires {total_tiles:,} tiles but only {num_photos} photos available.\n"
                f"   Solutions:\n"
                f"   - Enable image reuse (reuse_images=True)\n"
                f"   - Add more input photos (need at least {total_tiles - num_photos} more)\n"
                f"   - Reduce grid size to max {num_photos} tiles"
            )

        print(f"Creating mosaic with {grid_width}x{grid_height} tiles ({total_tiles:,} total)")
        print(f"Final mosaic size: {target_width_exact}x{target_height_exact} pixels")
        
        # Resize target image to fit exact grid dimensions
        target_img_resized = target_img.resize(
            (target_width_exact, target_height_exact),
            Image.Resampling.LANCZOS
        )
        
        # Create a new blank image for the mosaic
        mosaic = Image.new('RGB', (target_width_exact, target_height_exact))
        
        # Track which photos have been used (if reuse_images is False)
        used_indices = set()
        
        # Track recently used photos for repetition avoidance
        # Keep last 20 photos used (adjustable)
        recently_used = []
        max_recent_history = 20
        
        print()
        print("🎨 Generating mosaic...")
        if self.use_parallel:
            print(f"⚡ Using parallel processing with {cpu_count()} CPU cores")
        if self.use_edge_detection:
            print("🔍 Edge detection enabled")
        if self.avoid_repetition:
            print("🔄 Repetition avoidance enabled")
        print()
        
        # PARALLEL PROCESSING PATH
        if self.use_parallel:
            # Prepare data for parallel processing
            # We'll process each row in parallel
            row_data_list = [
                (row, grid_width, target_img_resized, used_indices.copy(), recently_used.copy())
                for row in range(grid_height)
            ]
            
            # Use multiprocessing Pool to process rows in parallel
            # cpu_count() returns number of CPU cores available
            with Pool(processes=cpu_count()) as pool:
                # Map each row to a worker process with progress bar
                all_row_results = list(tqdm(
                    pool.imap(self._process_row, row_data_list),
                    total=grid_height,
                    desc="Building mosaic",
                    unit="row"
                ))
            
            # Now place all the matched photos into the mosaic
            print("\n📸 Placing tiles...")
            for row, row_results in enumerate(tqdm(all_row_results, desc="Assembling", unit="row")):
                for col, best_match_idx in row_results:
                    # Calculate position
                    x = col * self.tile_size
                    y = row * self.tile_size
                    
                    # Get the matching photo
                    matching_photo = self.input_photos[best_match_idx]
                    
                    # Paste into mosaic
                    mosaic.paste(matching_photo, (x, y))
                    
                    # Update tracking
                    if not self.reuse_images:
                        used_indices.add(best_match_idx)
                    
                    if self.avoid_repetition:
                        recently_used.append(best_match_idx)
                        if len(recently_used) > max_recent_history:
                            recently_used.pop(0)  # Remove oldest
        
        # SEQUENTIAL PROCESSING PATH - ULTRA OPTIMIZED with batch operations
        else:
            print("🚀 Using optimized batch processing...")

            # Step 1: Convert target image to NumPy array (one-time operation)
            print("   Extracting tile data...")
            target_array = np.array(target_img_resized)

            # Step 2: Extract ALL tile colors and edge scores at once
            with tqdm(total=3, desc="Optimizing", unit="step") as pbar:
                tile_colors, tile_edges = self._extract_all_tile_data(target_array, grid_width, grid_height)
                pbar.update(1)

                # Step 3: Find ALL best matches in one batch operation
                pbar.set_description("Matching tiles")
                matches = self._find_all_matches_batch(tile_colors, tile_edges, grid_width, grid_height)
                pbar.update(1)

                # Step 4: Assemble mosaic using fast NumPy operations
                pbar.set_description("Assembling mosaic")
                mosaic_array = self._assemble_mosaic_fast(matches, grid_width, grid_height)
                pbar.update(1)

            # Convert NumPy array back to PIL Image
            mosaic = Image.fromarray(mosaic_array)
        
        print("\n💾 Saving mosaic...")
        
        # Calculate estimated file size
        file_size_mb = (target_width_exact * target_height_exact * 3) / (1024 * 1024)
        
        if file_size_mb > 5:
            print(f"   Processing large image (~{file_size_mb:.1f}MB), please wait...")
        
        # Save with progress indicator
        with tqdm(total=1, desc="Writing file", unit="image") as pbar:
            mosaic.save(output_path, quality=95)
            pbar.update(1)
        
        # Show actual file size
        actual_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ Saved: {output_path} ({actual_size_mb:.1f}MB)")
        
        return mosaic


# ============================================================================
# MAIN PROGRAM - This is where the program starts execution
# ============================================================================

def main():
    """
    Main function that runs the photo mosaic generator.
    Modify the parameters here to customize your mosaic.
    """
    
    print("=" * 60)
    print("🎨 PHOTO MOSAIC GENERATOR - ENHANCED VERSION")
    print("=" * 60)
    print()
    
    # ========================================================================
    # CONFIGURATION - MODIFY THESE VALUES
    # ========================================================================
    
    # Path to your target image (the image you want to recreate)
    # Supports: .jpg, .jpeg, .png, .bmp, .gif, .webp
    TARGET_IMAGE = "target.jpg"  # Change to your image file
    # Examples:
    # TARGET_IMAGE = "target.png"
    # TARGET_IMAGE = "my_photo.jpg"
    # TARGET_IMAGE = "vacation.jpeg"
    
    # Path to folder containing input photos (photos used to build mosaic)
    INPUT_PHOTOS_FOLDER = "input_photos"
    
    # Path where the final mosaic will be saved
    OUTPUT_IMAGE = "mosaic_output.png"
    
    # Auto-generate unique filenames? (True/False)
    # True = Each mosaic gets timestamp (mosaic_output_20231220_143055.png)
    # False = Overwrites the same file each time
    AUTO_NAME_FILES = True
    
    # Size of each tile in pixels (smaller = more detail but needs more photos)
    TILE_SIZE = 50
    
    # Allow reusing the same photo multiple times? (True/False)
    REUSE_IMAGES = True
    
    # ========================================================================
    # NEW FEATURES - ENABLE/DISABLE
    # ========================================================================

    # Use edge detection for better matching? (True/False)
    # Matches photos based on patterns AND color (higher quality)
    USE_EDGE_DETECTION = True

    # Avoid repetition of photos? (True/False)
    # Even with reuse enabled, tries to avoid using same photo consecutively
    AVOID_REPETITION = True

    # Use parallel processing? (True/False)
    # Makes generation 4-8x faster on multi-core CPUs
    USE_PARALLEL = True

    # Use photo caching? (True/False)
    # Saves loaded photos so next time is instant!
    USE_CACHE = True

    # ========================================================================
    # IMAGE VARIATIONS - Creates multiple versions of each source photo
    # ========================================================================

    # Generate variations of source images? (True/False)
    # Creates rotated, flipped, and color-adjusted versions of each photo
    # This multiplies the number of available tiles for better matching!
    USE_VARIATIONS = True

    # Which variation types to use? (list of options)
    # Options: 'rotate' (90/180/270 degrees), 'flip' (horizontal/vertical),
    #          'brightness' (lighter/darker), 'saturation' (vivid/muted)
    # Set to None to use defaults: ['rotate', 'flip', 'brightness']
    VARIATION_TYPES = ['rotate', 'flip', 'brightness']
    
    # ========================================================================
    # PERFORMANCE MODES
    # ========================================================================
    
    # Fast Mode (True/False)
    # Optimizes for SPEED over quality:
    # - Uses ultra-fast vectorized matching (~100x faster!)
    # - Already enabled by default with the new optimizations
    # Note: Edge detection adds quality but reduces speed
    FAST_MODE = False

    # GPU Acceleration (True/False)
    # Uses OpenCL to accelerate distance calculations on GPU
    # Works with AMD, NVIDIA, and Intel GPUs
    # Falls back to CPU automatically if no GPU available
    USE_GPU = True
    
    # ========================================================================
    # TARGET IMAGE SELECTION
    # ========================================================================
    
    print("Target Image Selection:")
    print("1. Use default (target.jpg)")
    print("2. Browse available images in current folder")
    print("3. Enter custom filename")
    print()
    
    target_choice = input("Choose option (1, 2, or 3): ").strip()
    
    if target_choice == "2":
        # Show available image files
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp')
        available_images = [f for f in os.listdir('.') 
                           if f.lower().endswith(image_extensions)]
        
        if not available_images:
            print("⚠️  No image files found in current folder!")
            print(f"Using default: {TARGET_IMAGE}")
        else:
            print(f"\nFound {len(available_images)} image(s):")
            for i, img in enumerate(available_images, 1):
                # Get file size
                size_mb = os.path.getsize(img) / (1024 * 1024)
                print(f"  {i}. {img} ({size_mb:.2f} MB)")
            
            print()
            try:
                img_choice = int(input(f"Select image (1-{len(available_images)}): ").strip())
                if 1 <= img_choice <= len(available_images):
                    TARGET_IMAGE = available_images[img_choice - 1]
                    print(f"✓ Selected: {TARGET_IMAGE}")
                else:
                    print(f"Invalid selection! Using default: {TARGET_IMAGE}")
            except ValueError:
                print(f"Invalid input! Using default: {TARGET_IMAGE}")
    
    elif target_choice == "3":
        # Custom filename
        custom_name = input("Enter image filename (e.g., my_photo.png): ").strip()
        if os.path.exists(custom_name):
            TARGET_IMAGE = custom_name
            print(f"✓ Using: {TARGET_IMAGE}")
        else:
            print(f"⚠️  File '{custom_name}' not found!")
            print(f"Using default: {TARGET_IMAGE}")
    else:
        # Option 1 or invalid - use default
        print(f"Using default target image: {TARGET_IMAGE}")
    
    print()
    
    # ========================================================================
    # GRID SIZE OPTIONS
    # ========================================================================
    
    print("Grid Size Options:")
    print("1. Auto-calculate (recommended)")
    print("2. Manual input (e.g., 120 x 100 tiles)")
    print()
    print("💡 Recommended sizes:")
    print("   • Small/Test: 50 x 40 (2,000 tiles)")
    print("   • Medium: 150 x 100 (15,000 tiles)")  
    print("   • Large: 300 x 200 (60,000 tiles)")
    print("   • Very Large: 600 x 400 (240,000 tiles)")
    print("   • Extreme: 1000 x 800 (800,000 tiles) - with optimizations!")
    print("   ⚠️  Above 1000x800 may still be problematic")
    print()
    
    choice = input("Choose option (1 or 2): ").strip()
    
    if choice == "2":
        # Manual grid size input
        print()
        print("Enter grid dimensions (tiles wide × tiles tall)")
        print("Example: For 120 tiles wide and 100 tiles tall, enter: 120 100")
        grid_input = input("Enter X Y: ").strip().split()
        
        try:
            grid_x = int(grid_input[0])
            grid_y = int(grid_input[1])
            
            # Validate reasonable sizes
            if grid_x <= 0 or grid_y <= 0:
                print("❌ Grid dimensions must be positive! Using auto-calculate.")
                GRID_SIZE = None
            elif grid_x > 1000 or grid_y > 1000:
                print(f"⚠️  Warning: {grid_x}x{grid_y} is extremely large!")
                print(f"   This creates {grid_x * grid_y:,} tiles and may crash.")
                confirm = input("   Continue anyway? (yes/no): ").strip().lower()
                if confirm == 'yes':
                    GRID_SIZE = (grid_x, grid_y)
                    print(f"Using grid size: {grid_x} × {grid_y} tiles (at your own risk!)")
                else:
                    print("Using auto-calculate instead.")
                    GRID_SIZE = None
            else:
                GRID_SIZE = (grid_x, grid_y)
                print(f"✓ Using grid size: {grid_x} × {grid_y} tiles")
        except (ValueError, IndexError):
            print("❌ Invalid input! Using auto-calculate instead.")
            GRID_SIZE = None
    else:
        # Auto-calculate
        GRID_SIZE = None
        print("Using auto-calculated grid size")
    
    print()
    
    # ========================================================================
    # END CONFIGURATION
    # ========================================================================
    
    try:
        # Create the mosaic generator with specified settings
        generator = PhotoMosaicGenerator(
            tile_size=TILE_SIZE,
            grid_size=GRID_SIZE,
            reuse_images=REUSE_IMAGES,
            use_edge_detection=USE_EDGE_DETECTION,
            avoid_repetition=AVOID_REPETITION,
            use_parallel=USE_PARALLEL,
            fast_mode=FAST_MODE,
            use_gpu=USE_GPU,
            use_variations=USE_VARIATIONS,
            variation_types=VARIATION_TYPES
        )
        
        # Load all input photos from the folder
        generator.load_input_photos(INPUT_PHOTOS_FOLDER, use_cache=USE_CACHE)
        
        # Generate the mosaic
        mosaic = generator.generate_mosaic(TARGET_IMAGE, OUTPUT_IMAGE, auto_name=AUTO_NAME_FILES)
        
        print()
        print("=" * 60)
        print("✅ SUCCESS! Your mosaic has been created.")
        print(f"📁 Output saved to: {OUTPUT_IMAGE}")
        print()
        print("Features used:")
        print(f"  🔍 Edge Detection: {USE_EDGE_DETECTION}")
        print(f"  🔄 Repetition Avoidance: {AVOID_REPETITION}")
        print(f"  ⚡ Parallel Processing: {USE_PARALLEL}")
        print(f"  💾 Photo Caching: {USE_CACHE}")
        print(f"  🚀 Fast Mode: {FAST_MODE}")
        print(f"  ⚡ Vectorized Matching: Enabled (100x faster!)")
        if USE_VARIATIONS:
            print(f"  🎨 Image Variations: Enabled ({', '.join(VARIATION_TYPES)})")
        else:
            print(f"  🎨 Image Variations: Disabled")
        if generator.use_gpu:
            print(f"  🎮 GPU Acceleration: Enabled ({GPU_BACKEND})")
        else:
            print(f"  🎮 GPU Acceleration: Disabled (CPU fallback)")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"\nERROR: File or folder not found!")
        print(f"Details: {e}")
        print("\nMake sure:")
        print(f"1. Target image '{TARGET_IMAGE}' exists in the same folder as this script")
        print(f"2. Input photos folder '{INPUT_PHOTOS_FOLDER}' exists and contains images")
        
    except Exception as e:
        print(f"\nERROR: Something went wrong!")
        print(f"Details: {e}")


# This ensures main() only runs when script is executed directly
if __name__ == "__main__":
    main()
