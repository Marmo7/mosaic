# Photo Mosaic Generator - User Guide

## What This Does
Creates a mosaic version of any image using your collection of photos. Each section of the target image is replaced with a photo that has a similar color.

---

## Step-by-Step Setup

### 1. Install Python
- Go to https://www.python.org/downloads/
- Download Python 3.8 or newer
- **IMPORTANT**: During installation, check "Add Python to PATH"
- Click Install

### 2. Install Required Libraries
Open Command Prompt (Windows) or Terminal (Mac/Linux) and type:
```bash
pip install pillow numpy
```

### 3. Organize Your Files
Create a folder structure like this:
```
my_mosaic_project/
│
├── photo_mosaic_generator.py  (the script I created)
├── target.jpg                  (your target image)
│
└── input_photos/               (folder with your photos)
    ├── photo1.jpg
    ├── photo2.jpg
    ├── photo3.jpg
    └── ... (add as many as you want)
```

---

## How to Use

### Quick Start
1. Put your target image in the same folder as the script
2. Rename it to `target.jpg` (or update the script)
3. Create a folder called `input_photos` with your photos
4. Run the script:
   ```bash
   python photo_mosaic_generator.py
   ```
5. Wait for it to complete
6. Find your mosaic in `mosaic_output.png`

### Customization Options

Open `photo_mosaic_generator.py` and find the CONFIGURATION section (around line 230).

You can change:

**TARGET_IMAGE**
- The image you want to recreate
- Example: `TARGET_IMAGE = "my_photo.jpg"`

**INPUT_PHOTOS_FOLDER**
- Folder containing photos to build the mosaic
- Example: `INPUT_PHOTOS_FOLDER = "my_pictures"`

**OUTPUT_IMAGE**
- Where to save the result
- Example: `OUTPUT_IMAGE = "my_mosaic.png"`

**TILE_SIZE**
- Size of each photo tile in pixels
- Smaller = more detail (needs more photos)
- Larger = less detail (needs fewer photos)
- Example: `TILE_SIZE = 30` (very detailed)
- Example: `TILE_SIZE = 100` (less detailed)

**REUSE_IMAGES**
- `True` = Photos can appear multiple times
- `False` = Each photo used only once (needs MANY photos)
- Example: `REUSE_IMAGES = False`

**GRID_SIZE**
- Manual control of mosaic dimensions
- `None` = Auto-calculate (recommended)
- Example: `GRID_SIZE = (120, 80)` for 120×80 tiles

---

## Tips for Best Results

### Photo Collection
- **More photos = better results**
- Recommended: At least 100-500 photos
- Diverse colors work best
- All photo formats work (jpg, png, gif, bmp)

### Target Image
- High contrast images work well
- Avoid very small images
- Landscape/portrait both work fine

### Performance
- Larger mosaics take longer to process
- Start with small TILE_SIZE (like 100) to test quickly
- Then reduce for more detail

---

## Troubleshooting

**"No module named PIL"**
- Solution: Run `pip install pillow`

**"File not found"**
- Make sure target image is in the same folder as the script
- Check file name matches exactly (case-sensitive)

**"No valid photos found"**
- Make sure input_photos folder exists
- Add image files (.jpg, .png, etc.) to the folder

**Mosaic looks blocky**
- Reduce TILE_SIZE (e.g., from 50 to 25)
- Add more input photos

**Program is slow**
- Normal for large mosaics
- Reduce grid size or increase TILE_SIZE for faster processing

**Out of memory error**
- Reduce GRID_SIZE
- Use smaller target image
- Increase TILE_SIZE

---

## Example Settings

### High Detail (needs 500+ photos)
```python
TILE_SIZE = 20
REUSE_IMAGES = True
```

### Balanced (needs 100-200 photos)
```python
TILE_SIZE = 50
REUSE_IMAGES = True
```

### Quick Test (needs 20-50 photos)
```python
TILE_SIZE = 100
REUSE_IMAGES = True
```

---

## Advanced Usage

Want to create multiple mosaics? You can modify the `main()` function to loop through different targets or settings.

---

## Need Help?

Common modifications you might want:
1. **Different output format**: Change `OUTPUT_IMAGE = "output.jpg"` for JPEG
2. **Preview without saving**: Comment out the `mosaic.save()` line
3. **Process multiple targets**: Create a loop in `main()` function

Enjoy creating your photo mosaics! 🎨
