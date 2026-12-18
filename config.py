"""
SPDCN global configuration file.
All hyperparameters, dataset paths, training strategies, etc. are managed here.
Simply import this module at the top of train.py.
"""

import os

# ---------------------------------------------------------------------------
# Dataset root directory (modify to match your actual data location)
# ---------------------------------------------------------------------------
DATA_ROOT = "/root/My/spdcn/SPDCN/data"

DATASET_PATHS = {
    "neu":       os.path.join(DATA_ROOT, "NEU_Seg-main"),
    "sd":        os.path.join(DATA_ROOT, "SD-saliency"),
    "magnetic":  os.path.join(DATA_ROOT, "Magnetic-tile"),
    "severstal": os.path.join(DATA_ROOT, "Severstal Steel Dataset"),
}

# ---------------------------------------------------------------------------
# Dataset default configuration
# ---------------------------------------------------------------------------
# num_classes       : number of segmentation classes
# image_size        : image size (H, W)
# batch_size        : batch size (adjust according to GPU memory)
# train_images_subdir : NEU dataset only, training image subdirectory
# test_images_subdir  : NEU dataset only, test image subdirectory
# train_masks_subdir  : NEU dataset only, training mask subdirectory
# test_masks_subdir   : NEU dataset only, test mask subdirectory

DATASET_DEFAULTS = {
    "neu": dict(
        num_classes=4,
        image_size=(200, 200),
        batch_size=32,
        train_images_subdir="images/train",
        test_images_subdir="images/test",
        train_masks_subdir="masks/train",
        test_masks_subdir="masks/test",
    ),
    "sd": dict(
        num_classes=2,
        image_size=(200, 200),
        batch_size=32,
    ),
    "magnetic": dict(
        num_classes=6,
        image_size=(256, 256),
        batch_size=8,
    ),
    "severstal": dict(
        num_classes=4,
        image_size=(1600, 256),
        batch_size=4,
    ),
}

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
EPOCHS              = 250
INITIAL_LR          = 1e-3
WEIGHT_DECAY        = 1e-4
LR_FACTOR           = 0.8          # ReduceLROnPlateau decay factor
LR_PATIENCE         = 10           # Patience for learning rate plateau
MIN_LR              = 1e-6
MAX_GRAD_NORM       = 5.0
EARLY_STOPPING_PATIENCE = 100
SEED                = 42
NUM_WORKERS         = 4
SP_THRESHOLD        = 0.02         # Small connected component filtering threshold (ratio)
NO_AUGMENT          = False        # True = disable data augmentation

# ---------------------------------------------------------------------------
# Model save path
# ---------------------------------------------------------------------------
SAVE_DIR            = "./results/"
LOG_FILE            = None          # None = automatically write to SAVE_DIR/dataset/result.txt

# ---------------------------------------------------------------------------
# Visualization configuration
# ---------------------------------------------------------------------------
VIS_ENABLED         = True          # Whether to generate test-set visualization after training
VIS_MAX_SAMPLES     = 20            # Maximum number of test images to visualize
# Number of columns in visualization image: 0=prediction only  1=original+prediction  2=original+GT+prediction
VIS_COLS            = 2

# ---------------------------------------------------------------------------
# Dataset color mapping (BGR format)
# ---------------------------------------------------------------------------
# Each dataset has its own high-contrast color scheme for paper visualization
# Format: {class_id: [B, G, R]}
DATASET_COLOR_MAP = {
    "neu": {
        0: [0, 0, 0],        # Background - black
        1: [255, 0, 0],      # Slag inclusion - red
        2: [0, 255, 0],      # Patch - green
        3: [0, 0, 255],      # Scratch - blue
    },
    "sd": {
        0: [0, 0, 0],        # Background - black
        1: [255, 0, 0],      # Inclusion - red
        2: [0, 255, 0],      # Patch - green
        3: [0, 0, 255],      # Scratch - blue
    },
    "magnetic": {
        0: [0, 0, 0],          # Background - black
        1: [255, 0, 255],      # Blowhole - pink-purple
        2: [0, 255, 255],      # Break - yellow
        3: [255, 165, 0],      # Crack - orange
        4: [165, 0, 255],      # Fray - purple
        5: [0, 255, 165],      # Uneven - cyan-green
    },
    "severstal": {
        0: [0, 0, 0],          # Background - black
        1: [255, 0, 0],        # Defect 1 - red
        2: [0, 255, 0],        # Defect 2 - green
        3: [0, 0, 255],        # Defect 3 - blue
    },
}

# ---------------------------------------------------------------------------
# Dataset class names (for legend)
# ---------------------------------------------------------------------------
DATASET_CLASS_NAMES = {
    "neu":       ["Background", "Slag inclusion", "Patch", "Scratch"],
    "sd":        ["Background", "Inclusion", "Patch", "Scratch"],
    "magnetic":  ["Background", "Blowhole", "Break", "Crack", "Fray", "Uneven"],
    "severstal": ["Background", "Defect 1", "Defect 2", "Defect 3"],
}