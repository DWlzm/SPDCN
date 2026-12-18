# SPDCN: Strip-based Deformable Convolutional Network for Steel Surface Defect Segmentation
<img width="1293" height="1083" alt="image" src="https://github.com/user-attachments/assets/c258ae35-3f46-4fc7-9108-5b063db12b8b" />


---
Please Cite this :
```
@misc{SPDCN2026,
      title={SPDCN: Strip-based Deformable Convolutional Network for Steel Surface Defect Segmentation}, 
      author={Zhongming Liu and Bingbing Jiang and Guangxin Wan and Xiang Zou},
      year={2026},
      eprint={2607.21456},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.21456}, 
}
```

## Environment Setup

### Dependencies

```bash
pip install torch torchvision
pip install opencv-python numpy pillow tqdm
pip install scikit-learn  # for metric computation
```

### Recommended Environment

- Python >= 3.8
- PyTorch >= 1.10 (requires torchvision.ops.deform_conv2d)
- torchvision >= 0.10.0
- CUDA >= 11.1 (for GPU training)

---

## Dataset Configuration

### Directory Structure Overview

```
/path/to/your/data/
├── NEU_Seg-main/              # NEU_Seg defect dataset
│   ├── images/
│   │   ├── train/              # Training images (.png/.jpg)
│   │   └── test/               # Test images
│   └── masks/
│       ├── train/              # Training masks
│       └── test/               # Test masks
│
├── SD-saliency/               # SD-Saliency-900 dataset
│   ├── Source Images/         # Original images
│   │   ├── In_1.png ... In_300.png     # Inclusion
│   │   ├── Pa_1.png ... Pa_300.png     # Patch
│   │   └── Sc_1.png ... Sc_300.png     # Scratch
│   └── Ground truth/           # Mask images
│
├── Magnetic-tile/              # Magnetic-Tile dataset
│   ├── MT_Blowhole/Imgs/      # Blowhole (.jpg + .png mask)
│   ├── MT_Break/Imgs/         # Break
│   ├── MT_Crack/Imgs/         # Crack
│   ├── MT_Fray/Imgs/          # Fray
│   └── MT_Uneven/Imgs/        # Uneven
│
└── Severstal Steel Dataset/    # Severstal steel defect dataset
    ├── train/images/ + train/labels/     # YOLO-format labels
    ├── valid/images/ + valid/labels/
    └── test/images/
```

### Dataset Descriptions

| Dataset           | Number of Classes                       | Image Size | Split Ratio                            |
| ----------------- | --------------------------------------- | ---------- | -------------------------------------- |
| **NEU_Seg**       | 4 classes (6 defect types grouped)      | 200x200    | Manual train/test split required       |
| **SD-Saliency**   | 4 classes (In/Pa/Sc + background)       | 200x200    | train:val:test = 7:1.5:1.5 (automatic) |
| **Magnetic-Tile** | 6 classes (5 defect types + background) | 256x256    | train:val:test = 7:1.5:1.5 (automatic) |
| **Severstal**     | 4 classes                               | 1600x256   | Split by folder                        |

---

## Configuration File

All configurable parameters are centralized in [config.py](file:///root/My/SPDCN/config.py); changes take effect automatically across all scripts.

| Configuration Block   | Key Items                                                    | Description                                                  |
| --------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **Paths**             | `DATA_ROOT`, `DATASET_PATHS`                                 | Dataset root directory and per-dataset paths                 |
| **Training**          | `EPOCHS`, `INITIAL_LR`, `WEIGHT_DECAY`, `EARLY_STOPPING_PATIENCE` | Number of epochs, learning rate, regularization, early stopping |
| **Data Augmentation** | `NO_AUGMENT`                                                 | Set to `True` to disable data augmentation                   |
| **Visualization**     | `VIS_ENABLED`, `VIS_MAX_SAMPLES`, `DATASET_COLOR_MAP`        | Visualization toggle, max samples, dataset color scheme      |
| **Color Mapping**     | `DATASET_COLOR_MAP`                                          | BGR colors for each class in each dataset                    |
| **Class Names**       | `DATASET_CLASS_NAMES`                                        | Names displayed in the legend                                |

> **To change dataset paths**: simply modify `DATA_ROOT` and `DATASET_PATHS` at the top of [config.py](file:///root/My/SPDCN/config.py).

---

## Quick Start

### Training

```bash
# NEU_Seg dataset
python train.py --dataset neu --data_root /path/to/NEU_Seg-main

# SD-Saliency dataset
python train.py --dataset sd --data_root /path/to/SD-saliency

# Magnetic-Tile dataset
python train.py --dataset magnetic --data_root /path/to/Magnetic-tile

# Severstal dataset
python train.py --dataset severstal --data_root /path/to/Severstal
```

### Training Arguments

| Argument            | Default          | Description                                           |
| ------------------- | ---------------- | ----------------------------------------------------- |
| `--dataset`         | `neu`            | Dataset: `neu` / `sd` / `magnetic` / `severstal`      |
| `--data_root`       | automatic        | Dataset root directory                                |
| `--epochs`          | 250              | Maximum number of training epochs                     |
| `--batch_size`      | dataset-specific | Batch size                                            |
| `--lr`              | 1e-3             | Initial learning rate                                 |
| `--num_classes`     | dataset-specific | Number of segmentation classes                        |
| `--image_size`      | dataset-specific | Image size                                            |
| `--device`          | cuda/cpu         | Device to run on                                      |
| `--save_dir`        | `./results/`     | Model save directory                                  |
| `--no_augment`      | False            | Disable data augmentation                             |
| `--patience`        | 100              | Early stopping patience                               |
| `--seed`            | 42               | Random seed                                           |
| `--no_vis`          | False            | Skip test-set visualization                           |
| `--vis_max_samples` | 20               | Maximum number of test-set visualization images saved |

### Example: Custom Configuration

```bash
python train.py \
    --dataset neu \
    --data_root /my/data/NEU_Seg-main \
    --epochs 300 \
    --batch_size 16 \
    --lr 5e-4 \
    --num_classes 4 \
    --save_dir /my/output/models \
    --device cuda
```

---

## Model Output

After training completes, models are saved to:

```
./results/{dataset}/
├── best.pth              # Best validation model
├── result.txt            # Training log
└── visualization/        # Test-set visualizations (three-column comparison: original / GT / prediction)
    ├── xxx.png
    └── ...
```

`best.pth` contains:

- `model_state` — model weights
- `epoch` — epoch corresponding to the best model
- `mIoU` / `mDice` / `Acc` — best validation metrics
- `per_class_iou` — IoU for each class
- `num_classes` — number of classes
- `args` — training hyperparameters

Visualization notes: each image is a three-column concatenation, from left to right: **original image**, **GT mask**, **predicted mask**, with a color legend overlaid in the top-left corner. Color schemes per dataset:

| Dataset           | Background | Class 1     | Class 2 | Class 3 | Class 4 | Class 5    |
| ----------------- | ---------- | ----------- | ------- | ------- | ------- | ---------- |
| **NEU_Seg**       | Black      | Red         | Green   | Blue    | —       | —          |
| **SD-Saliency**   | Black      | Red         | Green   | Blue    | —       | —          |
| **Magnetic-Tile** | Black      | Pink-purple | Yellow  | Orange  | Purple  | Cyan-green |
| **Severstal**     | Black      | Red         | Green   | Blue    | —       | —          |

---

## Project Structure

```
SPDCN/
├── SPDCN.py                   # Core model (SPDCN + F-MDCM + ADADC + IFCA)
├── train.py                   # Unified training script (supports all datasets)
├── utils_losses_metrics.py     # Loss functions and evaluation metrics
├── config.py                   # Global configuration (hyperparameters, dataset paths, color schemes)
├── datasetload/               # Dataset loading modules
│   ├── __init__.py
│   ├── defects.py             # NEU_Seg dataset
│   ├── sd.py                  # SD-Saliency dataset
│   ├── magnetic_tile.py        # Magnetic-Tile dataset
│   └── severstal.py           # Severstal dataset
├── vis/                        # Visualization utility scripts
├── results/                    # Training results
└── README.md
```

---

## Model Architecture

SPDCN consists of the following core modules:

| Module            | Description                                                  |
| ----------------- | ------------------------------------------------------------ |
| `F-MDCM`          | Fuzzy-enhanced Multi-scale Dilated Context Module: channel splitting + multi-kernel convolution + IFCA |
| `IFCA`            | Intuitionistic Fuzzy Channel Attention: membership / non-membership / hesitation three-valued weights |
| `ADADC`           | Adaptive Direction-Aware Deformable Convolution: strip-wise offset prediction + modulation mask |
| `Encoder-Decoder` | 4-stage encoder + bottleneck + skip-connection decoder       |
