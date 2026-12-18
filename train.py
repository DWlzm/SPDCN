"""SPDCN 统一训练脚本，支持 NEU / SD-Saliency / Magnetic-Tile / Severstal 数据集。

使用 --dataset 参数指定数据集：
  python train.py --dataset neu
  python train.py --dataset sd
  python train.py --dataset magnetic
  python train.py --dataset severstal

所有配置项均在 config.py 中统一管理。
"""

import os
import argparse
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from config import (
    DATASET_DEFAULTS,
    DATASET_COLOR_MAP,
    DATASET_CLASS_NAMES,
    DATASET_PATHS,
    SAVE_DIR,
    LOG_FILE,
    EPOCHS,
    INITIAL_LR,
    WEIGHT_DECAY,
    LR_FACTOR,
    LR_PATIENCE,
    MIN_LR,
    MAX_GRAD_NORM,
    EARLY_STOPPING_PATIENCE,
    SEED,
    NUM_WORKERS,
    SP_THRESHOLD,
    NO_AUGMENT,
    VIS_ENABLED,
    VIS_MAX_SAMPLES,
)
from SPDCN import SPDCN, build_spdcn
from datasetload import (
    DefectDataset,
    SDSaliencyDataset,
    MagneticTileDataset,
    SeverstalDataset,
)
from utils_losses_metrics import (
    DiceLoss,
    compute_confusion_matrix,
    metrics_from_confmat,
    evaluate_metrics,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# 数据加载器构建
# ---------------------------------------------------------------------------

def build_dataloaders(args):
    """根据 --dataset 构建 train / val / test DataLoader。"""
    if args.dataset == "neu":
        train_images = os.path.join(args.data_root, args.train_images_subdir)
        train_masks = os.path.join(args.data_root, args.train_masks_subdir)
        test_images = os.path.join(args.data_root, args.test_images_subdir)
        test_masks = os.path.join(args.data_root, args.test_masks_subdir)
        train_set = DefectDataset(
            images_dir=train_images, masks_dir=train_masks,
            augment=not args.no_augment, apply_clahe=False,
            sp_threshold=args.sp_threshold, num_classes=args.num_classes,
        )
        val_set = DefectDataset(
            images_dir=test_images, masks_dir=test_masks,
            augment=False, apply_clahe=False,
            sp_threshold=args.sp_threshold, num_classes=args.num_classes,
        )
        # NEU 没有独立的测试集，test 目录即作为 val，也作为可视化用的 test
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        test_loader = val_loader  # 复用

    elif args.dataset == "sd":
        imsz = (args.image_size, args.image_size)
        train_set = SDSaliencyDataset(
            data_root=args.data_root, split='train', augment=not args.no_augment,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        val_set = SDSaliencyDataset(
            data_root=args.data_root, split='val', augment=False,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        test_set = SDSaliencyDataset(
            data_root=args.data_root, split='test', augment=False,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

    elif args.dataset == "magnetic":
        imsz = (args.image_size, args.image_size)
        train_set = MagneticTileDataset(
            data_root=args.data_root, split='train', augment=not args.no_augment,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        val_set = MagneticTileDataset(
            data_root=args.data_root, split='val', augment=False,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        test_set = MagneticTileDataset(
            data_root=args.data_root, split='test', augment=False,
            apply_clahe=True, image_size=imsz, num_classes=args.num_classes,
            random_seed=args.seed,
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

    elif args.dataset == "severstal":
        train_set = SeverstalDataset(
            data_root=args.data_root, split='train', augment=not args.no_augment,
            apply_clahe=True, image_size=(args.image_size, args.image_size),
            num_classes=args.num_classes, random_seed=args.seed,
        )
        val_set = SeverstalDataset(
            data_root=args.data_root, split='valid', augment=False,
            apply_clahe=True, image_size=(args.image_size, args.image_size),
            num_classes=args.num_classes, random_seed=args.seed,
        )
        test_set = SeverstalDataset(
            data_root=args.data_root, split='test', augment=False,
            apply_clahe=True, image_size=(args.image_size, args.image_size),
            num_classes=args.num_classes, random_seed=args.seed,
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers, pin_memory=True)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)

    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# 训练 / 验证
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, ce_loss, dice_loss, device, num_classes, max_norm=5.0):
    model.train()
    total_loss, total_ce, total_dice, num_batches = 0.0, 0.0, 0.0, 0

    for batch in tqdm(loader, desc="Training", leave=False):
        x_ori = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits, _, _ = model(x_ori)
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = nn.functional.interpolate(logits, size=masks.shape[-2:],
                                               mode="bilinear", align_corners=False)

        loss_ce = ce_loss(logits, masks)
        loss_dice = dice_loss(logits, masks, num_classes=num_classes)
        loss = loss_ce + loss_dice

        optimizer.zero_grad()
        loss.backward()
        if max_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()

        total_loss += loss.item()
        total_ce += loss_ce.item()
        total_dice += loss_dice.item()
        num_batches += 1

    return total_loss / num_batches, total_ce / num_batches, total_dice / num_batches


@torch.no_grad()
def validate(model, loader, ce_loss, dice_loss, device, num_classes):
    model.eval()
    total_loss, total_ce, total_dice, num_batches = 0.0, 0.0, 0.0, 0
    all_preds, all_masks = [], []

    for batch in tqdm(loader, desc="Validating", leave=False):
        x_ori = batch["image"].to(device)
        masks = batch["mask"].to(device)

        logits, _, _ = model(x_ori)
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = nn.functional.interpolate(logits, size=masks.shape[-2:],
                                               mode="bilinear", align_corners=False)

        loss_ce = ce_loss(logits, masks)
        loss_dice = dice_loss(logits, masks, num_classes=num_classes)
        loss = loss_ce + loss_dice

        total_loss += loss.item()
        total_ce += loss_ce.item()
        total_dice += loss_dice.item()
        num_batches += 1

        preds = torch.argmax(logits, dim=1)
        all_preds.append(preds.cpu().numpy())
        all_masks.append(masks.cpu().numpy())

    avg_loss = total_loss / num_batches
    avg_ce = total_ce / num_batches
    avg_dice = total_dice / num_batches

    all_preds = np.concatenate(all_preds)
    all_masks = np.concatenate(all_masks)
    metrics = evaluate_metrics(all_masks, all_preds, num_classes)

    return avg_loss, avg_ce, avg_dice, metrics


# ---------------------------------------------------------------------------
# 测试集可视化
# ---------------------------------------------------------------------------

def _mask_to_colorimg(mask: np.ndarray, color_map: dict) -> np.ndarray:
    """将单通道掩膜转换为 BGR 彩色图像。"""
    h, w = mask.shape
    color_img = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        color_img[mask == class_id] = color
    return color_img


def _denormalize_image(img: np.ndarray) -> np.ndarray:
    """将归一化的 [0,1] 图像转换为 [0,255] uint8。"""
    # img: [C, H, W] or [H, W, C]
    if img.ndim == 3 and img.shape[0] in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return img


def _add_legend(img_bgr: np.ndarray, class_names: list, color_map: dict,
                font=cv2.FONT_HERSHEY_SIMPLEX, font_scale=0.55) -> np.ndarray:
    """在图像左上角叠加颜色图例。"""
    img_bgr = img_bgr.copy()
    x0, y0 = 5, 5
    line_h = 18
    for i, name in enumerate(class_names):
        color = tuple(color_map.get(i, [128, 128, 128]))
        cv2.rectangle(img_bgr, (x0, y0), (x0 + 20, y0 + line_h - 2), color, -1)
        cv2.putText(img_bgr, name, (x0 + 24, y0 + line_h - 5),
                    font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
        y0 += line_h
    return img_bgr


@torch.no_grad()
def visualize_predictions(model, loader, device, num_classes, dataset: str,
                         save_dir: str, max_samples: int = 20):
    """在测试集上推理，保存三列对比图 (原图 / GT / 预测)。"""
    model.eval()
    os.makedirs(save_dir, exist_ok=True)

    color_map = DATASET_COLOR_MAP.get(dataset, {})
    class_names = DATASET_CLASS_NAMES.get(dataset, [f"C{i}" for i in range(num_classes)])

    saved = 0
    for batch in tqdm(loader, desc="Visualizing", leave=False):
        x_ori = batch["image"].to(device)
        masks = batch["mask"].numpy()
        ids = batch["id"] if "id" in batch else [str(i) for i in range(len(masks))]

        logits, _, _ = model(x_ori)
        if logits.shape[-2:] != masks.shape[-2:]:
            logits = nn.functional.interpolate(logits, size=masks.shape[-2:],
                                               mode="bilinear", align_corners=False)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

        x_ori_np = x_ori.cpu().numpy()

        for i in range(len(ids)):
            sid = ids[i] if isinstance(ids[i], str) else str(ids[i].item())
            orig_img = _denormalize_image(x_ori_np[i])
            gt_color = _mask_to_colorimg(masks[i], color_map)
            pred_color = _mask_to_colorimg(preds[i], color_map)

            # 缩小宽高（Severstal 原始 1600x256 太大，缩放到 800 宽）
            scale = 800 / orig_img.shape[1] if orig_img.shape[1] > 800 else 1.0
            if scale < 1.0:
                new_w = int(orig_img.shape[1] * scale)
                new_h = int(orig_img.shape[0] * scale)
                orig_img = cv2.resize(orig_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
                gt_color = cv2.resize(gt_color, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                pred_color = cv2.resize(pred_color, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            # 添加图例
            orig_img = _add_legend(orig_img, class_names, color_map)
            gt_color = _add_legend(gt_color, class_names, color_map)
            pred_color = _add_legend(pred_color, class_names, color_map)

            # 横向拼接三图
            row = np.hstack([orig_img, gt_color, pred_color])
            cv2.imwrite(os.path.join(save_dir, f"{sid}.png"), row)
            saved += 1
            if saved >= max_samples:
                break
        if saved >= max_samples:
            break

    print(f"  可视化完成: {saved} 张图保存至 {save_dir}")
    return saved


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train SPDCN on multiple datasets")
    p.add_argument("--dataset", type=str, default="neu",
                   choices=["neu", "sd", "magnetic", "severstal"],
                   help="数据集: neu(NEU_Seg), sd(SD-Saliency), magnetic(Magnetic-tile), severstal(Severstal)")
    p.add_argument("--data_root", type=str, default=None,
                   help="数据集根目录（默认从 config.py 读取）")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=INITIAL_LR)
    p.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--num_classes", type=int, default=None)
    p.add_argument("--image_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save_dir", type=str, default=SAVE_DIR)
    p.add_argument("--log_file", type=str, default=LOG_FILE)
    p.add_argument("--no_augment", action="store_true", default=NO_AUGMENT,
                   help="禁用数据增强")
    p.add_argument("--sp_threshold", type=float, default=SP_THRESHOLD)
    p.add_argument("--lr_factor", type=float, default=LR_FACTOR)
    p.add_argument("--lr_patience", type=int, default=LR_PATIENCE)
    p.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE,
                   help="Early stopping 耐心值")
    p.add_argument("--min_lr", type=float, default=MIN_LR)
    p.add_argument("--max_norm", type=float, default=MAX_GRAD_NORM)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no_vis", action="store_true", default=not VIS_ENABLED,
                   help="训练结束后跳过测试集可视化")
    p.add_argument("--vis_max_samples", type=int, default=VIS_MAX_SAMPLES,
                   help="测试集可视化最多保存多少张图")

    # NEU 数据集专用子路径（其他数据集忽略）
    p.add_argument("--train_images_subdir", type=str,
                   default=DATASET_DEFAULTS["neu"]["train_images_subdir"])
    p.add_argument("--test_images_subdir", type=str,
                   default=DATASET_DEFAULTS["neu"]["test_images_subdir"])
    p.add_argument("--train_masks_subdir", type=str,
                   default=DATASET_DEFAULTS["neu"]["train_masks_subdir"])
    p.add_argument("--test_masks_subdir", type=str,
                   default=DATASET_DEFAULTS["neu"]["test_masks_subdir"])

    return p.parse_args()


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # 应用数据集默认值
    defaults = DATASET_DEFAULTS[args.dataset]
    args.data_root = args.data_root or DATASET_PATHS[args.dataset]
    args.num_classes = args.num_classes or defaults["num_classes"]
    args.batch_size = args.batch_size or defaults["batch_size"]
    if args.image_size is None and "image_size" in defaults:
        args.image_size = defaults["image_size"][0]

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"\n{'='*70}")
    print(f"SPDCN Training — Dataset: {args.dataset.upper()}")
    print(f"{'='*70}")
    print(f"  Device: {device}, Seed: {args.seed}")
    print(f"  Data root: {args.data_root}")
    print(f"  Num classes: {args.num_classes}, Image size: {args.image_size}")
    print(f"  Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"  LR: {args.lr}, Weight decay: {args.weight_decay}")
    print(f"  LR scheduler: ReduceLROnPlateau(factor={args.lr_factor}, patience={args.lr_patience})")
    print(f"  Early stopping patience: {args.patience}")
    print(f"  Augment: {not args.no_augment}")
    print()

    train_loader, val_loader, test_loader = build_dataloaders(args)
    print(f"  Train: {len(train_loader.dataset)}, Val: {len(val_loader.dataset)}, Test: {len(test_loader.dataset)}")

    # 模型
    model = build_spdcn(in_channels=3, base_channels=32, num_classes=args.num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  SPDCN params: {n_params / 1e6:.2f}M")

    # 损失 & 优化器
    ce_loss = nn.CrossEntropyLoss()
    dice_loss = DiceLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(
        optimizer, mode="max", factor=args.lr_factor,
        patience=args.lr_patience, verbose=True, min_lr=args.min_lr,
    )

    # 保存路径
    save_dir = os.path.join(args.save_dir, args.dataset)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "best.pth")
    if args.log_file is None:
        args.log_file = os.path.join(save_dir, "result.txt")
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=" * 70)
    log(f"SPDCN Training — Dataset: {args.dataset.upper()}")
    log(f"Data root: {args.data_root}")
    log(f"Num classes: {args.num_classes}, Image size: {args.image_size}")
    log(f"Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")
    log(f"Model params: {n_params / 1e6:.2f}M")
    log("=" * 70)

    best_miou = -1.0
    patience_counter = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t_loss, t_ce, t_dice = train_one_epoch(
            model, train_loader, optimizer, ce_loss, dice_loss,
            device, args.num_classes, args.max_norm,
        )
        v_loss, v_ce, v_dice, metrics = validate(
            model, val_loader, ce_loss, dice_loss, device, args.num_classes,
        )

        scheduler.step(metrics['mIoU'])
        lr_now = optimizer.param_groups[0]["lr"]

        log(f"Epoch [{epoch}/{args.epochs}]")
        log(f"  Train: loss={t_loss:.4f} (ce={t_ce:.4f}, dice={t_dice:.4f})")
        log(f"  Val:   loss={v_loss:.4f} (ce={v_ce:.4f}, dice={v_dice:.4f})")
        log(f"  Val mIoU: {metrics['mIoU']:.4f}, mDice: {metrics['mDice']:.4f}, Acc: {metrics['Acc']:.4f}")
        log(f"  LR: {lr_now:.2e}")

        if metrics['mIoU'] > best_miou:
            best_miou = metrics['mIoU']
            patience_counter = 0
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "mIoU": metrics['mIoU'],
                "mDice": metrics['mDice'],
                "Acc": metrics['Acc'],
                "per_class_iou": metrics['per_class_iou'],
                "num_classes": args.num_classes,
                "args": vars(args),
            }, save_path)
            log(f"  >> Best model saved (mIoU={best_miou:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                log(f"Early stopping at epoch {epoch}")
                break

        with open(args.log_file, 'w') as f:
            f.write('\n'.join(log_lines))

    elapsed = time.time() - start_time
    log(f"\nTraining completed in {elapsed:.1f}s")
    log(f"Best val mIoU: {best_miou:.4f}")
    with open(args.log_file, 'w') as f:
        f.write('\n'.join(log_lines))

    # --- 测试集可视化 ---
    if not args.no_vis:
        print(f"\n生成测试集可视化...")
        vis_save_dir = os.path.join(save_dir, "visualization")
        # 加载最佳模型（device 已转回 cpu/gpu，需要与保存时一致）
        visualize_predictions(
            model=model, loader=test_loader,
            device=device, num_classes=args.num_classes,
            dataset=args.dataset, save_dir=vis_save_dir,
            max_samples=args.vis_max_samples,
        )

    print(f"\nDone! Best model: {save_path} (mIoU={best_miou:.4f})")


if __name__ == "__main__":
    main()
