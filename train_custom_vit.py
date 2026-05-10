#!/usr/bin/env python3
"""
Anti-Spoofing Approach 1: Custom Vision Transformer (ViT)
=========================================================
Trains a custom-built ViT from scratch with an optimized pipeline:
  - CLAHE + histogram equalization preprocessing
  - Standardized 224x224 input
  - Advanced augmentation (MixUp, CutMix, AutoAugment)
  - Focal Loss + label smoothing
  - Cosine LR with warmup
  - EMA model weights
  - Gradient accumulation
  - AMP mixed precision

Dataset formats supported
--------------------------
Format A (auto split):
    data_dir/real/  data_dir/spoof/

Format B (explicit splits):
    data_dir/train/real/   data_dir/train/spoof/
    data_dir/val/real/     data_dir/val/spoof/
    data_dir/test/real/    data_dir/test/spoof/   (optional)

Example
-------
python train_custom_vit.py \
  --data-dir /path/to/dataset \
  --output-dir runs/custom_vit \
  --epochs 30 \
  --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # gracefully handle truncated/corrupted images
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CLASS_NAMES = ["real", "spoof"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMG_SIZE = 224


# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Dict, path: Path) -> None:
    with path.open("w") as f:
        json.dump(obj, f, indent=2)


def safe_metric(fn, y_true, y_score):
    try:
        return float(fn(y_true, y_score)) if len(set(y_true)) >= 2 else None
    except ValueError:
        return None


# ─────────────────────────────────────────────
# CLAHE Preprocessing Transform
# ─────────────────────────────────────────────
class CLAHETransform:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) in LAB space."""
    def __init__(self, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        img_np = np.array(img)
        lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(result)


class FrequencyDomainAugment:
    """Randomly mask high-frequency components (simulate compression artifacts)."""
    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        img_np = np.array(img).astype(np.float32)
        for c in range(3):
            fft = np.fft.fft2(img_np[:, :, c])
            fshift = np.fft.fftshift(fft)
            rows, cols = img_np.shape[:2]
            mask_r = random.randint(rows // 6, rows // 3)
            mask_c = random.randint(cols // 6, cols // 3)
            cx, cy = rows // 2, cols // 2
            fshift[cx - mask_r:cx + mask_r, cy - mask_c:cy + mask_c] *= random.uniform(0.5, 1.0)
            img_np[:, :, c] = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift)))
        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
        return Image.fromarray(img_np)


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
def build_transforms(use_clahe: bool = True) -> Tuple[Callable, Callable]:
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    pre = [CLAHETransform()] if use_clahe else []

    train_tf = T.Compose(
        pre + [
            T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
            T.RandomCrop(IMG_SIZE),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.1),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
            FrequencyDomainAugment(p=0.2),
            T.RandomGrayscale(p=0.05),
            T.ToTensor(),
            T.Normalize(mean, std),
            T.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ]
    )

    val_tf = T.Compose(
        pre + [
            T.Resize((IMG_SIZE, IMG_SIZE)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )
    return train_tf, val_tf


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
def collect_samples(root: Path) -> List[Tuple[str, int]]:
    samples = []
    for cls, label in CLASS_TO_IDX.items():
        folder = root / cls
        if not folder.exists():
            raise FileNotFoundError(f"Missing folder: {folder}")
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS:
                samples.append((str(p), label))
    if not samples:
        raise RuntimeError(f"No images found under {root}")
    return samples


def load_splits(data_dir: Path, val_ratio: float, seed: int):
    train_dir, val_dir, test_dir = data_dir / "train", data_dir / "val", data_dir / "test"
    if train_dir.exists() and val_dir.exists():
        tr = collect_samples(train_dir)
        va = collect_samples(val_dir)
        te = collect_samples(test_dir) if test_dir.exists() else None
        return tr, va, te
    all_s = collect_samples(data_dir)
    labels = [l for _, l in all_s]
    tr, va = train_test_split(all_s, test_size=val_ratio, random_state=seed, stratify=labels)
    return tr, va, None


class FaceDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], transform: Optional[Callable] = None):
        self.samples  = samples
        self.transform = transform
        self.labels   = [l for _, l in samples]

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            # Return a blank image if the file is corrupted/truncated
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        if self.transform:
            img = self.transform(img)
        return img, label


def weighted_sampler(dataset: FaceDataset) -> WeightedRandomSampler:
    labels = np.array(dataset.labels)
    counts = np.maximum(np.bincount(labels, minlength=2), 1)
    w = (1.0 / counts)[labels]
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), replacement=True)


def make_loaders(args):
    train_tf, val_tf = build_transforms(use_clahe=args.clahe)
    tr_s, va_s, te_s = load_splits(Path(args.data_dir), args.val_ratio, args.seed)

    tr_ds = FaceDataset(tr_s, train_tf)
    va_ds = FaceDataset(va_s, val_tf)
    te_ds = FaceDataset(te_s, val_tf) if te_s else None

    sampler = weighted_sampler(tr_ds) if args.weighted_sampler else None
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    tr_l = DataLoader(tr_ds, sampler=sampler, shuffle=(sampler is None), drop_last=True,  **kw)
    va_l = DataLoader(va_ds, shuffle=False, **kw)
    te_l = DataLoader(te_ds, shuffle=False, **kw) if te_ds else None

    summary = {
        "train": len(tr_ds), "val": len(va_ds), "test": len(te_ds) if te_ds else 0,
        "train_counts": dict(zip(CLASS_NAMES, np.bincount(tr_ds.labels, minlength=2).tolist())),
        "val_counts":   dict(zip(CLASS_NAMES, np.bincount(va_ds.labels, minlength=2).tolist())),
    }
    return tr_l, va_l, te_l, summary


# ─────────────────────────────────────────────
# MixUp / CutMix
# ─────────────────────────────────────────────
def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def rand_bbox(size, lam):
    H, W = size[2], size[3]
    cut_rat = math.sqrt(1.0 - lam)
    cut_h, cut_w = int(H * cut_rat), int(W * cut_rat)
    cx, cy = random.randint(0, W), random.randint(0, H)
    x1, y1 = max(cx - cut_w // 2, 0), max(cy - cut_h // 2, 0)
    x2, y2 = min(cx + cut_w // 2, W), min(cy + cut_h // 2, H)
    return x1, y1, x2, y2


def cutmix_data(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x1, y1, x2, y2 = rand_bbox(x.size(), lam)
    x_new = x.clone()
    x_new[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam = 1 - (x2 - x1) * (y2 - y1) / (x.size(2) * x.size(3))
    return x_new, y, y[idx], lam


# ─────────────────────────────────────────────
# Model: Custom ViT
# ─────────────────────────────────────────────
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x)


class DropPath(nn.Module):
    """Stochastic depth regularization."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device)
        mask = torch.floor(mask + keep)
        return x * mask / keep


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (embed_dim // num_heads) ** -0.5
        self.qkv  = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


class FFN(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=4, drop=0.0):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.fc1  = nn.Linear(embed_dim, hidden)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden, embed_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = Attention(embed_dim, num_heads, attn_drop, drop)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn   = FFN(embed_dim, mlp_ratio, drop)
        self.dp    = DropPath(drop_path)

    def forward(self, x):
        x = x + self.dp(self.attn(self.norm1(x)))
        x = x + self.dp(self.ffn(self.norm2(x)))
        return x


class CustomViT(nn.Module):
    def __init__(
        self,
        img_size=224, patch_size=16, embed_dim=768,
        depth=12, num_heads=12, mlp_ratio=4,
        drop=0.1, attn_drop=0.0, drop_path_rate=0.1,
        num_classes=2,
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop  = nn.Dropout(drop)

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop, attn_drop, dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head with bottleneck
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim // 2, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        x   = self.pos_drop(x)
        x   = self.blocks(x)
        x   = self.norm(x[:, 0])
        return self.head(x)


# ─────────────────────────────────────────────
# EMA
# ─────────────────────────────────────────────
class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, m_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.copy_(ema_p * self.decay + m_p.detach() * (1 - self.decay))


# ─────────────────────────────────────────────
# Loss
# ─────────────────────────────────────────────
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none", label_smoothing=label_smoothing)

    def forward(self, inputs, targets):
        ce = self.ce(inputs, targets)
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


# ─────────────────────────────────────────────
# LR schedule: linear warmup + cosine decay
# ─────────────────────────────────────────────
def build_scheduler(optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(warmup_epochs, 1)
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return min_lr + 0.5 * (1 - min_lr) * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────
# Metrics & evaluation
# ─────────────────────────────────────────────
@dataclass
class Metrics:
    split: str; model_name: str; loss: Optional[float]
    accuracy: float; balanced_accuracy: float
    precision: float; recall: float; f1: float
    roc_auc: Optional[float]; avg_precision: Optional[float]
    tn: int; fp: int; fn: int; tp: int
    specificity: float; sensitivity: float


def evaluate(model, loader, criterion, device, model_name, split, out_dir=None, save=False, threshold=0.5):
    model.eval()
    y_true, y_pred, y_prob, losses = [], [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            if criterion:
                losses.append(criterion(logits, labels).item())
            prob = torch.softmax(logits, 1)[:, 1]
            pred = (prob >= threshold).long()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
            y_prob.extend(prob.cpu().tolist())

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel().tolist()
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0

    m = Metrics(
        split=split, model_name=model_name,
        loss=float(np.mean(losses)) if losses else None,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        roc_auc=safe_metric(roc_auc_score, y_true, y_prob),
        avg_precision=safe_metric(average_precision_score, y_true, y_prob),
        tn=tn, fp=fp, fn=fn, tp=tp,
        specificity=float(spec), sensitivity=float(sens),
    )

    if save and out_dir:
        ensure_dir(out_dir)
        pfx = f"custom_vit_{split}"
        pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "prob_spoof": y_prob}).to_csv(
            out_dir / f"{pfx}_predictions.csv", index=False
        )
        save_json(asdict(m), out_dir / f"{pfx}_metrics.json")
        _save_cm(cm, out_dir / f"{pfx}_cm.png", f"Custom ViT – {split}")
        pd.DataFrame(cm, index=["true_real", "true_spoof"], columns=["pred_real", "pred_spoof"]).to_csv(
            out_dir / f"{pfx}_cm.csv"
        )
        report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)
        (out_dir / f"{pfx}_report.txt").write_text(report)

    return m


def _save_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted", ylabel="True", title=title)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i,j], ha="center", va="center",
                    color="white" if cm[i,j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────
def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(Path(args.output_dir))
    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    metrics_dir = ensure_dir(out_dir / "metrics")

    save_json(vars(args), out_dir / "config.json")
    print(f"Device: {device}")

    tr_l, va_l, te_l, summary = make_loaders(args)
    save_json(summary, out_dir / "data_summary.json")
    print(json.dumps(summary, indent=2))

    model = CustomViT(
        img_size=IMG_SIZE,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        drop=args.dropout,
        attn_drop=args.attn_drop,
        drop_path_rate=args.drop_path,
        num_classes=2,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    ema = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    criterion = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_scheduler(optimizer, args.warmup_epochs, args.epochs)
    scaler    = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    best_f1, best_epoch = -1.0, 0
    ckpt_path = ckpt_dir / "custom_vit_best.pt"
    history: List[Dict] = []

    # Early stopping
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, steps = 0.0, 0
        use_mixup   = args.mixup and random.random() < 0.5
        use_cutmix  = args.cutmix and not use_mixup and random.random() < 0.5

        for batch_idx, (imgs, labels) in enumerate(tr_l):
            imgs, labels = imgs.to(device), labels.to(device)

            # MixUp / CutMix
            if use_mixup:
                imgs, y_a, y_b, lam = mixup_data(imgs, labels, args.mixup_alpha)
            elif use_cutmix:
                imgs, y_a, y_b, lam = cutmix_data(imgs, labels, args.cutmix_alpha)
            else:
                y_a = y_b = labels; lam = 1.0

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                logits = model(imgs)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            if (batch_idx + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema:
                    ema.update(model)

            total_loss += loss.item() * args.grad_accum
            steps += 1

        scheduler.step()
        train_loss = total_loss / max(steps, 1)

        # Validate with EMA model if available
        eval_model = ema.ema if ema else model
        val_m = evaluate(eval_model, va_l, criterion, device, "Custom ViT", "val")

        improved = val_m.f1 > best_f1
        if improved:
            best_f1, best_epoch = val_m.f1, epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict() if ema else None,
                "optimizer_state_dict": optimizer.state_dict(),
                "best_f1": best_f1, "class_names": CLASS_NAMES,
            }, ckpt_path)
        else:
            patience_counter += 1

        row = {
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss, "time_s": round(time.time() - t0, 1),
            **{f"val_{k}": v for k, v in asdict(val_m).items() if k not in {"split", "model_name"}},
        }
        history.append(row)

        print(
            f"[Epoch {epoch:03d}/{args.epochs}] "
            f"loss={train_loss:.4f} val_f1={val_m.f1:.4f} "
            f"val_acc={val_m.accuracy:.4f} val_auc={val_m.roc_auc or 0:.4f} "
            f"best={best_f1:.4f} {'★' if improved else ''}"
        )

        if patience_counter >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {args.early_stop_patience} epochs)")
            break

    # Save history
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    _plot_history(history, out_dir / "training_curves.png")

    # Final evaluation with best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    eval_model = ema.ema if ema else model
    eval_model.load_state_dict(ckpt["ema_state_dict"] if ema else ckpt["model_state_dict"])

    print("\n===== Validation metrics (best checkpoint) =====")
    val_m = evaluate(eval_model, va_l, criterion, device, "Custom ViT", "val",
                     out_dir=metrics_dir, save=True)
    print(json.dumps(asdict(val_m), indent=2))

    if te_l:
        print("\n===== Test metrics =====")
        te_m = evaluate(eval_model, te_l, criterion, device, "Custom ViT", "test",
                        out_dir=metrics_dir, save=True)
        print(json.dumps(asdict(te_m), indent=2))

    print(f"\nBest val F1: {best_f1:.4f} @ epoch {best_epoch}")
    print(f"Outputs saved to: {out_dir.resolve()}")


def _plot_history(history: List[Dict], path: Path):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(df["epoch"], df["train_loss"], label="train_loss")
    if "val_loss" in df.columns:
        axes[0].plot(df["epoch"], df["val_loss"], label="val_loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].set_xlabel("Epoch")
    axes[1].plot(df["epoch"], df["val_accuracy"], label="accuracy")
    axes[1].plot(df["epoch"], df["val_balanced_accuracy"], label="balanced_acc")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].set_xlabel("Epoch")
    axes[2].plot(df["epoch"], df["val_f1"], label="f1_spoof")
    if "val_roc_auc" in df.columns:
        axes[2].plot(df["epoch"], df["val_roc_auc"].fillna(0), label="roc_auc")
    axes[2].set_title("F1 / AUC"); axes[2].legend(); axes[2].set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Custom ViT Anti-Spoofing Trainer")
    p.add_argument("--data-dir",    required=True)
    p.add_argument("--output-dir",  default="runs/custom_vit")
    p.add_argument("--epochs",      type=int,   default=30)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--val-ratio",   type=float, default=0.2)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight-decay",type=float, default=0.05)
    p.add_argument("--warmup-epochs",type=int,  default=5)
    p.add_argument("--grad-clip",   type=float, default=1.0)
    p.add_argument("--grad-accum",  type=int,   default=1)
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--attn-drop",   type=float, default=0.0)
    p.add_argument("--drop-path",   type=float, default=0.1)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ema-decay",   type=float, default=0.9999)
    p.add_argument("--patch-size",  type=int,   default=16)
    p.add_argument("--embed-dim",   type=int,   default=768)
    p.add_argument("--depth",       type=int,   default=12)
    p.add_argument("--num-heads",   type=int,   default=12)
    p.add_argument("--mlp-ratio",   type=float, default=4.0)
    p.add_argument("--mixup-alpha", type=float, default=0.4)
    p.add_argument("--cutmix-alpha",type=float, default=1.0)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--amp",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mixup",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cutmix",         action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--clahe",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weighted-sampler", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())