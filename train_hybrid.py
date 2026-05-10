#!/usr/bin/env python3
"""
Anti-Spoofing Approach 3: EfficientNet-B0 + Transformer Hybrid
===============================================================
EfficientNet-B0 extracts rich spatial features → converted to tokens →
refined by a lightweight Transformer encoder.

Enhanced pipeline:
  - CLAHE preprocessing in LAB space
  - Texture-aware augmentation (LBP simulation, JPEG compression)
  - Standardized 224×224 input
  - MixUp / CutMix
  - Class-balanced focal loss
  - Two-phase training: freeze backbone → full fine-tune
  - Cosine LR with linear warmup
  - EMA model weights
  - AMP mixed precision + gradient accumulation
  - Test-Time Augmentation (TTA) at evaluation

Dataset formats supported
--------------------------
Format A (auto split):  data_dir/real/  data_dir/spoof/
Format B (explicit):    data_dir/train/real|spoof   data_dir/val/real|spoof   [data_dir/test/...]

Example
-------
python train_hybrid.py \
  --data-dir /path/to/dataset \
  --output-dir runs/hybrid \
  --epochs-warmup 5 \
  --epochs-finetune 20 \
  --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
CLASS_NAMES  = ["real", "spoof"]
CLASS_TO_IDX = {n: i for i, n in enumerate(CLASS_NAMES)}
IMG_EXTS     = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMG_SIZE     = 224


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

def ensure_dir(p: Path) -> Path: p.mkdir(parents=True, exist_ok=True); return p
def save_json(obj, path): path.open("w").write(json.dumps(obj, indent=2))
def safe_m(fn, y_true, y_score):
    try: return float(fn(y_true, y_score)) if len(set(y_true)) >= 2 else None
    except ValueError: return None


# ─────────────────────────────────────────────
# Advanced preprocessing / augmentation
# ─────────────────────────────────────────────
class CLAHETransform:
    def __init__(self, clip=2.0, tile=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


class JpegAug:
    """Simulate JPEG compression at random quality."""
    def __init__(self, p=0.25, q_low=20, q_high=90):
        self.p = p; self.q_low = q_low; self.q_high = q_high

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        import io
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.q_low, self.q_high))
        buf.seek(0)
        return Image.open(buf).copy()


class TextureAug:
    """Apply simple texture-destroying / texture-preserving transforms."""
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        arr = np.array(img)
        mode = random.choice(["sharpen", "blur_local", "noise"])
        if mode == "sharpen":
            kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]], dtype=np.float32)
            for c in range(3):
                arr[:,:,c] = np.clip(cv2.filter2D(arr[:,:,c], -1, kernel), 0, 255)
        elif mode == "blur_local":
            k = random.choice([3, 5])
            arr = cv2.GaussianBlur(arr, (k, k), 0)
        else:
            noise = np.random.normal(0, random.uniform(5, 20), arr.shape).astype(np.int16)
            arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
def build_transforms(use_clahe=True):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    pre  = [CLAHETransform()] if use_clahe else []

    train_tf = T.Compose(pre + [
        T.Resize((IMG_SIZE + 24, IMG_SIZE + 24)),
        T.RandomCrop(IMG_SIZE),
        T.RandomHorizontalFlip(0.5),
        T.RandomRotation(12),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
        JpegAug(p=0.25),
        TextureAug(p=0.2),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.25),
        T.RandomGrayscale(0.05),
        T.ToTensor(),
        T.Normalize(mean, std),
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    val_tf = T.Compose(pre + [
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    return train_tf, val_tf


def tta_transforms():
    """5-crop TTA transforms."""
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    tfs = []
    for flip in [False, True]:
        for crop_fn in [
            T.CenterCrop(IMG_SIZE),
            T.RandomCrop(IMG_SIZE),
        ]:
            parts = [T.Resize((IMG_SIZE + 16, IMG_SIZE + 16)), crop_fn]
            if flip:
                parts.append(T.RandomHorizontalFlip(p=1.0))
            parts += [T.ToTensor(), T.Normalize(mean, std)]
            tfs.append(T.Compose(parts))
    return tfs


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
def collect_samples(root: Path):
    samples = []
    for cls, lbl in CLASS_TO_IDX.items():
        folder = root / cls
        if not folder.exists():
            raise FileNotFoundError(f"Missing: {folder}")
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                samples.append((str(p), lbl))
    if not samples:
        raise RuntimeError(f"No images in {root}")
    return samples


def load_splits(data_dir: Path, val_ratio, seed):
    tr_d, va_d, te_d = data_dir/"train", data_dir/"val", data_dir/"test"
    if tr_d.exists() and va_d.exists():
        return collect_samples(tr_d), collect_samples(va_d), \
               (collect_samples(te_d) if te_d.exists() else None)
    all_s = collect_samples(data_dir)
    labels = [l for _, l in all_s]
    tr, va = train_test_split(all_s, test_size=val_ratio, random_state=seed, stratify=labels)
    return tr, va, None


class FaceDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples; self.transform = transform
        self.labels = [l for _, l in samples]
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        return self.transform(img) if self.transform else img, label


class TTADataset(Dataset):
    """Dataset for test-time augmentation."""
    def __init__(self, samples, transforms_list):
        self.samples = samples
        self.tfs = transforms_list
        self.labels = [l for _, l in samples]
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        return [tf(img) for tf in self.tfs], label


def make_weighted_sampler(ds: FaceDataset):
    labels = np.array(ds.labels)
    counts = np.maximum(np.bincount(labels, minlength=2), 1)
    w = (1.0 / counts)[labels]
    return WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), True)


def make_loaders(args):
    tr_tf, va_tf = build_transforms(args.clahe)
    tr_s, va_s, te_s = load_splits(Path(args.data_dir), args.val_ratio, args.seed)
    tr_ds = FaceDataset(tr_s, tr_tf)
    va_ds = FaceDataset(va_s, va_tf)
    te_ds = FaceDataset(te_s, va_tf) if te_s else None
    sampler = make_weighted_sampler(tr_ds) if args.weighted_sampler else None
    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
    tr_l = DataLoader(tr_ds, sampler=sampler, shuffle=(sampler is None), drop_last=True, **kw)
    va_l = DataLoader(va_ds, shuffle=False, **kw)
    te_l = DataLoader(te_ds, shuffle=False, **kw) if te_ds else None
    summary = {
        "train": len(tr_ds), "val": len(va_ds), "test": len(te_ds) if te_ds else 0,
        "train_counts": dict(zip(CLASS_NAMES, np.bincount(tr_ds.labels, minlength=2).tolist())),
        "val_counts":   dict(zip(CLASS_NAMES, np.bincount(va_ds.labels, minlength=2).tolist())),
    }
    return tr_l, va_l, te_l, summary, va_s, te_s


# ─────────────────────────────────────────────
# MixUp / CutMix helpers
# ─────────────────────────────────────────────
def mixup(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam*x + (1-lam)*x[idx], y, y[idx], lam

def rand_bbox(size, lam):
    H, W = size[2], size[3]; cr = math.sqrt(1-lam)
    ch, cw = int(H*cr), int(W*cr)
    cx, cy = random.randint(0,W), random.randint(0,H)
    return max(cx-cw//2,0), max(cy-ch//2,0), min(cx+cw//2,W), min(cy+ch//2,H)

def cutmix(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x1,y1,x2,y2 = rand_bbox(x.size(), lam)
    xn = x.clone(); xn[:,:,y1:y2,x1:x2] = x[idx,:,y1:y2,x1:x2]
    return xn, y, y[idx], 1-(x2-x1)*(y2-y1)/(x.size(2)*x.size(3))

def mix_loss(criterion, pred, ya, yb, lam):
    return lam*criterion(pred,ya) + (1-lam)*criterion(pred,yb)


# ─────────────────────────────────────────────
# Model: EfficientNet-B0 + Transformer Hybrid
# ─────────────────────────────────────────────
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if not self.training or self.drop_prob == 0.0: return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,)*(x.ndim-1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * torch.floor(mask + keep) / keep


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4, drop=0.1, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, heads, dropout=attn_drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, dim), nn.Dropout(drop),
        )
        self.dp = DropPath(drop_path)

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + self.dp(h)
        x = x + self.dp(self.ffn(self.norm2(x)))
        return x


class HybridModel(nn.Module):
    """
    EfficientNet-B0 feature extractor → 7×7 spatial tokens →
    CLS-augmented Transformer → binary classifier.
    """
    def __init__(
        self,
        pretrained=True, embed_dim=256,
        num_heads=8, depth=4, pooled_hw=7,
        drop=0.1, attn_drop=0.0, drop_path_rate=0.1,
        num_classes=2,
    ):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features       # output: (B, 1280, H', W')
        self.pool     = nn.AdaptiveAvgPool2d((pooled_hw, pooled_hw))

        self.input_proj = nn.Sequential(
            nn.Linear(1280, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        num_tokens = pooled_hw * pooled_hw
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens + 1, embed_dim))
        self.pos_drop  = nn.Dropout(drop)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio=4,
                             drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Dual-branch classifier: CLS token + global avg pool of all tokens
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.size(0)
        # CNN feature extraction
        x = self.features(x)               # (B, 1280, H', W')
        x = self.pool(x)                   # (B, 1280, pooled_hw, pooled_hw)
        x = x.flatten(2).transpose(1, 2)   # (B, N, 1280)
        x = self.input_proj(x)             # (B, N, embed_dim)

        # Prepend CLS token + positional encoding
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        x   = self.pos_drop(x)

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # Dual readout: CLS + mean of patch tokens
        cls_out = x[:, 0]                  # (B, embed_dim)
        avg_out = x[:, 1:].mean(dim=1)     # (B, embed_dim)
        return self.head(torch.cat([cls_out, avg_out], dim=-1))

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True

    def transformer_params(self):
        return [p for n, p in self.named_parameters()
                if "features" not in n and p.requires_grad]

    def backbone_params(self):
        return [p for p in self.features.parameters() if p.requires_grad]


# ─────────────────────────────────────────────
# Focal Loss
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
# EMA
# ─────────────────────────────────────────────
class ModelEMA:
    def __init__(self, model, decay=0.9999):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ep, mp in zip(self.ema.parameters(), model.parameters()):
            ep.copy_(ep * self.decay + mp.detach() * (1 - self.decay))


# ─────────────────────────────────────────────
# Cosine + warmup scheduler
# ─────────────────────────────────────────────
def cosine_warmup(optimizer, warmup, total, min_lr=1e-6):
    def fn(epoch):
        if epoch < warmup: return (epoch+1)/max(warmup, 1)
        prog = (epoch-warmup)/max(total-warmup, 1)
        return min_lr + 0.5*(1-min_lr)*(1+math.cos(math.pi*prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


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


def evaluate(model, loader, criterion, device, model_name, split, out_dir=None, save=False, thr=0.5):
    model.eval()
    y_true, y_pred, y_prob, losses = [], [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            if criterion: losses.append(criterion(logits, labels).item())
            prob = torch.softmax(logits, 1)[:, 1]
            pred = (prob >= thr).long()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(pred.cpu().tolist())
            y_prob.extend(prob.cpu().tolist())

    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel().tolist()
    m = Metrics(
        split=split, model_name=model_name,
        loss=float(np.mean(losses)) if losses else None,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        roc_auc=safe_m(roc_auc_score, y_true, y_prob),
        avg_precision=safe_m(average_precision_score, y_true, y_prob),
        tn=tn, fp=fp, fn=fn, tp=tp,
        specificity=tn/(tn+fp) if (tn+fp) else 0.0,
        sensitivity=tp/(tp+fn) if (tp+fn) else 0.0,
    )
    if save and out_dir:
        ensure_dir(out_dir)
        pfx = f"hybrid_{split}"
        pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "prob_spoof": y_prob}).to_csv(
            out_dir / f"{pfx}_predictions.csv", index=False)
        save_json(asdict(m), out_dir / f"{pfx}_metrics.json")
        _plot_cm(cm, out_dir / f"{pfx}_cm.png", f"Hybrid – {split}")
        pd.DataFrame(cm, index=["true_real","true_spoof"], columns=["pred_real","pred_spoof"]).to_csv(
            out_dir / f"{pfx}_cm.csv")
        (out_dir / f"{pfx}_report.txt").write_text(
            classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    return m


def evaluate_tta(model, samples, transforms_list, device, batch_size, num_workers, model_name, split, out_dir=None, save=False):
    """Ensemble predictions over TTA transforms."""
    model.eval()
    mean = [0.485, 0.456, 0.406]; std = [0.229, 0.224, 0.225]

    all_probs = None
    labels_list = [l for _, l in samples]

    for tf in transforms_list:
        ds = FaceDataset(samples, transform=tf)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        probs = []
        with torch.no_grad():
            for imgs, _ in loader:
                logits = model(imgs.to(device))
                probs.extend(torch.softmax(logits, 1)[:, 1].cpu().tolist())
        probs = np.array(probs)
        all_probs = probs if all_probs is None else all_probs + probs

    y_prob = (all_probs / len(transforms_list)).tolist()
    y_true = labels_list
    y_pred = [int(p >= 0.5) for p in y_prob]

    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel().tolist()
    m = Metrics(
        split=f"{split}_tta", model_name=model_name,
        loss=None,
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        roc_auc=safe_m(roc_auc_score, y_true, y_prob),
        avg_precision=safe_m(average_precision_score, y_true, y_prob),
        tn=tn, fp=fp, fn=fn, tp=tp,
        specificity=tn/(tn+fp) if (tn+fp) else 0.0,
        sensitivity=tp/(tp+fn) if (tp+fn) else 0.0,
    )
    if save and out_dir:
        ensure_dir(out_dir)
        pfx = f"hybrid_{split}_tta"
        pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "prob_spoof": y_prob}).to_csv(
            out_dir / f"{pfx}_predictions.csv", index=False)
        save_json(asdict(m), out_dir / f"{pfx}_metrics.json")
        _plot_cm(cm, out_dir / f"{pfx}_cm.png", f"Hybrid TTA – {split}")
    return m


def _plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, cmap="Blues"); fig.colorbar(im, ax=ax)
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted", ylabel="True", title=title)
    t = cm.max()/2.0
    for i in range(2):
        for j in range(2):
            ax.text(j,i,cm[i,j], ha="center",va="center",
                    color="white" if cm[i,j]>t else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_history(history, path):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1,3, figsize=(15,4))
    axes[0].plot(df.epoch, df.train_loss, label="train"); axes[0].set_title("Loss"); axes[0].legend()
    axes[1].plot(df.epoch, df.val_accuracy, label="acc")
    axes[1].plot(df.epoch, df.val_balanced_accuracy, label="bal_acc")
    axes[1].set_title("Accuracy"); axes[1].legend()
    axes[2].plot(df.epoch, df.val_f1, label="f1")
    if "val_roc_auc" in df: axes[2].plot(df.epoch, df.val_roc_auc.fillna(0), label="auc")
    axes[2].set_title("F1 / AUC"); axes[2].legend()
    for a in axes: a.set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ─────────────────────────────────────────────
# Stage training helper
# ─────────────────────────────────────────────
def run_stage(model, ema, train_loader, val_loader, criterion, device,
              optimizer, scheduler, scaler, args,
              stage_name, num_epochs, start_epoch, best_f1, ckpt_path):
    history = []; patience = 0

    for ep in range(1, num_epochs+1):
        epoch = start_epoch + ep
        t0 = time.time()
        model.train()
        total_loss, steps = 0.0, 0
        use_mix = args.mixup  and random.random() < 0.5
        use_cut = args.cutmix and not use_mix and random.random() < 0.5

        for bi, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)

            if use_mix:   imgs, ya, yb, lam = mixup(imgs, labels, args.mixup_alpha)
            elif use_cut: imgs, ya, yb, lam = cutmix(imgs, labels, args.cutmix_alpha)
            else:         ya = yb = labels; lam = 1.0

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                logits = model(imgs)
                loss = mix_loss(criterion, logits, ya, yb, lam) / args.grad_accum

            scaler.scale(loss).backward()
            if (bi+1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema: ema.update(model)
            total_loss += loss.item() * args.grad_accum; steps += 1

        scheduler.step()
        train_loss = total_loss / max(steps, 1)
        eval_model = ema.ema if ema else model
        val_m = evaluate(eval_model, val_loader, criterion, device, "Hybrid", "val")
        improved = val_m.f1 > best_f1

        if improved:
            best_f1 = val_m.f1; patience = 0
            torch.save({
                "epoch": epoch, "stage": stage_name,
                "model_state_dict": model.state_dict(),
                "ema_state_dict": ema.ema.state_dict() if ema else None,
                "best_f1": best_f1, "class_names": CLASS_NAMES,
            }, ckpt_path)
        else:
            patience += 1

        row = {
            "epoch": epoch, "stage": stage_name,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "time_s": round(time.time()-t0, 1),
            **{f"val_{k}": v for k, v in asdict(val_m).items() if k not in {"split","model_name"}},
        }
        history.append(row)
        print(f"[{stage_name}][{epoch:03d}] loss={train_loss:.4f} "
              f"f1={val_m.f1:.4f} acc={val_m.accuracy:.4f} "
              f"auc={val_m.roc_auc or 0:.4f} best={best_f1:.4f} {'★' if improved else ''}")

        if patience >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}"); break

    return start_epoch + ep, best_f1, history


# ─────────────────────────────────────────────
# Main training entry point
# ─────────────────────────────────────────────
def train(args):
    set_seed(args.seed)
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ensure_dir(Path(args.output_dir))
    ckpt_dir    = ensure_dir(out_dir / "checkpoints")
    metrics_dir = ensure_dir(out_dir / "metrics")
    save_json(vars(args), out_dir / "config.json")
    print(f"Device: {device}")

    tr_l, va_l, te_l, summary, va_s, te_s = make_loaders(args)
    save_json(summary, out_dir / "data_summary.json")
    print(json.dumps(summary, indent=2))

    model = HybridModel(
        pretrained=not args.no_pretrained,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        depth=args.depth,
        pooled_hw=args.pooled_hw,
        drop=args.dropout,
        attn_drop=args.attn_drop,
        drop_path_rate=args.drop_path,
    ).to(device)

    n = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n:,}")

    ema  = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    criterion = FocalLoss(gamma=args.focal_gamma, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    ckpt_path = ckpt_dir / "hybrid_best.pt"
    all_history: List[Dict] = []
    best_f1, epoch_counter = -1.0, 0

    # ── Phase 1: freeze backbone, train transformer + head ─────────────────
    print("\n" + "="*60)
    print("Phase 1: Training Transformer + Head (EfficientNet frozen)")
    print("="*60)
    model.freeze_backbone()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable:,}")

    optimizer = torch.optim.AdamW(
        model.transformer_params(),
        lr=args.lr_warmup, weight_decay=args.weight_decay
    )
    scheduler = cosine_warmup(optimizer, args.warmup_epochs, args.epochs_warmup)
    epoch_counter, best_f1, h1 = run_stage(
        model, ema, tr_l, va_l, criterion, device,
        optimizer, scheduler, scaler, args,
        "phase1_frozen_backbone", args.epochs_warmup, epoch_counter, best_f1, ckpt_path
    )
    all_history.extend(h1)

    # ── Phase 2: full fine-tuning ──────────────────────────────────────────
    print("\n" + "="*60)
    print("Phase 2: Full fine-tuning (backbone unfrozen)")
    print("="*60)
    model.unfreeze_backbone()
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Lower LR for backbone vs transformer
    param_groups = [
        {"params": model.transformer_params(), "lr": args.lr_finetune},
        {"params": model.backbone_params(),    "lr": args.lr_finetune * args.backbone_lr_factor},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = cosine_warmup(optimizer, args.warmup_epochs, args.epochs_finetune)
    scaler    = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    epoch_counter, best_f1, h2 = run_stage(
        model, ema, tr_l, va_l, criterion, device,
        optimizer, scheduler, scaler, args,
        "phase2_full_finetune", args.epochs_finetune, epoch_counter, best_f1, ckpt_path
    )
    all_history.extend(h2)

    # Save training history
    pd.DataFrame(all_history).to_csv(out_dir / "history.csv", index=False)
    _plot_history(all_history, out_dir / "training_curves.png")

    # Load best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    eval_model = ema.ema if ema else model
    key = "ema_state_dict" if (ema and ckpt.get("ema_state_dict")) else "model_state_dict"
    eval_model.load_state_dict(ckpt[key])

    # ── Standard evaluation ────────────────────────────────────────────────
    print("\n===== Validation metrics (best checkpoint) =====")
    val_m = evaluate(eval_model, va_l, None, device, "Hybrid", "val",
                     out_dir=metrics_dir, save=True)
    print(json.dumps(asdict(val_m), indent=2))

    # ── TTA evaluation ─────────────────────────────────────────────────────
    if args.tta:
        print("\n===== Validation metrics with TTA =====")
        tta_tfs = tta_transforms()
        val_tta = evaluate_tta(eval_model, va_s, tta_tfs, device,
                               args.batch_size, args.num_workers,
                               "Hybrid", "val", out_dir=metrics_dir, save=True)
        print(json.dumps(asdict(val_tta), indent=2))

    if te_l:
        print("\n===== Test metrics =====")
        te_m = evaluate(eval_model, te_l, None, device, "Hybrid", "test",
                        out_dir=metrics_dir, save=True)
        print(json.dumps(asdict(te_m), indent=2))

        if args.tta and te_s:
            print("\n===== Test metrics with TTA =====")
            te_tta = evaluate_tta(eval_model, te_s, tta_tfs, device,
                                  args.batch_size, args.num_workers,
                                  "Hybrid", "test", out_dir=metrics_dir, save=True)
            print(json.dumps(asdict(te_tta), indent=2))

    print(f"\nBest val F1: {best_f1:.4f}")
    print(f"Outputs saved to: {out_dir.resolve()}")


# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="EfficientNet-B0 + Transformer Hybrid Anti-Spoofing Trainer")
    p.add_argument("--data-dir",    required=True)
    p.add_argument("--output-dir",  default="runs/hybrid")
    p.add_argument("--epochs-warmup",   type=int,   default=5)
    p.add_argument("--epochs-finetune", type=int,   default=20)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--val-ratio",   type=float, default=0.2)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--lr-warmup",   type=float, default=1e-4)
    p.add_argument("--lr-finetune", type=float, default=5e-5)
    p.add_argument("--backbone-lr-factor", type=float, default=0.1,
                   help="Backbone LR = lr_finetune × this factor")
    p.add_argument("--weight-decay",type=float, default=0.05)
    p.add_argument("--warmup-epochs",type=int,  default=3)
    p.add_argument("--grad-clip",   type=float, default=1.0)
    p.add_argument("--grad-accum",  type=int,   default=2)
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--attn-drop",   type=float, default=0.0)
    p.add_argument("--drop-path",   type=float, default=0.1)
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ema-decay",   type=float, default=0.9999)
    p.add_argument("--mixup-alpha", type=float, default=0.4)
    p.add_argument("--cutmix-alpha",type=float, default=1.0)
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--embed-dim",   type=int,   default=256)
    p.add_argument("--num-heads",   type=int,   default=8)
    p.add_argument("--depth",       type=int,   default=4)
    p.add_argument("--pooled-hw",   type=int,   default=7)
    p.add_argument("--no-pretrained",  action="store_true")
    p.add_argument("--amp",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tta",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mixup",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cutmix",         action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--clahe",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weighted-sampler", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())