#!/usr/bin/env python3
"""
Anti-Spoofing Approach 2: Pretrained ViT-B/16 (torchvision)
============================================================
Fine-tunes torchvision's ViT-B/16 in two stages:
  Stage 1 – train only the classification head (frozen backbone)
  Stage 2 – unfreeze and fine-tune the full network at a low LR

Enhanced pipeline:
  - CLAHE preprocessing in LAB space
  - Standardized 224×224 input
  - RandAugment + advanced augmentations
  - MixUp / CutMix
  - Label smoothing + class-weighted CE loss
  - Layerwise learning-rate decay (LLRD)
  - Cosine LR with linear warmup
  - EMA weights
  - AMP mixed precision
  - Gradient accumulation

Dataset formats supported
--------------------------
Format A (auto split):  data_dir/real/  data_dir/spoof/
Format B (explicit):    data_dir/train/real|spoof   data_dir/val/real|spoof   [data_dir/test/real|spoof]

Example
-------
python train_pretrained_vit.py \
  --data-dir /path/to/dataset \
  --output-dir runs/pretrained_vit \
  --epochs-stage1 5 \
  --epochs-stage2 20 \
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
from torchvision.models import ViT_B_16_Weights, vit_b_16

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
# CLAHE preprocessing
# ─────────────────────────────────────────────
class CLAHETransform:
    def __init__(self, clip=2.0, tile=(8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img)
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


class JpegCompressionAug:
    """Simulate JPEG compression artifacts (common in spoofed images)."""
    def __init__(self, p=0.2, quality_range=(30, 90)):
        self.p = p
        self.q_range = quality_range

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        import io
        q = random.randint(*self.q_range)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).copy()


# ─────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────
def build_transforms(use_clahe=True):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    pre  = [CLAHETransform()] if use_clahe else []

    train_tf = T.Compose(pre + [
        T.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        T.RandomCrop(IMG_SIZE),
        T.RandomHorizontalFlip(0.5),
        T.RandomRotation(15),
        T.ColorJitter(0.4, 0.4, 0.3, 0.08),
        JpegCompressionAug(p=0.2),
        T.RandAugment(num_ops=2, magnitude=9),
        T.RandomApply([T.GaussianBlur(3)], p=0.25),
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


def load_splits(data_dir: Path, val_ratio: float, seed: int):
    tr_d, va_d, te_d = data_dir/"train", data_dir/"val", data_dir/"test"
    if tr_d.exists() and va_d.exists():
        return collect_samples(tr_d), collect_samples(va_d), (collect_samples(te_d) if te_d.exists() else None)
    all_s = collect_samples(data_dir)
    labels = [l for _, l in all_s]
    tr, va = train_test_split(all_s, test_size=val_ratio, random_state=seed, stratify=labels)
    return tr, va, None


class FaceDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples; self.transform = transform
        self.labels  = [l for _, l in samples]
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        path, label = self.samples[i]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        return self.transform(img) if self.transform else img, label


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
    return tr_l, va_l, te_l, summary


# ─────────────────────────────────────────────
# MixUp / CutMix
# ─────────────────────────────────────────────
def mixup(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1-lam)*x[idx], y, y[idx], lam

def rand_bbox(size, lam):
    H, W = size[2], size[3]
    cr = math.sqrt(1-lam); ch, cw = int(H*cr), int(W*cr)
    cx, cy = random.randint(0,W), random.randint(0,H)
    return max(cx-cw//2,0), max(cy-ch//2,0), min(cx+cw//2,W), min(cy+ch//2,H)

def cutmix(x, y, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x1,y1,x2,y2 = rand_bbox(x.size(), lam)
    x_new = x.clone(); x_new[:,:,y1:y2,x1:x2] = x[idx,:,y1:y2,x1:x2]
    lam = 1 - (x2-x1)*(y2-y1)/(x.size(2)*x.size(3))
    return x_new, y, y[idx], lam

def mixed_criterion(ce, pred, ya, yb, lam):
    return lam * ce(pred, ya) + (1-lam) * ce(pred, yb)


# ─────────────────────────────────────────────
# Model: ViT-B/16 with enhanced head
# ─────────────────────────────────────────────
class PretrainedViT(nn.Module):
    def __init__(self, pretrained=True, num_classes=2, dropout=0.1):
        super().__init__()
        weights = ViT_B_16_Weights.DEFAULT if pretrained else None
        self.vit = vit_b_16(weights=weights)
        in_feat = self.vit.heads.head.in_features
        # Replace head with MLP classifier
        self.vit.heads.head = nn.Sequential(
            nn.LayerNorm(in_feat),
            nn.Linear(in_feat, in_feat // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_feat // 2, num_classes),
        )

    def forward(self, x):
        return self.vit(x)

    def freeze_backbone(self):
        for name, param in self.vit.named_parameters():
            if "heads" not in name:
                param.requires_grad = False

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def get_layer_groups(self):
        """
        Return strictly non-overlapping parameter groups for LLRD.
        Each named parameter is assigned to exactly one bucket by name prefix —
        no generator reuse, no id() collisions.

        Groups (high -> low LR):
          head          – vit.heads.*
          encoder_last  – last 4 transformer blocks
          encoder_early – all earlier transformer blocks
          stem          – everything else (patch proj, cls/pos tokens, ln)
        """
        num_layers = len(self.vit.encoder.layers)
        split = max(num_layers - 4, 0)

        head_params:          List[torch.nn.Parameter] = []
        encoder_last_params:  List[torch.nn.Parameter] = []
        encoder_early_params: List[torch.nn.Parameter] = []
        stem_params:          List[torch.nn.Parameter] = []

        for name, param in self.vit.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("heads."):
                head_params.append(param)
            elif name.startswith("encoder.layers."):
                try:
                    block_idx = int(name.split(".")[2])
                except (IndexError, ValueError):
                    stem_params.append(param)
                    continue
                if block_idx >= split:
                    encoder_last_params.append(param)
                else:
                    encoder_early_params.append(param)
            else:
                stem_params.append(param)

        return {
            "head":          head_params,
            "encoder_last":  encoder_last_params,
            "encoder_early": encoder_early_params,
            "stem":          stem_params,
        }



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
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        prog = (epoch - warmup) / max(total - warmup, 1)
        return min_lr + 0.5 * (1 - min_lr) * (1 + math.cos(math.pi * prog))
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
        pfx = f"pretrained_vit_{split}"
        pd.DataFrame({"y_true": y_true,"y_pred": y_pred,"prob_spoof": y_prob}).to_csv(
            out_dir / f"{pfx}_predictions.csv", index=False)
        save_json(asdict(m), out_dir / f"{pfx}_metrics.json")
        _plot_cm(cm, out_dir / f"{pfx}_cm.png", f"Pretrained ViT-B/16 – {split}")
        pd.DataFrame(cm, index=["true_real","true_spoof"], columns=["pred_real","pred_spoof"]).to_csv(
            out_dir / f"{pfx}_cm.csv")
        (out_dir / f"{pfx}_report.txt").write_text(
            classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))
    return m


def _plot_cm(cm, path, title):
    fig, ax = plt.subplots(figsize=(5,4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted", ylabel="True", title=title)
    t = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i,j], ha="center", va="center",
                    color="white" if cm[i,j] > t else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_history(history, path):
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(df.epoch, df.train_loss, label="train"); ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(df.epoch, df.val_accuracy, label="acc"); ax[1].plot(df.epoch, df.val_balanced_accuracy, label="bal_acc")
    ax[1].set_title("Accuracy"); ax[1].legend()
    ax[2].plot(df.epoch, df.val_f1, label="f1")
    if "val_roc_auc" in df: ax[2].plot(df.epoch, df.val_roc_auc.fillna(0), label="auc")
    ax[2].set_title("F1 / AUC"); ax[2].legend()
    for a in ax: a.set_xlabel("Epoch")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ─────────────────────────────────────────────
# Stage training helper
# ─────────────────────────────────────────────
def run_stage(
    model, ema, train_loader, val_loader, criterion, device,
    optimizer, scheduler, scaler, args,
    stage_name, num_epochs, start_epoch, best_f1, ckpt_path
):
    history = []
    patience = 0

    for ep in range(1, num_epochs + 1):
        epoch = start_epoch + ep
        t0 = time.time()
        model.train()
        total_loss, steps = 0.0, 0
        use_mix   = args.mixup  and random.random() < 0.5
        use_cut   = args.cutmix and not use_mix and random.random() < 0.5

        for bi, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)

            if use_mix:
                imgs, ya, yb, lam = mixup(imgs, labels, args.mixup_alpha)
            elif use_cut:
                imgs, ya, yb, lam = cutmix(imgs, labels, args.cutmix_alpha)
            else:
                ya = yb = labels; lam = 1.0

            with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                logits = model(imgs)
                loss   = mixed_criterion(criterion, logits, ya, yb, lam) / args.grad_accum

            scaler.scale(loss).backward()

            if (bi + 1) % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema: ema.update(model)

            total_loss += loss.item() * args.grad_accum; steps += 1

        scheduler.step()
        train_loss = total_loss / max(steps, 1)
        eval_model = ema.ema if ema else model
        val_m = evaluate(eval_model, val_loader, criterion, device, "Pretrained ViT-B/16", "val")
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
            "time_s": round(time.time() - t0, 1),
            **{f"val_{k}": v for k, v in asdict(val_m).items() if k not in {"split","model_name"}},
        }
        history.append(row)
        print(f"[{stage_name}][{epoch:03d}] loss={train_loss:.4f} "
              f"f1={val_m.f1:.4f} acc={val_m.accuracy:.4f} "
              f"auc={val_m.roc_auc or 0:.4f} best={best_f1:.4f} {'★' if improved else ''}")

        if patience >= args.early_stop_patience:
            print(f"Early stopping at epoch {epoch}")
            break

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

    tr_l, va_l, te_l, summary = make_loaders(args)
    save_json(summary, out_dir / "data_summary.json")
    print(json.dumps(summary, indent=2))

    model = PretrainedViT(
        pretrained=not args.no_pretrained,
        num_classes=2,
        dropout=args.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {n_params:,}")

    ema      = ModelEMA(model, decay=args.ema_decay) if args.ema else None
    scaler   = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    ckpt_path = ckpt_dir / "pretrained_vit_best.pt"
    all_history: List[Dict] = []
    best_f1, epoch_counter = -1.0, 0

    # ── Stage 1: frozen backbone, train head only ──────────────────────────
    print("\n" + "="*60)
    print("Stage 1: Training classification head (backbone frozen)")
    print("="*60)
    model.freeze_backbone()
    trainable_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (stage 1): {trainable_s1:,}")

    criterion_s1 = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer_s1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr_stage1, weight_decay=args.weight_decay
    )
    scheduler_s1 = cosine_warmup(optimizer_s1, args.warmup_epochs, args.epochs_stage1)

    epoch_counter, best_f1, h1 = run_stage(
        model, ema, tr_l, va_l, criterion_s1, device,
        optimizer_s1, scheduler_s1, scaler, args,
        "stage1_head_only", args.epochs_stage1, epoch_counter, best_f1, ckpt_path
    )
    all_history.extend(h1)

    # ── Stage 2: full fine-tuning with LLRD ────────────────────────────────
    print("\n" + "="*60)
    print("Stage 2: Full fine-tuning with layerwise LR decay")
    print("="*60)
    model.unfreeze_all()
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (stage 2): {n_params_trainable:,}")

    criterion_s2 = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # Layerwise LR decay: head > last blocks > early blocks > stem
    groups = model.get_layer_groups()
    f = args.llrd_factor  # e.g. 0.8 → each group multiplied down
    param_groups = [
        {"params": groups["head"],          "lr": args.lr_stage2},
        {"params": groups["encoder_last"],  "lr": args.lr_stage2 * f},
        {"params": groups["encoder_early"], "lr": args.lr_stage2 * f ** 2},
        {"params": groups["stem"],          "lr": args.lr_stage2 * f ** 3},
    ]
    # Drop empty groups, then print LR summary
    param_groups = [g for g in param_groups if len(g["params"]) > 0]
    for g in param_groups:
        print(f"  param group size={len(g['params'])}  lr={g['lr']:.2e}")

    # Sanity check: ensure no parameter appears in more than one group
    all_ids = [id(p) for g in param_groups for p in g["params"]]
    assert len(all_ids) == len(set(all_ids)), \
        "BUG: duplicate parameters detected across LLRD groups — check get_layer_groups()"

    optimizer_s2 = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler_s2 = cosine_warmup(optimizer_s2, args.warmup_epochs, args.epochs_stage2)

    # Reset scaler for stage 2
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    epoch_counter, best_f1, h2 = run_stage(
        model, ema, tr_l, va_l, criterion_s2, device,
        optimizer_s2, scheduler_s2, scaler, args,
        "stage2_full_finetune", args.epochs_stage2, epoch_counter, best_f1, ckpt_path
    )
    all_history.extend(h2)

    # Save history & plot
    pd.DataFrame(all_history).to_csv(out_dir / "history.csv", index=False)
    _plot_history(all_history, out_dir / "training_curves.png")

    # Load best checkpoint and evaluate
    ckpt = torch.load(ckpt_path, map_location=device)
    eval_model = ema.ema if ema else model
    key = "ema_state_dict" if ema and ckpt.get("ema_state_dict") else "model_state_dict"
    eval_model.load_state_dict(ckpt[key])

    print("\n===== Validation metrics (best checkpoint) =====")
    val_m = evaluate(eval_model, va_l, None, device, "Pretrained ViT-B/16", "val",
                     out_dir=metrics_dir, save=True)
    print(json.dumps(asdict(val_m), indent=2))

    if te_l:
        print("\n===== Test metrics =====")
        te_m = evaluate(eval_model, te_l, None, device, "Pretrained ViT-B/16", "test",
                        out_dir=metrics_dir, save=True)
        print(json.dumps(asdict(te_m), indent=2))

    print(f"\nBest val F1: {best_f1:.4f}")
    print(f"Outputs saved to: {out_dir.resolve()}")


# ─────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Pretrained ViT-B/16 Anti-Spoofing Trainer")
    p.add_argument("--data-dir",    required=True)
    p.add_argument("--output-dir",  default="runs/pretrained_vit")
    p.add_argument("--epochs-stage1", type=int,   default=5)
    p.add_argument("--epochs-stage2", type=int,   default=20)
    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--val-ratio",   type=float, default=0.2)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--lr-stage1",   type=float, default=1e-3)
    p.add_argument("--lr-stage2",   type=float, default=1e-5)
    p.add_argument("--llrd-factor", type=float, default=0.8,  help="Layerwise LR decay multiplier")
    p.add_argument("--weight-decay",type=float, default=0.05)
    p.add_argument("--warmup-epochs",type=int,  default=3)
    p.add_argument("--grad-clip",   type=float, default=1.0)
    p.add_argument("--grad-accum",  type=int,   default=2)
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ema-decay",   type=float, default=0.9999)
    p.add_argument("--mixup-alpha", type=float, default=0.4)
    p.add_argument("--cutmix-alpha",type=float, default=1.0)
    p.add_argument("--early-stop-patience", type=int, default=8)
    p.add_argument("--no-pretrained",  action="store_true")
    p.add_argument("--amp",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema",            action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mixup",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cutmix",         action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--clahe",          action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--weighted-sampler", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())