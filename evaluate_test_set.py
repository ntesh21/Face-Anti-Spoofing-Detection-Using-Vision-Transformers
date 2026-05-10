#!/usr/bin/env python3
"""
Evaluate anti-spoofing checkpoints on a dataset directory.

    dataset_dir/
      real/
      spoof/

Evaluates one or all of:
  - custom_vit       → architecture from train_custom_vit.py
  - pretrained_vit   → architecture from train_pretrained_vit.py
  - hybrid           → architecture from train_hybrid.py

IMPORTANT: The model architectures here MUST exactly match the training scripts.
  custom_vit   keys: cls_token, pos_embed, patch_embed, blocks, head
  pretrained_vit: torchvision ViT-B/16 with custom MLP head
  hybrid       keys: features, pool, input_proj, cls_token, pos_embed, blocks, norm, head

Checkpoint keys tried (in order):
  1. ema_state_dict   (EMA weights, best quality)
  2. model_state_dict (raw model weights)
  3. entire dict      (legacy flat checkpoint)

Outputs saved
-------------
  final_results.csv
  predictions_<model>.csv
  classification_report_<model>.txt
  confusion_matrix_<model>.csv / .png
  confusion_matrices.png     (all models side by side)
  roc_curves.png
  metric_comparison.png
  summary_table.png
  checkpoint_meta_<model>.json

Example
-------
python evaluate_test_set.py \
  --data-dir /path/to/eval_data \
  --output-dir runs/evaluation \
  --checkpoint-custom   runs/custom_vit/checkpoints/custom_vit_best.pt \
  --checkpoint-pretrained runs/pretrained_vit/checkpoints/pretrained_vit_best.pt \
  --checkpoint-hybrid   runs/hybrid/checkpoints/hybrid_best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageFile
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
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B0_Weights, ViT_B_16_Weights, efficientnet_b0, vit_b_16

ImageFile.LOAD_TRUNCATED_IMAGES = True  # handle any corrupted files gracefully

CLASS_NAMES = ["real", "spoof"]
IMG_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMG_SIZE    = 224


# ══════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════

class FaceEvalDataset(Dataset):
    def __init__(self, root_dir: str | Path, transform: T.Compose):
        self.root_dir  = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        for label, folder in enumerate(CLASS_NAMES):
            folder_path = self.root_dir / folder
            if not folder_path.exists():
                raise FileNotFoundError(f"Missing required folder: {folder_path}")
            for path in sorted(folder_path.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMG_EXTS:
                    self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(f"No images found under {self.root_dir}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (0, 0, 0))
        return self.transform(img), label, str(path)


# ══════════════════════════════════════════════════════════════════
# Model 1 – Custom ViT  (matches train_custom_vit.py exactly)
# ══════════════════════════════════════════════════════════════════

class PatchEmbedding(nn.Module):
    """patch_embed.proj / patch_embed.norm  ← exact key names in checkpoint"""
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        assert img_size % patch_size == 0
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__(); self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep  = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = torch.rand(shape, dtype=x.dtype, device=x.device)
        return x * torch.floor(mask + keep) / keep


class Attention(nn.Module):
    """attn.qkv / attn.proj  ← exact key names"""
    def __init__(self, embed_dim, num_heads, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.scale     = (embed_dim // num_heads) ** -0.5
        self.qkv       = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj      = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = self.attn_drop((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B, N, C)))


class FFN(nn.Module):
    """ffn.fc1 / ffn.fc2  ← exact key names"""
    def __init__(self, embed_dim, mlp_ratio=4, drop=0.0):
        super().__init__()
        hidden   = int(embed_dim * mlp_ratio)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, embed_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class TransformerBlock(nn.Module):
    """blocks.<i>.norm1 / blocks.<i>.attn / blocks.<i>.norm2 / blocks.<i>.ffn"""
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
    """
    Matches train_custom_vit.py exactly.
    Checkpoint keys: cls_token, pos_embed, patch_embed.*, blocks.*, norm, head.*
    """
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
        self.pos_embed  = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop   = nn.Dropout(drop)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop, attn_drop, dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, x):
        B  = x.size(0)
        x  = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        x   = self.pos_drop(x)
        x   = self.blocks(x)
        x   = self.norm(x[:, 0])
        return self.head(x)


# ══════════════════════════════════════════════════════════════════
# Model 2 – Pretrained ViT-B/16  (matches train_pretrained_vit.py)
# ══════════════════════════════════════════════════════════════════

class PretrainedViT(nn.Module):
    """
    Matches train_pretrained_vit.py exactly.
    Head: LayerNorm → Linear → GELU → Dropout → Linear
    """
    def __init__(self, num_classes=2, dropout=0.1):
        super().__init__()
        self.vit = vit_b_16(weights=None)   # no pretrained weights needed for eval
        in_feat  = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Sequential(
            nn.LayerNorm(in_feat),
            nn.Linear(in_feat, in_feat // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(in_feat // 2, num_classes),
        )

    def forward(self, x):
        return self.vit(x)


# ══════════════════════════════════════════════════════════════════
# Model 3 – Hybrid  (matches train_hybrid.py exactly)
# ══════════════════════════════════════════════════════════════════

class HybridTransformerBlock(nn.Module):
    """Uses nn.MultiheadAttention (matches train_hybrid.py)"""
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
    Matches train_hybrid.py exactly.
    Checkpoint keys: features.*, input_proj.*, cls_token, pos_embed, blocks.*, norm, head.*
    Dual-branch readout: CLS token + mean of patch tokens → head.
    """
    def __init__(
        self,
        embed_dim=256, num_heads=8, depth=4, pooled_hw=7,
        drop=0.1, attn_drop=0.0, drop_path_rate=0.1,
        num_classes=2,
    ):
        super().__init__()
        backbone      = efficientnet_b0(weights=None)
        self.features = backbone.features
        self.pool     = nn.AdaptiveAvgPool2d((pooled_hw, pooled_hw))

        self.input_proj = nn.Sequential(
            nn.Linear(1280, embed_dim),
            nn.LayerNorm(embed_dim),
        )

        num_tokens     = pooled_hw * pooled_hw
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed  = nn.Parameter(torch.zeros(1, num_tokens + 1, embed_dim))
        self.pos_drop   = nn.Dropout(drop)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            HybridTransformerBlock(embed_dim, num_heads, mlp_ratio=4,
                                   drop=drop, attn_drop=attn_drop, drop_path=dpr[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x):
        B   = x.size(0)
        x   = self.features(x)
        x   = self.pool(x)
        x   = x.flatten(2).transpose(1, 2)
        x   = self.input_proj(x)

        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1) + self.pos_embed
        x   = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        cls_out = x[:, 0]
        avg_out = x[:, 1:].mean(dim=1)
        return self.head(torch.cat([cls_out, avg_out], dim=-1))


# ══════════════════════════════════════════════════════════════════
# Model factory
# ══════════════════════════════════════════════════════════════════

def build_model(approach: str, args: argparse.Namespace) -> nn.Module:
    if approach == "custom_vit":
        return CustomViT(
            img_size=IMG_SIZE,
            patch_size=args.custom_patch_size,
            embed_dim=args.custom_embed_dim,
            depth=args.custom_depth,
            num_heads=args.custom_heads,
            mlp_ratio=args.custom_mlp_ratio,
            drop=args.dropout,
            attn_drop=args.attn_drop,
            drop_path_rate=args.drop_path,
        )
    if approach == "pretrained_vit":
        return PretrainedViT(num_classes=2, dropout=args.dropout)
    if approach == "hybrid":
        return HybridModel(
            embed_dim=args.hybrid_embed_dim,
            num_heads=args.hybrid_heads,
            depth=args.hybrid_depth,
            pooled_hw=args.hybrid_pooled_hw,
            drop=args.dropout,
            attn_drop=args.attn_drop,
            drop_path_rate=args.drop_path,
        )
    raise ValueError(f"Unknown approach: {approach}")


# ══════════════════════════════════════════════════════════════════
# Checkpoint loading  (EMA → model weights → raw dict)
# ══════════════════════════════════════════════════════════════════

def load_checkpoint(model: nn.Module, ckpt_path: str | Path, device: torch.device) -> Dict:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Unsupported checkpoint format in {ckpt_path}")

    # Priority: EMA weights > model weights > raw flat dict
    if "ema_state_dict" in ckpt and ckpt["ema_state_dict"] is not None:
        state_dict = ckpt["ema_state_dict"]
        print(f"  → Loaded EMA weights from checkpoint (epoch {ckpt.get('epoch','?')})")
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        print(f"  → Loaded model_state_dict from checkpoint (epoch {ckpt.get('epoch','?')})")
    else:
        state_dict = ckpt
        print("  → Loaded raw state dict from checkpoint")

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  WARNING – missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  WARNING – unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    if not missing and not unexpected:
        print("  ✓ All keys matched perfectly")

    return {k: v for k, v in ckpt.items() if k not in {"model_state_dict", "ema_state_dict", "optimizer_state_dict"}}


# ══════════════════════════════════════════════════════════════════
# Transform
# ══════════════════════════════════════════════════════════════════

def build_transform() -> T.Compose:
    return T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ══════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════

def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    all_paths, y_true, y_pred, y_prob = [], [], [], []
    total_loss, total_n = 0.0, 0

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item()
            total_n    += labels.numel()

            probs = torch.softmax(logits, 1)
            preds = probs.argmax(1)

            all_paths.extend(paths)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs[:, 1].cpu().tolist())

    return {
        "paths":  np.array(all_paths),
        "y_true": np.array(y_true),
        "y_pred": np.array(y_pred),
        "y_prob": np.array(y_prob),
        "loss":   total_loss / max(total_n, 1),
    }


def compute_metrics(model_name: str, ev: Dict, ckpt_path: str) -> Dict:
    y_true, y_pred, y_prob = ev["y_true"], ev["y_pred"], ev["y_prob"]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    def _safe(fn_metric, score=y_prob):
        try:
            return float(fn_metric(y_true, score)) if len(np.unique(y_true)) >= 2 else float("nan")
        except Exception:
            return float("nan")

    return {
        "model_name":        model_name,
        "loss":              ev["loss"],
        "accuracy":          float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_spoof":   float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_spoof":      float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_spoof":          float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc":           _safe(roc_auc_score),
        "average_precision": _safe(average_precision_score),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "specificity_real":  tn / (tn + fp) if (tn + fp) else 0.0,
        "sensitivity_spoof": tp / (tp + fn) if (tp + fn) else 0.0,
        "checkpoint":        str(ckpt_path),
    }


# ══════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════

def _safe_fn(name: str) -> str:
    for ch in " /-()" : name = name.replace(ch, "_")
    return name.lower()


def save_predictions(out_dir: Path, model_name: str, ev: Dict):
    pd.DataFrame({
        "image_path": ev["paths"],
        "true_label": ev["y_true"],
        "true_class": [CLASS_NAMES[i] for i in ev["y_true"]],
        "pred_label": ev["y_pred"],
        "pred_class": [CLASS_NAMES[i] for i in ev["y_pred"]],
        "prob_spoof": ev["y_prob"],
        "prob_real":  1.0 - ev["y_prob"],
    }).to_csv(out_dir / f"predictions_{_safe_fn(model_name)}.csv", index=False)


def save_report(out_dir: Path, model_name: str, ev: Dict):
    report = classification_report(ev["y_true"], ev["y_pred"],
                                   target_names=CLASS_NAMES, digits=6, zero_division=0)
    (out_dir / f"classification_report_{_safe_fn(model_name)}.txt").write_text(report)


def _draw_cm(ax, cm, model_name, m):
    total = cm.sum()
    annot = np.empty_like(cm, dtype=object)
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total if total else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=True, ax=ax,
                xticklabels=["Real (Live)", "Spoof (Fake)"],
                yticklabels=["Real (Live)", "Spoof (Fake)"])
    auc_str = f"{m['roc_auc']:.3f}" if not math.isnan(m["roc_auc"]) else "N/A"
    ax.set_title(
        f"{model_name}\nAcc={m['accuracy']*100:.1f}%  F1={m['f1_spoof']*100:.1f}%  AUC={auc_str}",
        fontsize=10, fontweight="bold"
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")


def plot_confusion_matrices(out_dir, eval_outputs, metrics_by_model):
    n    = len(eval_outputs)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1: axes = [axes]

    for ax, (name, ev) in zip(axes, eval_outputs.items()):
        cm = confusion_matrix(ev["y_true"], ev["y_pred"], labels=[0, 1])
        _draw_cm(ax, cm, name, metrics_by_model[name])
        pd.DataFrame(cm, index=["true_real", "true_spoof"],
                     columns=["pred_real", "pred_spoof"]).to_csv(
            out_dir / f"confusion_matrix_{_safe_fn(name)}.csv")

        # individual file
        fig2, ax2 = plt.subplots(figsize=(5, 4))
        _draw_cm(ax2, cm, name, metrics_by_model[name])
        fig2.tight_layout()
        fig2.savefig(out_dir / f"confusion_matrix_{_safe_fn(name)}.png", dpi=200)
        plt.close(fig2)

    fig.suptitle("Confusion Matrices – Anti-Spoofing Model Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)


def plot_roc_curves(out_dir, eval_outputs):
    plt.figure(figsize=(10, 8))
    for name, ev in eval_outputs.items():
        if len(np.unique(ev["y_true"])) < 2: continue
        fpr, tpr, _ = roc_curve(ev["y_true"], ev["y_prob"])
        auc = roc_auc_score(ev["y_true"], ev["y_prob"])
        plt.plot(fpr, tpr, linewidth=2.5, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], ":", linewidth=1.5, label="Random (AUC=0.500)")
    plt.title("ROC Curves – Anti-Spoofing Model Comparison", fontsize=15, fontweight="bold")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.grid(True, alpha=0.3); plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curves.png", dpi=200)
    plt.close()


def plot_metric_comparison(out_dir, results_df):
    cols   = ["accuracy", "precision_spoof", "recall_spoof", "f1_spoof", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    data   = results_df.set_index("model_name")[cols].copy()
    # replace NaN with 0 for plotting
    data   = data.fillna(0) * 100.0

    x, w = np.arange(len(cols)), 0.22
    plt.figure(figsize=(14, 6))
    for i, (mname, row) in enumerate(data.iterrows()):
        offset = (i - (len(data) - 1) / 2) * w
        bars = plt.bar(x + offset, row.values, w, label=mname)
        for b, v in zip(bars, row.values):
            plt.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                     f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    plt.title("Metric Comparison – Anti-Spoofing Architectures", fontsize=14, fontweight="bold")
    plt.ylabel("Score (%)"); plt.xticks(x, labels); plt.ylim(0, 108)
    plt.grid(axis="y", alpha=0.3); plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "metric_comparison.png", dpi=200)
    plt.close()


def plot_summary_table(out_dir, results_df):
    def _fmt_pct(v): return f"{v*100:.1f}%"
    def _fmt_auc(v): return f"{v:.4f}" if not math.isnan(v) else "N/A"

    display = pd.DataFrame({
        "Model":     results_df["model_name"],
        "Accuracy":  results_df["accuracy"].map(_fmt_pct),
        "Precision": results_df["precision_spoof"].map(_fmt_pct),
        "Recall":    results_df["recall_spoof"].map(_fmt_pct),
        "F1-Score":  results_df["f1_spoof"].map(_fmt_pct),
        "ROC-AUC":   results_df["roc_auc"].map(_fmt_auc),
        "Specificity": results_df["specificity_real"].map(_fmt_pct),
        "Sensitivity": results_df["sensitivity_spoof"].map(_fmt_pct),
    })

    fig, ax = plt.subplots(figsize=(15, 2.0 + 0.55 * len(display)))
    ax.axis("off")
    tbl = ax.table(cellText=display.values, colLabels=display.columns,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1, 1.8)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("0.8")
        if row == 0:
            cell.set_facecolor("#2c3e50")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f2f2f2")
    plt.tight_layout()
    plt.savefig(out_dir / "summary_table.png", dpi=200, bbox_inches="tight")
    plt.close()


# ══════════════════════════════════════════════════════════════════
# Args
# ══════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate anti-spoofing models.")
    p.add_argument("--data-dir",    required=True, help="Dir with real/ and spoof/ sub-folders.")
    p.add_argument("--output-dir",  default="runs/evaluation")
    p.add_argument("--approaches",  nargs="+", default=["all"],
                   choices=["all", "custom_vit", "pretrained_vit", "hybrid"])

    p.add_argument("--checkpoint-custom",
                   default="runs/custom_vit/checkpoints/custom_vit_best.pt")
    p.add_argument("--checkpoint-pretrained",
                   default="runs/pretrained_vit/checkpoints/pretrained_vit_best.pt")
    p.add_argument("--checkpoint-hybrid",
                   default="runs/hybrid/checkpoints/hybrid_best.pt")

    p.add_argument("--batch-size",  type=int,   default=32)
    p.add_argument("--num-workers", type=int,   default=4)
    p.add_argument("--device",      default="auto", choices=["auto", "cpu", "cuda"])

    # Custom ViT hyper-params (must match training)
    p.add_argument("--custom-patch-size",  type=int,   default=16)
    p.add_argument("--custom-embed-dim",   type=int,   default=768)
    p.add_argument("--custom-depth",       type=int,   default=12)
    p.add_argument("--custom-heads",       type=int,   default=12)
    p.add_argument("--custom-mlp-ratio",   type=float, default=4.0)

    # Hybrid hyper-params (must match training)
    p.add_argument("--hybrid-embed-dim",   type=int,   default=256)
    p.add_argument("--hybrid-depth",       type=int,   default=4)
    p.add_argument("--hybrid-heads",       type=int,   default=8)
    p.add_argument("--hybrid-pooled-hw",   type=int,   default=7)

    # Shared
    p.add_argument("--dropout",     type=float, default=0.1)
    p.add_argument("--attn-drop",   type=float, default=0.0)
    p.add_argument("--drop-path",   type=float, default=0.1)

    return p.parse_args()


# ══════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════

PRETTY = {
    "custom_vit":     "Custom ViT (Scratch)",
    "pretrained_vit": "Pretrained ViT-B/16",
    "hybrid":         "CNN-Transformer Hybrid",
}

CKPT_KEY = {
    "custom_vit":     "checkpoint_custom",
    "pretrained_vit": "checkpoint_pretrained",
    "hybrid":         "checkpoint_hybrid",
}


def main():
    args    = parse_args()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
              if args.device == "auto" else torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    approaches = (["custom_vit", "pretrained_vit", "hybrid"]
                  if "all" in args.approaches else args.approaches)

    ckpt_map = {
        "custom_vit":     args.checkpoint_custom,
        "pretrained_vit": args.checkpoint_pretrained,
        "hybrid":         args.checkpoint_hybrid,
    }

    transform = build_transform()
    dataset   = FaceEvalDataset(args.data_dir, transform)
    loader    = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                           num_workers=args.num_workers,
                           pin_memory=(device.type == "cuda"))

    print(f"Device     : {device}")
    print(f"Dataset    : {args.data_dir}  ({len(dataset)} images)")
    print(f"Output dir : {out_dir}\n")

    eval_outputs:     Dict = {}
    metrics_by_model: Dict = {}
    rows:             List = []

    for approach in approaches:
        model_name = PRETTY[approach]
        ckpt_path  = ckpt_map[approach]

        print("=" * 60)
        print(f"Evaluating: {model_name}")
        print(f"Checkpoint: {ckpt_path}")

        model = build_model(approach, args).to(device)
        meta  = load_checkpoint(model, ckpt_path, device)
        ev    = evaluate_model(model, loader, device)
        m     = compute_metrics(model_name, ev, ckpt_path)

        eval_outputs[model_name]     = ev
        metrics_by_model[model_name] = m
        rows.append(m)

        save_predictions(out_dir, model_name, ev)
        save_report(out_dir, model_name, ev)

        (out_dir / f"checkpoint_meta_{_safe_fn(model_name)}.json").write_text(
            json.dumps(meta, indent=2, default=str)
        )

        auc_str = f"{m['roc_auc']:.4f}" if not math.isnan(m["roc_auc"]) else "N/A"
        print(f"  accuracy={m['accuracy']*100:.2f}%  "
              f"f1={m['f1_spoof']*100:.2f}%  "
              f"auc={auc_str}")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(out_dir / "final_results.csv", index=False)

    print("\n===== Generating plots =====")
    plot_roc_curves(out_dir, eval_outputs)
    plot_metric_comparison(out_dir, results_df)
    plot_confusion_matrices(out_dir, eval_outputs, metrics_by_model)
    plot_summary_table(out_dir, results_df)

    print("\n===== Final Results =====")
    display_cols = ["model_name", "accuracy", "precision_spoof", "recall_spoof",
                    "f1_spoof", "roc_auc", "specificity_real", "sensitivity_spoof"]
    print(results_df[display_cols].to_string(index=False))
    print(f"\nAll outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()