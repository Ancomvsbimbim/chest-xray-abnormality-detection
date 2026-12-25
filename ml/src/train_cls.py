"""
Bước 6: Huấn luyện & đánh giá mô hình phân loại đa nhãn ảnh X-quang phổi (Transfer Learning).
Tối ưu cho NVIDIA Quadro T1000 4 GB VRAM (mixed precision fp16, batch nhỏ, cache nhanh).
Xuất đầy đủ chỉ số và biểu đồ phục vụ báo cáo đồ án tốt nghiệp.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RAW_TRAIN_DIR = ROOT / "data" / "raw" / "train"
LABELS_CSV = ROOT / "data" / "processed" / "classification_labels.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "outputs" / "figures"
LOG_DIR = ROOT / "outputs" / "logs"

TARGET_CLASSES = [
    "Cardiomegaly",
    "Lung Opacity",
    "Pleural effusion",
    "Nodule/Mass",
]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CXRDataset(Dataset):
    def __init__(self, rows, img_dir: Path, transform=None):
        self.rows = rows
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        img_path = self.img_dir / f"{r['image_id']}.png"
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = np.array([float(r[c]) for c in TARGET_CLASSES], dtype=np.float32)
        return img, torch.from_numpy(target)


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Linear(in_features, num_classes)
        return model
    if arch == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported arch: {arch}")


def load_splits():
    splits = {"train": [], "val": [], "test": []}
    with LABELS_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            splits[r["split"]].append(r)
    return splits


@torch.no_grad()
def predict(model, loader, device, use_amp: bool):
    model.eval()
    all_probs = []
    all_targets = []
    t0 = time.perf_counter()
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(imgs)
            probs = torch.sigmoid(logits)
        all_probs.append(probs.float().cpu().numpy())
        all_targets.append(targets.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return probs_np, targets_np, elapsed


def compute_aucs(targets, probs):
    aucs = {}
    for i, c in enumerate(TARGET_CLASSES):
        if len(np.unique(targets[:, i])) < 2:
            aucs[c] = float("nan")
        else:
            aucs[c] = float(roc_auc_score(targets[:, i], probs[:, i]))
    valid = [v for v in aucs.values() if not np.isnan(v)]
    mean_auc = float(np.mean(valid)) if valid else 0.0
    return aucs, mean_auc


def tune_thresholds(targets, probs):
    """Tìm ngưỡng tối ưu F1 trên tập validation cho từng lớp."""
    best_thrs = {}
    for i, c in enumerate(TARGET_CLASSES):
        best_t, best_f1 = 0.5, -1.0
        for t in np.linspace(0.15, 0.85, 71):
            preds = (probs[:, i] >= t).astype(int)
            f1 = f1_score(targets[:, i], preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(round(t, 2))
        best_thrs[c] = best_t
    return best_thrs


def evaluate_detailed(targets, probs, thresholds):
    per_class = {}
    for i, c in enumerate(TARGET_CLASSES):
        y_true = targets[:, i].astype(int)
        thr = thresholds[c]
        y_pred = (probs[:, i] >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        per_class[c] = {
            "threshold": thr,
            "auc_roc": round(float(roc_auc_score(y_true, probs[:, i])), 4),
            "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "specificity": round(float(spec), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        }
    macro = {
        k: round(float(np.mean([per_class[c][k] for c in TARGET_CLASSES])), 4)
        for k in ("auc_roc", "sensitivity", "specificity", "precision", "f1_score")
    }
    return per_class, macro


def save_plots(history, targets, probs, detailed):
    # 1. Learning curves
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Loss theo Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCEWithLogitsLoss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_mean_auc"] for h in history], marker="o", color="tab:green", label="Val Mean AUC-ROC")
    axes[1].set_title("Mean AUC-ROC trên tập Validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC-ROC")
    axes[1].set_ylim(0.5, 1.0)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. ROC curves trên tập test
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, c in enumerate(TARGET_CLASSES):
        fpr, tpr, _ = roc_curve(targets[:, i], probs[:, i])
        auc = detailed[c]["auc_roc"]
        ax.plot(fpr, tpr, lw=2, label=f"{c} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_title("Đường cong ROC trên tập kiểm tra độc lập (Test)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_curves_test.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrices (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.5))
    for i, c in enumerate(TARGET_CLASSES):
        ax = axes[i // 2, i % 2]
        d = detailed[c]
        mat = np.array([[d["tn"], d["fp"]], [d["fn"], d["tp"]]])
        im = ax.imshow(mat, cmap="Blues")
        for r_idx in range(2):
            for c_idx in range(2):
                val = mat[r_idx, c_idx]
                color = "white" if val > mat.max() * 0.55 else "black"
                ax.text(c_idx, r_idx, str(val), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Dự đoán 0", "Dự đoán 1"])
        ax.set_yticklabels(["Thực tế 0", "Thực tế 1"])
        ax.set_title(f"{c} (thr={d['threshold']:.2f})")
    fig.suptitle("Ma trận nhầm lẫn trên tập Test (4 lớp)", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "confusion_matrices_test.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="densenet121", choices=["densenet121", "resnet50"])
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Bật fp16 AMP (mặc định tắt để tránh NaN trên Quadro T1000)")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    print(f"Device: {device} | AMP: {use_amp} | Arch: {args.arch} | ImgSize: {args.img_size} | Batch: {args.batch_size} | Epochs: {args.epochs}")

    splits = load_splits()
    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=7),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = CXRDataset(splits["train"], RAW_TRAIN_DIR, train_tf)
    val_ds = CXRDataset(splits["val"], RAW_TRAIN_DIR, eval_tf)
    test_ds = CXRDataset(splits["test"], RAW_TRAIN_DIR, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=use_amp)

    # Tính pos_weight xử lý mất cân bằng lớp từ tập train
    n_train = len(splits["train"])
    pos_counts = np.array([sum(int(r[c]) for r in splits["train"]) for c in TARGET_CLASSES], dtype=np.float32)
    neg_counts = n_train - pos_counts
    # Giới hạn pos_weight <= 8.0 để ổn định gradient và tránh quá nhiều false positive
    pos_weight = np.clip(neg_counts / np.maximum(pos_counts, 1.0), 1.0, 8.0)
    print("pos_weight:", {c: round(float(w), 2) for c, w in zip(TARGET_CLASSES, pos_weight)})

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    model = build_model(args.arch, len(TARGET_CLASSES), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = MODELS_DIR / f"{args.arch}_best.pth"
    best_val_auc = -1.0
    history = []
    train_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
            loss = criterion(logits.float(), targets.float())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss không hợp lệ ({loss.item()}) tại epoch {epoch}. Hãy giảm learning rate hoặc tắt AMP.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * imgs.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        train_loss = running_loss / n_train

        # Đánh giá trên validation
        model.eval()
        val_loss_sum = 0.0
        val_probs_list, val_targets_list = [], []
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                targets_gpu = targets.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, targets_gpu)
                    probs = torch.sigmoid(logits)
                val_loss_sum += loss.item() * imgs.size(0)
                val_probs_list.append(probs.float().cpu().numpy())
                val_targets_list.append(targets.numpy())
        val_loss = val_loss_sum / len(val_ds)
        val_probs = np.concatenate(val_probs_list, axis=0)
        val_targets = np.concatenate(val_targets_list, axis=0)
        val_aucs, val_mean_auc = compute_aucs(val_targets, val_probs)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_mean_auc": round(val_mean_auc, 5),
            **{f"val_auc_{c}": round(val_aucs[c], 5) for c in TARGET_CLASSES},
            "lr": round(optimizer.param_groups[0]["lr"], 7),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_mean_auc={val_mean_auc:.4f} | " +
            " ".join(f"{c[:5]}={val_aucs[c]:.3f}" for c in TARGET_CLASSES)
        )

        if val_mean_auc > best_val_auc:
            best_val_auc = val_mean_auc
            best_thrs = tune_thresholds(val_targets, val_probs)
            torch.save({
                "arch": args.arch,
                "classes": TARGET_CLASSES,
                "img_size": args.img_size,
                "epoch": epoch,
                "val_mean_auc": best_val_auc,
                "val_aucs": val_aucs,
                "thresholds": best_thrs,
                "model_state_dict": model.state_dict(),
            }, ckpt_path)
            print(f"  -> Saved best checkpoint ({ckpt_path.name}, val_mean_auc={best_val_auc:.4f})")

    total_train_min = (time.perf_counter() - train_start) / 60.0

    # Lưu lịch sử CSV
    hist_csv = LOG_DIR / "cls_history.csv"
    with hist_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # Tải lại checkpoint tốt nhất và đánh giá trên tập TEST độc lập
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_thrs = ckpt["thresholds"]

    test_probs, test_targets, test_elapsed = predict(model, test_loader, device, use_amp)
    per_class, macro = evaluate_detailed(test_targets, test_probs, best_thrs)
    ms_per_img = (test_elapsed * 1000.0) / len(test_ds)

    save_plots(history, test_targets, test_probs, per_class)

    metrics_out = {
        "arch": args.arch,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "best_epoch": ckpt["epoch"],
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_train_minutes": round(total_train_min, 2),
        "test_inference_ms_per_image": round(ms_per_img, 2),
        "val_best_mean_auc": round(float(best_val_auc), 4),
        "test_macro": macro,
        "test_per_class": per_class,
        "checkpoint_path": str(ckpt_path),
    }
    (LOG_DIR / "cls_metrics.json").write_text(json.dumps(metrics_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KẾT QUẢ TRÊN TẬP TEST ĐỘC LẬP ===")
    print(f"Best epoch: {ckpt['epoch']} | Train time: {total_train_min:.2f} min | Inference: {ms_per_img:.2f} ms/ảnh")
    print(f"{'Class':<18} | {'Thr':>5} | {'AUC':>6} | {'Sens':>6} | {'Spec':>6} | {'Prec':>6} | {'F1':>6}")
    print("-" * 68)
    for c in TARGET_CLASSES:
        d = per_class[c]
        print(f"{c:<18} | {d['threshold']:>5.2f} | {d['auc_roc']:>6.4f} | {d['sensitivity']:>6.4f} | {d['specificity']:>6.4f} | {d['precision']:>6.4f} | {d['f1_score']:>6.4f}")
    print("-" * 68)
    print(f"{'MACRO AVG':<18} | {'-':>5} | {macro['auc_roc']:>6.4f} | {macro['sensitivity']:>6.4f} | {macro['specificity']:>6.4f} | {macro['precision']:>6.4f} | {macro['f1_score']:>6.4f}")
    print(f"\nĐã lưu biểu đồ tại {FIG_DIR} và metrics tại {LOG_DIR / 'cls_metrics.json'}")


if __name__ == "__main__":
    main()
