"""
Huấn luyện & đánh giá mô hình phát hiện vùng tổn thương YOLOv8n (4 lớp cốt lõi)
trên bộ dữ liệu VinDr-CXR đã gộp box (data/processed/yolo/labels/).

Dùng os.link (NTFS hardlink) để KHÔNG nhân đôi 2 GB ảnh trên ổ đĩa.
Tối ưu cho NVIDIA Quadro T1000 4 GB VRAM (amp=False tránh NaN trên Turing, imgsz=512, batch=8).
"""
import argparse
import csv
import json
import os
import random
import shutil
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_IMG_DIR = ROOT / "data" / "raw" / "train"
LABELS_CSV = ROOT / "data" / "processed" / "classification_labels.csv"
YOLO_LABELS_SRC = ROOT / "data" / "processed" / "yolo" / "labels"
YOLO_RUN_DIR = Path(tempfile.gettempdir()) / "vindr_cxr_yolo_dataset"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "outputs" / "figures"
LOG_DIR = ROOT / "outputs" / "logs"

TARGET_CLASSES = [
    "Cardiomegaly",
    "Lung Opacity",
    "Pleural effusion",
    "Nodule/Mass",
]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    shutil.copy2(src, dst)


def build_yolo_dataset(neg_train: int = 500, neg_eval: int = 120, seed: int = 42) -> Path:
    """Tạo thư mục chuẩn Ultralytics YOLO: images/{train,val,test} và labels/{train,val,test}."""
    rng = random.Random(seed)
    rows_by_split = {"train": [], "val": [], "test": []}
    with LABELS_CSV.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_split[r["split"]].append(r)

    if YOLO_RUN_DIR.exists():
        shutil.rmtree(YOLO_RUN_DIR)

    counts = {}
    for sp, rows in rows_by_split.items():
        img_out = YOLO_RUN_DIR / "images" / sp
        lbl_out = YOLO_RUN_DIR / "labels" / sp
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        pos = [r for r in rows if r["any_target_abnormality"] == "1"]
        neg = [r for r in rows if r["any_target_abnormality"] == "0"]
        rng.shuffle(neg)
        keep_neg = neg[: (neg_train if sp == "train" else neg_eval)]
        selected = pos + keep_neg

        for r in selected:
            iid = r["image_id"]
            src_img = RAW_IMG_DIR / f"{iid}.png"
            src_lbl = YOLO_LABELS_SRC / sp / f"{iid}.txt"
            if src_img.exists() and src_lbl.exists():
                _link_or_copy(src_img, img_out / f"{iid}.png")
                _link_or_copy(src_lbl, lbl_out / f"{iid}.txt")
        counts[sp] = {"positive": len(pos), "negative": len(keep_neg), "total": len(selected)}

    yaml_path = YOLO_RUN_DIR / "dataset.yaml"
    yaml_text = (
        f"path: {YOLO_RUN_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"names:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(TARGET_CLASSES))
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print("YOLO dataset prepared:", counts)
    return yaml_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from ultralytics import YOLO

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    yaml_path = build_yolo_dataset(seed=args.seed)
    t0 = time.perf_counter()

    model = YOLO(args.model)
    project_dir = ROOT / "outputs" / "yolo_runs"
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=args.workers,
        amp=False,          # Tránh NaN fp16 trên Quadro T1000
        seed=args.seed,
        project=str(project_dir),
        name="vindr_cxr_4cls",
        exist_ok=True,
        patience=6,
        verbose=True,
    )

    train_minutes = (time.perf_counter() - t0) / 60.0
    run_dir = Path(results.save_dir)
    best_src = run_dir / "weights" / "best.pt"
    best_dst = MODELS_DIR / "yolov8_best.pt"
    if best_src.exists():
        shutil.copy2(best_src, best_dst)
        print(f"Saved best YOLO checkpoint to {best_dst}")

    # Copy biểu đồ huấn luyện cho báo cáo
    for fname, dst_name in [
        ("results.png", "yolo_training_curves.png"),
        ("val_batch0_pred.jpg", "yolo_val_predictions.jpg"),
    ]:
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, FIG_DIR / dst_name)

    # Đánh giá trên tập TEST độc lập
    best_model = YOLO(str(best_dst))
    metrics = best_model.val(data=str(yaml_path), split="test", imgsz=args.imgsz, batch=args.batch, device=0, workers=args.workers, amp=False)

    per_class = {}
    ap50_list = metrics.box.ap50.tolist() if hasattr(metrics.box, "ap50") else []
    ap_list = metrics.box.ap.tolist() if hasattr(metrics.box, "ap") else []
    for i, cname in enumerate(TARGET_CLASSES):
        per_class[cname] = {
            "ap50": round(float(ap50_list[i]), 4) if i < len(ap50_list) else 0.0,
            "ap50_95": round(float(ap_list[i]), 4) if i < len(ap_list) else 0.0,
        }

    out = {
        "model": args.model,
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "batch": args.batch,
        "seed": args.seed,
        "train_minutes": round(train_minutes, 2),
        "test_precision": round(float(metrics.box.mp), 4),
        "test_recall": round(float(metrics.box.mr), 4),
        "test_map50": round(float(metrics.box.map50), 4),
        "test_map50_95": round(float(metrics.box.map), 4),
        "per_class": per_class,
        "checkpoint_path": str(best_dst),
    }
    (LOG_DIR / "yolo_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KẾT QUẢ YOLOv8 TRÊN TẬP TEST ĐỘC LẬP ===")
    print(f"Train time: {train_minutes:.2f} min")
    print(f"mAP@50: {out['test_map50']:.4f} | mAP@50-95: {out['test_map50_95']:.4f} | P: {out['test_precision']:.4f} | R: {out['test_recall']:.4f}")
    for c, v in per_class.items():
        print(f"  - {c:<18}: AP@50={v['ap50']:.4f} | AP@50-95={v['ap50_95']:.4f}")


if __name__ == "__main__":
    main()
