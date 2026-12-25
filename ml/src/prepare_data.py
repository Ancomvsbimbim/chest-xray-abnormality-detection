"""
Bước 4: Chuẩn bị dữ liệu sạch cho phân loại đa nhãn & phát hiện tổn thương (YOLOv8).
- Chốt 4 lớp cốt lõi sát đề cương trên VinDr-CXR:
    0: Cardiomegaly (Bóng tim to)
    1: Lung Opacity (Đám mờ phổi)
    2: Pleural effusion (Tràn dịch màng phổi)
    3: Nodule/Mass (Nốt mờ / khối mờ)
- Chia stratified 70% train / 15% val / 15% test (seed=42) trên 15.000 ảnh có nhãn
  (vì tập test 3.000 ảnh của cuộc thi Kaggle không công bố nhãn thật).
- Quy đổi bounding box từ kích thước gốc (train_meta.csv) về 512x512 và gộp box trùng
  từ nhiều bác sĩ (IoU >= 0.5, giữ tọa độ trung bình có đếm num_votes).
- Vẽ ảnh mẫu có bounding box bác sĩ vào outputs/figures/sample_annotated_grid.png.
"""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
TRAIN_IMG_DIR = RAW_DIR / "train"
PROC_DIR = ROOT / "data" / "processed"
YOLO_DIR = PROC_DIR / "yolo"
FIG_DIR = ROOT / "outputs" / "figures"

TARGET_CLASSES = [
    "Cardiomegaly",      # ID 3
    "Lung Opacity",      # ID 7
    "Pleural effusion",  # ID 10
    "Nodule/Mass",       # ID 8
]
CLASS_TO_IDX = {name: i for i, name in enumerate(TARGET_CLASSES)}
CLASS_COLORS = {
    "Cardiomegaly": (255, 80, 80),       # đỏ
    "Lung Opacity": (255, 195, 0),       # vàng cam
    "Pleural effusion": (0, 200, 255),   # xanh cyan
    "Nodule/Mass": (120, 255, 100),      # xanh lá
}
CLASS_VI = {
    "Cardiomegaly": "Tim to (Cardiomegaly)",
    "Lung Opacity": "Dam mo phoi (Lung Opacity)",
    "Pleural effusion": "Tran dich mang phoi (Pleural effusion)",
    "Nodule/Mass": "Not mo / Khoi mo (Nodule/Mass)",
}

IMG_SIZE = 512
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
MERGE_IOU = 0.50


def box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def merge_boxes(boxes, iou_thr=MERGE_IOU):
    """Gộp các box trùng nhau giữa nhiều bác sĩ bằng clustering theo IoU."""
    clusters = []
    for b in boxes:
        matched = False
        for cl in clusters:
            rep = cl["mean"]
            if box_iou(b, rep) >= iou_thr:
                cl["items"].append(b)
                n = len(cl["items"])
                cl["mean"] = [sum(x[i] for x in cl["items"]) / n for i in range(4)]
                matched = True
                break
        if not matched:
            clusters.append({"items": [b], "mean": list(b)})
    return [(cl["mean"], len(cl["items"])) for cl in clusters]


def stratified_split(image_labels):
    """Chia stratified theo tổ hợp nhãn (multi-label signature) với seed cố định."""
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for img_id, lbl in image_labels.items():
        sig = tuple(lbl[c] for c in TARGET_CLASSES)
        groups[sig].append(img_id)

    splits = {}
    for sig, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n = len(ids)
        n_train = int(round(n * TRAIN_RATIO))
        n_val = int(round(n * VAL_RATIO))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for i, img_id in enumerate(ids):
            if i < n_train:
                splits[img_id] = "train"
            elif i < n_train + n_val:
                splits[img_id] = "val"
            else:
                splits[img_id] = "test"
    return splits


def draw_sample_grid(boxes_by_img, out_path):
    """Vẽ lưới 2x2 ảnh mẫu (mỗi lớp 1 ảnh) kèm bounding box bác sĩ."""
    cell = IMG_SIZE
    pad = 16
    title_h = 34
    canvas_w = cell * 2 + pad * 3
    canvas_h = (cell + title_h) * 2 + pad * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
    draw_canvas = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
        font_sm = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    for idx, cname in enumerate(TARGET_CLASSES):
        # Chọn ảnh minh họa sạch (chỉ có 1 lớp duy nhất, 1-3 box, ưu tiên nhiều bác sĩ đồng thuận)
        candidates = []
        for img_id, blist in boxes_by_img.items():
            matched = [b for b in blist if b["class_name"] == cname]
            if matched:
                other = len(blist) - len(matched)
                n_boxes = len(matched)
                max_votes = max(b["num_votes"] for b in matched)
                clean_count = 1 if 1 <= n_boxes <= 3 else 0
                candidates.append((clean_count, 1 if other == 0 else 0, max_votes, -n_boxes, -other, img_id))
        candidates.sort(reverse=True)
        chosen_id = candidates[0][5]

        img = Image.open(TRAIN_IMG_DIR / f"{chosen_id}.png").convert("RGB").resize((cell, cell))
        draw = ImageDraw.Draw(img)
        for b in boxes_by_img[chosen_id]:
            color = CLASS_COLORS[b["class_name"]]
            x1, y1, x2, y2 = b["x_min"], b["y_min"], b["x_max"], b["y_max"]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{b['class_name']} ({b['num_votes']}v)"
            draw.rectangle([x1, max(0, y1 - 18), min(cell, x1 + len(label) * 7 + 8), y1], fill=color)
            draw.text((x1 + 4, max(0, y1 - 17)), label, fill=(0, 0, 0), font=font_sm)

        row, col = divmod(idx, 2)
        ox = pad + col * (cell + pad)
        oy = pad + row * (cell + title_h + pad)
        draw_canvas.text((ox, oy + 6), f"{CLASS_VI[cname]} | {chosen_id[:8]}", fill=(235, 240, 245), font=font)
        canvas.paste(img, (ox, oy + title_h))

    canvas.save(out_path)


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Đọc kích thước ảnh gốc (dim0 = height, dim1 = width)
    meta = {}
    with (RAW_DIR / "train_meta.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["image_id"]] = (float(r["dim0"]), float(r["dim1"]))

    # 2. Đọc nhãn và gom box theo (image_id, class_name)
    image_labels = {}
    raw_boxes = defaultdict(lambda: defaultdict(list))

    with (RAW_DIR / "train.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            img_id = r["image_id"]
            if img_id not in image_labels:
                image_labels[img_id] = {c: 0 for c in TARGET_CLASSES}
            cname = r["class_name"]
            if cname in CLASS_TO_IDX:
                image_labels[img_id][cname] = 1
                h, w = meta[img_id]
                sx = IMG_SIZE / w
                sy = IMG_SIZE / h
                x1 = max(0.0, min(IMG_SIZE - 1.0, float(r["x_min"]) * sx))
                y1 = max(0.0, min(IMG_SIZE - 1.0, float(r["y_min"]) * sy))
                x2 = max(x1 + 1.0, min(float(IMG_SIZE), float(r["x_max"]) * sx))
                y2 = max(y1 + 1.0, min(float(IMG_SIZE), float(r["y_max"]) * sy))
                raw_boxes[img_id][cname].append([x1, y1, x2, y2])

    # 3. Chia train/val/test stratified
    splits = stratified_split(image_labels)

    # 4. Lưu classification_labels.csv
    cls_csv = PROC_DIR / "classification_labels.csv"
    split_counts = Counter()
    class_split_counts = {s: Counter() for s in ("train", "val", "test")}
    any_target_counts = Counter()

    with cls_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split"] + TARGET_CLASSES + ["any_target_abnormality"])
        for img_id in sorted(image_labels):
            sp = splits[img_id]
            lbl = image_labels[img_id]
            vals = [lbl[c] for c in TARGET_CLASSES]
            any_abn = 1 if sum(vals) > 0 else 0
            w.writerow([img_id, sp] + vals + [any_abn])
            split_counts[sp] += 1
            any_target_counts[sp] += any_abn
            for c, v in zip(TARGET_CLASSES, vals):
                class_split_counts[sp][c] += v

    # 5. Gộp box trùng & lưu boxes_512.csv + YOLO label files
    boxes_csv = PROC_DIR / "boxes_512.csv"
    boxes_by_img = defaultdict(list)
    total_merged_boxes = 0
    for sp in ("train", "val", "test"):
        (YOLO_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    with boxes_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split", "class_id", "class_name", "x_min", "y_min", "x_max", "y_max", "num_votes"])
        for img_id in sorted(image_labels):
            sp = splits[img_id]
            yolo_lines = []
            for cname in TARGET_CLASSES:
                cid = CLASS_TO_IDX[cname]
                b_list = raw_boxes[img_id].get(cname, [])
                if not b_list:
                    continue
                for mean_box, votes in merge_boxes(b_list):
                    x1, y1, x2, y2 = [round(v, 2) for v in mean_box]
                    w.writerow([img_id, sp, cid, cname, x1, y1, x2, y2, votes])
                    boxes_by_img[img_id].append({
                        "class_id": cid, "class_name": cname,
                        "x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2,
                        "num_votes": votes,
                    })
                    cx = ((x1 + x2) / 2.0) / IMG_SIZE
                    cy = ((y1 + y2) / 2.0) / IMG_SIZE
                    bw = (x2 - x1) / IMG_SIZE
                    bh = (y2 - y1) / IMG_SIZE
                    yolo_lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    total_merged_boxes += 1

            # Ghi file nhãn YOLO (chỉ tạo nội dung nếu có box; file rỗng = ảnh âm tính)
            label_path = YOLO_DIR / "labels" / sp / f"{img_id}.txt"
            label_path.write_text("\n".join(yolo_lines), encoding="utf-8")

    # 6. Lưu ảnh mẫu có bounding box bác sĩ
    grid_path = FIG_DIR / "sample_annotated_grid.png"
    draw_sample_grid(boxes_by_img, grid_path)

    # 7. Lưu thống kê JSON & in bảng
    summary = {
        "seed": SEED,
        "img_size": IMG_SIZE,
        "target_classes": TARGET_CLASSES,
        "split_image_counts": dict(split_counts),
        "any_target_abnormality_counts": dict(any_target_counts),
        "class_split_counts": {sp: dict(c) for sp, c in class_split_counts.items()},
        "total_merged_boxes": total_merged_boxes,
    }
    (PROC_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== CHIA TẬP STRATIFIED (70/15/15, seed=42) ===")
    print(f"{'Class / Group':<26} | {'Train':>7} | {'Val':>7} | {'Test':>7} | {'Total':>7}")
    print("-" * 66)
    print(f"{'TOTAL IMAGES':<26} | {split_counts['train']:>7} | {split_counts['val']:>7} | {split_counts['test']:>7} | {sum(split_counts.values()):>7}")
    print(f"{'Any target abnormality':<26} | {any_target_counts['train']:>7} | {any_target_counts['val']:>7} | {any_target_counts['test']:>7} | {sum(any_target_counts.values()):>7}")
    for c in TARGET_CLASSES:
        tr, va, te = class_split_counts["train"][c], class_split_counts["val"][c], class_split_counts["test"][c]
        print(f"{c:<26} | {tr:>7} | {va:>7} | {te:>7} | {tr + va + te:>7}")
    print(f"\nTổng bounding box đã gộp (IoU>={MERGE_IOU}): {total_merged_boxes}")
    print(f"Đã lưu:\n- {cls_csv}\n- {boxes_csv}\n- {grid_path}")


if __name__ == "__main__":
    main()
