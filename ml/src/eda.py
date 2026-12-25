"""
Bước 3: Thống kê dữ liệu VinDr-CXR (EDA) bằng Python chuẩn.
Xuất bảng phân bố lớp ra outputs/logs/class_distribution.csv và eda_summary.json
để phục vụ chốt nhãn và đưa vào báo cáo đồ án.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
LOG_DIR = ROOT / "outputs" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_csv = RAW_DIR / "train.csv"
    meta_csv = RAW_DIR / "train_meta.csv"
    train_img_dir = RAW_DIR / "train"

    rows = []
    with train_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        for r in reader:
            rows.append(r)

    meta_ids = set()
    with meta_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta_ids.add(r["image_id"])

    png_ids = {p.stem for p in train_img_dir.glob("*.png")}

    all_images = set()
    radiologists = set()
    class_names = {}
    ann_counts = Counter()
    img_sets_by_class = defaultdict(set)
    labels_by_img = defaultdict(set)
    missing_bbox_for_finding = 0
    invalid_bbox = 0

    for r in rows:
        img_id = r["image_id"]
        cid = int(r["class_id"])
        cname = r["class_name"]
        rad_id = r["rad_id"]

        all_images.add(img_id)
        radiologists.add(rad_id)
        class_names[cid] = cname
        ann_counts[cid] += 1
        img_sets_by_class[cid].add(img_id)
        labels_by_img[img_id].add(cid)

        if cid != 14:  # không phải "No finding"
            if not (r["x_min"] and r["y_min"] and r["x_max"] and r["y_max"]):
                missing_bbox_for_finding += 1
            else:
                x1, y1, x2, y2 = float(r["x_min"]), float(r["y_min"]), float(r["x_max"]), float(r["y_max"])
                if x2 <= x1 or y2 <= y1:
                    invalid_bbox += 1

    no_finding_only = sum(1 for s in labels_by_img.values() if s == {14})
    has_finding = len(all_images) - no_finding_only
    multi_label_imgs = sum(1 for s in labels_by_img.values() if len(s - {14}) >= 2)
    conflict_imgs = sum(1 for s in labels_by_img.values() if 14 in s and len(s) > 1)

    total_imgs = len(all_images)

    # Lưu bảng CSV
    csv_out = LOG_DIR / "class_distribution.csv"
    with csv_out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "num_annotations", "num_unique_images", "pct_of_images"])
        for cid in sorted(class_names):
            n_img = len(img_sets_by_class[cid])
            pct = round(n_img * 100.0 / total_imgs, 2)
            w.writerow([cid, class_names[cid], ann_counts[cid], n_img, pct])

    summary = {
        "columns": columns,
        "total_annotations": len(rows),
        "unique_images_in_csv": total_imgs,
        "unique_images_in_meta": len(meta_ids),
        "png_files_in_train": len(png_ids),
        "csv_missing_png": len(all_images - png_ids),
        "png_missing_csv": len(png_ids - all_images),
        "num_radiologists": len(radiologists),
        "num_classes_including_no_finding": len(class_names),
        "no_finding_images": no_finding_only,
        "abnormal_images": has_finding,
        "multi_label_abnormal_images": multi_label_imgs,
        "images_with_both_finding_and_no_finding": conflict_imgs,
        "missing_bbox_for_finding": missing_bbox_for_finding,
        "invalid_bbox": invalid_bbox,
    }
    json_out = LOG_DIR / "eda_summary.json"
    json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # In báo cáo ra màn hình
    print("=== TỔNG QUAN VINDR-CXR (TRAIN) ===")
    for k, v in summary.items():
        if k != "columns":
            print(f"- {k}: {v}")
    print("\n=== PHÂN BỐ 15 LỚP (sắp xếp theo số ảnh giảm dần) ===")
    print(f"{'ID':>2} | {'Class Name':<22} | {'Boxes/Rows':>10} | {'Images':>7} | {'% Images':>8}")
    print("-" * 62)
    for cid in sorted(class_names, key=lambda c: len(img_sets_by_class[c]), reverse=True):
        n_img = len(img_sets_by_class[cid])
        pct = n_img * 100.0 / total_imgs
        print(f"{cid:>2} | {class_names[cid]:<22} | {ann_counts[cid]:>10} | {n_img:>7} | {pct:>7.2f}%")

    print(f"\nĐã lưu:\n- {csv_out}\n- {json_out}")


if __name__ == "__main__":
    main()
