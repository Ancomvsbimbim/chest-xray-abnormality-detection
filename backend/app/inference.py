"""
Dịch vụ suy luận AI cho Web Demo:
- Đọc ảnh DICOM (.dcm/.dicom) bằng pydicom hoặc ảnh PNG/JPG bằng Pillow.
- Phân loại đa nhãn bằng DenseNet121 (PyTorch).
- Sinh bản đồ nhiệt Grad-CAM cho lớp có xác suất cao nhất (và từng lớp khi cần).
- Hỗ trợ tùy chọn mô hình detection YOLOv8 (models/yolov8_best.pt) để vẽ khung khoanh vùng.
"""
import base64
import io
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pydicom
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.gradcam import GradCAM, get_target_layer, overlay_heatmap

MODELS_DIR = ROOT / "models"
CLS_CKPT_PATH = MODELS_DIR / "densenet121_best.pth"
DET_CKPT_PATH = MODELS_DIR / "yolov8_best.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_LABELS_VI = {
    "Cardiomegaly": "Bóng tim to",
    "Lung Opacity": "Đám mờ phổi",
    "Pleural effusion": "Tràn dịch màng phổi",
    "Nodule/Mass": "Nốt mờ / khối mờ",
}

PREVIEW_SIZE = 512


def _build_classifier(arch: str, num_classes: int) -> nn.Module:
    if arch == "densenet121":
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
        return model
    if arch == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Kiến trúc không hỗ trợ: {arch}")


def _to_data_url_png(rgb_or_rgba: np.ndarray) -> str:
    mode = "RGBA" if rgb_or_rgba.shape[2] == 4 else "RGB"
    img = Image.fromarray(rgb_or_rgba, mode=mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _heatmap_to_rgba_data_url(cam: np.ndarray, size: int = PREVIEW_SIZE) -> str:
    """Trả về ảnh RGBA chỉ chứa màu nhiệt (để Frontend kéo thanh độ mờ mượt mà)."""
    cam_resized = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    cam_clipped = np.clip(cam_resized, 0.0, 1.0)
    heat_u8 = np.uint8(255 * cam_clipped)
    bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Làm vùng nền (nhiệt rất thấp < 0.15) trong suốt hơn cho dễ nhìn cấu trúc phổi
    alpha = np.where(cam_clipped < 0.15, 0.0, np.clip((cam_clipped - 0.15) / 0.85, 0.0, 1.0))
    alpha_u8 = np.uint8(alpha * 255)
    rgba = np.dstack([rgb, alpha_u8])
    return _to_data_url_png(rgba)


def read_medical_image(file_bytes: bytes, ext: str) -> Tuple[np.ndarray, int, int, str]:
    """Đọc file DICOM / PNG / JPG thành mảng RGB uint8 và kích thước gốc."""
    ext_low = ext.lower()
    if ext_low in (".dcm", ".dicom"):
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        arr = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        arr = arr * slope + intercept
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = arr.max() - arr
        # Chuẩn hóa theo percentile để tăng tương phản ảnh X-quang
        lo, hi = np.percentile(arr, [1, 99])
        if hi - lo > 1e-6:
            arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            arr = np.zeros_like(arr)
        gray = np.uint8(arr * 255)
        if gray.ndim == 2:
            rgb = np.stack([gray, gray, gray], axis=-1)
        else:
            rgb = gray[:, :, :3]
        h, w = rgb.shape[:2]
        return rgb, w, h, "dicom"

    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    rgb = np.array(img, dtype=np.uint8)
    h, w = rgb.shape[:2]
    fmt = "png" if ext_low == ".png" else "jpg"
    return rgb, w, h, fmt


class CXRInferenceService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cls_model: Optional[nn.Module] = None
        self.cls_arch: str = "densenet121"
        self.classes: List[str] = list(CLASS_LABELS_VI.keys())
        self.img_size: int = 320
        self.thresholds: Dict[str, float] = {c: 0.5 for c in self.classes}
        self.gradcam: Optional[GradCAM] = None
        self.det_model = None
        self.transform = None
        self.load_models()

    def load_models(self) -> None:
        if CLS_CKPT_PATH.exists():
            ckpt = torch.load(CLS_CKPT_PATH, map_location=self.device, weights_only=False)
            self.cls_arch = ckpt.get("arch", "densenet121")
            self.classes = ckpt.get("classes", self.classes)
            self.img_size = int(ckpt.get("img_size", 320))
            self.thresholds = ckpt.get("thresholds", {c: 0.5 for c in self.classes})
            model = _build_classifier(self.cls_arch, len(self.classes))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device).eval()
            self.cls_model = model
            self.gradcam = GradCAM(model, get_target_layer(model, self.cls_arch))
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

        if DET_CKPT_PATH.exists():
            try:
                from ultralytics import YOLO
                self.det_model = YOLO(str(DET_CKPT_PATH))
            except Exception:
                self.det_model = None

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "cls_loaded": self.cls_model is not None,
            "det_loaded": self.det_model is not None,
            "arch": self.cls_arch,
            "device": str(self.device),
            "gpu_name": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
            "classes": [
                {"name": c, "label_vi": CLASS_LABELS_VI.get(c, c), "threshold": self.thresholds.get(c, 0.5)}
                for c in self.classes
            ],
            "disclaimer": "Công cụ hỗ trợ nghiên cứu/tham khảo, không thay thế chẩn đoán chuyên môn của bác sĩ.",
        }

    def predict(self, file_bytes: bytes, ext: str, det_conf: float = 0.25) -> Dict[str, Any]:
        if self.cls_model is None or self.gradcam is None or self.transform is None:
            raise RuntimeError("Chưa tìm thấy trọng số phân loại (models/densenet121_best.pth). Hãy hoàn tất bước huấn luyện trước.")

        t_start = time.perf_counter()
        rgb, orig_w, orig_h, file_format = read_medical_image(file_bytes, ext)
        preview_rgb = cv2.resize(rgb, (PREVIEW_SIZE, PREVIEW_SIZE), interpolation=cv2.INTER_AREA)

        pil_img = Image.fromarray(rgb)
        tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        t_prep = time.perf_counter()

        with torch.no_grad():
            logits = self.cls_model(tensor)
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t_infer = time.perf_counter()

        predictions = []
        for idx, cname in enumerate(self.classes):
            p = float(probs[idx])
            thr = float(self.thresholds.get(cname, 0.5))
            predictions.append({
                "class_name": cname,
                "label_vi": CLASS_LABELS_VI.get(cname, cname),
                "probability": round(p, 4),
                "percent": round(p * 100.0, 2),
                "threshold": round(thr, 2),
                "detected": bool(p >= thr),
            })

        predictions_sorted = sorted(predictions, key=lambda x: x["probability"], reverse=True)
        top_pred = predictions_sorted[0]
        top_idx = self.classes.index(top_pred["class_name"])
        has_abnormality = any(p["detected"] for p in predictions)

        # Sinh Grad-CAM cho lớp có xác suất cao nhất (và cũng tạo map theo từng lớp)
        cam_by_class: Dict[str, str] = {}
        tensor_cam = tensor.clone().detach().requires_grad_(True)
        top_cam = self.gradcam.generate(tensor_cam, top_idx)
        overlay_rgb = overlay_heatmap(preview_rgb, top_cam, alpha=0.45)
        cam_by_class[top_pred["class_name"]] = _heatmap_to_rgba_data_url(top_cam, PREVIEW_SIZE)

        # Tùy chọn chạy detection YOLOv8 nếu đã huấn luyện
        boxes: List[Dict[str, Any]] = []
        detection_used = False
        if self.det_model is not None:
            detection_used = True
            det_res = self.det_model.predict(preview_rgb, conf=det_conf, verbose=False)
            if det_res and len(det_res) > 0:
                b_obj = det_res[0].boxes
                if b_obj is not None:
                    for i in range(len(b_obj)):
                        xyxy = b_obj.xyxy[i].cpu().numpy().tolist()
                        cid = int(b_obj.cls[i].item())
                        conf = float(b_obj.conf[i].item())
                        cname = self.classes[cid] if 0 <= cid < len(self.classes) else f"class_{cid}"
                        boxes.append({
                            "class_name": cname,
                            "label_vi": CLASS_LABELS_VI.get(cname, cname),
                            "confidence": round(conf, 4),
                            "percent": round(conf * 100.0, 1),
                            "x1": round(float(xyxy[0]), 1),
                            "y1": round(float(xyxy[1]), 1),
                            "x2": round(float(xyxy[2]), 1),
                            "y2": round(float(xyxy[3]), 1),
                        })

        t_end = time.perf_counter()
        timings = {
            "preprocess_ms": round((t_prep - t_start) * 1000.0, 1),
            "inference_ms": round((t_infer - t_prep) * 1000.0, 1),
            "gradcam_and_post_ms": round((t_end - t_infer) * 1000.0, 1),
            "total_ms": round((t_end - t_start) * 1000.0, 1),
        }

        return {
            "file_format": file_format,
            "image_width": orig_w,
            "image_height": orig_h,
            "preview_size": PREVIEW_SIZE,
            "has_abnormality": has_abnormality,
            "top_class": top_pred["class_name"],
            "top_prob": top_pred["probability"],
            "model_name": self.cls_arch,
            "detection_used": detection_used,
            "predictions": predictions_sorted,
            "boxes": boxes,
            "original_image": _to_data_url_png(preview_rgb),
            "gradcam_heatmap": cam_by_class[top_pred["class_name"]],
            "gradcam_overlay": _to_data_url_png(overlay_rgb),
            "gradcam_class": top_pred["class_name"],
            "timings": timings,
            "disclaimer": "Kết quả chỉ mang tính hỗ trợ tham khảo/nghiên cứu, không thay thế chẩn đoán chuyên môn của bác sĩ.",
        }
