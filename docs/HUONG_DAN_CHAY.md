# Hướng dẫn cài đặt và chạy Web Demo

> **Lưu ý:** Hệ thống là **công cụ hỗ trợ nghiên cứu và sàng lọc tham khảo**, không thay thế chẩn đoán chuyên môn của bác sĩ.

## 1. Cấu trúc chính
- `ml/src/eda.py`: thống kê bộ dữ liệu VinDr-CXR (`train.csv`, `train_meta.csv`).
- `ml/src/prepare_data.py`: chốt 4 lớp mục tiêu, chia tập stratified 70/15/15 (`seed=42`), gộp bounding box và xuất nhãn YOLO.
- `ml/src/train_cls.py`: huấn luyện và đánh giá mô hình `DenseNet121` (Transfer Learning, `fp32`, `224×224`).
- `ml/src/gradcam.py`: sinh bản đồ nhiệt giải thích Grad-CAM.
- `backend/app/`: API FastAPI (`/api/health`, `/api/predict`, `/api/history`) + SQLite.
- `frontend/`: giao diện Web Demo React + TypeScript.

## 2. Chạy nhanh Web Demo (khi bảo vệ đồ án)
Mở PowerShell tại thư mục gốc dự án và chạy:
```powershell
.\run_demo.ps1
```
Hoặc mở thủ công 2 cửa sổ PowerShell:
- **Backend:**
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```
- **Frontend:**
  ```powershell
  cd frontend
  npm run dev
  ```
Truy cập trình duyệt tại: **http://localhost:5173**

## 3. Tái huấn luyện mô hình phân loại (nếu cần)
```powershell
.\.venv\Scripts\python.exe ml/src/train_cls.py --arch densenet121 --img-size 224 --batch-size 16 --epochs 5 --lr 1e-4 --num-workers 2
```
Kết quả và biểu đồ tự động lưu tại:
- `models/densenet121_best.pth`
- `outputs/logs/cls_metrics.json`, `outputs/logs/cls_history.csv`
- `outputs/figures/training_curves.png`, `roc_curves_test.png`, `confusion_matrices_test.png`

## 4. Tích hợp mô hình Detection YOLOv8 (tùy chọn)
Nhãn YOLO đã được tạo sẵn trong `data/processed/yolo/labels/{train,val,test}/`. Khi huấn luyện xong trọng số YOLOv8, chỉ cần đặt file tại `models/yolov8_best.pt` và khởi động lại Backend — Web Demo sẽ tự động bật chế độ vẽ khung khoanh vùng nghi ngờ.
