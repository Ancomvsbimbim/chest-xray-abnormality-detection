"""
FastAPI Backend cho Hệ thống hỗ trợ phát hiện bất thường trên ảnh X-quang phổi (Web Demo).
"""
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .db import delete_case, get_case, init_db, list_cases, save_case
from .inference import CXRInferenceService

ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB

app = FastAPI(
    title="Chest X-ray Abnormality Detection API",
    version="1.0.0",
    description="API hỗ trợ sàng lọc bất thường ảnh X-quang phổi (DenseNet121 + Grad-CAM + optional YOLOv8). Chỉ phục vụ nghiên cứu/tham khảo.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service: Optional[CXRInferenceService] = None


@app.on_event("startup")
def on_startup():
    global service
    init_db()
    service = CXRInferenceService()


@app.get("/api/health")
def health():
    if service is None:
        return {"status": "starting"}
    return service.health()


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    det_conf: float = Query(0.25, ge=0.05, le=0.95),
):
    if service is None:
        raise HTTPException(status_code=503, detail="Hệ thống đang khởi động.")

    filename = file.filename or "upload.png"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' không được hỗ trợ. Vui lòng tải ảnh .dcm, .dicom, .png, .jpg hoặc .jpeg.",
        )

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Tệp tải lên bị rỗng.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=400, detail="Dung lượng tệp vượt quá giới hạn 25 MB.")

    try:
        result = service.predict(data, ext, det_conf=det_conf)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể đọc hoặc phân tích ảnh này ({type(e).__name__}: {e}).",
        )

    case_id = uuid.uuid4().hex[:12]
    save_case({
        "id": case_id,
        "filename": filename,
        "file_format": result["file_format"],
        "image_width": result["image_width"],
        "image_height": result["image_height"],
        "has_abnormality": result["has_abnormality"],
        "top_class": result["top_class"],
        "top_prob": result["top_prob"],
        "predictions": result["predictions"],
        "boxes": result["boxes"],
        "timings": result["timings"],
        "model_name": result["model_name"],
        "detection_used": result["detection_used"],
    })
    result["case_id"] = case_id
    result["filename"] = filename
    return result


@app.get("/api/history")
def history(limit: int = Query(30, ge=1, le=100)):
    return {"items": list_cases(limit=limit)}


@app.get("/api/history/{case_id}")
def history_detail(case_id: str):
    item = get_case(case_id)
    if not item:
        raise HTTPException(status_code=404, detail="Không tìm thấy ca thử nghiệm.")
    return item


@app.delete("/api/history/{case_id}")
def history_delete(case_id: str):
    ok = delete_case(case_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy ca thử nghiệm.")
    return {"deleted": True, "id": case_id}
