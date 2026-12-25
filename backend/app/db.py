"""
SQLite lưu metadata ca thử nghiệm Web Demo (KHÔNG lưu thông tin định danh bệnh nhân).
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = ROOT / "backend" / "demo_history.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL,
                image_width INTEGER NOT NULL,
                image_height INTEGER NOT NULL,
                has_abnormality INTEGER NOT NULL,
                top_class TEXT NOT NULL,
                top_prob REAL NOT NULL,
                predictions_json TEXT NOT NULL,
                boxes_json TEXT NOT NULL,
                timings_json TEXT NOT NULL,
                model_name TEXT NOT NULL,
                detection_used INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_case(record: Dict[str, Any]) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO cases (
                id, filename, file_format, image_width, image_height,
                has_abnormality, top_class, top_prob,
                predictions_json, boxes_json, timings_json,
                model_name, detection_used, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["filename"],
                record["file_format"],
                record["image_width"],
                record["image_height"],
                1 if record["has_abnormality"] else 0,
                record["top_class"],
                record["top_prob"],
                json.dumps(record["predictions"], ensure_ascii=False),
                json.dumps(record["boxes"], ensure_ascii=False),
                json.dumps(record["timings"], ensure_ascii=False),
                record["model_name"],
                1 if record["detection_used"] else 0,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def list_cases(limit: int = 30) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM cases ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_case(case_id: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_case(case_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM cases WHERE id = ?", (case_id,))
        conn.commit()
    return cur.rowcount > 0


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "filename": row["filename"],
        "file_format": row["file_format"],
        "image_width": row["image_width"],
        "image_height": row["image_height"],
        "has_abnormality": bool(row["has_abnormality"]),
        "top_class": row["top_class"],
        "top_prob": row["top_prob"],
        "predictions": json.loads(row["predictions_json"]),
        "boxes": json.loads(row["boxes_json"]),
        "timings": json.loads(row["timings_json"]),
        "model_name": row["model_name"],
        "detection_used": bool(row["detection_used"]),
        "created_at": row["created_at"],
    }
