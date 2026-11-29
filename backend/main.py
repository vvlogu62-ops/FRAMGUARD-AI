from __future__ import annotations

import time
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO

app = FastAPI(title="FARMGUARD AI Detection API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# YOLO11n is a COCO-pretrained general object detector.
# It detects person plus the animal classes listed in README.md.
@lru_cache(maxsize=1)
def get_model() -> YOLO:
    return YOLO("yolo11n.pt")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "online",
        "model": "YOLO11n",
        "model_weights": "yolo11n.pt",
        "device": "CPU by default",
    }


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 12 MB or smaller.")

    image_array = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode this image.")

    height, width = frame.shape[:2]
    started = time.perf_counter()
    try:
        model = get_model()
        results = model.predict(source=frame, imgsz=640, conf=0.35, verbose=False, device="cpu")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"AI model could not start. Check internet access for the first weights download. Details: {exc}",
        ) from exc

    detections: list[dict[str, Any]] = []
    allowed_animals = {
        "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe",
    }
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = str(model.names[class_id]).lower()
            if class_name != "person" and class_name not in allowed_animals:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detections.append({
                "class_name": class_name,
                "confidence": float(box.conf.item()),
                "x1": max(0.0, min(x1, width)),
                "y1": max(0.0, min(y1, height)),
                "x2": max(0.0, min(x2, width)),
                "y2": max(0.0, min(y2, height)),
            })

    return {
        "detections": detections,
        "image_width": width,
        "image_height": height,
        "model": "YOLO11n",
        "inference_ms": (time.perf_counter() - started) * 1000,
    }
