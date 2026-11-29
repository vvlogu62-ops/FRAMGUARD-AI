from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLOWorld

torch.set_num_threads(1)
cv2.setNumThreads(1)

app = FastAPI(title="FARMGUARD AI Detection API", version="1.0.0")
logger = logging.getLogger(__name__)
allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "https://farmguard-ai-web.vercel.app,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_WEIGHTS_FILENAME = "yolov8s-worldv2.pt"
LOCAL_MODEL_WEIGHTS = Path(__file__).with_name(MODEL_WEIGHTS_FILENAME)
MODEL_WEIGHTS = str(
    LOCAL_MODEL_WEIGHTS
    if LOCAL_MODEL_WEIGHTS.is_file()
    else Path(tempfile.gettempdir()) / MODEL_WEIGHTS_FILENAME
)
INFERENCE_IMAGE_SIZE = 320
MAX_IMAGE_BYTES = 4 * 1024 * 1024
TEXT_EMBEDDINGS_PATH = Path(__file__).with_name("text_embeddings.json")
DEER_PROMPTS = (
    "deer", "white-tailed deer", "red deer", "roe deer", "mule deer",
    "fallow deer", "sika deer", "red deer stag", "stag", "doe", "fawn",
)
ANIMAL_CLASSES = (
    "cow", "goat", "pig", *DEER_PROMPTS, "sheep", "elephant", "peacock",
)
DETECTION_CLASSES = ("person", *ANIMAL_CLASSES)
DEER_ONLY_PROMPTS = DEER_PROMPTS

_INFERENCE_LOCK = Lock()


@lru_cache(maxsize=1)
def get_text_embeddings() -> dict[str, torch.Tensor]:
    with TEXT_EMBEDDINGS_PATH.open(encoding="utf-8") as embeddings_file:
        embeddings: dict[str, list[float]] = json.load(embeddings_file)
    return {
        prompt: torch.tensor(features, dtype=torch.float32)
        for prompt, features in embeddings.items()
    }


def create_world_model(classes: tuple[str, ...]) -> YOLOWorld:
    model = YOLOWorld(MODEL_WEIGHTS)
    world_model = model.model
    embeddings = get_text_embeddings()
    world_model.txt_feats = torch.stack([embeddings[name] for name in classes]).unsqueeze(0)
    world_model.model[-1].nc = len(classes)
    world_model.names = list(classes)
    return model


@lru_cache(maxsize=1)
def get_model() -> YOLOWorld:
    return create_world_model(DETECTION_CLASSES)


def run_inference(
    frame: np.ndarray,
    mode: Literal["all", "deer"],
) -> tuple[tuple[str, ...], Any]:
    classes = DEER_ONLY_PROMPTS if mode == "deer" else DETECTION_CLASSES
    with _INFERENCE_LOCK:
        model = get_model()
        world_model = model.model
        embeddings = get_text_embeddings()
        world_model.txt_feats = torch.stack(
            [embeddings[name] for name in classes]
        ).unsqueeze(0)
        world_model.model[-1].nc = len(classes)
        world_model.names = list(classes)
        results = model.predict(
            source=frame,
            imgsz=INFERENCE_IMAGE_SIZE,
            conf=0.15,
            verbose=False,
            device="cpu",
        )
    return classes, results


def box_iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    x1 = max(first["x1"], second["x1"])
    y1 = max(first["y1"], second["y1"])
    x2 = min(first["x2"], second["x2"])
    y2 = min(first["y2"], second["y2"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = (first["x2"] - first["x1"]) * (first["y2"] - first["y1"])
    second_area = (second["x2"] - second["x1"]) * (second["y2"] - second["y1"])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "online",
        "model": "YOLO-World v2",
        "model_weights": MODEL_WEIGHTS_FILENAME,
        "prompt_classes": len(DETECTION_CLASSES),
        "device": "CPU by default",
    }


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    mode: Literal["all", "deer"] = Query("all"),
) -> dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 4 MB or smaller.")

    image_array = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode this image.")

    height, width = frame.shape[:2]
    started = time.perf_counter()
    try:
        class_names, results = await run_in_threadpool(run_inference, frame, mode)
    except Exception as exc:
        logger.exception("AI model inference failed.")
        raise HTTPException(
            status_code=503,
            detail=f"AI model inference failed. Details: {exc}",
        ) from exc

    detections: list[dict[str, Any]] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = class_names[class_id].lower()
            if class_name not in DETECTION_CLASSES:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            detection = {
                "class_name": "deer" if class_name in DEER_PROMPTS else class_name,
                "confidence": float(box.conf.item()),
                "x1": max(0.0, min(x1, width)),
                "y1": max(0.0, min(y1, height)),
                "x2": max(0.0, min(x2, width)),
                "y2": max(0.0, min(y2, height)),
            }
            if detection["class_name"] == "deer":
                duplicate_index = next(
                    (index for index, existing in enumerate(detections)
                     if existing["class_name"] == "deer" and box_iou(existing, detection) >= 0.5),
                    None,
                )
                if duplicate_index is not None:
                    if detection["confidence"] > detections[duplicate_index]["confidence"]:
                        detections[duplicate_index] = detection
                    continue
            detections.append(detection)

    return {
        "detections": detections,
        "image_width": width,
        "image_height": height,
        "model": "YOLO-World v2 (deer-focused)" if mode == "deer" else "YOLO-World v2",
        "inference_ms": (time.perf_counter() - started) * 1000,
    }
