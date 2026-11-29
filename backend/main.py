from __future__ import annotations

import os
import time
from functools import lru_cache
from typing import Any, Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLOWorld

app = FastAPI(title="FARMGUARD AI Detection API", version="1.0.0")
allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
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

MODEL_WEIGHTS = "yolov8s-worldv2.pt"
DEER_PROMPTS = (
    "deer", "white-tailed deer", "red deer", "roe deer", "mule deer",
    "fallow deer", "sika deer", "red deer stag", "stag", "doe", "fawn",
    "caribou",
)
ANIMAL_CLASSES = (
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear",
    "zebra", "giraffe", *DEER_PROMPTS, "elk", "moose", "reindeer",
    "antelope", "gazelle", "wild boar", "pig",
    "monkey", "macaque", "baboon", "gorilla", "chimpanzee", "fox", "wolf",
    "coyote", "hyena", "lion", "tiger", "leopard", "cheetah", "rabbit",
    "hare", "squirrel", "raccoon", "badger", "otter", "beaver", "kangaroo",
    "koala", "camel", "donkey", "goat", "buffalo", "bison", "yak",
    "llama", "alpaca", "chicken", "duck", "goose", "turkey", "peacock",
    "parrot", "eagle", "owl", "hawk", "crow", "pigeon", "swan", "ostrich",
    "emu", "penguin", "crocodile", "alligator", "snake", "lizard", "turtle",
    "frog", "toad", "fish", "shark", "dolphin", "whale", "seal", "bat",
    "rat", "mouse", "bee", "butterfly", "spider",
)
DETECTION_CLASSES = ("person", *ANIMAL_CLASSES)
DEER_ONLY_PROMPTS = DEER_PROMPTS
DEER_CONFUSION_CLASSES = {
    "horse", "zebra", "bear", "hyena", "leopard", "antelope", "gazelle",
    "moose", "elk", "reindeer", "wild boar", "fox", "wolf", "coyote",
}
DEER_OVERLAP_CLASSES = DEER_CONFUSION_CLASSES | {"deer"}


@lru_cache(maxsize=1)
def get_model() -> YOLOWorld:
    model = YOLOWorld(MODEL_WEIGHTS)
    model.set_classes(list(DETECTION_CLASSES))
    return model


@lru_cache(maxsize=1)
def get_deer_model() -> YOLOWorld:
    model = YOLOWorld(MODEL_WEIGHTS)
    model.set_classes(list(DEER_ONLY_PROMPTS))
    return model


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
        "model_weights": MODEL_WEIGHTS,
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
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 12 MB or smaller.")

    image_array = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode this image.")

    height, width = frame.shape[:2]
    started = time.perf_counter()
    try:
        model = get_deer_model() if mode == "deer" else get_model()
        results = model.predict(source=frame, imgsz=640, conf=0.15, verbose=False, device="cpu")
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"AI model could not start. Check internet access for the first weights download. Details: {exc}",
        ) from exc

    detections: list[dict[str, Any]] = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = str(model.names[class_id]).lower()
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

    if mode == "all" and not any(item["class_name"] == "deer" for item in detections):
        if any(item["class_name"] in DEER_CONFUSION_CLASSES for item in detections):
            try:
                deer_model = get_deer_model()
                deer_results = deer_model.predict(
                    source=frame, imgsz=640, conf=0.25, verbose=False, device="cpu",
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Deer-focused detection could not run. Details: {exc}",
                ) from exc
            for result in deer_results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                    deer_detection = {
                        "class_name": "deer",
                        "confidence": float(box.conf.item()),
                        "x1": max(0.0, min(x1, width)),
                        "y1": max(0.0, min(y1, height)),
                        "x2": max(0.0, min(x2, width)),
                        "y2": max(0.0, min(y2, height)),
                    }
                    overlap_indices = [
                        index for index, existing in enumerate(detections)
                        if existing["class_name"] in DEER_OVERLAP_CLASSES
                        and box_iou(existing, deer_detection) >= 0.5
                    ]
                    if overlap_indices:
                        first_index = overlap_indices[0]
                        detections[first_index] = deer_detection
                        for index in reversed(overlap_indices[1:]):
                            detections.pop(index)
                    else:
                        if not any(
                            existing["class_name"] == "person"
                            and box_iou(existing, deer_detection) >= 0.5
                            for existing in detections
                        ):
                            detections.append(deer_detection)

    return {
        "detections": detections,
        "image_width": width,
        "image_height": height,
        "model": "YOLO-World v2 (deer-focused)" if mode == "deer" else "YOLO-World v2",
        "inference_ms": (time.perf_counter() - started) * 1000,
    }
