from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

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

MODEL_FILENAME = "yolov8s-worldv2.onnx"
MODEL_PATH = Path(__file__).with_name(MODEL_FILENAME)
INFERENCE_IMAGE_SIZE = 320
MAX_IMAGE_BYTES = 4 * 1024 * 1024
TEXT_EMBEDDINGS_PATH = Path(__file__).with_name("text_embeddings.json")
DEER_PROMPTS = (
    "deer", "white-tailed deer", "red deer", "roe deer", "mule deer",
    "fallow deer", "sika deer", "red deer stag", "stag", "doe", "fawn",
)
GOAT_PROMPTS = ("goat", "domestic goat", "billy goat", "nanny goat", "goat kid")
ANIMAL_CLASSES = (
    "cow", *GOAT_PROMPTS, "pig", *DEER_PROMPTS, "sheep", "elephant", "peacock",
)
DETECTION_CLASSES = ("person", *ANIMAL_CLASSES)
DEER_ONLY_PROMPTS = DEER_PROMPTS
PROMPT_LABELS = {prompt: "goat" for prompt in GOAT_PROMPTS}

_INFERENCE_LOCK = Lock()


@lru_cache(maxsize=1)
def get_onnx_session() -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def prepare_model_input(
    frame: np.ndarray,
) -> tuple[np.ndarray, float, int, int]:
    height, width = frame.shape[:2]
    scale = min(INFERENCE_IMAGE_SIZE / height, INFERENCE_IMAGE_SIZE / width)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    horizontal_padding = (INFERENCE_IMAGE_SIZE - resized_width) / 2
    vertical_padding = (INFERENCE_IMAGE_SIZE - resized_height) / 2
    left = round(horizontal_padding - 0.1)
    right = round(horizontal_padding + 0.1)
    top = round(vertical_padding - 0.1)
    bottom = round(vertical_padding + 0.1)

    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = np.ascontiguousarray(
        padded[:, :, ::-1].transpose(2, 0, 1)[None],
        dtype=np.float32,
    ) / 255.0
    return tensor, scale, left, top


def run_inference(
    frame: np.ndarray,
    mode: Literal["all", "deer"],
) -> list[tuple[str, float, float, float, float, float]]:
    model_input, scale, pad_x, pad_y = prepare_model_input(frame)
    with _INFERENCE_LOCK:
        session = get_onnx_session()
        predictions = session.run(
            None,
            {session.get_inputs()[0].name: model_input},
        )[0][0]

    detections = []
    for x1, y1, x2, y2, confidence, class_id in predictions:
        if confidence < 0.15:
            continue
        class_index = int(class_id)
        if not 0 <= class_index < len(DETECTION_CLASSES):
            continue
        class_name = DETECTION_CLASSES[class_index]
        if mode == "deer" and class_name not in DEER_PROMPTS:
            continue

        detections.append(
            (
                "deer" if class_name in DEER_PROMPTS else PROMPT_LABELS.get(class_name, class_name),
                float(confidence),
                max(0.0, min((float(x1) - pad_x) / scale, frame.shape[1])),
                max(0.0, min((float(y1) - pad_y) / scale, frame.shape[0])),
                max(0.0, min((float(x2) - pad_x) / scale, frame.shape[1])),
                max(0.0, min((float(y2) - pad_y) / scale, frame.shape[0])),
            )
        )
    return detections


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
        "model_weights": MODEL_FILENAME,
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
        inference_detections = await run_in_threadpool(run_inference, frame, mode)
    except Exception as exc:
        logger.exception("AI model inference failed.")
        raise HTTPException(
            status_code=503,
            detail=f"AI model inference failed. Details: {exc}",
        ) from exc

    detections: list[dict[str, Any]] = []
    for class_name, confidence, x1, y1, x2, y2 in inference_detections:
        detection = {
            "class_name": class_name,
            "confidence": confidence,
            "x1": max(0.0, min(x1, width)),
            "y1": max(0.0, min(y1, height)),
            "x2": max(0.0, min(x2, width)),
            "y2": max(0.0, min(y2, height)),
        }
        if detection["class_name"] in {"deer", "goat"}:
            duplicate_index = next(
                (index for index, existing in enumerate(detections)
                 if existing["class_name"] == detection["class_name"]
                 and box_iou(existing, detection) >= 0.5),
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
