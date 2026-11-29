# FARMGUARD AI – Real Animal & Human Detection

This version extends the supplied React/Vite camera prototype with a **real YOLO11n inference backend**.

## What is implemented

- Approved FARMGUARD AI dark-green dashboard layout implemented, with the original detection workflow retained.
- Laptop / USB camera preview using browser camera permission.
- Live frame sampling (about once every 1.2 seconds) and sending frames to the local AI API.
- YOLO11n inference using the pretrained COCO weights.
- Person detection plus supported COCO animal classes.
- Bounding boxes, class labels, confidence scores and inference time.
- Photo upload and one-shot image analysis.
- Session detection history.
- Farm map using the saved device location or manually entered coordinates.
- Current conditions and daily high/low from Open-Meteo, refreshed every 10 minutes.
- Honest empty state: no detection is shown when the model finds nothing.

## Model class limitation

The pretrained `yolo11n.pt` COCO model supports these classes used by this app:

- Human: `person`
- Animals: `bird`, `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`, `giraffe`

**Deer, wild boar and monkey are not classes in this pretrained model.** To detect those reliably, collect suitable labelled farm images and train/fine-tune a custom model. The app intentionally does not pretend the current model supports them.

## Requirements

- Windows 10/11
- Node.js 20 or 22 LTS recommended (avoid using an experimental/current Node version for this project)
- Python 3.11 (recommended for the PyTorch/Ultralytics dependency stack)
- Internet access for the first Python dependency install and first YOLO weights download

## Run the frontend

Open PowerShell in this project folder:

```powershell
npm.cmd install
npm.cmd run dev
```

Open the Vite URL, usually `http://localhost:5173`.

## Run the AI backend

In a **second terminal**, run:

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

If PowerShell blocks activation, do not change the machine execution policy. Run the venv Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Alternatively, double-click `START_AI_BACKEND.bat` from the project root. It expects Python 3.11 to be installed and available as `py -3.11`.

The first backend start may take time while packages install. The first detection request downloads `yolo11n.pt` automatically (internet required). Keep both frontend and backend terminals running.

## Verify the backend

Open `http://127.0.0.1:8000/api/health`. It should return JSON with `"status": "online"`.

## Notes

- The frontend Vite dev server proxies `/api` requests to `http://127.0.0.1:8000`.
- Camera access is allowed on `localhost` in modern browsers.
- Farm location can be set with browser geolocation permission or entered manually; the coordinates are stored in this browser.
- Map tiles are embedded from OpenStreetMap and weather data is requested from Open-Meteo using the selected coordinates. These services receive the coordinates to provide the requested map and weather.
- Inference runs on CPU by default; speed depends on the laptop.
- The camera preview works without the AI backend; AI detection requires the Python backend to be running.
- Live preview sends sampled frames to the local backend. It is not a continuous full-FPS video stream.
- This is a detection prototype, not an identity-recognition or person-tracking system.
- Do not expose the development API directly to the public internet. Add authentication, HTTPS and deployment hardening before remote use.


## Dashboard layout

The dashboard uses the approved dark-green FARMGUARD AI visual layout. Detection metrics are populated only from actual API results. Battery and other hardware telemetry remain unavailable until the respective devices are connected.
