# FARMGUARD AI – Real Animal & Human Detection

This version extends the supplied React/Vite camera prototype with a **YOLO-World open-vocabulary detection backend**.

## What is implemented

- Approved FARMGUARD AI dark-green dashboard layout implemented, with the original detection workflow retained.
- Laptop / USB camera preview using browser camera permission.
- Live frame sampling (about once every 1.2 seconds) and sending frames to the local AI API.
- YOLO-World inference restricted to people and cows, goats, pigs, deer, sheep, elephants and peacocks.
- Bounding boxes, class labels, confidence scores and inference time.
- CLIP text embeddings are generated during the build so the runtime does not load the 338 MB text model.
- CPU inference runs outside the async web event loop, is serialized to avoid duplicate model memory, and uses one CPU thread.
- Render's build downloads the YOLO weights so the first live request does not need network access; CPU inference uses a 320-pixel model input, so small or distant animals may be harder to detect.
- Photo upload and one-shot image analysis.
- Video upload analysis, sampling one frame every 2 seconds and reporting unique detected animal/person labels across the clip.
- Browser notification beeps for sheep, goat, elephant, peacock, deer and cow detections.
- Session detection history.
- Farm map using the saved device location or manually entered coordinates.
- Current conditions and daily high/low from Open-Meteo, refreshed every 10 minutes.
- Honest empty state: no detection is shown when the model finds nothing.

## Model coverage and video limits

YOLO-World is configured to detect only people and cows, goats, pigs, deer, sheep, elephants and peacocks. Deer aliases are normalized to the `deer` label. Detection is not guaranteed in every image; results depend on visibility, image quality, and model confidence. It is not a substitute for a validated species-specific model.

Video analysis accepts browser-supported video formats up to 2 minutes long. The browser samples one frame every 2 seconds and sends each still frame to the local detection API sequentially. Brief appearances between sampled frames may be missed; the app reports unique labels and their strongest confidence across the sampled frames, not continuous tracking or animal counts.

Audio alerts use a roughly two-second alternating browser tone rather than external animal-sound files. Click **Test sound** once to enable and verify browser audio; alerts are rate-limited to avoid repeated tones while an animal remains in view. Check browser-tab and system volume if the test is marked ON but remains inaudible.

## Requirements

- Windows 10/11
- Node.js 20 or 22 LTS recommended (avoid using an experimental/current Node version for this project)
- Python 3.11 (recommended for the PyTorch/Ultralytics dependency stack)
- Internet access for the first Python dependency install and first YOLO-World weights download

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
python build_text_embeddings.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

If PowerShell blocks activation, do not change the machine execution policy. Run the venv Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_text_embeddings.py
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Alternatively, double-click `START_AI_BACKEND.bat` from the project root. It expects Python 3.11 to be installed and available as `py -3.11`.

The first backend setup may take time while packages and CLIP embeddings are prepared (internet required). The setup generates `text_embeddings.json`; do not commit this generated file. The first local detection request downloads the YOLO weights. Keep both frontend and backend terminals running.

## Deploy the backend on Render

The root `render.yaml` defines a Python web service using the free plan, Python 3.11.11, and the backend's requirements. Its build step prepares CLIP embeddings and downloads YOLO weights before the service starts. Push the repository to GitHub, then create a Render Blueprint from that repository. Render's free service may sleep when idle; its first request after sleep can take longer.

The Vercel deployment serves the Vite frontend and rewrites `/api/*` requests to the Render backend. The model inference still runs on Render; Vercel is only an API gateway because this PyTorch model is too large for a reliable Vercel serverless deployment. The Render CORS setting also permits the production Vercel domain and local Vite development origins.

## Verify the backend

Open `http://127.0.0.1:8000/api/health`. It should return JSON with `"status": "online"`.

## Notes

- The frontend Vite dev server proxies `/api` requests to `http://127.0.0.1:8000`.
- Camera access is allowed on `localhost` in modern browsers.
- Farm location can be set with browser geolocation permission or entered manually; the coordinates are stored in this browser.
- Map tiles are embedded from OpenStreetMap and weather data is requested from Open-Meteo using the selected coordinates. These services receive the coordinates to provide the requested map and weather.
- YOLO-World inference runs on CPU; its CLIP text embeddings are prepared before the service starts. Video analysis time depends on the laptop and the number of sampled frames.
- The camera preview works without the AI backend; AI detection requires the Python backend to be running.
- Live preview sends sampled frames to the local backend. It is not a continuous full-FPS video stream.
- This is a detection prototype, not an identity-recognition or person-tracking system.
- Do not expose the development API directly to the public internet. Add authentication, HTTPS and deployment hardening before remote use.


## Dashboard layout

The dashboard uses the approved dark-green FARMGUARD AI visual layout. Detection metrics are populated only from actual API results. Battery and other hardware telemetry remain unavailable until the respective devices are connected.
