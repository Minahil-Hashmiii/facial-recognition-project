from pathlib import Path
import shutil
import time
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
try:
    from .recognition import FaceRecognizer
except ImportError:
    from recognition import FaceRecognizer

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = ROOT / "backend" / "uploads"
OUTPUTS = ROOT / "backend" / "outputs"
UPLOADS.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="LFW Facial Recognition API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
recognizer = None

@app.on_event("startup")
def load_model_once():
    global recognizer
    recognizer = FaceRecognizer()

@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": recognizer is not None}

@app.get("/api/gallery")
def gallery():
    return {"people": [{"name": k, "samples": len(v)}
                       for k, v in recognizer.gallery.items()]}

@app.post("/api/recognize/image")
async def recognize_image(file: UploadFile = File(...)):
    data = await file.read()
    arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "The uploaded file is not a readable image.")
    start = time.perf_counter()
    faces = recognizer.detect(frame)
    elapsed = (time.perf_counter() - start) * 1000
    return {"faces": faces, "latency_ms": round(elapsed, 2),
            "fps": round(1000 / elapsed, 2) if elapsed else 0}

@app.post("/api/enroll")
async def enroll(name: str = Form(...), file: UploadFile = File(...)):
    clean_name = name.strip()
    if not clean_name or len(clean_name) > 60:
        raise HTTPException(400, "Enter a name between 1 and 60 characters.")
    data = await file.read()
    try:
        image = Image.open(__import__("io").BytesIO(data)).convert("RGB")
    except OSError:
        raise HTTPException(400, "The uploaded file is not a readable image.")
    try:
        result = recognizer.enroll(clean_name, image)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"message": "Person enrolled successfully.", **result}

@app.post("/api/recognize/frame")
async def recognize_frame(file: UploadFile = File(...)):
    data = await file.read()
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Invalid webcam frame.")
    start = time.perf_counter()
    faces = recognizer.detect(frame)
    elapsed = (time.perf_counter() - start) * 1000
    return {"faces": faces, "latency_ms": round(elapsed, 2),
            "fps": round(1000 / elapsed, 2) if elapsed else 0}

@app.post("/api/recognize/video")
async def recognize_video(file: UploadFile = File(...),
                          frame_skip: int = Form(3)):
    frame_skip = max(1, min(int(frame_skip), 10))
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    source = UPLOADS / ("input" + suffix)
    with source.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise HTTPException(400, "Could not open the uploaded video.")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = OUTPUTS / "processed_video.webm"
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"VP80"),
                             fps_in, (width, height))
    frame_no, processed, last_faces = 0, 0, []
    start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_no % frame_skip == 0:
            last_faces = recognizer.detect(frame)
            processed += 1
        for face in last_faces:
            x, y, w, h = face["box"]
            label = face["name"] + " | d=" + str(face["distance"])
            cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 210, 90), 2)
            cv2.putText(frame, label, (x, max(20, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40,210,90), 2)
        writer.write(frame)
        frame_no += 1
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - start
    return {"video_url": "/outputs/processed_video.webm",
            "frames": frame_no, "processed_frames": processed,
            "frame_skip": frame_skip,
            "processing_fps": round(frame_no / elapsed, 2) if elapsed else 0}

# The backend also serves the dashboard: one server, one URL, no connection errors.
# Keep this mount last so the /api routes take priority.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
