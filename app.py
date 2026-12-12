"""API cục bộ cho nhận dạng biển số từ ảnh và video."""

from pathlib import Path
import os
import shutil
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src.pipeline import analyze, annotate
from src.recognition import METHODS

BASE = Path(__file__).resolve().parent
UPLOADS = BASE / "uploads"
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)
IMAGE_LIMIT = 20 * 1024**2
VIDEO_LIMIT = 250 * 1024**2
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

app = FastAPI(title="Nhận dạng biển số xe Việt Nam")


def check_method(method: str) -> None:
    if method not in METHODS:
        raise HTTPException(422, "Phuong phap nhan dang khong hop le.")
    if method == "tesseract" and not shutil.which("tesseract"):
        raise HTTPException(503, "Chua cai Tesseract hoac chua them vao PATH.")


def new_job() -> Path:
    folder = OUTPUTS / uuid4().hex
    folder.mkdir()
    return folder


def url(file: Path) -> str:
    return f"/outputs/{file.parent.name}/{file.name}"


def save_jpeg(file: Path, image: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Khong the ma hoa anh dau ra.")
    file.write_bytes(encoded.tobytes())
    return url(file)


def plate_rows(plates, job: Path, prefix: str) -> list[dict]:
    return [{"plate_thumb": save_jpeg(job / f"{prefix}_{index}.jpg", plate.crop), **plate.as_dict()}
            for index, plate in enumerate(plates)]


@app.get("/api/health")
def health():
    return {"status": "ok", "methods": list(METHODS[:2]), "tesseract": bool(shutil.which("tesseract"))}


@app.post("/api/process_image")
def process_image(file: UploadFile = File(...), method: str = Form("hog")):
    check_method(method)
    data = file.file.read(IMAGE_LIMIT+1)
    if len(data) > IMAGE_LIMIT:
        raise HTTPException(413, "Anh vuot qua 20 MiB.")
    if not data:
        raise HTTPException(422, "Anh rong.")
    try:
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise HTTPException(422, "Khong doc duoc anh.") from exc
    if image is None:
        raise HTTPException(422, "Khong doc duoc anh.")

    start = perf_counter()
    plates = analyze(image, method)
    job = new_job()
    return {"ok": True, "method": method, "elapsed": round(perf_counter()-start, 3),
            "annotated_image": save_jpeg(job / "annotated.jpg", annotate(image, plates)),
            "results": plate_rows(plates, job, "plate")}


def process_video(path: Path, frame_stride: int, method: str, save_annotated: bool) -> dict:
    cap = cv2.VideoCapture(str(path))
    writer = None
    job = None
    start = perf_counter()
    total, analyzed = 0, 0
    completed = False
    results = []
    annotated_url = None
    try:
        if not cap.isOpened():
            raise HTTPException(422, "Khong mo duoc video.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(422, "Video khong co khung hinh doc duoc.")
        job = new_job()
        if save_annotated:
            name = job / "annotated.avi"
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"MJPG"), fps/frame_stride, (w, h))
            if not writer.isOpened():
                raise HTTPException(500, "Khong khoi tao duoc video ket qua.")
            annotated_url = url(name)
        while ok and frame is not None:
            if total % frame_stride == 0:
                plates = analyze(frame, method)
                if writer is not None:
                    writer.write(annotate(frame, plates))
                for row in plate_rows(plates, job, f"frame_{total}"):
                    results.append({"frame": total, "time_seconds": round(total/fps, 3), **row})
                analyzed += 1
            total += 1
            ok, frame = cap.read()
        completed = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not completed and job is not None:
            shutil.rmtree(job, ignore_errors=True)
    return {"ok": True, "method": method, "read_frames": total, "processed_frames": analyzed,
            "elapsed": round(perf_counter()-start, 3), "annotated_video": annotated_url, "results": results}


@app.post("/api/process_local")
def process_local(frame_stride: int = Form(3, ge=1, le=120), method: str = Form("hog"),
                  save_annotated: bool = Form(True)):
    check_method(method)
    UPLOADS.mkdir(exist_ok=True)
    configured = os.environ.get("ALPR_DEFAULT_VIDEO", "").strip()
    path = Path(configured).resolve() if configured else UPLOADS / "12.mp4"
    if not path.is_file():
        raise HTTPException(404, "Dat video mau tai uploads/12.mp4 hoac cau hinh ALPR_DEFAULT_VIDEO.")
    return process_video(path, frame_stride, method, save_annotated)


@app.post("/api/process")
def process_upload(file: UploadFile = File(...), frame_stride: int = Form(3, ge=1, le=120),
                   method: str = Form("hog"), save_annotated: bool = Form(True)):
    check_method(method)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(422, "Chi ho tro video MP4, AVI, MOV, MKV hoac WEBM.")
    UPLOADS.mkdir(exist_ok=True)
    path = UPLOADS / f"{uuid4().hex}{suffix}"
    try:
        size = 0
        with path.open("xb") as output:
            while chunk := file.file.read(1024**2):
                size += len(chunk)
                if size > VIDEO_LIMIT:
                    raise HTTPException(413, "Video vuot qua 250 MiB.")
                output.write(chunk)
        return process_video(path, frame_stride, method, save_annotated)
    finally:
        path.unlink(missing_ok=True)


app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
app.mount("/", StaticFiles(directory=BASE / "frontend", html=True), name="frontend")
