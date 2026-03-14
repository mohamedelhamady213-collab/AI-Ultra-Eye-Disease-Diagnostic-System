"""
app.py - FastAPI Server for AI Ultra Eye Disease Diagnostic System

Endpoints:
    GET  /                  - Dashboard page
    POST /api/predict       - Predict from uploaded image
    POST /api/predict-eyes  - Detect eyes in image, predict each
    POST /api/webcam-frame  - Process a single webcam frame
    POST /api/report        - Generate PDF report
    GET  /api/history       - Get scan history
    GET  /api/history/{id}  - Get single scan record
    GET  /api/classes       - Get disease class names
    GET  /api/status        - Server health check
"""

import os
import io
import uuid
import base64
import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from starlette.requests import Request

from predict import load_model, predict_image, predict_frame, compare_eyes
from utils import (
    detect_eyes,
    generate_heatmap_overlay,
    save_heatmap_image,
    generate_pdf_report,
    save_scan_record,
    create_scan_record,
    load_history,
    get_class_names,
    REPORTS_DIR,
    HISTORY_DIR,
)

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Ultra Eye Disease Diagnostic System",
    description="Professional AI-powered eye disease detection with Grad-CAM visualization",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/reports", StaticFiles(directory="reports"), name="reports")
app.mount("/scan_history", StaticFiles(directory="scan_history"), name="scan_history")
templates = Jinja2Templates(directory="templates")

# Load model on startup
@app.on_event("startup")
async def startup_event():
    load_model()
    print("AI Ultra Eye Diagnostic System is ready.")

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.get("/")
async def dashboard(request: Request):
    """Serve the main dashboard page."""
    return templates.TemplateResponse("index.html", {"request": request})

# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/status")
async def status():
    """Health check endpoint."""
    return {
        "status": "online",
        "system": "AI Ultra Eye Disease Diagnostic System",
        "version": "1.0.0",
        "timestamp": datetime.datetime.now().isoformat(),
    }


@app.get("/api/classes")
async def get_classes():
    """Return available disease classes."""
    return {"classes": get_class_names()}


@app.post("/api/predict")
async def predict_single(file: UploadFile = File(...)):
    """
    Predict disease from a single uploaded eye image.
    Returns prediction with confidence scores and Grad-CAM heatmap.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    result = predict_image(image, return_cam=True)

    # Encode heatmap overlay as base64
    overlay_b64 = None
    if result.get("overlay") is not None:
        _, buffer = cv2.imencode(".png", cv2.cvtColor(result["overlay"], cv2.COLOR_RGB2BGR))
        overlay_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "disease": result["disease"],
        "confidence": result["confidence"],
        "all_predictions": result["all_predictions"],
        "heatmap_overlay": overlay_b64,
    }


@app.post("/api/predict-eyes")
async def predict_eyes(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
):
    """
    Detect both eyes in an uploaded image and predict disease for each.
    Optionally generates a PDF report.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Detect and predict
    frame_result = predict_frame(image)

    response = {
        "left_eye": None,
        "right_eye": None,
        "comparison": None,
        "left_crop_b64": None,
        "right_crop_b64": None,
        "left_heatmap_b64": None,
        "right_heatmap_b64": None,
    }

    # Process left eye
    if frame_result["left_eye"]:
        left = frame_result["left_eye"]
        response["left_eye"] = {
            "disease": left["disease"],
            "confidence": left["confidence"],
            "all_predictions": left["all_predictions"],
        }
        if frame_result["left_crop"] is not None:
            _, buf = cv2.imencode(".png", frame_result["left_crop"])
            response["left_crop_b64"] = base64.b64encode(buf).decode("utf-8")
        if left.get("overlay") is not None:
            _, buf = cv2.imencode(".png", cv2.cvtColor(left["overlay"], cv2.COLOR_RGB2BGR))
            response["left_heatmap_b64"] = base64.b64encode(buf).decode("utf-8")

    # Process right eye
    if frame_result["right_eye"]:
        right = frame_result["right_eye"]
        response["right_eye"] = {
            "disease": right["disease"],
            "confidence": right["confidence"],
            "all_predictions": right["all_predictions"],
        }
        if frame_result["right_crop"] is not None:
            _, buf = cv2.imencode(".png", frame_result["right_crop"])
            response["right_crop_b64"] = base64.b64encode(buf).decode("utf-8")
        if right.get("overlay") is not None:
            _, buf = cv2.imencode(".png", cv2.cvtColor(right["overlay"], cv2.COLOR_RGB2BGR))
            response["right_heatmap_b64"] = base64.b64encode(buf).decode("utf-8")

    # Compare
    if frame_result["left_eye"] and frame_result["right_eye"]:
        response["comparison"] = compare_eyes(
            frame_result["left_eye"], frame_result["right_eye"]
        )

    return response


@app.post("/api/webcam-frame")
async def process_webcam_frame(file: UploadFile = File(...)):
    """Process a single webcam frame for real-time analysis."""
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid frame data")

    frame_result = predict_frame(frame)

    response = {"left_eye": None, "right_eye": None, "comparison": None}

    if frame_result["left_eye"]:
        left = frame_result["left_eye"]
        response["left_eye"] = {
            "disease": left["disease"],
            "confidence": left["confidence"],
            "all_predictions": left["all_predictions"],
        }
        if left.get("overlay") is not None:
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(left["overlay"], cv2.COLOR_RGB2BGR))
            response["left_eye"]["heatmap_b64"] = base64.b64encode(buf).decode("utf-8")

    if frame_result["right_eye"]:
        right = frame_result["right_eye"]
        response["right_eye"] = {
            "disease": right["disease"],
            "confidence": right["confidence"],
            "all_predictions": right["all_predictions"],
        }
        if right.get("overlay") is not None:
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(right["overlay"], cv2.COLOR_RGB2BGR))
            response["right_eye"]["heatmap_b64"] = base64.b64encode(buf).decode("utf-8")

    if frame_result["left_eye"] and frame_result["right_eye"]:
        response["comparison"] = compare_eyes(
            frame_result["left_eye"], frame_result["right_eye"]
        )

    return response


@app.post("/api/report")
async def generate_report(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
):
    """Generate a full PDF medical report from an uploaded image."""
    if not patient_id:
        patient_id = f"P-{uuid.uuid4().hex[:6].upper()}"

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    frame_result = predict_frame(image)

    left_result = frame_result["left_eye"] or {
        "disease": "Not Detected",
        "confidence": 0.0,
        "all_predictions": {},
    }
    right_result = frame_result["right_eye"] or {
        "disease": "Not Detected",
        "confidence": 0.0,
        "all_predictions": {},
    }

    # Save eye crops and heatmaps for the report
    scan_id = uuid.uuid4().hex[:8]
    left_img_path = None
    right_img_path = None
    left_heatmap_path = None
    right_heatmap_path = None

    if frame_result["left_crop"] is not None:
        left_img_path = str(HISTORY_DIR / f"{scan_id}_left.png")
        cv2.imwrite(left_img_path, frame_result["left_crop"])
        if left_result.get("overlay") is not None:
            left_heatmap_path = str(HISTORY_DIR / f"{scan_id}_left_heatmap.png")
            save_heatmap_image(left_result["overlay"], left_heatmap_path)

    if frame_result["right_crop"] is not None:
        right_img_path = str(HISTORY_DIR / f"{scan_id}_right.png")
        cv2.imwrite(right_img_path, frame_result["right_crop"])
        if right_result.get("overlay") is not None:
            right_heatmap_path = str(HISTORY_DIR / f"{scan_id}_right_heatmap.png")
            save_heatmap_image(right_result["overlay"], right_heatmap_path)

    # Generate PDF
    report_path = generate_pdf_report(
        patient_id=patient_id,
        left_result=left_result,
        right_result=right_result,
        left_img_path=left_img_path,
        right_img_path=right_img_path,
        left_heatmap_path=left_heatmap_path,
        right_heatmap_path=right_heatmap_path,
    )

    # Save to history
    record = create_scan_record(
        patient_id=patient_id,
        left_result={k: v for k, v in left_result.items() if k not in ("heatmap", "overlay")},
        right_result={k: v for k, v in right_result.items() if k not in ("heatmap", "overlay")},
        left_img_path=left_img_path or "",
        right_img_path=right_img_path or "",
        report_path=report_path,
    )
    save_scan_record(record)

    return {
        "report_path": report_path,
        "report_url": f"/{report_path}",
        "patient_id": patient_id,
        "scan_id": scan_id,
        "left_eye": {k: v for k, v in left_result.items() if k not in ("heatmap", "overlay")},
        "right_eye": {k: v for k, v in right_result.items() if k not in ("heatmap", "overlay")},
    }


@app.get("/api/history")
async def get_history():
    """Return scan history."""
    return {"history": load_history()}


@app.get("/api/history/{scan_id}")
async def get_scan(scan_id: str):
    """Return a single scan record by ID."""
    history = load_history()
    for record in history:
        if record.get("id") == scan_id:
            return record
    raise HTTPException(status_code=404, detail="Scan not found")


@app.get("/api/report/download/{filename}")
async def download_report(filename: str):
    """Download a generated PDF report."""
    filepath = REPORTS_DIR / filename
    if not filepath.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(
        str(filepath),
        media_type="application/pdf",
        filename=filename,
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
