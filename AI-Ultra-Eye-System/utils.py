"""
utils.py - Helper Functions for AI Ultra Eye Disease Diagnostic System

Contains:
- Image preprocessing and augmentation
- Eye detection using MediaPipe / OpenCV
- Grad-CAM heatmap generation
- PDF medical report generation
- Scan history management (JSON-based)
"""

import os
import json
import uuid
import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from fpdf import FPDF

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMG_SIZE = 224
CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Macular Degeneration",
    "Cataract",
]
REPORTS_DIR = Path("reports")
HISTORY_DIR = Path("scan_history")
HISTORY_FILE = HISTORY_DIR / "history.json"
MODEL_PATH = Path("model/eye_disease_model.pth")

REPORTS_DIR.mkdir(exist_ok=True)
HISTORY_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image(image: np.ndarray, size: int = IMG_SIZE) -> torch.Tensor:
    """Resize, normalize, and convert an image to a model-ready tensor."""
    img = cv2.resize(image, (size, size))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else img
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    return tensor


def load_image(path: str) -> np.ndarray:
    """Load an image from disk."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    return img

# ---------------------------------------------------------------------------
# Eye Detection
# ---------------------------------------------------------------------------

def detect_eyes_mediapipe(frame: np.ndarray):
    """
    Detect face and extract left/right eye regions using MediaPipe Face Mesh.
    Returns (left_eye_crop, right_eye_crop) or (None, None).
    """
    import mediapipe as mp

    mp_face_mesh = mp.solutions.face_mesh
    h, w = frame.shape[:2]

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return None, None

        landmarks = results.multi_face_landmarks[0].landmark

        # Left eye landmark indices (from user's perspective)
        left_eye_indices = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                           173, 157, 158, 159, 160, 161, 246]
        # Right eye landmark indices
        right_eye_indices = [362, 382, 381, 380, 374, 373, 390, 249,
                            263, 466, 388, 387, 386, 385, 384, 398]

        left_eye_crop = _crop_eye_region(frame, landmarks, left_eye_indices, w, h)
        right_eye_crop = _crop_eye_region(frame, landmarks, right_eye_indices, w, h)

        return left_eye_crop, right_eye_crop


def detect_eyes_cascade(frame: np.ndarray):
    """
    Fallback eye detection using Haar cascades.
    Returns (left_eye_crop, right_eye_crop) or (None, None).
    """
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_eye.xml"
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None, None

    x, y, fw, fh = faces[0]
    face_roi = frame[y : y + fh, x : x + fw]
    gray_face = gray[y : y + fh, x : x + fw]
    eyes = eye_cascade.detectMultiScale(gray_face, 1.1, 5)

    if len(eyes) < 2:
        return None, None

    eyes = sorted(eyes, key=lambda e: e[0])
    left_eye = _extract_eye(face_roi, eyes[0])
    right_eye = _extract_eye(face_roi, eyes[1])
    return left_eye, right_eye


def detect_eyes(frame: np.ndarray):
    """Detect eyes using MediaPipe, falling back to Haar cascades."""
    try:
        left, right = detect_eyes_mediapipe(frame)
        if left is not None and right is not None:
            return left, right
    except Exception:
        pass
    return detect_eyes_cascade(frame)


def _crop_eye_region(frame, landmarks, indices, w, h, padding=30):
    """Crop eye region from frame based on landmark indices with padding."""
    xs = [int(landmarks[i].x * w) for i in indices]
    ys = [int(landmarks[i].y * h) for i in indices]
    x1 = max(0, min(xs) - padding)
    y1 = max(0, min(ys) - padding)
    x2 = min(w, max(xs) + padding)
    y2 = min(h, max(ys) + padding)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def _extract_eye(face_roi, eye_rect, padding=10):
    """Extract eye crop from face ROI."""
    ex, ey, ew, eh = eye_rect
    h, w = face_roi.shape[:2]
    x1 = max(0, ex - padding)
    y1 = max(0, ey - padding)
    x2 = min(w, ex + ew + padding)
    y2 = min(h, ey + eh + padding)
    crop = face_roi[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop

# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

class GradCAM:
    """Generate Grad-CAM heatmaps for model interpretability."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None):
        """Generate Grad-CAM heatmap for a given input and class."""
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        target = output[0, class_idx]
        target.backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        if cam.max() != cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx


def generate_heatmap_overlay(
    original_img: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on the original image."""
    h, w = original_img.shape[:2]
    cam_resized = cv2.resize(cam, (w, h))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    if len(original_img.shape) == 2:
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_GRAY2RGB)
    else:
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_rgb, 1 - alpha, heatmap, alpha, 0)
    return overlay


def save_heatmap_image(overlay: np.ndarray, save_path: str):
    """Save a heatmap overlay image to disk."""
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0, dpi=150)
    plt.close()

# ---------------------------------------------------------------------------
# PDF Report Generation
# ---------------------------------------------------------------------------

class MedicalReportPDF(FPDF):
    """Professional medical report PDF generator."""

    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.set_text_color(0, 51, 102)
        self.cell(0, 10, "AI Ultra Eye Disease Diagnostic Report", ln=True, align="C")
        self.set_draw_color(0, 51, 102)
        self.line(10, 25, 200, 25)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(
            0,
            10,
            f"AI Ultra Eye Diagnostic System - Page {self.page_no()}/{{nb}}",
            align="C",
        )


def generate_pdf_report(
    patient_id: str,
    left_result: dict,
    right_result: dict,
    left_img_path: Optional[str] = None,
    right_img_path: Optional[str] = None,
    left_heatmap_path: Optional[str] = None,
    right_heatmap_path: Optional[str] = None,
) -> str:
    """
    Generate a professional PDF medical report.

    Parameters
    ----------
    patient_id : str
        Patient identifier.
    left_result : dict
        {"disease": str, "confidence": float, "all_predictions": dict}
    right_result : dict
        Same structure as left_result.
    left_img_path, right_img_path : str, optional
        Paths to original eye images.
    left_heatmap_path, right_heatmap_path : str, optional
        Paths to Grad-CAM heatmap images.

    Returns
    -------
    str
        Path to the generated PDF file.
    """
    pdf = MedicalReportPDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=20)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = str(uuid.uuid4())[:8].upper()

    # Patient Info
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 8, "Patient Information", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Patient ID: {patient_id}", ln=True)
    pdf.cell(0, 6, f"Report ID: {report_id}", ln=True)
    pdf.cell(0, 6, f"Date/Time: {now}", ln=True)
    pdf.ln(5)

    # Left Eye Results
    _add_eye_section(pdf, "Left Eye", left_result, left_img_path, left_heatmap_path)

    # Right Eye Results
    _add_eye_section(pdf, "Right Eye", right_result, right_img_path, right_heatmap_path)

    # Comparison
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 8, "Left / Right Eye Comparison", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    if left_result["disease"] == right_result["disease"]:
        pdf.cell(
            0,
            6,
            f"Both eyes: {left_result['disease']} "
            f"(L: {left_result['confidence']:.1f}%, R: {right_result['confidence']:.1f}%)",
            ln=True,
        )
    else:
        pdf.cell(0, 6, f"Left eye: {left_result['disease']} ({left_result['confidence']:.1f}%)", ln=True)
        pdf.cell(0, 6, f"Right eye: {right_result['disease']} ({right_result['confidence']:.1f}%)", ln=True)
    pdf.ln(5)

    # Recommendations
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 8, "Recommendations", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    recommendations = _get_recommendations(left_result["disease"], right_result["disease"])
    for rec in recommendations:
        pdf.cell(0, 6, f"  - {rec}", ln=True)
    pdf.ln(5)

    # Disclaimer
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(128, 128, 128)
    pdf.multi_cell(
        0,
        5,
        "Disclaimer: This report is generated by an AI system and is intended "
        "for screening purposes only. It does not constitute a medical diagnosis. "
        "Please consult a qualified ophthalmologist for definitive evaluation.",
    )

    filename = f"report_{patient_id}_{report_id}.pdf"
    filepath = str(REPORTS_DIR / filename)
    pdf.output(filepath)
    return filepath


def _add_eye_section(pdf, title, result, img_path, heatmap_path):
    """Add an eye diagnosis section to the PDF."""
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(0, 51, 102)
    pdf.cell(0, 8, title, ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 6, f"  Diagnosis: {result['disease']}", ln=True)
    pdf.cell(0, 6, f"  Confidence: {result['confidence']:.1f}%", ln=True)

    if "all_predictions" in result:
        pdf.set_font("Helvetica", "", 9)
        for disease, conf in result["all_predictions"].items():
            pdf.cell(0, 5, f"    {disease}: {conf:.1f}%", ln=True)
        pdf.set_font("Helvetica", "", 10)

    # Images side by side
    y_before = pdf.get_y()
    img_added = False
    if img_path and os.path.exists(img_path):
        try:
            pdf.image(img_path, x=15, y=y_before + 2, w=80)
            img_added = True
        except Exception:
            pass
    if heatmap_path and os.path.exists(heatmap_path):
        try:
            pdf.image(heatmap_path, x=110, y=y_before + 2, w=80)
            img_added = True
        except Exception:
            pass
    if img_added:
        pdf.ln(60)
    pdf.ln(5)


def _get_recommendations(left_disease: str, right_disease: str) -> list:
    """Generate recommendations based on detected diseases."""
    recs = []
    diseases = {left_disease, right_disease}

    if diseases == {"Normal"}:
        recs.append("Eyes appear healthy. Continue regular eye checkups annually.")
        return recs

    if "Diabetic Retinopathy" in diseases:
        recs.append("Diabetic retinopathy detected. Urgent referral to a retinal specialist recommended.")
        recs.append("Monitor blood sugar levels closely and maintain HbA1c < 7%.")
    if "Glaucoma" in diseases:
        recs.append("Glaucoma indicators detected. Intraocular pressure testing recommended.")
        recs.append("Schedule visual field testing and OCT scan with an ophthalmologist.")
    if "Macular Degeneration" in diseases:
        recs.append("Signs of macular degeneration detected. Anti-VEGF therapy evaluation recommended.")
        recs.append("Use Amsler grid for self-monitoring and report any changes immediately.")
    if "Cataract" in diseases:
        recs.append("Cataract detected. Surgical evaluation recommended if vision is impaired.")
        recs.append("Protect eyes from UV exposure with quality sunglasses.")

    recs.append("Follow up with a qualified ophthalmologist for comprehensive examination.")
    return recs

# ---------------------------------------------------------------------------
# Scan History Management
# ---------------------------------------------------------------------------

def load_history() -> list:
    """Load scan history from JSON file."""
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, "r") as f:
            return json.load(f)
    return []


def save_scan_record(record: dict):
    """Append a scan record to history."""
    history = load_history()
    history.append(record)
    with open(HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)


def create_scan_record(
    patient_id: str,
    left_result: dict,
    right_result: dict,
    left_img_path: str = "",
    right_img_path: str = "",
    report_path: str = "",
) -> dict:
    """Create a scan history record."""
    return {
        "id": str(uuid.uuid4())[:8],
        "patient_id": patient_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "left_eye": left_result,
        "right_eye": right_result,
        "left_image": left_img_path,
        "right_image": right_img_path,
        "report_path": report_path,
    }


def get_class_names() -> list:
    """Return the list of disease class names."""
    return CLASS_NAMES.copy()
