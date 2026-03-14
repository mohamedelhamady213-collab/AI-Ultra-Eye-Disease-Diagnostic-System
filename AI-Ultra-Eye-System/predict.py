"""
predict.py - Real-Time Prediction and Webcam Analysis

Contains:
- Model loading and inference
- Single-image prediction with Grad-CAM
- Webcam real-time analysis with eye detection
- Left/right eye comparison
"""

import os
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from utils import (
    IMG_SIZE,
    CLASS_NAMES,
    MODEL_PATH,
    GradCAM,
    detect_eyes,
    generate_heatmap_overlay,
    save_heatmap_image,
    preprocess_image,
)
from train_model import build_model, get_target_layer

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

_model = None
_device = None
_class_names = CLASS_NAMES
_backbone = "efficientnet_b0"
_grad_cam = None


def load_model(model_path: str = None, device: str = None):
    """
    Load the trained model from disk.

    Parameters
    ----------
    model_path : str, optional
        Path to the saved model checkpoint.
    device : str, optional
        Device to use ('cuda' or 'cpu').

    Returns
    -------
    tuple
        (model, device, class_names)
    """
    global _model, _device, _class_names, _backbone, _grad_cam

    if model_path is None:
        model_path = str(MODEL_PATH)

    if device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        _device = torch.device(device)

    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Using demo mode with random predictions.")
        _model = None
        return None, _device, _class_names

    checkpoint = torch.load(model_path, map_location=_device, weights_only=False)

    _class_names = checkpoint.get("class_names", CLASS_NAMES)
    _backbone = checkpoint.get("backbone", "efficientnet_b0")
    num_classes = checkpoint.get("num_classes", len(_class_names))

    _model = build_model(num_classes, backbone=_backbone, pretrained=False)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model = _model.to(_device)
    _model.eval()

    # Initialize Grad-CAM
    target_layer = get_target_layer(_model, _backbone)
    _grad_cam = GradCAM(_model, target_layer)

    print(f"Model loaded: {_backbone} with {num_classes} classes")
    print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A')}")
    return _model, _device, _class_names


def get_display_class_names():
    """Return display-friendly class names."""
    return [n.replace("_", " ").title() for n in _class_names]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def _get_transform():
    """Get the inference transform."""
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def predict_image(image: np.ndarray, return_cam: bool = True) -> dict:
    """
    Run prediction on a single eye image.

    Parameters
    ----------
    image : np.ndarray
        BGR image of an eye.
    return_cam : bool
        Whether to generate Grad-CAM heatmap.

    Returns
    -------
    dict
        {
            "disease": str,
            "confidence": float,
            "all_predictions": {class_name: confidence, ...},
            "heatmap": np.ndarray or None,
            "overlay": np.ndarray or None,
        }
    """
    display_names = get_display_class_names()

    if _model is None:
        # Demo mode: generate plausible random predictions
        probs = np.random.dirichlet(np.ones(len(display_names)))
        idx = int(np.argmax(probs))
        return {
            "disease": display_names[idx],
            "confidence": float(probs[idx] * 100),
            "all_predictions": {
                name: float(p * 100) for name, p in zip(display_names, probs)
            },
            "heatmap": None,
            "overlay": None,
        }

    # Preprocess
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = _get_transform()
    input_tensor = transform(rgb).unsqueeze(0).to(_device)

    # Prediction
    with torch.no_grad():
        output = _model(input_tensor)
        probabilities = F.softmax(output, dim=1)[0]

    probs = probabilities.cpu().numpy()
    idx = int(np.argmax(probs))

    result = {
        "disease": display_names[idx],
        "confidence": float(probs[idx] * 100),
        "all_predictions": {
            name: float(p * 100) for name, p in zip(display_names, probs)
        },
        "heatmap": None,
        "overlay": None,
    }

    # Grad-CAM
    if return_cam and _grad_cam is not None:
        cam_input = transform(rgb).unsqueeze(0).to(_device)
        cam_input.requires_grad = True
        cam, _ = _grad_cam.generate(cam_input, class_idx=idx)
        overlay = generate_heatmap_overlay(image, cam)
        result["heatmap"] = cam
        result["overlay"] = overlay

    return result


def predict_frame(frame: np.ndarray) -> dict:
    """
    Detect eyes in a frame and run prediction on each.

    Parameters
    ----------
    frame : np.ndarray
        BGR camera frame.

    Returns
    -------
    dict
        {
            "left_eye": prediction_dict or None,
            "right_eye": prediction_dict or None,
            "left_crop": np.ndarray or None,
            "right_crop": np.ndarray or None,
        }
    """
    left_crop, right_crop = detect_eyes(frame)

    result = {
        "left_eye": None,
        "right_eye": None,
        "left_crop": left_crop,
        "right_crop": right_crop,
    }

    if left_crop is not None and left_crop.size > 0:
        result["left_eye"] = predict_image(left_crop)

    if right_crop is not None and right_crop.size > 0:
        result["right_eye"] = predict_image(right_crop)

    return result


def compare_eyes(left_result: dict, right_result: dict) -> dict:
    """
    Compare left and right eye predictions.

    Returns
    -------
    dict
        Comparison summary with match status and details.
    """
    if left_result is None or right_result is None:
        return {"status": "incomplete", "message": "Could not detect both eyes."}

    same_disease = left_result["disease"] == right_result["disease"]
    conf_diff = abs(left_result["confidence"] - right_result["confidence"])

    comparison = {
        "status": "match" if same_disease else "mismatch",
        "left_disease": left_result["disease"],
        "left_confidence": left_result["confidence"],
        "right_disease": right_result["disease"],
        "right_confidence": right_result["confidence"],
        "confidence_difference": conf_diff,
        "message": "",
    }

    if same_disease:
        comparison["message"] = (
            f"Both eyes show {left_result['disease']} "
            f"(L: {left_result['confidence']:.1f}%, R: {right_result['confidence']:.1f}%)"
        )
    else:
        comparison["message"] = (
            f"Different conditions detected - "
            f"Left: {left_result['disease']} ({left_result['confidence']:.1f}%), "
            f"Right: {right_result['disease']} ({right_result['confidence']:.1f}%)"
        )

    return comparison


# ---------------------------------------------------------------------------
# Webcam Real-Time Analysis (standalone mode)
# ---------------------------------------------------------------------------
def run_webcam_analysis():
    """Run real-time webcam analysis with eye detection and prediction overlay."""
    load_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    print("Webcam analysis started. Press 'q' to quit, 's' to save snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = predict_frame(frame)
        display = frame.copy()

        # Overlay results
        y_offset = 30
        if result["left_eye"]:
            text = f"Left Eye: {result['left_eye']['disease']} ({result['left_eye']['confidence']:.1f}%)"
            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            y_offset += 30

        if result["right_eye"]:
            text = f"Right Eye: {result['right_eye']['disease']} ({result['right_eye']['confidence']:.1f}%)"
            cv2.putText(display, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("AI Ultra Eye Diagnostic", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            snapshot_path = f"scan_history/snapshot_{cv2.getTickCount()}.png"
            cv2.imwrite(snapshot_path, frame)
            print(f"Snapshot saved: {snapshot_path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_analysis()
