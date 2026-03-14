# AI Ultra Eye Disease Diagnostic System

A professional AI-powered eye disease diagnostic system that analyzes retinal and anterior eye images to detect multiple eye diseases simultaneously, with Grad-CAM visual explanations and PDF medical report generation.

## Features

- **Multi-Disease Detection**: Diabetic Retinopathy, Glaucoma, Macular Degeneration, Cataract, Normal Eye
- **Real-Time Webcam Scanning**: Live face/eye detection with instant AI predictions
- **Grad-CAM Heatmaps**: Visual explanations showing which regions influenced the AI decision
- **PDF Medical Reports**: Professional reports with patient ID, date, predictions, confidence scores, heatmaps, and recommendations
- **Left/Right Eye Comparison**: Automatic eye detection, cropping, and side-by-side comparison
- **Scan History**: Local storage of all scans with images, predictions, and downloadable reports
- **Image Upload**: Analyze any eye image offline
- **Fully Offline**: Works entirely offline after initial setup
- **Extensible**: Easily add new disease classes and retrain

## Project Structure

```
AI-Ultra-Eye-System/
├── app.py                # FastAPI server (main entry point)
├── train_model.py        # Local training pipeline
├── predict.py            # Prediction logic & webcam analysis
├── utils.py              # Helper functions (Grad-CAM, PDF, eye detection)
├── requirements.txt      # Python dependencies
├── dataset/              # Training images organized by class
│   ├── normal/
│   ├── diabetic_retinopathy/
│   ├── glaucoma/
│   ├── macular_degeneration/
│   ├── cataract/
│   └── other_diseases/
├── model/                # Trained model files
├── static/               # CSS, JavaScript
│   ├── style.css
│   └── app.js
├── templates/            # HTML templates
│   └── index.html
├── reports/              # Generated PDF reports
└── scan_history/         # Saved scan records
```

## File Descriptions

| File | Purpose |
|------|---------|
| `app.py` | FastAPI server with REST API endpoints for prediction, report generation, scan history, and serving the dashboard UI |
| `train_model.py` | Complete training pipeline: dataset loading, augmentation, model building (EfficientNet-B0 or ResNet-50), training loop, evaluation, and metric visualization |
| `predict.py` | Model loading, single-image prediction with Grad-CAM, webcam real-time analysis, left/right eye comparison |
| `utils.py` | Image preprocessing, MediaPipe/Haar cascade eye detection, Grad-CAM class, PDF report generation (FPDF), scan history management (JSON) |
| `static/style.css` | Dashboard styling with responsive design |
| `static/app.js` | Frontend JavaScript for image upload, webcam control, results display, history panel |
| `templates/index.html` | Dashboard HTML with tabs for upload, webcam, and history |

---

## Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install all dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Place your eye images in the `dataset/` folder organized by disease class:

```
dataset/
├── normal/              # Healthy eye images
├── diabetic_retinopathy/ # DR images
├── glaucoma/            # Glaucoma images
├── macular_degeneration/ # AMD images
├── cataract/            # Cataract images
└── other_diseases/      # (optional) Additional classes
```

**Recommended datasets:**
- [ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) (5,000 images)
- [EyePACS / APTOS](https://www.kaggle.com/c/aptos2019-blindness-detection) (88,000+ DR images)
- [RIM-ONE](http://medimrg.webs.ull.es/) (Glaucoma)
- [ACRIMA](https://figshare.com/articles/dataset/CNNs_for_Automatic_Glaucoma_Assessment/7613135) (Glaucoma)
- [iChallenge-AMD](https://refuge.grand-challenge.org/) (AMD)

You can combine multiple datasets to reach 150-200k images for best accuracy.

### 3. Train the Model

```bash
# Default training with EfficientNet-B0
python train_model.py --data_dir dataset --epochs 30 --batch_size 32

# Use ResNet-50 backbone
python train_model.py --data_dir dataset --epochs 50 --model resnet50 --batch_size 16

# Full options
python train_model.py \
    --data_dir dataset \
    --epochs 50 \
    --batch_size 32 \
    --lr 0.0001 \
    --model efficientnet_b0 \
    --workers 4
```

**Training output saved to `model/`:**
- `eye_disease_model.pth` — Trained model weights
- `training_config.json` — Training configuration
- `training_history.png` — Loss/accuracy curves
- `confusion_matrix.png` — Test set confusion matrix
- `classification_report.txt` — Per-class precision/recall/F1

### 4. Run the Server

```bash
# Start FastAPI server
python app.py

# Or with uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open your browser to **http://localhost:8000** to access the dashboard.

### 5. Use the Dashboard

- **Image Upload Tab**: Upload an eye/face image for analysis. The system detects both eyes, runs predictions, and shows Grad-CAM heatmaps.
- **Webcam Tab**: Start your webcam for real-time eye scanning. Capture frames or enable continuous analysis.
- **History Tab**: View all past scans with downloadable PDF reports.
- **PDF Reports**: Click "Generate PDF Report" to create a professional medical report.

---

## AI Model Architecture

### Backbone Options

| Model | Parameters | Input Size | Notes |
|-------|-----------|------------|-------|
| EfficientNet-B0 | 5.3M | 224x224 | Default. Fast, accurate, memory-efficient |
| ResNet-50 | 25.6M | 224x224 | Alternative. Well-studied, robust |

### Training Pipeline

1. **Data Loading**: Images loaded from class-organized folders
2. **Augmentation**: Random flip, rotation (20°), color jitter, affine transforms, Gaussian blur
3. **Normalization**: ImageNet mean/std normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
4. **Split**: 70% train, 15% validation, 15% test
5. **Loss**: CrossEntropyLoss (categorical crossentropy equivalent in PyTorch)
6. **Optimizer**: Adam (lr=1e-4) with ReduceLROnPlateau scheduler
7. **Transfer Learning**: ImageNet pretrained weights, fine-tuned on eye data
8. **Best Model**: Saved based on best validation accuracy

### Grad-CAM Heatmap Generation

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the image regions most important for the model's prediction:

1. Forward pass through the model
2. Compute gradients of the target class score with respect to the last convolutional layer
3. Global average pool the gradients to get channel importance weights
4. Compute weighted sum of feature maps
5. Apply ReLU and normalize to [0, 1]
6. Resize and overlay on original image with color map

---

## Real-Time Webcam Analysis

1. **Face Detection**: MediaPipe Face Mesh detects facial landmarks (468 points)
2. **Eye Extraction**: Left eye (landmarks 33, 133, etc.) and right eye (landmarks 362, 263, etc.) are cropped with padding
3. **Fallback**: If MediaPipe fails, Haar cascade classifiers are used
4. **Prediction**: Each eye crop is preprocessed and fed through the model
5. **Overlay**: Grad-CAM heatmap is generated and overlaid on the eye image
6. **Comparison**: Left vs. right eye predictions are compared for asymmetry detection

---

## PDF Medical Report

Each report includes:
- Patient ID and Report ID
- Date and timestamp
- Left eye: diagnosis, confidence, prediction breakdown, eye image, Grad-CAM heatmap
- Right eye: same
- Left/right comparison summary
- Clinical recommendations based on detected conditions
- Disclaimer noting AI screening purpose

Reports are saved to `reports/` and downloadable from the dashboard.

---

## Adding New Disease Classes

### Step 1: Add Images

Create a new folder in `dataset/` with images:

```bash
mkdir dataset/my_new_disease
# Add images (JPG, PNG, etc.) to this folder
```

### Step 2: Retrain

```bash
python train_model.py --data_dir dataset --epochs 30
```

The system automatically discovers classes from folder names. No code changes needed.

### Step 3: Restart Server

```bash
python app.py
```

The model loads the new class names automatically from the saved checkpoint.

---

## Retraining Locally Offline

After adding new images or new disease classes:

```bash
# Full retrain
python train_model.py --data_dir dataset --epochs 50 --batch_size 32

# Fine-tune with lower learning rate (recommended for small additions)
python train_model.py --data_dir dataset --epochs 20 --lr 0.00005
```

All training runs completely offline. No internet connection required after initial dependency installation.

---

## Scan History Management

- Stored in `scan_history/history.json`
- Each record contains: patient ID, timestamp, left/right predictions, image paths, report path
- Accessible via dashboard History tab or API (`GET /api/history`)
- Fully offline — no cloud storage

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Dashboard page |
| `GET` | `/api/status` | Health check |
| `GET` | `/api/classes` | List disease classes |
| `POST` | `/api/predict` | Predict single eye image |
| `POST` | `/api/predict-eyes` | Detect eyes + predict both |
| `POST` | `/api/webcam-frame` | Process webcam frame |
| `POST` | `/api/report` | Generate PDF report |
| `GET` | `/api/history` | Get scan history |
| `GET` | `/api/history/{id}` | Get single scan record |
| `GET` | `/api/report/download/{file}` | Download PDF report |

---

## Offline Operation

After initial setup, the entire system works offline:
- **Model inference**: Runs locally on CPU or GPU
- **Eye detection**: MediaPipe and OpenCV run locally
- **PDF generation**: FPDF generates reports locally
- **Storage**: JSON-based history, local file system
- **Frontend**: Served by FastAPI, no CDN dependencies

---

## GitHub Setup

```bash
# Initialize (already done)
git init
git add .
git commit -m "Initial commit: AI Ultra Eye Disease Diagnostic System"

# Create repo on GitHub, then:
git remote add origin https://github.com/YOUR_USERNAME/AI-Ultra-Eye-System.git
git branch -M main
git push -u origin main
```

**Note:** The trained model file (`model/eye_disease_model.pth`) may be too large for GitHub. Use [Git LFS](https://git-lfs.github.com/) or add it to `.gitignore` and include training instructions in the README.

```bash
# If using Git LFS
git lfs install
git lfs track "*.pth"
git add .gitattributes
```

---

## Requirements

- Python 3.9+
- PyTorch 2.0+
- See `requirements.txt` for full list

### Hardware

- **CPU**: Works on any modern CPU (inference ~0.5s per image)
- **GPU (optional)**: NVIDIA GPU with CUDA for faster training
- **RAM**: 8GB minimum, 16GB recommended for training
- **Storage**: Depends on dataset size (1-50GB typical)
