# 🚗 RoadVision AI — Road Recognition for Autonomous Vehicles
## Polygon Segmentation System | End-to-End Project

---

## 🗂️ Project Structure

```
road-segmentation/
├── backend/
│   ├── train.py          # U-Net training + synthetic dataset generator
│   ├── server.py         # Flask REST API server
│   ├── models/           # Saved model weights (.pth)
│   ├── data/             # Generated dataset (images + masks + annotations.json)
│   ├── results/          # Training curves + sample predictions
│   └── static/
│       ├── index.html    # Frontend dashboard
│       └── app.js        # JavaScript application logic
└── requirements.txt
```

---

## 🏗️ Architecture

### Dataset
- **Synthetic Road Scene Generator** creates 400+ realistic road images
- **COCO-style polygon annotations** (JSON) for each class
- **6 semantic classes**: sky, road, sidewalk, vegetation, vehicle, lane_marking
- Augmentation: horizontal flip, brightness jitter

### Model: U-Net
```
Input (3×256×256)
  → Encoder: [64 → 128 → 256 → 512] with MaxPool
  → Bottleneck: 1024 channels
  → Decoder: ConvTranspose2d + skip connections
  → Output: (6×H×W) class logits
```

### Loss Function
- **Combined**: CrossEntropy + Dice Loss (1:1 ratio)
- Optimizer: AdamW + Cosine Annealing LR scheduler

### Inference API
- `POST /api/segment`       → multipart image upload → JSON with masks + polygons
- `POST /api/segment/base64` → base64 image → JSON
- `GET  /api/demo`          → generate + segment synthetic scene
- `GET  /api/status`        → model health check
- `GET  /api/classes`       → class definitions + colors

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (generates dataset automatically)
```bash
cd backend
python train.py
```
This will:
- Generate 400 synthetic road images with polygon annotations
- Train U-Net for 30 epochs (~5–15 min on CPU, ~1–3 min on GPU)
- Save model to `models/road_segmentation_unet.pth`
- Save training curves to `results/training_curves.png`
- Save sample predictions to `results/sample_predictions.png`

### 3. Start the API server
```bash
cd backend
python server.py
```

### 4. Open the dashboard
Navigate to `http://localhost:5000` in your browser.

---

## 🎯 Features

| Feature | Description |
|--------|-------------|
| **U-Net Segmentation** | Encoder-decoder with skip connections |
| **6 Semantic Classes** | road, lane_marking, sidewalk, vehicle, vegetation, sky |
| **Polygon Extraction** | OpenCV contour → simplified polygon per class |
| **COCO Annotations** | Full JSON dataset with bbox + segmentation |
| **REST API** | Flask server with multipart & base64 endpoints |
| **Interactive Dashboard** | 4-view display: overlay, original, mask, polygon SVG |
| **Live Coverage Stats** | Per-class pixel coverage with animated bars |
| **Polygon Registry** | Hover-to-highlight SVG polygon overlays |
| **Export** | Download segmentation mask as PNG |
| **Demo Mode** | One-click synthetic scene generation + inference |

---

## 📊 Class Color Map

| Class | Color | RGB |
|-------|-------|-----|
| Sky | 🔵 Steel Blue | (70, 130, 180) |
| Road | 🟣 Purple | (128, 64, 128) |
| Sidewalk | 🩷 Pink | (244, 35, 232) |
| Vegetation | 🟢 Olive | (107, 142, 35) |
| Vehicle | 🔵 Dark Blue | (0, 0, 142) |
| Lane Marking | 🟡 Yellow | (220, 220, 0) |

---

## 🔌 API Reference

### POST /api/segment
```bash
curl -X POST http://localhost:5000/api/segment \
  -F "image=@road_photo.jpg"
```

Response:
```json
{
  "success": true,
  "inference_ms": 45.2,
  "image_size": [512, 256],
  "classes": {
    "road": {
      "class_id": 1,
      "color": [128, 64, 128],
      "polygons": [{"points": [[x,y],...], "area": 12400.0}],
      "pixel_count": 32000,
      "coverage_pct": 48.8
    },
    ...
  },
  "overlay_image": "<base64>",
  "mask_image": "<base64>",
  "original_image": "<base64>"
}
```

---

## 🧠 Training Details

| Parameter | Value |
|-----------|-------|
| Image size | 256×256 |
| Batch size | 8 |
| Epochs | 30 |
| LR | 1e-3 (cosine decay) |
| Optimizer | AdamW |
| Loss | Dice + CrossEntropy |
| Train/Val split | 80/20 |

---

## 🚀 Extending to Real Datasets

Replace the synthetic generator with any of these real datasets:
- **Cityscapes** (https://www.cityscapes-dataset.com)
- **KITTI** (http://www.cvlibs.net/datasets/kitti)
- **BDD100K** (https://bdd-data.berkeley.edu)
- **CamVid** (http://mi.eng.cam.ac.uk/research/projects/VideoRec/CamVid)

Update `CONFIG["num_classes"]` and `CLASS_COLORS` accordingly.
