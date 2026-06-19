# 🚗 ANPR — Automatic Number Plate Recognition System

A production-grade, multi-camera ANPR surveillance system built on YOLOv8 + PaddleOCR, exposing a FastAPI REST interface and real-time MJPEG web dashboard.

---

## What It Does

| Feature | Detail |
|---|---|
| Vehicle detection | YOLOv8n COCO model — cars, bikes, buses, trucks |
| Plate detection | Custom YOLOv8 model (`combinedlicensebest.pt`) |
| OCR | PaddleOCR (English, CPU-optimised) with Pakistani plate post-processing |
| Multi-camera | Up to N RTSP streams, each with independent ROI, state, and tracking |
| Active Learning | Borderline detections auto-queued for human review and fine-tune dataset |
| Alerts | Telegram push notification on blacklisted vehicles |
| Dashboard | Live MJPEG stream with overlay, detection sidebar, ROI config UI |

---

## Input / Output

### Realtime stream (primary mode)
- **Input:** RTSP URLs configured in `.env`
- **Output:** Annotated MJPEG stream at `GET /stream/{camera_id}`

### REST API (single image)
```
POST /api/anpr/detect
Content-Type: application/json

{ "image": "<base64-encoded JPEG/PNG>" }
```

**Response:**
```json
{
  "plate": "ABC-1234",
  "confidence": 0.91,
  "bbox": [120, 45, 310, 95],
  "valid": true,
  "processed_image_url": "/api/image?path=detections_crops/ABC-1234_1715123456.jpg"
}
```
On no detection:
```json
{ "plate": null, "confidence": 0.0, "bbox": null, "valid": false }
```

### Bulk Test Upload
```
POST /api/test/bulk
Content-Type: multipart/form-data
files: [image1.jpg, image2.jpg, ...]
```

---

## JSON Schema — Detection Event (Database)

```json
{
  "id": 42,
  "timestamp": "2025-05-13 10:30:00",
  "plate_text": "LEE5852",
  "confidence": 0.87,
  "crop_path": "detections_crops/LEE5852_1715123456.jpg",
  "camera_id": "Camera_1",
  "vehicle_id": 7
}
```

---

## Installation

### Prerequisites
- Python 3.10+
- NVIDIA GPU (optional — CPU-only is fully supported)
- FFmpeg on PATH (for RTSP via VidGear)

### Steps

```bash
# 1. Clone and enter directory
cd License_Plate_Detection

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
# Edit .env with your RTSP URLs, model paths, Telegram credentials

# 5. Place model files
#    - model/combinedlicensebest.pt  (custom plate model)
#    - yolov8n.pt                    (downloaded automatically by ultralytics)

# 6. Run
python main.py
# Dashboard → http://localhost:8000
# API docs  → http://localhost:8000/docs
```

### Docker

```bash
docker-compose up --build
```

---

## Environment Variables

See `.env.example` for the full list. Key variables:

| Variable | Required | Default | Description |
|---|---|---|---|
| `RTSP_URL_1` | ✅ | — | Camera 1 substream RTSP URL |
| `RTSP_URL_2` | ❌ | — | Camera 2 substream RTSP URL |
| `RTSP_URL_2_MAIN` | ❌ | — | Camera 2 high-res mainstream URL |
| `PLATE_MODEL_PATH` | ✅ | `model/combinedlicensebest.pt` | YOLOv8 plate detection model |
| `COCO_MODEL_PATH` | ❌ | `yolov8n.pt` | YOLOv8 vehicle detection model |
| `DB_PATH` | ❌ | `anpr_database.db` | SQLite database path |
| `TELEGRAM_TOKEN` | ❌ | — | Telegram Bot API token |
| `TELEGRAM_CHAT_ID` | ❌ | — | Telegram chat/group ID |
| `DEBUG_MODE` | ❌ | `False` | Enable verbose OCR logging |
| `LOG_FILE` | ❌ | `app.log` | Log file path |

---

## Testing Locally

```bash
# Single image via API
curl -X POST http://localhost:8000/api/anpr/detect \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64 string>"}'

# Upload via browser
# → http://localhost:8000/test

# Health check
curl http://localhost:8000/health
```

---

## Known Limitations

- OCR accuracy drops on plates at **>45° horizontal angle**
- Plates smaller than ~**40×15 px** in the frame are unreliably detected
- Only Pakistani plate formats (`AB1234`, `ABC1234`, `LE121234`) are validated — other regions will be rejected
- CPU-only inference: expect ~3–5 FPS effective detection throughput per camera on a mid-range CPU
- `RTSP_URL_2_MAIN` mainstream capture is only exposed through the Camera_2 UI button

---

## Architecture Overview

```
RTSP Streams
    ↓ (Camera threads, VidGear)
update_frame()
    ↓
input_queue (maxsize=1, latest-frame strategy)
    ↓
detection_worker (Thread)
  → track_vehicles() [YOLOv8 COCO]
  → detect_plates()  [YOLOv8 custom]
  → ROI polygon check
    ↓
ocr_queue (maxsize=20)
    ↓
ocr_worker x2 (Threads)
  → read_plate() [PaddleOCR + post-processing]
  → cluster_reads() [fuzzy stabilization]
    ↓
handle_stabilized_plate() [asyncio]
  → DB log → Telegram alert → Video clip
    ↓
StreamRenderer (Thread) → MJPEG → Browser
```
