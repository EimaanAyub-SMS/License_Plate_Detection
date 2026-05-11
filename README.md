# Deep-Surveillance ANPR System

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![YOLOv8](https://img.shields.io/badge/Object%20Detection-YOLOv8-red)](https://github.com/ultralytics/ultralytics)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR-orange)](https://github.com/PaddlePaddle/PaddleOCR)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)](https://fastapi.tiangolo.com/)

A production-grade Automatic Number Plate Recognition (ANPR) system designed for real-time surveillance, featuring multi-camera support, active learning pipelines, and high-performance tracking.

## 🚀 Key Features

- **Multi-Camera RTSP Streaming**: Connect and process multiple high-definition camera feeds concurrently.
- **YOLOv8 Detection & Tracking**: Real-time vehicle detection and robust BoTSORT/ByteTrack tracking.
- **High-Accuracy OCR**: Powered by PaddleOCR for reliable character extraction in diverse lighting conditions.
- **Intelligent ROI Filtering**: Customizable Region of Interest (ROI) with strict "Plate-in-Polygon" validation to eliminate false positives.
- **Active Learning Pipeline**: Automatically flags borderline detections for human review to continuously improve model accuracy.
- **Real-time Web Dashboard**: Interactive FastAPI-based dashboard for live monitoring and system configuration.
- **Database Integration**: Full event logging with SQLite/PostgreSQL support, including plate crops and timestamps.
- **Telegram Alerts**: Instant notifications for blacklisted vehicles or security events.

## 🛠 Tech Stack

- **Core**: Python 3.11+
- **AI/ML**: Ultralytics (YOLOv8), PaddlePaddle, PaddleOCR
- **Backend**: FastAPI, Uvicorn
- **Computer Vision**: OpenCV, VidGear
- **Database**: SQL-Alchemy, Aiosqlite
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript (WebSockets for real-time updates)

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/EimaanAyub-SMS/License_Plate_Detection.git
   cd License_Plate_Detection
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Setup**:
   Create a `.env` file in the root directory and configure your RTSP streams and paths:
   ```env
   RTSP_URL=rtsp://your_camera_stream
   PLATE_MODEL_PATH=model/best.pt
   DB_PATH=anpr_database.db
   ```

## 🚦 Usage

Start the main application:
```bash
python main.py
```
The dashboard will be available at `http://localhost:8000`.

## 📂 Project Structure

- `main.py`: Application entry point and API routes.
- `detector.py`: YOLOv8 vehicle and plate detection logic.
- `ocr.py`: PaddleOCR integration and plate text extraction.
- `camera.py`: Robust RTSP frame acquisition.
- `database.py`: Async database operations and event logging.
- `utils.py`: High-performance drawing utilities and geometry filters.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---
Developed by [Eimaan Ayub](https://github.com/EimaanAyub-SMS)
