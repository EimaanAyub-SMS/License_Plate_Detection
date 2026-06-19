import torch
# Monkey‑patch torch.load for custom checkpoints
_original_torch_load = torch.load
def _torch_load_allow_all(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _torch_load_allow_all

from ultralytics import YOLO
import numpy as np
import cv2
import config
from logger_config import logger

import threading

class Detector:
    def __init__(self, plate_model_path: str, conf_thresh: float = 0.2):
        # Load models from config paths
        self.coco_model = YOLO(config.COCO_MODEL_PATH)
        self.plate_model = YOLO(plate_model_path)
        
        self.conf_thresh = conf_thresh
        # COCO classes for vehicles: 2 (car), 3 (motorcycle), 5 (bus), 7 (truck)
        self.vehicle_classes = [2, 3, 5, 7]
        self.plate_crop_padding = 0.12 # 12% expansion on each side
        
        # Lock to prevent PyTorch/MKL thread thrashing when multiple cars are processed concurrently
        self.yolo_lock = threading.Lock()

    def expand_bbox(self, x1, y1, x2, y2, frame_w, frame_h):
        """Expand bounding box by padding to ensure edge characters aren't clipped."""
        w, h = x2 - x1, y2 - y1
        x1 = max(0, int(x1 - w * self.plate_crop_padding))
        y1 = max(0, int(y1 - h * self.plate_crop_padding))
        x2 = min(frame_w, int(x2 + w * self.plate_crop_padding))
        y2 = min(frame_h, int(y2 + h * self.plate_crop_padding))
        return x1, y1, x2, y2

    def track_vehicles(self, frame: np.ndarray, imgsz: int = 480, roi_zone=None, conf_thresh=None):
        """
        Track vehicles with high efficiency. 
        imgsz=480 is a sweet spot for CPU-based YOLO tracking.
        """
        conf = conf_thresh if conf_thresh is not None else self.conf_thresh
        h, w = frame.shape[:2]
        
        # 1. Calculate ROI Bounding Box for Cropping
        zone = roi_zone if roi_zone else config.ROI_ZONE
        roi_pts = np.array([[int(px * w), int(py * h)] for px, py in zone], np.int32)
        rx, ry, rw, rh = cv2.boundingRect(roi_pts)
        
        # 2. Crop to ROI (Add small buffer)
        pad = 10 # Reduced padding
        cx1, cy1 = max(0, rx - pad), max(0, ry - pad)
        cx2, cy2 = min(w, rx + rw + pad), min(h, ry + rh + pad)
        
        roi_crop = frame[cy1:cy2, cx1:cx2]
        if roi_crop.size == 0: return []

        # 3. Track on the small crop
        # CRITICAL: We resize to a fixed size to prevent BoTSORT/OpenCV Assertion errors 
        # when the ROI crop size changes due to rounding or stream jitter.
        track_input_size = 640
        tracking_img = cv2.resize(roi_crop, (track_input_size, track_input_size))
        
        results = self.coco_model.track(
            tracking_img, 
            persist=True, 
            classes=self.vehicle_classes,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
            tracker="custom_tracker.yaml",
            max_det=20
        )
        
        # 4. Parse and Offset coordinates
        detections = []
        res = results[0]
        if res.boxes is not None:
            # Scale back from track_input_size to original roi_crop size
            sh, sw = roi_crop.shape[:2]
            scale_x = sw / track_input_size
            scale_y = sh / track_input_size
            
            for box in res.boxes:
                # Get local coordinates on the resized tracking image
                lx1, ly1, lx2, ly2 = box.xyxy[0].tolist()
                box_conf = float(box.conf[0])  # LOGIC-05: renamed to avoid shadowing conf_thresh
                
                # Scale back to roi_crop coordinates
                rx1, ry1, rx2, ry2 = lx1 * scale_x, ly1 * scale_y, lx2 * scale_x, ly2 * scale_y
                
                # Global coordinates
                gx1, gy1, gx2, gy2 = rx1 + cx1, ry1 + cy1, rx2 + cx1, ry2 + cy1
                
                # 5. Strict Point-in-Polygon Filter
                # Check if either the bottom-center (tire contact) or body center is inside the polygon.
                # This is highly robust for boundary cases and motorcycles.
                base_x, base_y = (gx1 + gx2) / 2, gy2
                center_x, center_y = (gx1 + gx2) / 2, (gy1 + gy2) / 2
                
                is_inside = (cv2.pointPolygonTest(roi_pts, (base_x, base_y), False) >= 0 or
                             cv2.pointPolygonTest(roi_pts, (center_x, center_y), False) >= 0)
                
                if is_inside:
                    # Get track ID and class ID
                    track_id = -1
                    if hasattr(box, "id") and box.id is not None:
                        track_id = int(box.id[0])
                    
                    class_id = int(box.cls[0]) if hasattr(box, "cls") and box.cls is not None else 2
                    
                    detections.append({
                        "bbox": [gx1, gy1, gx2, gy2],
                        "conf": box_conf,
                        "track_id": track_id,
                        "class_id": class_id
                    })
                
        return detections

    def detect_plates(self, frame: np.ndarray, imgsz: int = 640, conf: float = None):
        """Detect license plates."""
        target_conf = conf if conf is not None else self.conf_thresh
        with self.yolo_lock:
            results = self.plate_model.predict(
                frame, 
                conf=target_conf,
                imgsz=imgsz,
                verbose=False
            )
        return results[0]
