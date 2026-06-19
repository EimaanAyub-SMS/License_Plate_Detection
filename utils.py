import cv2
import csv
import datetime
import re
import numpy as np

# ---------- Helper Functions ----------

def clean_text(text: str) -> str:
    """Upper‑case and keep only alphanumeric characters."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())

def get_sharpness_score(image: np.ndarray) -> float:
    """Calculate the Laplacian variance to score image sharpness."""
    if image is None or image.size == 0: return 0.0
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    except:
        return 0.0

def parse_boxes(results):
    """Safe parsing of YOLOv8 tracking results.
    Returns a list of dicts with keys:
        'bbox' -> [x1, y1, x2, y2]
        'conf' -> confidence float
        'track_id' -> int (or -1 if missing)
    """
    detections = []
    if not results or not hasattr(results, "boxes"):
        return detections
        
    for box in results.boxes:
        # box.xyxy is a tensor of shape (1,4)
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        # ByteTrack may provide an ID tensor; handle missing or None safely
        if hasattr(box, "id") and box.id is not None:
            try:
                track_id = int(box.id[0])
            except Exception:
                track_id = -1
        else:
            track_id = -1
        detections.append({"bbox": [x1, y1, x2, y2], "conf": conf, "track_id": track_id})
    return detections

def draw_bbox(frame, bbox, track_id, plate_text, owner, plate_crop=None, is_placeholder=False, plate_bbox=None):
    """Draw a premium, high-tech surveillance overlay."""
    x1, y1, x2, y2 = map(int, bbox)
    h_frame, w_frame = frame.shape[:2]
    
    # 1. Professional Styling
    # Thin blue/orange for tracking, Thick glowing green for identified plates
    color = (255, 180, 50) if is_placeholder else (0, 255, 100)
    thickness = 1 if is_placeholder else 2
    
    # Draw corner-only box for a "high-tech" look
    length = 20
    # Top Left
    cv2.line(frame, (x1, y1), (x1 + length, y1), color, thickness + 1)
    cv2.line(frame, (x1, y1), (x1, y1 + length), color, thickness + 1)
    # Top Right
    cv2.line(frame, (x2, y1), (x2 - length, y1), color, thickness + 1)
    cv2.line(frame, (x2, y1), (x2, y1 + length), color, thickness + 1)
    # Bottom Left
    cv2.line(frame, (x1, y2), (x1 + length, y2), color, thickness + 1)
    cv2.line(frame, (x1, y2), (x1, y2 - length), color, thickness + 1)
    # Bottom Right
    cv2.line(frame, (x2, y2), (x2 - length, y2), color, thickness + 1)
    cv2.line(frame, (x2, y2), (x2, y2 - length), color, thickness + 1)
    
    # 2. Status Label with Background (Semi-transparent)
    if is_placeholder:
        label = f"SCANNING ID:{track_id}"
        label_color = (255, 180, 50)
    else:
        label = plate_text if plate_text else "ANALYZING..."
        label_color = (0, 255, 100)

    # Position label above the box, but keep it within frame
    text_y = max(y1 - 10, 25)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
    
    # Draw label backing
    cv2.rectangle(frame, (x1, text_y - th - 5), (x1 + tw + 10, text_y + 5), (20, 20, 20), -1)
    cv2.rectangle(frame, (x1, text_y - th - 5), (x1 + tw + 10, text_y + 5), label_color, 1)
    cv2.putText(frame, label, (x1 + 5, text_y), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    # 2.5 Draw a thin sub-box around the license plate if available
    if plate_bbox is not None:
        px_x1, py_y1, px_x2, py_y2 = map(int, plate_bbox)
        # Ensure plate coordinates are within frame before drawing
        px_x1 = max(0, min(px_x1, w_frame - 1))
        py_y1 = max(0, min(py_y1, h_frame - 1))
        px_x2 = max(0, min(px_x2, w_frame - 1))
        py_y2 = max(0, min(py_y2, h_frame - 1))
        cv2.rectangle(frame, (px_x1, py_y1), (px_x2, py_y2), color, 1)

    # 3. Enhanced Picture-in-Picture (PiP) for the Plate
    if plate_crop is not None and plate_crop.size > 0:
        try:
            target_w = 140
            ch, cw = plate_crop.shape[:2]
            target_h = int(ch * (target_w / cw))
            crop_resized = cv2.resize(plate_crop, (target_w, target_h))
            
            # Position PiP below the vehicle box, aligned to its left edge
            px1 = max(5, min(x1, w_frame - target_w - 5))
            py1 = y2 + 10
            
            # If it goes off the bottom of the screen, put it above the vehicle box instead
            if py1 + target_h + 20 > h_frame:
                py1 = max(5, y1 - target_h - 35)
            
            # Background for PiP
            cv2.rectangle(frame, (px1-2, py1-2), (px1+target_w+2, py1+target_h+20), (30, 30, 30), -1)
            cv2.rectangle(frame, (px1-2, py1-2), (px1+target_w+2, py1+target_h+20), (0, 255, 100), 1)
            
            frame[py1:py1+target_h, px1:px1+target_w] = crop_resized
            
            # Owner display in PiP
            display_owner = owner if owner else "CHECKING..."
            cv2.putText(frame, display_owner, (px1 + 5, py1 + target_h + 15), 
                        cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)
        except:
            pass

def draw_roi(frame, roi_zone):
    """Draw the polygonal ROI on the frame."""
    import config
    if not hasattr(config, "SHOW_ROI_OVERLAY") or not config.SHOW_ROI_OVERLAY:
        return
        
    h, w = frame.shape[:2]
    pts = np.array([[int(x * w), int(y * h)] for x, y in roi_zone], np.int32)
    pts = pts.reshape((-1, 1, 2))
    
    # Draw Magenta Polygon
    cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 255), thickness=2)
    
    # Add Label
    label_pos = (pts[0][0][0], pts[0][0][1] - 10)
    cv2.putText(frame, "DETECTION ZONE", label_pos, 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
