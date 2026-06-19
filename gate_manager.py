import uuid
import datetime
import time
import threading
import asyncio
import os
import cv2
import numpy as np
from logger_config import logger
from ocr import read_plate
from database import log_detection_event, get_vehicle_info, log_review_sample
from alerts import send_telegram_alert
from utils import parse_boxes, get_sharpness_score

class GateEvent:
    def __init__(self, plate_string, confidence, timestamp_entry, frame_snapshot, track_id, bbox, plate_bbox=None, plate_crop=None, is_suppressed=False):
        self.event_id = uuid.uuid4()
        self.plate_string = plate_string
        self.confidence = confidence
        self.timestamp_entry = timestamp_entry
        self.timestamp_exit = None
        self.status = "active"  # "active" | "closed"
        self.frame_snapshot = frame_snapshot
        self.track_id = track_id
        self.bbox = bbox
        self.plate_bbox = plate_bbox
        self.plate_crop = plate_crop
        self.is_suppressed = is_suppressed

class GateEventManager:
    def __init__(self, parent, camera_id):
        self.parent = parent
        self.camera_id = camera_id
        
        # Background subtractor for gate zone motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=24, detectShadows=False
        )
        
        # Deduplication cache: plate_string -> last_seen_timestamp
        self.dedup_cache = {}
        self.dedup_window = 15.0  # seconds
        
        # Event states
        self.active_events = {}  # track_id -> GateEvent
        self.absent_frames = {}  # track_id -> count
        self.processed_track_ids = set()
        
        # Burst state
        self.burst_states = {}   # track_id -> list of frames
        self.burst_max_frames = 3   # Reduced from 10 to 3 for instant response on stationary cars
        self.burst_min_frames = 1
        
        # ROI caching
        self.last_roi_zone = None
        self.roi_mask = None
        self.motion_threshold = 200
        
        # OCR call tracking for FPS counter
        self.ocr_calls_count = 0
        self.last_fps_log_time = time.time()
        
        logger.info(f"GateEventManager initialized for {camera_id}")

    def update_roi(self, frame_shape, roi_zone):
        """Update ROI mask and motion threshold if ROI zone changes."""
        if self.last_roi_zone != roi_zone or self.roi_mask is None:
            self.last_roi_zone = roi_zone
            h, w = frame_shape[:2]
            
            # Create a black mask and fill the ROI polygon with white
            self.roi_mask = np.zeros((h, w), dtype=np.uint8)
            roi_pts = np.array([[int(px * w), int(py * h)] for px, py in roi_zone], np.int32)
            cv2.fillPoly(self.roi_mask, [roi_pts], 255)
            
            # Compute motion threshold dynamically (1% of ROI area, minimum 200 pixels)
            roi_area = cv2.contourArea(roi_pts)
            self.motion_threshold = max(200, int(roi_area * 0.01))
            logger.info(f"GateEventManager [{self.camera_id}]: ROI updated. Area: {roi_area:.1f}px, Motion Threshold: {self.motion_threshold}px")
            
            # Reset event states to prevent ghost tracks when ROI shifts
            self.active_events.clear()
            self.absent_frames.clear()
            self.burst_states.clear()
            self.processed_track_ids.clear()
            
            # Clear parent caches to prevent old plate crops/texts from showing up if the tracker reuses an ID
            with self.parent.lock:
                if self.camera_id in self.parent.seen_plates:
                    self.parent.seen_plates[self.camera_id].clear()
                if self.camera_id in self.parent.seen_crops:
                    self.parent.seen_crops[self.camera_id].clear()
                if self.camera_id in self.parent.seen_owners:
                    self.parent.seen_owners[self.camera_id].clear()

    def log_ocr_fps(self):
        """Log the OCR execution rate (calls per second) to confirm rate limiting."""
        now = time.time()
        elapsed = now - self.last_fps_log_time
        if elapsed >= 1.0:
            ocr_fps = self.ocr_calls_count / elapsed
            logger.info(f"[{self.camera_id}] OCR Execution Rate: {ocr_fps:.2f} calls/sec (Total in interval: {self.ocr_calls_count})")
            self.ocr_calls_count = 0
            self.last_fps_log_time = now

    def process_frame(self, frame, settings):
        """Main entry point called on every frame by the detection loop."""
        self.log_ocr_fps()
        h, w = frame.shape[:2]
        
        # 1. Update ROI & Background Subtraction
        self.update_roi(frame.shape, settings["roi_zone"])
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fg_mask = self.bg_subtractor.apply(gray)
        fg_roi = cv2.bitwise_and(fg_mask, fg_mask, mask=self.roi_mask)
        motion_pixels = cv2.countNonZero(fg_roi)
        motion_detected = motion_pixels > self.motion_threshold
        
        # 2. Monitor ROI using the existing vehicle tracker
        tracked_vehicles = self.parent.detector.track_vehicles(
            frame, roi_zone=settings["roi_zone"], conf_thresh=0.15
        )
        
        # Render lists for parent display update
        display_plates = []
        
        # 3. State Machine Logic (Multi-Vehicle)
        
        # Update existing active events
        for track_id, event in list(self.active_events.items()):
            active_vehicle = None
            for v in tracked_vehicles:
                if str(v.get("track_id")) == track_id:
                    active_vehicle = v
                    break
            
            if active_vehicle is not None:
                event.bbox = active_vehicle["bbox"]
                self.absent_frames[track_id] = 0
                display_plates.append({
                    "bbox": event.bbox,
                    "plate_bbox": event.plate_bbox,
                    "conf": event.confidence,
                    "assigned_car_id": event.track_id,
                    "is_placeholder": event.plate_string == "UNREADABLE",
                    "vehicle_type": "Car"
                })
            else:
                self.absent_frames[track_id] = self.absent_frames.get(track_id, 0) + 1
                if self.absent_frames[track_id] >= 15:
                    event.status = "closed"
                    event.timestamp_exit = datetime.datetime.now()
                    logger.info(f"Gate Event Closed: {event.plate_string} exited.")
                    
                    self.processed_track_ids.discard(track_id)
                    del self.active_events[track_id]
                    del self.absent_frames[track_id]
                    
        # Update burst collections
        for track_id, frames in list(self.burst_states.items()):
            active_vehicle = None
            for v in tracked_vehicles:
                if str(v.get("track_id")) == track_id:
                    active_vehicle = v
                    break
            
            if active_vehicle is not None:
                frames.append((frame.copy(), active_vehicle["bbox"]))
                
                display_plates.append({
                    "bbox": active_vehicle["bbox"],
                    "plate_bbox": None,
                    "conf": 0.0,
                    "assigned_car_id": track_id,
                    "is_placeholder": True,
                    "vehicle_type": "Car"
                })
                
                if len(frames) >= self.burst_max_frames:
                    threading.Thread(
                        target=self._process_burst,
                        args=(list(frames), track_id),
                        daemon=True
                    ).start()
                    del self.burst_states[track_id]
            else:
                if len(frames) >= self.burst_min_frames:
                    threading.Thread(
                        target=self._process_burst,
                        args=(list(frames), track_id),
                        daemon=True
                    ).start()
                del self.burst_states[track_id]

        # Check for new vehicles
        for v in tracked_vehicles:
            tid = str(v.get("track_id"))
            if tid != "unknown" and tid not in self.processed_track_ids and tid not in self.burst_states and tid not in self.active_events:
                # Trigger burst collection for any new vehicle in ROI (no motion needed)
                logger.info(f"Gate trigger: New vehicle {tid} entered ROI.")
                self.burst_states[tid] = [(frame.copy(), v["bbox"])]
                self.processed_track_ids.add(tid)
                
                display_plates.append({
                    "bbox": v["bbox"],
                    "plate_bbox": None,
                    "conf": 0.0,
                    "assigned_car_id": tid,
                    "is_placeholder": True,
                    "vehicle_type": "Car"
                })
        
        # Update parent variables under parent lock to keep UI stream renderer in sync
        with self.parent.lock:
            self.parent.all_plates[self.camera_id] = display_plates
            
            if self.camera_id not in self.parent.seen_plates:
                self.parent.seen_plates[self.camera_id] = {}
            if self.camera_id not in self.parent.seen_crops:
                self.parent.seen_crops[self.camera_id] = {}
                
            for track_id, event in self.active_events.items():
                self.parent.seen_plates[self.camera_id][track_id] = event.plate_string
                if event.plate_crop is not None:
                    self.parent.seen_crops[self.camera_id][track_id] = event.plate_crop

    def _process_burst(self, burst_frames, track_id):
        """Processes the captured burst in a background thread to prevent UI lag."""
        try:
            logger.info(f"Processing burst of {len(burst_frames)} frames for track {track_id}...")
            candidates = []
            plate_crops_info = []
            
            for idx, (frame, bbox) in enumerate(burst_frames):
                h, w = frame.shape[:2]
                vx1, vy1, vx2, vy2 = map(int, bbox)
                
                # Aspect-ratio preserving square crop of the vehicle
                v_w = vx2 - vx1
                v_h = vy2 - vy1
                cx = (vx1 + vx2) // 2
                cy = (vy1 + vy2) // 2
                max_dim = max(v_w, v_h)
                pad = 40
                
                crop_x1 = max(0, cx - max_dim // 2 - pad)
                crop_y1 = max(0, cy - max_dim // 2 - pad)
                crop_x2 = min(w, cx + max_dim // 2 + pad)
                crop_y2 = min(h, cy + max_dim // 2 + pad)
                
                car_crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if car_crop.size == 0:
                    continue
                    
                # Detect plate inside the vehicle crop (use 640 imgsz to match static ONNX input shape)
                plate_results = self.parent.detector.detect_plates(car_crop, imgsz=640)
                local_plates = parse_boxes(plate_results)
                
                if local_plates:
                    # Use the highest confidence plate box
                    local_plates.sort(key=lambda x: x["conf"], reverse=True)
                    lp = local_plates[0]
                    l_px1, l_py1, l_px2, l_py2 = lp["bbox"]
                    
                    # Convert back to global coordinates
                    g_px1 = max(0, l_px1 + crop_x1)
                    g_py1 = max(0, l_py1 + crop_y1)
                    g_px2 = min(w, l_px2 + crop_x1)
                    g_py2 = min(h, l_py2 + crop_y1)
                    
                    # Spatial containment check: ensure plate center is inside the vehicle bbox
                    plate_cx = (g_px1 + g_px2) / 2.0
                    plate_cy = (g_py1 + g_py2) / 2.0
                    vx1, vy1, vx2, vy2 = bbox
                    
                    if not (vx1 <= plate_cx <= vx2 and vy1 <= plate_cy <= vy2):
                        logger.warning(f"Discarded plate detection for track {track_id} because it lies outside vehicle bbox.")
                        continue
                    
                    # Expand bounding box
                    ex1, ey1, ex2, ey2 = self.parent.detector.expand_bbox(g_px1, g_py1, g_px2, g_py2, w, h)
                    plate_crop = frame[ey1:ey2, ex1:ex2]
                    
                    if plate_crop.size > 0:
                        plate_crops_info.append({
                            "plate_crop": plate_crop,
                            "plate_bbox": [g_px1, g_py1, g_px2, g_py2],
                            "frame": frame,
                            "bbox": bbox,
                            "yolo_conf": lp["conf"]
                        })
                        
            # Sort by YOLO confidence (best plate detections first)
            plate_crops_info.sort(key=lambda x: x["yolo_conf"], reverse=True)
            
            # Only run OCR on the top 3 best plate crops to save massive time
            for info in plate_crops_info[:3]:
                self.ocr_calls_count += 1
                read_text, conf, processed_img = read_plate(info["plate_crop"], debug=True)
                if read_text:
                    candidates.append({
                        "plate_string": read_text,
                        "confidence": conf,
                        "plate_crop": info["plate_crop"],
                        "plate_bbox": info["plate_bbox"],
                        "frame": info["frame"],
                        "bbox": info["bbox"]
                    })
                    # EARLY EXIT: If we found a highly confident read, stop processing more crops!
                    if conf >= 0.85:
                        logger.info(f"High confidence plate found ({conf:.2f}), stopping OCR for track {track_id}.")
                        break
                            
            # Find best candidate by confidence
            best_candidate = None
            if candidates:
                candidates.sort(key=lambda x: x["confidence"], reverse=True)
                best_candidate = candidates[0]
                
            now = time.time()
            timestamp_entry = datetime.datetime.now()
            
            if best_candidate is not None:
                plate_text = best_candidate["plate_string"]
                conf = best_candidate["confidence"]
                
                # --- DUPLICATE SUPPRESSION ---
                is_duplicate = False
                if plate_text in self.dedup_cache:
                    last_seen = self.dedup_cache[plate_text]
                    if now - last_seen < self.dedup_window:
                        is_duplicate = True
                
                if is_duplicate:
                    logger.info(f"Duplicate suppressed: {plate_text} seen within duplicate window.")
                    self.active_events[track_id] = GateEvent(
                        plate_string=plate_text,
                        confidence=conf,
                        timestamp_entry=timestamp_entry,
                        frame_snapshot=best_candidate["frame"],
                        track_id=track_id,
                        bbox=best_candidate["bbox"],
                        plate_bbox=best_candidate["plate_bbox"],
                        plate_crop=best_candidate["plate_crop"],
                        is_suppressed=True
                    )
                else:
                    self.dedup_cache[plate_text] = now
                    print(f"[ENTRY] {plate_text} / {conf:.2f} / {timestamp_entry}", flush=True)
                    
                    self.active_events[track_id] = GateEvent(
                        plate_string=plate_text,
                        confidence=conf,
                        timestamp_entry=timestamp_entry,
                        frame_snapshot=best_candidate["frame"],
                        track_id=track_id,
                        bbox=best_candidate["bbox"],
                        plate_bbox=best_candidate["plate_bbox"],
                        plate_crop=best_candidate["plate_crop"],
                        is_suppressed=False
                    )
                    
                    # Trigger Async Logging to Database, Alerts, and Video Clip recorder
                    asyncio.run_coroutine_threadsafe(
                        self._handle_successful_entry(self.active_events[track_id]),
                        self.parent.loop
                    )
            else:
                # Unreadable plate
                print(f"[ENTRY] UNREADABLE / 0.00 / {timestamp_entry}", flush=True)
                self.active_events[track_id] = GateEvent(
                    plate_string="UNREADABLE",
                    confidence=0.0,
                    timestamp_entry=timestamp_entry,
                    frame_snapshot=burst_frames[0][0],
                    track_id=track_id,
                    bbox=burst_frames[0][1],
                    is_suppressed=False
                )
                
            logger.info(f"Finished processing burst for track {track_id}. Result: {self.active_events[track_id].plate_string}")
        except Exception as e:
            logger.error(f"Exception in _process_burst for track {track_id}: {e}", exc_info=True)

    async def _handle_successful_entry(self, event):
        """Asynchronous database logger, owner lookup, and telegram alerts."""
        plate_text = event.plate_string
        conf = event.confidence
        
        # 1. Owner lookup
        info = await get_vehicle_info(plate_text)
        owner_name = info['owner_name'] if (info and info['owner_name']) else "Unknown"
        
        with self.parent.lock:
            if self.camera_id not in self.parent.seen_owners:
                self.parent.seen_owners[self.camera_id] = {}
            self.parent.seen_owners[self.camera_id][event.track_id] = owner_name
            
        # 2. Save crop to disk
        os.makedirs("detections_crops", exist_ok=True)
        crop_path = f"detections_crops/{plate_text}_{int(time.time())}.jpg"
        if event.plate_crop is not None:
            cv2.imwrite(crop_path, event.plate_crop)
            
        # 3. Log to DB
        await log_detection_event(plate_text, conf, crop_path, camera_id=self.camera_id, vehicle_type="Car")
        
        # 4. Active learning review queueing
        if conf < 0.85:
            await log_review_sample(
                image_path=crop_path,
                prediction=plate_text,
                confidence=conf,
                fuzzy_score=1.0,
                track_id=event.track_id,
                camera_id=self.camera_id,
                model_v=self.parent.model_registry.registry.get("active_version", "v1")
            )
            
        # 5. Video clip saving using parent's rolling frame buffer
        with self.parent.lock:
            frame_snapshot = list(self.parent.frame_buffer)
        if frame_snapshot:
            video_name = f"{plate_text}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
            self.parent.recorder.save_clip(video_name, frame_snapshot)
            
        # 6. Telegram alerts for blacklisted vehicles
        if info and info['is_blacklisted']:
            await send_telegram_alert(f"🚨 BLACKLIST: {plate_text} (Owner: {owner_name})", crop_path)
