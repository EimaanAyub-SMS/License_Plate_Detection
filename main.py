import config # Sets all stability flags and loads .env
import argparse
import datetime
import cv2
import numpy as np
import threading
import time
import queue
import os
import asyncio
from collections import Counter
from rapidfuzz import fuzz
from fastapi import FastAPI, BackgroundTasks, File, UploadFile
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil

from camera import Camera
from detector import Detector
from alerts import send_telegram_alert
from utils import draw_bbox, parse_boxes, draw_roi, get_sharpness_score
from recorder import VideoRecorder
from logger_config import logger
from database import init_db, log_detection_event, get_vehicle_info, get_recent_events, log_review_sample
from model_registry import ModelRegistry
from ocr import read_plate, init_ocr

app = FastAPI(title="High-Performance ANPR System")

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
ai_processor = None
camera_instance = None
stream_renderer = None

class StreamRenderer:
    def __init__(self, fps=30):
        self.latest_jpegs = {} # Dictionary mapping camera_id -> jpeg_buffer
        self.fps = fps
        self.running = True
        self.lock = threading.Lock()
        self.actual_fps = {} # Per-camera FPS
        self.frame_counts = {} # Per-camera counter for FPS calculation
        self.last_fps_time = time.time()
        self.thread = threading.Thread(target=self._render_loop, daemon=True)
        
    def start(self):
        self.thread.start()
        logger.info("Stream Renderer Started.")

    def _render_loop(self):
        """Background thread that prepares frames for the livestream."""
        frame_count = 0
        start_time = time.time()
        
        # Prepare "No Signal" placeholder
        no_signal = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(no_signal, "NO CAMERA SIGNAL", (150, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, placeholder_buffer = cv2.imencode('.jpg', no_signal)
        placeholder_bytes = placeholder_buffer.tobytes() if ret else None
        
        # Initialize default placeholders
        with self.lock:
            for cam_id in config.CAMERAS.keys():
                self.latest_jpegs[cam_id] = placeholder_bytes

        while self.running:
            loop_start = time.time()
            ts_text = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            if ai_processor is None:
                time.sleep(0.5)
                continue

            for cam_id in config.CAMERAS.keys():
                try:
                    # 1. Grab latest data with a short lock
                    with ai_processor.lock:
                        frame = ai_processor.display_frames.get(cam_id)
                        
                        # Staleness check
                        is_stale = False
                        if hasattr(ai_processor, 'last_cam_update'):
                            last_update = ai_processor.last_cam_update.get(cam_id, 0)
                            if time.time() - last_update > 5.0:
                                is_stale = True
                        
                        if frame is None or is_stale:
                            # Draw a "No Signal" placeholder for this camera
                            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                            cv2.putText(placeholder, f"{cam_id} DISCONNECTED", (100, 240), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                            cv2.putText(placeholder, ts_text, (100, 280), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                            ret, buffer = cv2.imencode('.jpg', placeholder)
                            if ret:
                                with self.lock:
                                    self.latest_jpegs[cam_id] = buffer.tobytes()
                            continue

                        frame = frame.copy()
                        plates = list(ai_processor.all_plates.get(cam_id, []))
                        seen = ai_processor.seen_plates.get(cam_id, {})
                        crops = ai_processor.seen_crops.get(cam_id, {})
                        owners = ai_processor.seen_owners.get(cam_id, {})
                    
                    # 2. Rendering
                    h_orig, w_orig = frame.shape[:2]
                    display_w = 1024
                    display_h = int(h_orig * (display_w / w_orig))
                    draw_f = cv2.resize(frame, (display_w, display_h))
                    sx, sy = display_w / w_orig, display_h / h_orig
                    
                    settings = config.load_settings(cam_id)
                    draw_roi(draw_f, settings["roi_zone"])
                    
                    if not settings["detection_enabled"]:
                        cv2.putText(draw_f, "DETECTION PAUSED", (display_w//2 - 150, display_h//2), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    
                    for p in plates:
                        cid = str(p.get("assigned_car_id", "unknown"))
                        owner = owners.get(cid, "...")
                        bbox = p.get("bbox")
                        if bbox:
                            gx1, gy1, gx2, gy2 = bbox
                            scaled_bbox = [gx1*sx, gy1*sy, gx2*sx, gy2*sy]
                            is_placeholder = p.get('is_placeholder', False)
                            draw_bbox(draw_f, scaled_bbox, cid, seen.get(cid), owner, plate_crop=crops.get(cid), is_placeholder=is_placeholder)
                    
                    # 2.5 Add System Timestamp (Always fresh)
                    cv2.putText(draw_f, f"{cam_id} | {ts_text}", (20, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # 3. Encode to JPEG
                    ret, buffer = cv2.imencode('.jpg', draw_f, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ret:
                        with self.lock:
                            self.latest_jpegs[cam_id] = buffer.tobytes()
                            self.frame_counts[cam_id] = self.frame_counts.get(cam_id, 0) + 1
                    
                except Exception as e:
                    logger.error(f"Renderer Error for {cam_id}: {e}")
            
            # Update FPS every 2 seconds
            now = time.time()
            if now - self.last_fps_time >= 2.0:
                elapsed = now - self.last_fps_time
                with self.lock:
                    for cid in self.frame_counts:
                        self.actual_fps[cid] = self.frame_counts[cid] / elapsed
                    self.frame_counts = {}
                self.last_fps_time = now

            time.sleep(1.0 / self.fps)

    def get_latest_frame(self, camera_id):
        with self.lock:
            return self.latest_jpegs.get(camera_id)

class ANPRSystem:
    def __init__(self, model_path, db_path, debug=False, conf_thresh=0.15):
        self.detector = Detector(model_path, conf_thresh=conf_thresh)
        self.db_path = db_path
        self.debug = debug
        self.model_registry = ModelRegistry()
        
        # State & Results (Per-Camera)
        self.all_plates = {}    # cam_id -> list of plates
        self.display_frames = {} # cam_id -> latest frame
        self.last_cam_update = {} # cam_id -> timestamp
        
        # Per-Camera State (Prevents cross-camera leaks and ID reuse on ROI shift)
        self.seen_plates = {}    # cam_id -> {track_id -> text}
        self.seen_crops = {}     # cam_id -> {track_id -> image}
        self.seen_owners = {}    # cam_id -> {track_id -> owner_name}
        self.ocr_history = {}    # cam_id -> {track_id -> list of (text, conf)}
        self.stabilized_ids = {} # cam_id -> set(track_id)
        self.seen_ids = {}       # cam_id -> set(track_id)
        
        self.last_roi = {}       # cam_id -> roi_points (to detect shifts)
        self.best_plate_scores = {} # cam_id -> {track_id -> score}
        self.best_plate_crops = {}  # cam_id -> {track_id -> image}
        self.last_ocr_time = {}     # cam_id -> {track_id -> timestamp}
        self.frame_counts = {}      # track_id -> int (can stay global as it's a simple counter)
        
        # Shared loop for background tasks (Started in a dedicated thread)
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        
        # Ensure dataset directories exist
        os.makedirs(os.path.join("dataset", "images"), exist_ok=True)
        os.makedirs(os.path.join("dataset", "labels"), exist_ok=True)
        
        self.running = True
        self.lock = threading.Lock()
        
        # Frame Buffer for Video Clips (Pre-trigger)
        self.frame_buffer = []
        self.buffer_max = 60 # ~3 seconds at 20fps
        
        # Queues
        self.input_queue = queue.Queue(maxsize=1)   # Latest frame for Detection (always newest)
        self.ocr_queue = queue.Queue(maxsize=20)    # Crops for OCR (20 slots feeds 2 worker threads)
        
        # Mainstream (High-Res) Cameras for snapshots
        self.mainstream_cams = {}
        for cam_id, url in config.MAIN_STREAMS.items():
            if url:
                self.mainstream_cams[cam_id] = Camera(url)
                logger.info(f"Mainstream (High-Res) connection established for {cam_id}")

        # Workers
        self.recorder = VideoRecorder(output_dir="recordings")
        self.detection_thread = threading.Thread(target=self.detection_worker, daemon=True)
        # Two OCR threads: one handles the fast-fire first-10-frames, the other handles
        # ongoing best-sharpness crops. This halves effective OCR latency on CPU.
        self.ocr_thread = threading.Thread(target=self.ocr_worker, daemon=True, name="OCRWorker-1")
        self.ocr_thread2 = threading.Thread(target=self.ocr_worker, daemon=True, name="OCRWorker-2")
        self.eviction_thread = threading.Thread(target=self.eviction_worker, daemon=True)

        # Per-track frame counts (for OCR fast-fire logic)
        self.frame_counts = {}
        # Per-track counts of frames where no plate was found (for active learning)
        self.missing_plate_counts = {}

    def start(self):
        self.detection_thread.start()
        self.ocr_thread.start()
        self.ocr_thread2.start()
        self.eviction_thread.start()
        logger.info("ANPR System Workers Started (2x OCR threads).")

    def eviction_worker(self):
        """Periodically evict stale track state to prevent memory leaks in 24/7 deployments."""
        EVICTION_INTERVAL_SEC = 300   # Run eviction every 5 minutes

        while self.running:
            time.sleep(EVICTION_INTERVAL_SEC)
            try:
                evicted = 0
                with self.lock:
                    for cam_id in list(self.seen_plates.keys()):
                        # Find all currently active track IDs for this camera
                        active_ids = set()
                        if cam_id in self.all_plates:
                            for p in self.all_plates[cam_id]:
                                cid = str(p.get("assigned_car_id", ""))
                                if cid: active_ids.add(cid)

                        # Evict stale entries from per-camera dicts
                        # We use a union of all known keys to find things to evict
                        all_known_ids = (
                            set(self.seen_plates.get(cam_id, {}).keys()) |
                            set(self.ocr_history.get(cam_id, {}).keys()) |
                            self.stabilized_ids.get(cam_id, set())
                        )
                        stale_ids = all_known_ids - active_ids

                        for sid in stale_ids:
                            self.seen_plates.get(cam_id, {}).pop(sid, None)
                            self.seen_crops.get(cam_id, {}).pop(sid, None)
                            self.seen_owners.get(cam_id, {}).pop(sid, None)
                            self.ocr_history.get(cam_id, {}).pop(sid, None)
                            self.best_plate_scores.get(cam_id, {}).pop(sid, None)
                            self.best_plate_crops.get(cam_id, {}).pop(sid, None)
                            self.stabilized_ids.get(cam_id, set()).discard(sid)
                            self.seen_ids.get(cam_id, set()).discard(sid)
                            evicted += 1

                if evicted:
                    logger.info(f"State eviction: removed {evicted} stale track(s).")
            except Exception as e:
                logger.error(f"Eviction worker error: {e}", exc_info=True)


    def cluster_reads(self, reads: list[tuple[str, float]]) -> str:
        """Fuzzy clustering to find the most likely plate string."""
        valid_reads = [t for t, c in reads if c >= 0.60]
        if not valid_reads: return ""
        clusters = []
        for read in valid_reads:
            matched = False
            for cluster in clusters:
                if fuzz.ratio(read, cluster[0]) >= 75:
                    cluster.append(read)
                    matched = True
                    break
            if not matched: clusters.append([read])
        best_cluster = max(clusters, key=len)
        top = Counter(best_cluster).most_common(1)
        return top[0][0] if top else ""

    def detection_worker(self):
        """High-speed detection worker using Latest-Frame strategy."""
        logger.info("Detection worker started.")
        while self.running:
            try:
                frame, camera_id = self.input_queue.get(timeout=1.0)
                h, w, _ = frame.shape
                
                # Inference (ROI per camera)
                settings = config.load_settings(camera_id)
                if not settings["detection_enabled"]:
                    continue # Skip this frame if detection is paused
                
                # --- ROI SHIFT DETECTION ---
                # If the ROI has changed, clear the state for this camera to prevent ID reuse/leakage
                current_roi = settings["roi_zone"]
                if camera_id in self.last_roi and self.last_roi[camera_id] != current_roi:
                    logger.info(f"ROI Change detected for {camera_id}. Clearing local cache.")
                    with self.lock:
                        self.seen_plates[camera_id] = {}
                        self.seen_crops[camera_id] = {}
                        self.seen_owners[camera_id] = {}
                        self.ocr_history[camera_id] = {}
                        self.stabilized_ids[camera_id] = set()
                        self.seen_ids[camera_id] = set()
                        self.best_plate_scores[camera_id] = {}
                        self.best_plate_crops[camera_id] = {}
                        self.last_ocr_time[camera_id] = {}
                        
                        # Flush the OCR queue to drop stale frames from the old ROI
                        while not self.ocr_queue.empty():
                            try: self.ocr_queue.get_nowait()
                            except: break
                self.last_roi[camera_id] = current_roi
                    
                raw_vehicles = self.detector.track_vehicles(frame, roi_zone=current_roi, conf_thresh=0.15)
                
                current_plates = []
                for v in raw_vehicles:
                    vx1, vy1, vx2, vy2 = map(int, v["bbox"])
                    track_id = str(v.get("track_id", "unknown"))
                    
                    # 1. Deep Detection: Always find plate inside vehicle crop to handle motion/perspective
                    # We add a generous buffer to the car crop for safety
                    pad = 50
                    car_crop = frame[max(0, vy1-pad):min(h, vy2+pad), max(0, vx1-pad):min(w, vx2+pad)]
                    
                    if car_crop.size > 0:
                        # Detect plates within the vehicle area
                        local_plates = parse_boxes(self.detector.detect_plates(car_crop))
                        
                        if local_plates:
                            # Use the highest confidence plate in the vehicle area
                            lp = sorted(local_plates, key=lambda x: x["conf"], reverse=True)[0]
                            l_px1, l_py1, l_px2, l_py2 = lp["bbox"]
                            
                            # Offset local plate coordinates back to global frame
                            g_px1 = l_px1 + vx1 - pad
                            g_py1 = l_py1 + vy1 - pad
                            g_px2 = l_px2 + vx1 - pad
                            g_py2 = l_py2 + vy1 - pad
                            
                            # --- STRICT PLATE ROI CHECK ---
                            # Ensure the PLATE itself is inside the zone, not just the car
                            roi_pts = np.array([[int(px * w), int(py * h)] for px, py in settings["roi_zone"]], np.int32)
                            plate_cx, plate_cy = (g_px1 + g_px2) / 2, (g_py1 + g_py2) / 2
                            if cv2.pointPolygonTest(roi_pts, (plate_cx, plate_cy), False) < 0:
                                # Plate is outside the zone, show as placeholder car instead
                                current_plates.append({
                                    "bbox": [vx1, vy1, vx2, vy2],
                                    "conf": 0,
                                    "assigned_car_id": v["track_id"],
                                    "is_placeholder": True
                                })
                                continue

                            lp["bbox"] = [g_px1, g_py1, g_px2, g_py2]
                            lp["assigned_car_id"] = v["track_id"]
                            current_plates.append(lp)
                        else:
                            # Show vehicle tracking (placeholder) even if plate not yet found/detected
                            current_plates.append({
                                "bbox": [vx1, vy1, vx2, vy2],
                                "conf": 0,
                                "assigned_car_id": v["track_id"],
                                "is_placeholder": True
                            })
                            
                            # Active Learning: If we track a car for > 30 frames without a plate, log it for review
                            if v.get("track_id") and not self.seen_plates.get(track_id):
                                self.missing_plate_counts[track_id] = self.missing_plate_counts.get(track_id, 0) + 1
                                if self.missing_plate_counts[track_id] == 30:  # Log once per track
                                    crop_path = f"detections_crops/miss_{track_id}_{int(time.time())}.jpg"
                                    cv2.imwrite(crop_path, car_crop)
                                    asyncio.run_coroutine_threadsafe(
                                        log_review_sample(crop_path, "MISSING_PLATE", 0.0, 0.0, track_id, camera_id=camera_id),
                                        self.loop
                                    )

                with self.lock:
                    self.all_plates[camera_id] = current_plates
                
                # 3. Best Frame Selection & OCR Queue
                for p in current_plates:
                    # Skip placeholder detections (vehicle tracked but no plate bbox yet)
                    if p.get("is_placeholder", False):
                        continue

                    car_id = str(p.get("assigned_car_id", "unknown"))
                    if car_id in self.stabilized_ids.get(camera_id, set()):
                        continue
                    
                    px1, py1, px2, py2 = map(int, p["bbox"])
                    px1, py1, px2, py2 = self.detector.expand_bbox(px1, py1, px2, py2, w, h)
                    plate_crop = frame[py1:py2, px1:px2]
                    
                    if plate_crop.size > 0:
                        # 3.1 Fast-Fire: For the first 10 frames, fire OCR aggressively for an instant hit
                        if camera_id not in self.seen_ids: self.seen_ids[camera_id] = set()
                        if car_id not in self.seen_ids[camera_id]:
                            self.seen_ids[camera_id].add(car_id)
                            self.frame_counts[car_id] = 0
                        
                        self.frame_counts[car_id] = self.frame_counts.get(car_id, 0) + 1
                        
                        score = get_sharpness_score(plate_crop)
                        if camera_id not in self.best_plate_scores: self.best_plate_scores[camera_id] = {}
                        if camera_id not in self.best_plate_crops: self.best_plate_crops[camera_id] = {}
                        if camera_id not in self.last_ocr_time: self.last_ocr_time[camera_id] = {}
                        
                        is_new_best = score > self.best_plate_scores[camera_id].get(car_id, 0)
                        
                        # 3.2 Fire if it's the first 10 frames OR if this is a sharper crop than before
                        # Rate-limit: skip if we processed an OCR for this car within the last 500ms.
                        # This prevents parked vehicles from flooding the OCR queue.
                        OCR_COOLDOWN = 0.5  # seconds
                        now = time.time()
                        last_ocr = self.last_ocr_time[camera_id].get(car_id, 0)
                        within_fast_fire = self.frame_counts[car_id] <= 10
                        cooldown_ok = (now - last_ocr) >= OCR_COOLDOWN

                        if (within_fast_fire or is_new_best) and (within_fast_fire or cooldown_ok):
                            if is_new_best:
                                self.best_plate_scores[camera_id][car_id] = score
                                self.best_plate_crops[camera_id][car_id] = plate_crop.copy()
                            
                            if not self.ocr_queue.full():
                                self.ocr_queue.put((car_id, camera_id, plate_crop.copy()))
                                self.last_ocr_time[camera_id][car_id] = now

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Detection worker error: {e}")

    def ocr_worker(self):
        """Asynchronous OCR and Database worker.

        Design principles:
        - A car_id is 'stabilized' once we have enough matching OCR reads (>=3 fuzzy matches)
          OR a single read with very high confidence (>0.90).
        - Once stabilized, we fire exactly ONE database event and stop processing that track.
        - The DB event (handle_stabilized_plate) is fired from the asyncio loop thread via
          run_coroutine_threadsafe to avoid blocking the OCR thread.
        """
        logger.info("OCR worker started.")
        
        while self.running:
            read_text, conf = None, 0.0  # Always reset per iteration to avoid stale values
            try:
                car_id, camera_id, plate_crop = self.ocr_queue.get(timeout=1.0)
                
                # Skip tracks already fully resolved
                if car_id in self.stabilized_ids.get(camera_id, set()):
                    continue

                read_text, conf, _ = read_plate(plate_crop, debug=self.debug)
                if not read_text:
                    continue

                fire_event = False
                stable_plate = None

                with self.lock:
                    if camera_id not in self.ocr_history:
                        self.ocr_history[camera_id] = {}
                    if car_id not in self.ocr_history[camera_id]:
                        self.ocr_history[camera_id][car_id] = []
                    self.ocr_history[camera_id][car_id].append((read_text, conf))
                    history = list(self.ocr_history[camera_id][car_id])  # snapshot under lock

                # Work on the snapshot outside the lock to minimize contention
                stabilized_text = self.cluster_reads(history)
                if not stabilized_text:
                    continue

                # Count fuzzy matches to stabilized candidate
                match_count = len([r for r, _ in history if fuzz.ratio(r, stabilized_text) >= 80])

                # Threshold 1: 3 consistent fuzzy matches OR a single ultra-high-confidence hit
                high_conf_hit = conf >= 0.90
                # Threshold 2: 2 exact string matches OR ultra-high conf (fast-lock)
                counter = Counter(r for r, _ in history)
                top_count = counter.most_common(1)[0][1] if counter else 0
                fast_lock = top_count >= 2 or conf >= 0.92

                should_stabilize = match_count >= 3 or high_conf_hit or fast_lock

                if should_stabilize:
                    with self.lock:
                        if camera_id not in self.stabilized_ids: self.stabilized_ids[camera_id] = set()
                        if camera_id not in self.seen_plates: self.seen_plates[camera_id] = {}
                        if camera_id not in self.seen_crops: self.seen_crops[camera_id] = {}

                        # Guard: another thread may have stabilized this car_id in the meantime
                        if car_id not in self.stabilized_ids[camera_id]:
                            self.stabilized_ids[camera_id].add(car_id)
                            self.seen_plates[camera_id][car_id] = stabilized_text
                            self.seen_crops[camera_id][car_id] = plate_crop
                            stable_plate = stabilized_text
                            fire_event = True

                # Fire the DB event exactly once, OUTSIDE any lock
                if fire_event and stable_plate:
                    asyncio.run_coroutine_threadsafe(
                        self.handle_stabilized_plate(car_id, stable_plate, conf, plate_crop, camera_id),
                        self.loop
                    )

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"OCR worker error: {e}", exc_info=True)

    async def handle_stabilized_plate(self, car_id, plate_text, conf, plate_crop, camera_id="Unknown"):
        """Log to DB, update owner cache, and trigger active learning / recording."""
        # Deduplication Check: suppress re-logging the same plate seen in the last 30s
        recent_events = await get_recent_events(30)
        if any(fuzz.ratio(plate_text, lp) > 85 for lp, _ in recent_events):
            logger.debug(f"Suppressing duplicate: {plate_text}")
            return

        # Owner Lookup
        info = await get_vehicle_info(plate_text)
        owner_name = info['owner_name'] if (info and info['owner_name']) else "Unknown"
        with self.lock:
            if camera_id not in self.seen_owners: self.seen_owners[camera_id] = {}
            self.seen_owners[camera_id][car_id] = owner_name

        # Save crop to disk
        os.makedirs("detections_crops", exist_ok=True)
        crop_path = f"detections_crops/{plate_text}_{int(time.time())}.jpg"
        cv2.imwrite(crop_path, plate_crop)
        await log_detection_event(plate_text, conf, crop_path, camera_id=camera_id)
        
        # Active Learning: Queue borderline samples for human review
        with self.lock:
            history = list(self.ocr_history.get(camera_id, {}).get(car_id, []))
        fuzzy_score = (
            len([r for r, _ in history if fuzz.ratio(r, plate_text) >= 85]) / len(history)
            if history else 0.0
        )
            
        if conf < 0.85 or fuzzy_score < 0.7:
            await log_review_sample(
                image_path=crop_path, 
                prediction=plate_text, 
                confidence=conf, 
                fuzzy_score=fuzzy_score, 
                track_id=car_id,
                camera_id=camera_id,
                model_v=self.model_registry.registry.get("active_version", "v1")
            )
        
        # Trigger Video Recording — only if we have buffered frames
        with self.lock:
            frame_snapshot = list(self.frame_buffer)
        if frame_snapshot:
            video_name = f"{plate_text}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
            self.recorder.save_clip(video_name, frame_snapshot)

        if info and info['is_blacklisted']:
            await send_telegram_alert(f"🚨 BLACKLIST: {plate_text} (Owner: {owner_name})", crop_path)

    def update_frame(self, frame, camera_id):
        """Update the input queue, shared display frames, and the rolling frame buffer."""
        # Only queue for detection if enabled
        settings = config.load_settings(camera_id)
        if settings.get("detection_enabled", True):
            try:
                self.input_queue.put_nowait((frame, camera_id))
            except queue.Full:
                pass

        with self.lock:
            self.display_frames[camera_id] = frame
            self.last_cam_update[camera_id] = time.time()
            # Maintain a rolling pre-trigger buffer for video clip saving
            self.frame_buffer.append(frame.copy())
            if len(self.frame_buffer) > self.buffer_max:
                self.frame_buffer.pop(0)

    async def manual_capture(self, camera_id):
        """Perform a high-resolution capture and OCR on the mainstream feed."""
        main_cam = self.mainstream_cams.get(camera_id)
        if main_cam and main_cam.frame is not None:
            # Take a safe copy — the frame attribute is updated by a background thread
            frame = main_cam.frame.copy()
        else:
            # Fallback to most recent display frame
            with self.lock:
                raw = self.display_frames.get(camera_id)
            frame = raw.copy() if raw is not None else None

        if frame is None:
            return {"status": "error", "message": "No frame available"}
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{camera_id}_{timestamp}.jpg"
        filepath = os.path.join("dataset", "images", filename)
        cv2.imwrite(filepath, frame)
        
        # Schedule high-res OCR on the captured frame without blocking the API response
        asyncio.run_coroutine_threadsafe(
            self.process_manual_frame(frame, camera_id, filepath, timestamp),
            self.loop
        )
        return {"status": "ok", "filename": filename}

    async def process_manual_frame(self, frame, camera_id, filepath, timestamp):
        """Dedicated high-resolution processing pipeline for captured frames."""
        # 1. Detect Car
        vehicles = self.detector.track_vehicles(frame, imgsz=640) # Higher res for detection
        if not vehicles:
            # If no car found, still log the full frame to review queue
            await log_review_sample(filepath, "NO_VEHICLE", 0.0, 0.0, "MANUAL", camera_id=camera_id)
            return
            
        # 2. Pick the most central vehicle
        v = vehicles[0] # For now, take the first/best one
        vx1, vy1, vx2, vy2 = map(int, v["bbox"])
        
        # 3. Detect Plate inside high-res car crop
        pad = 80 # Extra padding for high-res
        h, w = frame.shape[:2]
        car_crop = frame[max(0, vy1-pad):min(h, vy2+pad), max(0, vx1-pad):min(w, vx2+pad)]
        
        plates = parse_boxes(self.detector.detect_plates(car_crop))
        if not plates:
            await log_review_sample(filepath, "NO_PLATE", 0.0, 0.0, "MANUAL", camera_id=camera_id)
            return
            
        # 4. OCR on pre-processed crop
        lp = sorted(plates, key=lambda x: x["conf"], reverse=True)[0]
        lpx1, lpy1, lpx2, lpy2 = map(int, lp["bbox"])
        plate_crop = car_crop[lpy1:lpy2, lpx1:lpx2]
        
        text, conf, _ = read_plate(plate_crop)
        
        # 5. Log to Review Queue
        await log_review_sample(filepath, text, conf, 0.0, "MANUAL", camera_id=camera_id)

async def gen_frames(camera_id):
    """Zero-latency MJPEG stream generator for a specific camera.
    
    Uses a pre-rendered frame from StreamRenderer to keep this generator
    as lightweight as possible — no AI work happens here.
    """
    yield_count = 0
    yield_start = time.time()
    logger.info(f"New stream client connected: {camera_id}")
    
    try:
        while True:
            if stream_renderer is None:
                await asyncio.sleep(0.1)
                continue
                
            buffer = stream_renderer.get_latest_frame(camera_id)
            if buffer:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + 
                       buffer + b'\r\n')
                
                yield_count += 1
                if yield_count % 100 == 0:
                    elapsed = time.time() - yield_start
                    if elapsed > 0:
                        logger.debug(f"Stream {camera_id}: {100/elapsed:.1f} FPS delivered to client")
                    yield_start = time.time()
            
            # Target ~25fps delivery
            await asyncio.sleep(0.04)
            
    except asyncio.CancelledError:
        # Client disconnected — this is normal, exit cleanly without logging an error
        pass
    except Exception as e:
        logger.error(f"Unexpected error in gen_frames for {camera_id}: {e}", exc_info=True)
    finally:
        logger.info(f"Stream client disconnected: {camera_id}")


@app.on_event("startup")
async def startup_event():
    global ai_processor, camera_instance, stream_renderer
    await init_db()
    
    rtsp_url = os.getenv("RTSP_URL")
    model_path = os.getenv("PLATE_MODEL_PATH")
    db_path = os.getenv("DB_PATH")
    
    # Initialize AI (Can be slow, but runs in background threads)
    ai_processor = ANPRSystem(model_path, db_path, debug=True)
    ai_processor.start()
    
    # Initialize Stream Renderer (Instant)
    stream_renderer = StreamRenderer(fps=25)
    stream_renderer.start()
    
    # Initialize Camera Workers
    for cam_id, rtsp_url in config.CAMERAS.items():
        if not rtsp_url: continue
        
        def make_task(cid, url):
            def camera_task():
                try:
                    logger.info(f"Connecting to {cid}: {url[:20]}...")
                    cam = Camera(url)
                    while ai_processor.running:
                        f = cam.read()
                        if f is not None:
                            ai_processor.update_frame(f, cid)
                        time.sleep(0.01)
                except Exception as e:
                    logger.error(f"Camera {cid} error: {e}")
            return camera_task
            
        threading.Thread(target=make_task(cam_id, rtsp_url), daemon=True).start()

@app.get("/")
async def index():
    """Simple dashboard to view the stream and detections."""
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ANPR | Surveillance Center</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #3b82f6;
                --bg: #0b0f1a;
                --sidebar-bg: #111827;
                --card-bg: #1f2937;
                --text: #f3f4f6;
                --text-muted: #9ca3af;
            }
            
            body { 
                background: var(--bg); 
                color: var(--text); 
                font-family: 'Outfit', sans-serif; 
                margin: 0; 
                height: 100vh;
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }
            
            .header {
                background: rgba(17, 24, 39, 0.8);
                backdrop-filter: blur(12px);
                padding: 0.75rem 2rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                border-bottom: 1px solid rgba(255,255,255,0.05);
                z-index: 100;
            }

            .logo {
                font-size: 1.25rem;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }

            .logo-dot {
                width: 10px;
                height: 10px;
                background: #ef4444;
                border-radius: 50%;
                animation: pulse 2s infinite;
            }

            @keyframes pulse {
                0% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
                70% { transform: scale(1); box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
                100% { transform: scale(0.95); box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
            }

            .main-layout {
                display: flex;
                flex: 1;
                overflow: hidden;
            }

            .sidebar {
                width: 350px;
                background: var(--sidebar-bg);
                border-left: 1px solid rgba(255,255,255,0.05);
                display: flex;
                flex-direction: column;
                overflow: hidden;
            }

            .sidebar-header {
                padding: 1.5rem;
                border-bottom: 1px solid rgba(255,255,255,0.05);
                font-weight: 600;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            .detection-list {
                flex: 1;
                overflow-y: auto;
                padding: 1rem;
            }

            .detection-card {
                background: var(--card-bg);
                border-radius: 0.75rem;
                padding: 1rem;
                margin-bottom: 1rem;
                border: 1px solid rgba(255,255,255,0.05);
                display: flex;
                gap: 1rem;
                animation: slideIn 0.3s ease-out;
            }

            @keyframes slideIn { from { opacity: 0; transform: translateX(20px); } to { opacity: 1; transform: translateX(0); } }

            .detection-thumb {
                width: 80px;
                height: 40px;
                background: #000;
                border-radius: 0.25rem;
                object-fit: cover;
            }

            .detection-info { flex: 1; }
            .detection-plate { font-weight: 600; font-size: 1.1rem; color: #34d399; }
            .detection-time { font-size: 0.75rem; color: var(--text-muted); }

            .viewport {
                flex: 1;
                padding: 2rem;
                display: flex;
                flex-direction: column;
                gap: 1rem;
                background: radial-gradient(circle at center, #111827 0%, #0b0f1a 100%);
            }

            .stream-container {
                flex: 1;
                background: #000;
                border-radius: 1rem;
                overflow: hidden;
                position: relative;
                border: 1px solid rgba(255,255,255,0.1);
                box-shadow: 0 25px 50px -12px rgba(0,0,0,0.5);
            }

            .stream-img { width: 100%; height: 100%; object-fit: contain; }
            
            .stream-overlay {
                position: absolute;
                top: 1.5rem;
                left: 1.5rem;
                background: rgba(17, 24, 39, 0.6);
                backdrop-filter: blur(8px);
                padding: 0.5rem 1rem;
                border-radius: 0.5rem;
                border: 1px solid rgba(255,255,255,0.1);
                display: flex;
                align-items: center;
                gap: 0.75rem;
                font-size: 0.9rem;
            }

            .toolbar { display: flex; gap: 1rem; }
            .btn {
                background: rgba(31, 41, 55, 0.8);
                color: #fff;
                border: 1px solid rgba(255,255,255,0.1);
                padding: 0.5rem 1rem;
                border-radius: 0.5rem;
                font-size: 0.85rem;
                font-weight: 500;
                cursor: pointer;
                transition: all 0.2s;
                text-decoration: none;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            .btn:hover { background: rgba(55, 65, 81, 1); border-color: var(--primary); }
            .btn-primary { background: var(--primary); border-color: var(--primary); }
            
            #roi-canvas { position: absolute; top: 0; left: 0; pointer-events: none; }
            
            select.btn { appearance: none; padding-right: 2rem; background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' fill='none' viewBox='0 0 24 24' stroke='white'%3E%3Cpath stroke-linecap='round' stroke-linejoin='round' stroke-width='2' d='dp 19l-7 7-7-7'/%3E%3C/svg%3E"); background-repeat: no-repeat; background-position: right 0.75rem center; background-size: 1rem; }
        </style>
    </head>
    <body>
        <div class="header">
            <div class="logo">
                <div class="logo-dot"></div>
                ANPR SURVEILLANCE CENTER
            </div>
            <div class="toolbar">
                <a href="/test" class="btn">🧪 Test Model</a>
                <a href="/review" class="btn">📋 Review Queue</a>
                <select id="cam-selector" class="btn">
                    <!-- Populated by JS -->
                </select>
                <button id="config-roi" class="btn">📐 Config Zone</button>
                <button id="toggle-detection" class="btn">🛑 Pause AI</button>
                <button id="save-roi" class="btn btn-primary" style="display:none;">💾 Save</button>
                <button id="cancel-roi" class="btn" style="display:none;">Cancel</button>
            </div>
        </div>

        <div class="main-layout">
            <div class="viewport">
                <div class="stream-container" id="stream-container">
                    <div class="stream-overlay">
                        <span id="active-cam-name">Camera_1</span>
                        <span id="stream-type-badge" style="font-size: 0.7rem; color: #3b82f6; border: 1px solid #3b82f6; padding: 0 4px; border-radius: 4px; margin-left: 5px;">SUBSTREAM</span>
                        <span style="color: #10b981">● LIVE</span>
                    </div>
                    <img id="main-stream" class="stream-img" src="/stream/Camera_1">
                    <div id="flash-overlay" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; background: #fff; opacity: 0; pointer-events: none; transition: opacity 0.1s; z-index: 100;"></div>
                    <canvas id="roi-canvas"></canvas>
                    <button id="manual-capture-btn" class="btn btn-primary" style="position: absolute; bottom: 2rem; left: 50%; transform: translateX(-50%); padding: 1rem 2rem; border-radius: 3rem; font-size: 1rem; box-shadow: 0 10px 25px rgba(59, 130, 246, 0.5); display: none;">📷 CAPTURE</button>
                </div>
            </div>

            <div class="sidebar">
                <div class="sidebar-header">
                    RECENT DETECTIONS
                    <span style="font-size: 0.75rem; color: var(--primary);">REAL-TIME</span>
                </div>
                <div class="detection-list" id="detection-list">
                    <!-- Dynamic detections -->
                </div>
            </div>
        </div>

        <script>
            const cameras = {{ cameras_json }};
            const selector = document.getElementById('cam-selector');
            const mainStream = document.getElementById('main-stream');
            const camNameDisplay = document.getElementById('active-cam-name');
            const detectionList = document.getElementById('detection-list');
            
            let activeCam = Object.keys(cameras)[0];
            let isConfiguring = false;
            let points = [];

            // Initialize Camera Selector
            Object.keys(cameras).forEach(cid => {
                const opt = document.createElement('option');
                opt.value = cid;
                opt.innerText = cid;
                selector.appendChild(opt);
            });

            selector.onchange = (e) => {
                activeCam = e.target.value;
                mainStream.src = `/stream/${activeCam}`;
                camNameDisplay.innerText = activeCam;
                updateToggleBtn();
            };

            const captureBtn = document.getElementById('manual-capture-btn');
            const flash = document.getElementById('flash-overlay');

            async function updateToggleBtn() {
                const resp = await fetch(`/api/config/status?camera_id=${activeCam}`);
                const data = await resp.json();
                const btn = document.getElementById('toggle-detection');
                if (data.detection_enabled) {
                    btn.innerText = "🛑 Pause AI";
                    btn.classList.remove('btn-primary');
                } else {
                    btn.innerText = "▶️ Resume AI";
                    btn.classList.add('btn-primary');
                }
                
                // Show capture only for Camera 2
                captureBtn.style.display = (activeCam === 'Camera_2') ? 'flex' : 'none';
            }

            async function triggerCapture() {
                flash.style.opacity = '1';
                setTimeout(() => flash.style.opacity = '0', 100);
                
                const resp = await fetch(`/api/capture?camera_id=${activeCam}`, {method: 'POST'});
                const data = await resp.json();
                console.log("Capture triggered:", data);
            }

            captureBtn.onclick = triggerCapture;
            
            document.getElementById('toggle-detection').onclick = async () => {
                await fetch(`/api/config/toggle?camera_id=${activeCam}`, {method: 'POST'});
                updateToggleBtn();
            };

            window.addEventListener('keydown', (e) => {
                if ((e.code === 'Space' || e.key.toLowerCase() === 'c') && activeCam === 'Camera_2') {
                    if (document.activeElement.tagName !== 'INPUT') {
                        e.preventDefault();
                        triggerCapture();
                    }
                }
            });

            updateToggleBtn();

            // ROI Configuration Logic
            const canvas = document.getElementById('roi-canvas');
            const container = document.getElementById('stream-container');

            function syncCanvas() {
                canvas.width = mainStream.clientWidth;
                canvas.height = mainStream.clientHeight;
                canvas.style.top = mainStream.offsetTop + "px";
                canvas.style.left = mainStream.offsetLeft + "px";
            }

            document.getElementById('config-roi').onclick = () => {
                isConfiguring = true;
                points = [];
                syncCanvas();
                document.getElementById('config-roi').style.display = 'none';
                document.getElementById('save-roi').style.display = 'flex';
                document.getElementById('cancel-roi').style.display = 'flex';
                draw();
            };

            document.getElementById('cancel-roi').onclick = () => {
                isConfiguring = false;
                document.getElementById('config-roi').style.display = 'flex';
                document.getElementById('save-roi').style.display = 'none';
                document.getElementById('cancel-roi').style.display = 'none';
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);
            };

            mainStream.onclick = (e) => {
                if (!isConfiguring) return;
                const rect = mainStream.getBoundingClientRect();
                const x = (e.clientX - rect.left) / rect.width;
                const y = (e.clientY - rect.top) / rect.height;
                if (points.length < 4) {
                    points.push([x, y]);
                    draw();
                }
            };

            function draw() {
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.strokeStyle = '#3b82f6';
                ctx.fillStyle = '#3b82f6';
                ctx.lineWidth = 3;

                points.forEach(p => {
                    ctx.beginPath();
                    ctx.arc(p[0] * canvas.width, p[1] * canvas.height, 5, 0, Math.PI * 2);
                    ctx.fill();
                });

                if (points.length > 1) {
                    ctx.beginPath();
                    ctx.moveTo(points[0][0] * canvas.width, points[0][1] * canvas.height);
                    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0] * canvas.width, points[i][1] * canvas.height);
                    if (points.length === 4) ctx.closePath();
                    ctx.stroke();
                }
            }

            document.getElementById('save-roi').onclick = async () => {
                if (points.length !== 4) return alert("Select 4 points");
                await fetch(`/api/config/roi?camera_id=${activeCam}`, {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({roi_zone: points})
                });
                document.getElementById('cancel-roi').onclick();
            };

            // Real-time Detection List Fetching
            async function updateDetections() {
                try {
                    const resp = await fetch('/detections');
                    const data = await resp.json();
                    
                    const currentIds = Array.from(detectionList.children).map(c => c.dataset.id);
                    
                    data.forEach((d, i) => {
                        if (!currentIds.includes(String(d.id))) {
                            const card = document.createElement('div');
                            card.className = 'detection-card';
                            card.dataset.id = d.id;
                            card.innerHTML = `
                                <img src="/api/image?path=${d.crop_path}" class="detection-thumb" onerror="this.src='https://via.placeholder.com/80x40?text=Plate'">
                                <div class="detection-info">
                                    <div class="detection-plate">${d.plate_text}</div>
                                    <div class="detection-time">${new Date(d.timestamp).toLocaleTimeString()}</div>
                                </div>
                                <div style="font-size: 0.7rem; color: #10b981">${(d.confidence*100).toFixed(0)}%</div>
                            `;
                            detectionList.prepend(card);
                            
                            // Keep only top 50
                            if (detectionList.children.length > 50) {
                                detectionList.removeChild(detectionList.lastChild);
                            }
                        }
                    });
                } catch (e) { console.error("Update error", e); }
            }

            setInterval(updateDetections, 2000);
            updateDetections();
            window.onresize = syncCanvas;
            setTimeout(syncCanvas, 1000);
        </script>
    </body>
    </html>
    """
    import json
    content = content.replace("{{ cameras_json }}", json.dumps(config.CAMERAS))
    return HTMLResponse(content=content)

@app.post("/api/capture")
async def trigger_capture(camera_id: str = "Camera_2"):
    """API endpoint to trigger a high-resolution mainstream capture."""
    return await ai_processor.manual_capture(camera_id)

@app.post("/api/review/confirm")
async def confirm_review(data: dict):
    """
    Finalize a review entry:
    1. Update ground truth text
    2. Save the plate CROP image to dataset/images/ for fine-tuning
    3. Update PaddleOCR master label file (rec_gt_train.txt)
    4. Append to CSV audit log
    """
    plate_text = data.get("plate_text", "").upper().strip()
    image_path = data.get("image_path")  # Path to the plate crop in detections_crops/
    camera_id = data.get("camera_id", "Unknown")
    
    if not plate_text or not image_path:
        return {"status": "error", "message": "Missing data"}

    # 1. Ensure dataset directories exist
    os.makedirs(os.path.join(config.DATASET_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(config.DATASET_DIR, "labels"), exist_ok=True)

    # 2. Dataset Pathing — use consistent naming
    base_name = os.path.basename(image_path).replace(".jpg", "")
    dataset_img_name = f"{base_name}.jpg"
    dataset_img_path = os.path.join(config.DATASET_DIR, "images", dataset_img_name)
    label_path = os.path.join(config.DATASET_DIR, "labels", f"{base_name}.txt")
    
    # 3. Copy the plate crop (NOT the full frame) — PaddleOCR rec training needs
    #    tightly cropped text images, not full surveillance frames.
    plate_crop = cv2.imread(image_path)
    if plate_crop is not None:
        cv2.imwrite(dataset_img_path, plate_crop)
        
        # Save ground truth label as individual file
        with open(label_path, "w") as f:
            f.write(plate_text)
            
        # 4. Update PaddleOCR master label file (rec_gt_train.txt)
        #    Format: relative_path\tlabel  (path relative to dataset dir)
        master_label_file = os.path.join(config.DATASET_DIR, "rec_gt_train.txt")
        line = f"images/{dataset_img_name}\t{plate_text}\n"
        with open(master_label_file, "a") as f:
            f.write(line)
            
        # 5. Master CSV Logging
        csv_file = os.path.join(config.DATASET_DIR, "dataset_log.csv")
        file_exists = os.path.isfile(csv_file)
        with open(csv_file, "a") as f:
            if not file_exists:
                f.write("filename,plate_text,camera_id,timestamp,corrected\n")
            timestamp = datetime.datetime.now().isoformat()
            f.write(f"{base_name},{plate_text},{camera_id},{timestamp},True\n")
    else:
        return {"status": "error", "message": f"Image not found: {image_path}"}

    return {"status": "ok", "message": "Added to dataset"}

@app.get("/api/dataset/stats")
async def get_dataset_stats():
    """Return count of samples in the dataset."""
    try:
        count = len(os.listdir(os.path.join(config.DATASET_DIR, "labels")))
        return {"total_samples": count}
    except:
        return {"total_samples": 0}

@app.get("/review")
async def review_dashboard():
    """Human-in-the-loop dashboard for correcting OCR samples with premium design."""
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ANPR | Review Queue</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #10b981;
                --primary-dark: #059669;
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text: #f8fafc;
                --text-muted: #94a3b8;
                --danger: #ef4444;
            }
            
            body { 
                background: var(--bg); 
                color: var(--text); 
                font-family: 'Outfit', sans-serif; 
                margin: 0; 
                min-height: 100vh;
                background-image: radial-gradient(circle at top right, #064e3b 0%, transparent 25%),
                                radial-gradient(circle at bottom left, #064e3b 0%, transparent 25%);
            }
            
            .nav { 
                background: rgba(30, 41, 59, 0.8); 
                backdrop-filter: blur(12px);
                padding: 1rem 2rem; 
                display: flex; 
                justify-content: center;
                gap: 2rem; 
                border-bottom: 1px solid rgba(255,255,255,0.05);
                position: sticky;
                top: 0;
                z-index: 100;
            }
            
            .nav a { 
                color: var(--text-muted); 
                text-decoration: none; 
                font-weight: 500; 
                transition: 0.2s;
                font-size: 0.9rem;
            }
            
            .nav a:hover, .nav a.active { color: var(--text); }
            .nav a.active { color: #10b981; border-bottom: 2px solid #10b981; padding-bottom: 4px; }

            .container { 
                max-width: 1200px; 
                margin: 3rem auto; 
                padding: 0 1.5rem; 
            }

            .header {
                text-align: center;
                margin-bottom: 3rem;
            }

            .header h1 {
                font-size: 2.5rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
                background: linear-gradient(to right, #10b981, #34d399);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .header p { color: var(--text-muted); font-size: 1.1rem; }

            .queue-grid {
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
            }

            .sample-card { 
                background: var(--card-bg); 
                border-radius: 1.5rem; 
                padding: 1.5rem; 
                display: grid;
                grid-template-columns: 350px 1fr 250px;
                gap: 2rem;
                align-items: center; 
                border: 1px solid rgba(255,255,255,0.05);
                box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
                transition: transform 0.2s;
            }

            @media (max-width: 1024px) {
                .sample-card { grid-template-columns: 1fr; }
                .sample-img { width: 100% !important; }
            }

            .sample-img { 
                width: 350px; 
                height: 120px; 
                object-fit: contain; 
                border-radius: 0.75rem;
                background: #000;
                border: 1px solid rgba(255,255,255,0.1);
            }

            .info-panel h3 { margin: 0 0 0.5rem 0; font-size: 1.2rem; }
            .metrics { display: flex; gap: 0.8rem; margin-bottom: 1rem; }
            
            .badge { 
                padding: 0.25rem 0.75rem; 
                border-radius: 2rem; 
                font-size: 0.75rem; 
                font-weight: 600;
                background: rgba(255,255,255,0.05);
            }
            .badge-low { color: #ef4444; background: rgba(239, 68, 68, 0.1); }
            .badge-mid { color: #f59e0b; background: rgba(245, 158, 11, 0.1); }
            .badge-high { color: #10b981; background: rgba(16, 185, 129, 0.1); }

            .prediction-box {
                font-size: 0.9rem;
                color: var(--text-muted);
            }
            .prediction-val {
                font-size: 1.8rem;
                font-weight: 600;
                color: #10b981;
                margin-top: 0.2rem;
            }

            .controls {
                display: flex;
                flex-direction: column;
                gap: 0.8rem;
            }

            .correction-input {
                background: #0f172a;
                border: 1px solid #334155;
                color: #fff;
                padding: 0.8rem;
                border-radius: 0.5rem;
                font-size: 1.2rem;
                font-family: 'Outfit', sans-serif;
                font-weight: 600;
                text-align: center;
                text-transform: uppercase;
            }

            .correction-input:focus {
                outline: none;
                border-color: var(--primary);
                box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.2);
            }

            .btn {
                padding: 0.8rem;
                border: none;
                border-radius: 0.5rem;
                cursor: pointer;
                font-weight: 600;
                transition: 0.2s;
                font-family: 'Outfit', sans-serif;
            }

            .btn-approve { background: var(--primary); color: white; }
            .btn-approve:hover { background: var(--primary-dark); transform: translateY(-1px); }
            
            .btn-reject { background: transparent; color: var(--text-muted); border: 1px solid #334155; }
            .btn-reject:hover { background: rgba(239, 68, 68, 0.1); color: #ef4444; border-color: #ef4444; }

            .empty-state {
                text-align: center;
                padding: 5rem;
                color: var(--text-muted);
            }
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/">📡 Live Stream</a>
            <a href="/review" class="active">📋 Review Queue</a>
            <a href="/test">🧪 Test Lab</a>
        </div>

        <div class="container">
            <div class="header">
                <h1>Review & Refine</h1>
                <p>Curate your AI's learning data by approving or correcting OCR samples.</p>
            </div>
            
            <div id="queue-list" class="queue-grid">
                <div class="empty-state">Scanning database for pending samples...</div>
            </div>
        </div>

        <script>
            async function loadQueue() {
                const resp = await fetch('/api/review/queue');
                const samples = await resp.json();
                const list = document.getElementById('queue-list');
                
                if (samples.length === 0) {
                    list.innerHTML = `
                        <div class="empty-state">
                            <div style="font-size: 3rem; margin-bottom: 1rem;">✨</div>
                            <h3>Queue is Empty</h3>
                            <p>All samples have been reviewed. Good job!</p>
                        </div>
                    `;
                    return;
                }

                list.innerHTML = '';
                samples.forEach(s => {
                    let confClass = 'badge-high';
                    if (s.confidence < 0.6) confClass = 'badge-low';
                    else if (s.confidence < 0.85) confClass = 'badge-mid';

                    const card = document.createElement('div');
                    card.className = 'sample-card';
                    card.innerHTML = `
                        <img src="/api/image?path=${s.image_path}" class="sample-img">
                        <div class="info-panel">
                            <h3>Track: ${s.track_id}</h3>
                            <div class="metrics">
                                <span class="badge ${confClass}">Conf: ${(s.confidence*100).toFixed(1)}%</span>
                                <span class="badge">Consistency: ${(s.fuzzy_score*100).toFixed(1)}%</span>
                                <span class="badge">Model: ${s.model_version}</span>
                            </div>
                            <div class="prediction-box">
                                AI PREDICTION
                                <div class="prediction-val">${s.prediction}</div>
                            </div>
                        </div>
                        <div class="controls">
                            <input type="text" class="correction-input" id="correct-${s.id}" value="${s.prediction}">
                            <button class="btn btn-approve" onclick="approve(${s.id}, '${s.image_path}', '${s.camera_id}')">Confirm & Add to Dataset</button>
                            <button class="btn btn-reject" onclick="reject(${s.id})">Discard Sample</button>
                        </div>
                    `;
                    list.appendChild(card);
                });
            }

            async function approve(id, imagePath, cameraId) {
                const text = document.getElementById(`correct-${id}`).value;
                const btn = event.target;
                btn.disabled = true;
                btn.innerText = "Saving...";
                
                await fetch(`/api/review/approve/${id}?text=${text}&image_path=${imagePath}&camera_id=${cameraId}`, {method: 'POST'});
                loadQueue();
            }

            async function reject(id) {
                const btn = event.target;
                btn.disabled = true;
                await fetch(`/api/review/reject/${id}`, {method: 'POST'});
                loadQueue();
            }

            loadQueue();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=content)

@app.get("/api/image")
async def get_image(path: str):
    from fastapi.responses import FileResponse
    return FileResponse(path)

@app.get("/api/review/queue")
async def get_review_queue():
    import aiosqlite
    async with aiosqlite.connect(os.getenv("DB_PATH")) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM review_queue WHERE reviewed = 0 ORDER BY timestamp DESC") as cursor:
            return [dict(row) for row in await cursor.fetchall()]

@app.post("/api/review/approve/{id}")
async def approve_sample(id: int, text: str, image_path: str, camera_id: str = "Unknown"):
    """
    Unified Approval:
    1. Update DB status (corrected_text, reviewed, approved)
    2. Copy the plate CROP to dataset/images/ for fine-tuning
    3. Append to PaddleOCR master label file
    """
    corrected = text.upper().strip()

    import aiosqlite
    async with aiosqlite.connect(os.getenv("DB_PATH")) as db:
        await db.execute(
            "UPDATE review_queue SET corrected_text = ?, reviewed = 1, approved = 1 WHERE id = ?",
            (corrected, id)
        )
        await db.commit()
    
    # Ensure dataset directories exist
    os.makedirs(os.path.join(config.DATASET_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(config.DATASET_DIR, "labels"), exist_ok=True)

    # Copy the plate crop (NOT full frame) to the dataset
    base_name = os.path.basename(image_path).replace(".jpg", "")
    dataset_img_name = f"{base_name}.jpg"
    dataset_img_path = os.path.join(config.DATASET_DIR, "images", dataset_img_name)
    label_path = os.path.join(config.DATASET_DIR, "labels", f"{base_name}.txt")
    
    plate_crop = cv2.imread(image_path)
    if plate_crop is not None:
        cv2.imwrite(dataset_img_path, plate_crop)
        with open(label_path, "w") as f:
            f.write(corrected)
        
        # PaddleOCR Training Format: relative_path\tlabel
        master_label_file = os.path.join(config.DATASET_DIR, "rec_gt_train.txt")
        with open(master_label_file, "a") as f:
            f.write(f"images/{dataset_img_name}\t{corrected}\n")
    else:
        logger.warning(f"Approve: image not found at {image_path}")
            
    return {"status": "ok"}

@app.post("/api/review/reject/{id}")
async def reject_sample(id: int):
    import aiosqlite
    async with aiosqlite.connect(os.getenv("DB_PATH")) as db:
        await db.execute("UPDATE review_queue SET reviewed = 1, approved = 0 WHERE id = ?", (id,))
        await db.commit()
    return {"status": "ok"}

async def process_manual_image(file: UploadFile):
    """Internal helper to process a single uploaded image."""
    # 1. Save temporary file
    ts = int(time.time() * 1000)
    temp_path = f"detections_crops/test_{ts}.jpg"
    os.makedirs("detections_crops", exist_ok=True)
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2. Read image
    frame = cv2.imread(temp_path)
    if frame is None:
        return {"status": "error", "message": f"Invalid format: {file.filename}"}

    # 3. Process with AI
    raw_plates = parse_boxes(ai_processor.detector.detect_plates(frame))
    
    results = []
    for p in raw_plates:
        px1, py1, px2, py2 = map(int, p["bbox"])
        plate_crop = frame[py1:py2, px1:px2]
        
        if plate_crop.size > 0:
            read_text, conf, _ = read_plate(plate_crop)
            if read_text:
                # Log to DB as a manual test event
                await log_detection_event(read_text, conf, temp_path)
                
                # ALSO add to Review Queue (Active Learning) as requested
                await log_review_sample(
                    image_path=temp_path,
                    prediction=read_text,
                    confidence=float(conf),
                    fuzzy_score=1.0, # Manual test is considered high-intent
                    track_id=f"manual_{ts}",
                    model_v=ai_processor.model_registry.registry.get("active_version", "v1")
                )
                
                results.append({
                    "plate": read_text,
                    "confidence": float(conf),
                    "bbox": p["bbox"]
                })

    return {
        "status": "ok",
        "filename": file.filename,
        "detections_found": len(results),
        "results": results,
        "image_url": f"/api/image?path={temp_path}"
    }

@app.post("/api/test/upload")
async def test_uploaded_image(file: UploadFile = File(...)):
    """Process a single manually uploaded image."""
    res = await process_manual_image(file)
    if res["status"] == "error":
        return JSONResponse(res, status_code=400)
    return res

@app.post("/api/test/bulk")
async def bulk_test_images(files: list[UploadFile] = File(...)):
    """Process multiple images in bulk."""
    all_results = []
    for file in files:
        res = await process_manual_image(file)
        all_results.append(res)
    return {"status": "ok", "total_files": len(files), "details": all_results}

@app.post("/api/config/roi")
async def update_roi(camera_id: str, data: dict):
    """Update and persist the detection ROI for a specific camera."""
    import config
    new_roi = [tuple(p) for p in data.get("roi_zone", [])]
    if len(new_roi) == 4:
        config.save_settings(camera_id, roi_zone=new_roi)
        logger.info(f"Detection Zone Updated for {camera_id}.")
        return {"status": "ok"}
    return {"status": "failed", "message": "ROI must have 4 points"}

@app.get("/api/config/status")
async def get_config_status(camera_id: str):
    import config
    return config.load_settings(camera_id)

@app.post("/api/config/toggle")
async def toggle_detection(camera_id: str):
    import config
    current = config.load_settings(camera_id)
    new_state = not current["detection_enabled"]
    config.save_settings(camera_id, detection_enabled=new_state)
    logger.info(f"Detection {'Enabled' if new_state else 'Disabled'} for {camera_id}")
    return {"status": "ok", "detection_enabled": new_state}

@app.post("/api/model/reload")
async def reload_model(version: str = "active", path: str = None):
    """Hot-swap the OCR recognition model without restarting the server.
    
    Args:
        version: Named version from model registry (e.g. 'v2')
        path:    Direct path to model dir (e.g. 'output/pak_plates_v2')
                 Takes priority over version if provided.
    """
    if not ai_processor:
        return {"status": "failed", "message": "AI processor not initialized"}

    # Resolve model directory
    if path and os.path.isdir(path):
        model_dir = path
    elif version == "active":
        model_dir = ai_processor.model_registry.get_active_path()
    else:
        # Check both models/ and output/ directories
        candidates = [
            os.path.join("models", version),
            os.path.join("output", version),
        ]
        model_dir = next((c for c in candidates if os.path.isdir(c)), None)

    if not model_dir or not os.path.isdir(model_dir):
        return {"status": "failed", "message": f"Model directory not found: {model_dir or version}"}

    try:
        init_ocr(rec_model_dir=model_dir)
        if version != "active":
            ai_processor.model_registry.set_active(version)

        # Clear stabilized IDs so all vehicles are re-evaluated with the new model
        with ai_processor.lock:
            ai_processor.stabilized_ids.clear()
            ai_processor.ocr_history.clear()

        logger.info(f"Model hot-swapped to: {model_dir}")
        return {"status": "reloaded", "version": version, "path": model_dir}
    except Exception as e:
        logger.error(f"Model reload failed: {e}", exc_info=True)
        return {"status": "failed", "message": str(e)}

@app.get("/stream/{camera_id}")
async def video_feed(camera_id: str):
    return StreamingResponse(
        gen_frames(camera_id), 
        media_type="multipart/x-mixed-replace;boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0"
        }
    )

@app.get("/health")
async def health_check():
    """System health status."""
    renderer_status = "0"
    if stream_renderer:
        fps_vals = [f"{v:.1f}" for v in stream_renderer.actual_fps.values()]
        renderer_status = ", ".join(fps_vals) if fps_vals else "0"
        
    return {
        "status": "healthy",
        "ai_active": ai_processor is not None,
        "renderer_fps": renderer_status,
        "uptime": str(datetime.datetime.now())
    }

@app.get("/detections")
async def get_detections():
    import aiosqlite
    async with aiosqlite.connect(os.getenv("DB_PATH")) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM detections ORDER BY timestamp DESC LIMIT 50") as cursor:
            return [dict(row) for row in await cursor.fetchall()]

@app.get("/test")
async def test_lab_page():
    """Manual image testing lab UI with premium design."""
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ANPR | Model Test Lab</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #3b82f6;
                --primary-dark: #2563eb;
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text: #f8fafc;
                --text-muted: #94a3b8;
                --success: #10b981;
                --danger: #ef4444;
            }
            
            body { 
                background: var(--bg); 
                color: var(--text); 
                font-family: 'Outfit', sans-serif; 
                margin: 0; 
                min-height: 100vh;
                background-image: radial-gradient(circle at top right, #1e3a8a 0%, transparent 25%),
                                radial-gradient(circle at bottom left, #1e3a8a 0%, transparent 25%);
            }
            
            .nav { 
                background: rgba(30, 41, 59, 0.8); 
                backdrop-filter: blur(12px);
                padding: 1rem 2rem; 
                display: flex; 
                justify-content: center;
                gap: 2rem; 
                border-bottom: 1px solid rgba(255,255,255,0.05);
                position: sticky;
                top: 0;
                z-index: 100;
            }
            
            .nav a { 
                color: var(--text-muted); 
                text-decoration: none; 
                font-weight: 500; 
                transition: 0.2s;
                font-size: 0.9rem;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            
            .nav a:hover, .nav a.active { color: var(--text); }
            .nav a.active { color: var(--primary); }

            .container { 
                max-width: 1000px; 
                margin: 3rem auto; 
                padding: 0 1.5rem; 
            }

            .header {
                text-align: center;
                margin-bottom: 3rem;
            }

            .header h1 {
                font-size: 2.5rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
                background: linear-gradient(to right, #fff, #94a3b8);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }

            .header p {
                color: var(--text-muted);
                font-size: 1.1rem;
            }

            .upload-section {
                background: var(--card-bg);
                border-radius: 1.5rem;
                padding: 3rem;
                border: 1px solid rgba(255,255,255,0.05);
                box-shadow: 0 20px 25px -5px rgba(0,0,0,0.1), 0 10px 10px -5px rgba(0,0,0,0.04);
                text-align: center;
            }

            .upload-box { 
                border: 2px dashed #334155; 
                padding: 4rem 2rem; 
                border-radius: 1rem; 
                cursor: pointer; 
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                background: rgba(15, 23, 42, 0.3);
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 1rem;
            }

            .upload-box:hover { 
                border-color: var(--primary); 
                background: rgba(59, 130, 246, 0.05);
                transform: translateY(-2px);
            }

            .upload-icon {
                font-size: 3rem;
                color: var(--primary);
                opacity: 0.8;
            }

            .upload-box h3 { margin: 0; font-weight: 600; }
            .upload-box p { margin: 0; color: var(--text-muted); font-size: 0.9rem; }

            .main-content {
                display: grid;
                grid-template-columns: 1fr;
                gap: 2rem;
                margin-top: 2rem;
            }

            @media (min-width: 768px) {
                .main-content { grid-template-columns: 1.5fr 1fr; }
            }

            #preview-container {
                background: var(--card-bg);
                border-radius: 1rem;
                padding: 1rem;
                border: 1px solid rgba(255,255,255,0.05);
                display: none;
                overflow: hidden;
            }

            #preview { 
                width: 100%; 
                border-radius: 0.5rem; 
                display: block;
            }

            .results-panel {
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }

            .result-card { 
                background: var(--card-bg); 
                padding: 1.5rem; 
                border-radius: 1rem;
                border: 1px solid rgba(255,255,255,0.05);
                border-left: 4px solid var(--success);
                animation: slideIn 0.4s ease-out;
                position: relative;
            }

            @keyframes slideIn {
                from { opacity: 0; transform: translateX(20px); }
                to { opacity: 1; transform: translateX(0); }
            }

            .result-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.5rem;
            }

            .plate-text {
                font-size: 1.5rem;
                font-weight: 600;
                color: var(--success);
                letter-spacing: 1px;
            }

            .conf-pill {
                background: rgba(16, 185, 129, 0.1);
                color: var(--success);
                padding: 0.25rem 0.75rem;
                border-radius: 2rem;
                font-size: 0.8rem;
                font-weight: 600;
            }

            .status-badge {
                font-size: 0.75rem;
                color: var(--text-muted);
                display: flex;
                align-items: center;
                gap: 0.4rem;
                margin-top: 0.5rem;
            }

            .status-icon {
                width: 8px;
                height: 8px;
                border-radius: 50%;
                background: var(--success);
                box-shadow: 0 0 8px var(--success);
            }

            .loading-overlay {
                display: none;
                position: fixed;
                inset: 0;
                background: rgba(15, 23, 42, 0.8);
                backdrop-filter: blur(4px);
                z-index: 1000;
                justify-content: center;
                align-items: center;
                flex-direction: column;
                gap: 1.5rem;
            }

            .spinner {
                width: 50px;
                height: 50px;
                border: 3px solid rgba(59, 130, 246, 0.1);
                border-top: 3px solid var(--primary);
                border-radius: 50%;
                animation: spin 1s linear infinite;
            }

            @keyframes spin { to { transform: rotate(360deg); } }

            .btn-home {
                display: inline-flex;
                align-items: center;
                gap: 0.5rem;
                color: var(--text-muted);
                text-decoration: none;
                margin-bottom: 1rem;
                font-size: 0.9rem;
                transition: 0.2s;
            }
            .btn-home:hover { color: var(--text); }
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/">📡 Live Stream</a>
            <a href="/review">📋 Review Queue</a>
            <a href="/test" class="active">🧪 Test Lab</a>
        </div>

        <div class="loading-overlay" id="loading">
            <div class="spinner"></div>
            <p id="loading-text">Analyzing high-resolution plate data...</p>
        </div>

        <div class="container">
            <div class="header">
                <h1>Model Test Lab</h1>
                <p>Upload vehicle images (single or bulk) to validate OCR accuracy and sync with the Review Queue.</p>
            </div>
            
            <div class="upload-section" id="upload-section">
                <div class="upload-box" onclick="document.getElementById('file-input').click()">
                    <div class="upload-icon">📚</div>
                    <h3>Drop images or click to bulk upload</h3>
                    <p>Supports multiple JPG, PNG, WEBP (Max 10MB per file)</p>
                    <input type="file" id="file-input" hidden onchange="uploadImages()" accept="image/*" multiple>
                </div>
            </div>

            <div id="stats-summary" style="display:none; margin-top: 2rem; background: rgba(59, 130, 246, 0.1); padding: 1rem; border-radius: 1rem; border: 1px solid var(--primary); text-align: center;">
                <span id="total-stats" style="font-weight: 600; color: var(--primary);"></span>
            </div>

            <div class="main-content" id="results-grid" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1.5rem; margin-top: 2rem;">
                <!-- Dynamic results will appear here -->
            </div>
        </div>

        <script>
            async function uploadImages() {
                const fileInput = document.getElementById('file-input');
                if (!fileInput.files.length) return;

                const loading = document.getElementById('loading');
                const loadingText = document.getElementById('loading-text');
                const resultsGrid = document.getElementById('results-grid');
                const statsSummary = document.getElementById('stats-summary');
                const totalStats = document.getElementById('total-stats');

                loading.style.display = 'flex';
                loadingText.innerText = `Processing ${fileInput.files.length} images...`;
                resultsGrid.innerHTML = "";
                statsSummary.style.display = 'none';

                const formData = new FormData();
                for (let i = 0; i < fileInput.files.length; i++) {
                    formData.append('files', fileInput.files[i]);
                }

                try {
                    const resp = await fetch('/api/test/bulk', {
                        method: 'POST',
                        body: formData
                    });
                    const data = await resp.json();
                    
                    if (data.status === 'ok') {
                        let totalPlates = 0;
                        
                        data.details.forEach(res => {
                            const wrapper = document.createElement('div');
                            wrapper.style.display = 'flex';
                            wrapper.style.flexDirection = 'column';
                            wrapper.style.gap = '0.5rem';
                            
                            const imgHtml = res.status === 'ok' ? `<img src="${res.image_url}" style="width: 100%; border-radius: 0.5rem; aspect-ratio: 16/9; object-fit: cover; border: 1px solid rgba(255,255,255,0.1)">` : '';
                            
                            let resultsHtml = '';
                            if (res.status === 'ok') {
                                totalPlates += res.detections_found;
                                if (res.detections_found === 0) {
                                    resultsHtml = `<div class="result-card" style="border-left-color: var(--danger); padding: 1rem;"><div class="plate-text" style="font-size: 1rem; color: var(--danger)">No Plates</div></div>`;
                                } else {
                                    res.results.forEach(r => {
                                        resultsHtml += `
                                            <div class="result-card" style="padding: 1rem;">
                                                <div class="result-header">
                                                    <span class="plate-text" style="font-size: 1.1rem;">${r.plate}</span>
                                                    <span class="conf-pill" style="font-size: 0.7rem;">${(r.confidence * 100).toFixed(0)}%</span>
                                                </div>
                                                <div class="status-badge" style="font-size: 0.65rem;">
                                                    <div class="status-icon"></div> Review Queue Sync
                                                </div>
                                            </div>
                                        `;
                                    });
                                }
                            } else {
                                resultsHtml = `<div class="result-card" style="border-left-color: var(--danger); padding: 1rem;"><div class="plate-text" style="font-size: 1rem; color: var(--danger)">Error</div></div>`;
                            }

                            wrapper.innerHTML = `
                                <div style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 0.2rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">${res.filename || 'Unknown'}</div>
                                ${imgHtml}
                                ${resultsHtml}
                            `;
                            resultsGrid.appendChild(wrapper);
                        });

                        statsSummary.style.display = 'block';
                        totalStats.innerText = `✅ Bulk Import Complete: Processed ${data.total_files} files, found ${totalPlates} plates. All samples added to Review Queue.`;
                    }
                } catch (e) {
                    console.error(e);
                    alert("Bulk upload failed. See console for details.");
                } finally {
                    loading.style.display = 'none';
                    fileInput.value = ''; // Reset
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
