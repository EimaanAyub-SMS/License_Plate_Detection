import config # Sets all stability flags and loads .env
import argparse
import datetime
from zoneinfo import ZoneInfo
import cv2
import numpy as np
import threading
import time
import queue
import os
import asyncio
from collections import Counter, deque
import base64
from rapidfuzz import fuzz
from fastapi import FastAPI, BackgroundTasks, File, UploadFile
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil
import subprocess
import sys

# Pakistan Standard Time (UTC+5) — all timestamps use this timezone
_PKT = ZoneInfo("Asia/Karachi")
def now_pkt() -> datetime.datetime:
    """Return current datetime in Pakistan Standard Time (Islamabad)."""
    return datetime.datetime.now(_PKT)

from camera import Camera
from detector import Detector
from alerts import send_telegram_alert
from utils import draw_bbox, parse_boxes, draw_roi, get_sharpness_score
from recorder import VideoRecorder
from logger_config import logger
from database import init_db, log_detection_event, get_vehicle_info, get_recent_events, log_review_sample, get_all_owners, add_owner, register_vehicle, get_registered_vehicles, delete_owner, delete_vehicle
from model_registry import ModelRegistry
from ocr import read_plate, init_ocr
from gate_manager import GateEventManager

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
training_manager = None

class TrainingManager:
    def __init__(self):
        self.process = None
        self.status = "idle" # idle, training, completed, failed
        self.logs = deque(maxlen=500)
        self.start_time = None
        self.thread = None

    def _run_training(self):
        self.status = "training"
        self.start_time = time.time()
        self.logs.append(f"[{now_pkt()}] Starting fine-tuning pipeline...")
        
        try:
            # Launch finetune.py using the current python interpreter
            cmd = [sys.executable, "finetune.py"]
            self.process = subprocess.Popen(
                cmd, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.STDOUT, 
                text=True, 
                bufsize=1, 
                universal_newlines=True
            )
            
            for line in self.process.stdout:
                self.logs.append(line.strip())
                # Periodic log to file or console if needed
            
            self.process.wait()
            if self.process.returncode == 0:
                self.status = "completed"
                self.logs.append(f"[{now_pkt()}] Training COMPLETED successfully.")
            else:
                self.status = "failed"
                self.logs.append(f"[{now_pkt()}] Training FAILED with exit code {self.process.returncode}")
                
        except Exception as e:
            self.status = "failed"
            self.logs.append(f"[{now_pkt()}] Training ERROR: {str(e)}")
        finally:
            self.process = None

    def start(self):
        if self.status == "training":
            return False
        self.logs.clear()
        self.thread = threading.Thread(target=self._run_training, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        if self.process:
            self.process.terminate()
            self.status = "idle"
            self.logs.append(f"[{now_pkt()}] Training STOPPED by user.")
            return True
        return False

    def get_status(self):
        return {
            "status": self.status,
            "logs": list(self.logs),
            "uptime": int(time.time() - self.start_time) if self.start_time and self.status == "training" else 0
        }

class StreamRenderer:
    def __init__(self, fps=30):
        self.latest_jpegs = {} # Dictionary mapping camera_id -> jpeg_buffer
        self.frame_ids = {} # Dictionary mapping camera_id -> frame_id (int)
        self.fps = fps
        self.running = True
        self.lock = threading.Lock()
        self.actual_fps = {} # Per-camera FPS
        self.frame_counts = {} # Per-camera counter for FPS calculation
        self.last_fps_time = time.time()
        self.active_clients = {} # Dictionary mapping camera_id -> active client count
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
                self.frame_ids[cam_id] = 0

        while self.running:
            loop_start = time.time()
            ts_text = now_pkt().strftime("%Y-%m-%d %H:%M:%S")
            
            if ai_processor is None:
                time.sleep(0.5)
                continue

            for cam_id in config.CAMERAS.keys():
                try:
                    # Check if this camera has active streaming clients to conserve major CPU
                    with self.lock:
                        has_clients = self.active_clients.get(cam_id, 0) > 0
                    
                    if not has_clients:
                        # Skip rendering if no one is watching
                        continue
                        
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
                            ret, buffer = cv2.imencode('.jpg', placeholder, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                            if ret:
                                with self.lock:
                                    self.latest_jpegs[cam_id] = buffer.tobytes()
                                    self.frame_ids[cam_id] = self.frame_ids.get(cam_id, 0) + 1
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
                            
                            p_bbox = p.get("plate_bbox")
                            scaled_p_bbox = None
                            if p_bbox:
                                pgx1, pgy1, pgx2, pgy2 = p_bbox
                                scaled_p_bbox = [pgx1*sx, pgy1*sy, pgx2*sx, pgy2*sy]
                                
                            is_placeholder = p.get('is_placeholder', False)
                            draw_bbox(draw_f, scaled_bbox, cid, seen.get(cid), owner, plate_crop=crops.get(cid), is_placeholder=is_placeholder, plate_bbox=scaled_p_bbox)
                    
                    # 2.5 Add System Timestamp (Always fresh)
                    cv2.putText(draw_f, f"{cam_id} | {ts_text}", (20, 40), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    
                    # 3. Encode to JPEG (optimized quality to 75 to reduce size/latency)
                    ret, buffer = cv2.imencode('.jpg', draw_f, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ret:
                        with self.lock:
                            self.latest_jpegs[cam_id] = buffer.tobytes()
                            self.frame_ids[cam_id] = self.frame_ids.get(cam_id, 0) + 1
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

            # Dynamic sleep to precisely target self.fps
            elapsed = time.time() - loop_start
            sleep_time = max(0.002, (1.0 / self.fps) - elapsed)
            time.sleep(sleep_time)

    def get_latest_frame(self, camera_id):
        with self.lock:
            return self.latest_jpegs.get(camera_id), self.frame_ids.get(camera_id, 0)

class ANPRSystem:
    def __init__(self, model_path, db_path, debug=False, conf_thresh=0.15):
        self.gate_managers = {}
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
        self.failed_ocr_attempts = {} # track_id -> int (failed OCR attempts count)
        self.track_last_seen = {}   # cam_id -> {track_id -> timestamp}
        
        # Shared loop for background tasks (Started in a dedicated thread)
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        
        # Ensure dataset directories exist
        os.makedirs(os.path.join("dataset", "images"), exist_ok=True)
        os.makedirs(os.path.join("dataset", "labels"), exist_ok=True)
        
        self.running = True
        self.lock = threading.Lock()
        
        # Frame Buffer for Video Clips (Pre-trigger) — deque for O(1) eviction
        self.buffer_max = 60  # ~3 seconds at 20fps
        self.frame_buffer = deque(maxlen=self.buffer_max)
        
        # Queues
        self.input_queue = queue.Queue(maxsize=1)   # Latest frame for Detection (always newest)
        self.ocr_queue = queue.Queue(maxsize=20)    # Crops for OCR (20 slots feeds 2 worker threads)
        
        # No mainstream/secondary cameras configured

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
                            self.failed_ocr_attempts.pop(sid, None)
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
        """High-speed detection worker using GateEventManager."""
        logger.info("Detection worker started with GateEventManager.")
        while self.running:
            try:
                frame, camera_id = self.input_queue.get(timeout=1.0)
                
                # Load settings
                settings = config.load_settings(camera_id)
                if not settings.get("detection_enabled", True):
                    continue
                
                # Get or create GateEventManager for this camera
                if camera_id not in self.gate_managers:
                    self.gate_managers[camera_id] = GateEventManager(parent=self, camera_id=camera_id)
                
                # Let GateEventManager process the frame
                self.gate_managers[camera_id].process_frame(frame, settings)
                
                # Keep parent's display update for the stream
                with self.lock:
                    self.display_frames[camera_id] = frame
                    self.last_cam_update[camera_id] = time.time()
                    self.frame_buffer.append(frame.copy())
                    
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Detection worker error: {e}", exc_info=True)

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
                car_id, camera_id, plate_crop, vehicle_type = self.ocr_queue.get(timeout=1.0)
                
                # Skip tracks already fully resolved
                if car_id in self.stabilized_ids.get(camera_id, set()):
                    continue

                read_text, conf, _ = read_plate(plate_crop, debug=self.debug)
                if not read_text:
                    with self.lock:
                        self.failed_ocr_attempts[car_id] = self.failed_ocr_attempts.get(car_id, 0) + 1
                        failed_count = self.failed_ocr_attempts[car_id]
                        history_count = len(self.ocr_history.get(camera_id, {}).get(car_id, []))
                    
                    if failed_count + history_count >= 5:
                        with self.lock:
                            if camera_id not in self.stabilized_ids: self.stabilized_ids[camera_id] = set()
                            if camera_id not in self.seen_plates: self.seen_plates[camera_id] = {}
                            if camera_id not in self.seen_crops: self.seen_crops[camera_id] = {}
                            if camera_id not in self.seen_owners: self.seen_owners[camera_id] = {}
                            
                            if car_id not in self.stabilized_ids[camera_id]:
                                self.stabilized_ids[camera_id].add(car_id)
                                self.seen_plates[camera_id][car_id] = "UNREADABLE"
                                self.seen_crops[camera_id][car_id] = plate_crop
                                self.seen_owners[camera_id][car_id] = "Unknown"
                        logger.info(f"Stabilized car_id {car_id} as UNREADABLE after {failed_count + history_count} failed/empty OCR attempts.")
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
                    with self.lock:
                        failed_count = self.failed_ocr_attempts.get(car_id, 0)
                    if failed_count + len(history) >= 5:
                        with self.lock:
                            if camera_id not in self.stabilized_ids: self.stabilized_ids[camera_id] = set()
                            if camera_id not in self.seen_plates: self.seen_plates[camera_id] = {}
                            if camera_id not in self.seen_crops: self.seen_crops[camera_id] = {}
                            if camera_id not in self.seen_owners: self.seen_owners[camera_id] = {}
                            
                            if car_id not in self.stabilized_ids[camera_id]:
                                self.stabilized_ids[camera_id].add(car_id)
                                self.seen_plates[camera_id][car_id] = "UNREADABLE"
                                self.seen_crops[camera_id][car_id] = plate_crop
                                self.seen_owners[camera_id][car_id] = "Unknown"
                        logger.info(f"Stabilized car_id {car_id} as UNREADABLE after {failed_count + len(history)} attempts (failed to cluster).")
                    continue

                # Count fuzzy matches to stabilized candidate
                match_count = len([r for r, _ in history if fuzz.ratio(r, stabilized_text) >= 80])

                # Threshold 1: 2 consistent fuzzy matches OR a single high-confidence hit
                high_conf_hit = conf >= 0.85
                # Threshold 2: 2 exact string matches OR high conf (fast-lock)
                counter = Counter(r for r, _ in history)
                top_count = counter.most_common(1)[0][1] if counter else 0
                fast_lock = top_count >= 2 or match_count >= 2 or conf >= 0.87

                should_stabilize = match_count >= 2 or high_conf_hit or fast_lock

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
                else:
                    with self.lock:
                        failed_count = self.failed_ocr_attempts.get(car_id, 0)
                    if failed_count + len(history) >= 5:
                        with self.lock:
                            if camera_id not in self.stabilized_ids: self.stabilized_ids[camera_id] = set()
                            if camera_id not in self.seen_plates: self.seen_plates[camera_id] = {}
                            if camera_id not in self.seen_crops: self.seen_crops[camera_id] = {}
                            if camera_id not in self.seen_owners: self.seen_owners[camera_id] = {}
                            
                            if car_id not in self.stabilized_ids[camera_id]:
                                self.stabilized_ids[camera_id].add(car_id)
                                self.seen_plates[camera_id][car_id] = "UNREADABLE"
                                self.seen_crops[camera_id][car_id] = plate_crop
                                self.seen_owners[camera_id][car_id] = "Unknown"
                        logger.info(f"Stabilized car_id {car_id} as UNREADABLE after {failed_count + len(history)} inconsistent/un-stabilized OCR attempts.")

                # Fire the DB event exactly once, OUTSIDE any lock
                if fire_event and stable_plate:
                    asyncio.run_coroutine_threadsafe(
                        self.handle_stabilized_plate(car_id, stable_plate, conf, plate_crop, camera_id, vehicle_type),
                        self.loop
                    )

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"OCR worker error: {e}", exc_info=True)

    async def handle_stabilized_plate(self, car_id, plate_text, conf, plate_crop, camera_id="Unknown", vehicle_type="Car"):
        """Log to DB, update owner cache, and trigger active learning / recording."""
        # Deduplication Check: suppress re-logging the same plate seen in the last 30s
        recent_events = await get_recent_events(30)
        cam_recent = [(lp, ts) for lp, ts in recent_events]
        if any(fuzz.ratio(plate_text, lp) >= 75 for lp, _ in cam_recent):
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
        await log_detection_event(plate_text, conf, crop_path, camera_id=camera_id, vehicle_type=vehicle_type)
        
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
            video_name = f"{plate_text}_{now_pkt().strftime('%Y%m%d_%H%M%S')}.avi"
            self.recorder.save_clip(video_name, frame_snapshot)

        if info and info['is_blacklisted']:
            await send_telegram_alert(f"🚨 BLACKLIST: {plate_text} (Owner: {owner_name})", crop_path)

    def update_frame(self, frame, camera_id):
        """Update the input queue, shared display frames, and the rolling frame buffer."""
        # Only queue for detection if enabled
        settings = config.load_settings(camera_id)
        if settings.get("detection_enabled", True):
            try:
                # Put a copy of the frame to prevent raw buffer changes across threads
                self.input_queue.put_nowait((frame.copy(), camera_id))
            except queue.Full:
                pass

        with self.lock:
            self.display_frames[camera_id] = frame
            self.last_cam_update[camera_id] = time.time()
            # Maintain a rolling pre-trigger buffer for video clip saving
            # deque(maxlen=...) evicts oldest entry automatically — O(1)
            self.frame_buffer.append(frame.copy())



async def gen_frames(camera_id):
    """Adaptive MJPEG stream generator for a specific camera.

    Industry-standard improvements over a naive fixed-sleep generator:
      - Frame deduplication  : only yields when the renderer has produced a NEW frame
                               (detected via a clean frame sequence counter).
                               This prevents the browser from re-rendering the same JPEG
                               when the AI pipeline is slower than the target FPS.
      - Adaptive sleep       : accounts for the real time spent in each loop iteration so
                               that frame delivery stays consistently close to TARGET_FPS
                               regardless of transient load spikes or slow awaits.
    """
    _TARGET_FPS   = 25
    _FRAME_INTERVAL = 1.0 / _TARGET_FPS   # 40 ms ideal cadence
    _MIN_SLEEP    = 0.004                  # never busy-spin faster than 250 Hz

    yield_count  = 0
    yield_start  = time.monotonic()
    last_frame_id = -1                    # dedup tracker
    last_yield_t = time.monotonic()

    logger.info(f"New stream client connected: {camera_id}")

    # Register active streaming client
    if stream_renderer:
        with stream_renderer.lock:
            stream_renderer.active_clients[camera_id] = (
                stream_renderer.active_clients.get(camera_id, 0) + 1
            )
            logger.info(
                f"Active clients for {camera_id}: "
                f"{stream_renderer.active_clients[camera_id]}"
            )

    try:
        while True:
            loop_start = time.monotonic()

            if stream_renderer is None:
                await asyncio.sleep(0.1)
                continue

            buffer, frame_id = stream_renderer.get_latest_frame(camera_id)
            if buffer:
                # ── Frame deduplication ───────────────────────────────────
                # Compare frame_id sequence counter rather than hashing.
                if frame_id != last_frame_id:
                    yield (
                        b'--frame\r\n'
                        b'Content-Type: image/jpeg\r\n\r\n'
                        + buffer
                        + b'\r\n'
                    )
                    last_frame_id = frame_id
                    last_yield_t = time.monotonic()

                    yield_count += 1
                    if yield_count % 100 == 0:
                        elapsed = time.monotonic() - yield_start
                        if elapsed > 0:
                            logger.debug(
                                f"Stream {camera_id}: "
                                f"{100 / elapsed:.1f} FPS delivered to client"
                            )
                        yield_start = time.monotonic()

            # ── Adaptive sleep ────────────────────────────────────────────
            # Compute how much of the 40ms budget we already consumed and
            # sleep only the remainder.  This keeps delivery cadence stable
            # even when the buffer fetch or yield itself takes variable time.
            elapsed_this_iter = time.monotonic() - loop_start
            sleep_time = max(_MIN_SLEEP, _FRAME_INTERVAL - elapsed_this_iter)
            await asyncio.sleep(sleep_time)

    except asyncio.CancelledError:
        # Client disconnected — this is normal, exit cleanly.
        pass
    except Exception as e:
        logger.error(
            f"Unexpected error in gen_frames for {camera_id}: {e}",
            exc_info=True,
        )
    finally:
        logger.info(f"Stream client disconnected: {camera_id}")
        if stream_renderer:
            with stream_renderer.lock:
                stream_renderer.active_clients[camera_id] = max(
                    0,
                    stream_renderer.active_clients.get(camera_id, 0) - 1,
                )
                logger.info(
                    f"Active clients for {camera_id} remaining: "
                    f"{stream_renderer.active_clients[camera_id]}"
                )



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
    
    # Initialize Training Manager
    global training_manager
    training_manager = TrainingManager()
    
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
                <a href="/review" class="btn">📋 Review Queue</a>
                <a href="/management" class="btn">👤 Management</a>
                <a href="/train" class="btn">🧠 AI Lab</a>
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
                    <!-- Stream health: reconnecting overlay (hidden by default) -->
                    <div id="reconnect-overlay" style="
                        display: none;
                        position: absolute; top: 0; left: 0; width: 100%; height: 100%;
                        background: rgba(11, 15, 26, 0.85);
                        backdrop-filter: blur(6px);
                        z-index: 200;
                        flex-direction: column;
                        align-items: center;
                        justify-content: center;
                        gap: 1rem;
                        color: #f3f4f6;
                        font-family: 'Outfit', sans-serif;
                    ">
                        <div style="width: 48px; height: 48px; border: 3px solid rgba(59,130,246,0.3); border-top-color: #3b82f6; border-radius: 50%; animation: spin 0.9s linear infinite;"></div>
                        <div style="font-size: 1rem; font-weight: 500; color: #9ca3af;">Reconnecting to stream&hellip;</div>
                        <div id="reconnect-cam-label" style="font-size: 0.75rem; color: #4b5563;"></div>
                    </div>
                    <style>@keyframes spin { to { transform: rotate(360deg); } }</style>
                    <canvas id="roi-canvas"></canvas>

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

            function formatDetectionTime(ts) {
                const date = new Date(ts);
                const now = new Date();
                
                const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
                const yesterday = new Date(today);
                yesterday.setDate(yesterday.getDate() - 1);
                
                const compareDate = new Date(date.getFullYear(), date.getMonth(), date.getDate());
                
                const timeStr = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
                
                if (compareDate.getTime() === today.getTime()) {
                    return timeStr;
                } else if (compareDate.getTime() === yesterday.getTime()) {
                    return `Yesterday, ${timeStr}`;
                } else {
                    const dateStr = date.toLocaleDateString([], { month: 'short', day: 'numeric' });
                    return `${dateStr}, ${timeStr}`;
                }
            }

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
            }

            document.getElementById('toggle-detection').onclick = async () => {
                await fetch(`/api/config/toggle?camera_id=${activeCam}`, {method: 'POST'});
                updateToggleBtn();
            };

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
                                    <div class="detection-owner" style="font-size: 0.8rem; color: var(--text-muted);">${d.vehicle_type || 'Car'} &bull; ${d.owner_name || 'Unknown Owner'}</div>
                                    <div class="detection-time">${formatDetectionTime(d.timestamp)}</div>
                                </div>
                                <div style="display: flex; flex-direction: column; align-items: flex-end; gap: 4px;">
                                    <div style="font-size: 0.7rem; color: #10b981">${(d.confidence*100).toFixed(0)}%</div>
                                    ${d.is_blacklisted ? '<div style="font-size: 0.6rem; background: #ef4444; color: white; padding: 2px 4px; border-radius: 4px;">BLACKLIST</div>' : ''}
                                </div>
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

            // ── Stream Health Watchdog ───────────────────────────────────────
            // Industry standard: auto-reconnect on connection failure.
            // Shows reconnect overlay and retries connection on image error.
            let isReconnecting = false;
            const reconnectOverlay = document.getElementById('reconnect-overlay');
            const reconnectCamLabel = document.getElementById('reconnect-cam-label');
            let reconnectTimer = null;

            function attemptReconnect() {
                if (!isReconnecting) {
                    isReconnecting = true;
                    reconnectCamLabel.textContent = activeCam;
                    reconnectOverlay.style.display = 'flex';
                }
                
                // Retry connection with cache buster
                const cacheBuster = '?t=' + Date.now();
                mainStream.src = `/stream/${activeCam}` + cacheBuster;
                
                // Schedule next retry if this one fails
                if (reconnectTimer) clearTimeout(reconnectTimer);
                reconnectTimer = setTimeout(attemptReconnect, 5000);
            }

            mainStream.onload = () => {
                if (isReconnecting) {
                    // Stream recovered — hide overlay and clear retry timer
                    isReconnecting = false;
                    reconnectOverlay.style.display = 'none';
                    if (reconnectTimer) {
                        clearTimeout(reconnectTimer);
                        reconnectTimer = null;
                    }
                }
            };

            mainStream.onerror = () => {
                // Connection failed or lost — trigger reconnect sequence
                attemptReconnect();
            };
        </script>
    </body>
    </html>
    """
    import json
    content = content.replace("{{ cameras_json }}", json.dumps(config.CAMERAS))
    return HTMLResponse(content=content)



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
            timestamp = now_pkt().isoformat()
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
                                <div style="margin-top: 0.5rem; font-size: 0.85rem; color: var(--text-muted);">
                                    Owner: <span style="color: var(--text);">${s.owner_name || 'Unknown'}</span>
                                </div>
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

import pathlib
_IMAGE_SAFE_ROOT = pathlib.Path("detections_crops").resolve()
_DATASET_SAFE_ROOT = pathlib.Path("dataset").resolve()

@app.get("/api/image")
async def get_image(path: str):
    """Serve a stored image file — restricted to safe directories (BUG-04 path-traversal fix)."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    # Allow only filenames, strip any directory traversal
    safe_name = pathlib.Path(path).name
    for safe_root in (_IMAGE_SAFE_ROOT, _DATASET_SAFE_ROOT):
        candidate = (safe_root / safe_name).resolve()
        if candidate.exists() and str(candidate).startswith(str(safe_root)):
            return FileResponse(candidate)
    raise HTTPException(status_code=404, detail="Image not found")

@app.get("/api/review/queue")
async def get_review_queue():
    import aiosqlite
    from database import DB_PATH as _DB  # BUG-05: use constant, not getenv (can be None)
    async with aiosqlite.connect(_DB) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT r.*, o.name as owner_name
            FROM review_queue r
            LEFT JOIN vehicles v ON r.prediction = v.plate_number
            LEFT JOIN owners o ON v.owner_id = o.id
            WHERE r.reviewed = 0 
            ORDER BY r.timestamp DESC
        ''') as cursor:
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
    from database import DB_PATH as _DB  # BUG-05 fix
    async with aiosqlite.connect(_DB) as db:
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
    from database import DB_PATH as _DB  # BUG-05 fix
    async with aiosqlite.connect(_DB) as db:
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
        "uptime": str(now_pkt())
    }

@app.get("/detections")
async def get_detections():
    import aiosqlite
    from database import DB_PATH as _DB
    async with aiosqlite.connect(_DB) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT d.id, d.vehicle_id, d.plate_text, d.confidence, d.crop_path, d.camera_id, d.vehicle_type,
                   strftime('%Y-%m-%dT%H:%M:%SZ', d.timestamp) as timestamp,
                   o.name as owner_name, v.is_blacklisted
            FROM detections d
            LEFT JOIN vehicles v ON d.plate_text = v.plate_number
            LEFT JOIN owners o ON v.owner_id = o.id
            ORDER BY d.timestamp DESC LIMIT 50
        ''') as cursor:
            return [dict(row) for row in await cursor.fetchall()]

@app.get("/management")
async def management_page():
    """Vehicle and Owner Management UI."""
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ANPR | Management</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&display=swap" rel="stylesheet">
        <style>
            :root {
                --primary: #3b82f6;
                --bg: #0f172a;
                --card-bg: #1e293b;
                --text: #f8fafc;
                --text-muted: #94a3b8;
                --danger: #ef4444;
                --success: #10b981;
            }
            body { background: var(--bg); color: var(--text); font-family: 'Outfit', sans-serif; margin: 0; min-height: 100vh; }
            .nav { background: rgba(30, 41, 59, 0.8); backdrop-filter: blur(12px); padding: 1rem 2rem; display: flex; justify-content: center; gap: 2rem; border-bottom: 1px solid rgba(255,255,255,0.05); position: sticky; top: 0; z-index: 100; }
            .nav a { color: var(--text-muted); text-decoration: none; font-weight: 500; transition: 0.2s; font-size: 0.9rem; }
            .nav a:hover, .nav a.active { color: var(--text); }
            .nav a.active { color: var(--primary); border-bottom: 2px solid var(--primary); padding-bottom: 4px; }
            .container { max-width: 1200px; margin: 3rem auto; padding: 0 1.5rem; display: grid; grid-template-columns: 1fr 1fr; gap: 2rem; }
            .card { background: var(--card-bg); border-radius: 1rem; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.05); display: flex; flex-direction: column; }
            .card h2 { margin-top: 0; display: flex; align-items: center; gap: 0.5rem; font-size: 1.25rem; }
            .form-group { margin-bottom: 1rem; }
            label { display: block; margin-bottom: 0.5rem; font-size: 0.9rem; color: var(--text-muted); }
            input, select { width: 100%; background: #0f172a; border: 1px solid #334155; color: #fff; padding: 0.75rem; border-radius: 0.5rem; font-family: inherit; box-sizing: border-box; transition: 0.2s; }
            input:focus { outline: none; border-color: var(--primary); }
            .btn { background: var(--primary); color: white; border: none; padding: 0.75rem 1.5rem; border-radius: 0.5rem; cursor: pointer; font-weight: 600; width: 100%; margin-top: auto; transition: 0.2s; }
            .btn:hover { opacity: 0.9; transform: translateY(-1px); }
            .btn-danger { background: rgba(239, 68, 68, 0.1); color: var(--danger); border: 1px solid rgba(239, 68, 68, 0.2); width: auto; padding: 0.4rem 0.8rem; font-size: 0.8rem; margin: 0; }
            .btn-danger:hover { background: var(--danger); color: white; }
            .list-table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
            .list-table th { text-align: left; padding: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.1); color: var(--text-muted); font-weight: 400; font-size: 0.85rem; }
            .list-table td { padding: 0.75rem; border-bottom: 1px solid rgba(255,255,255,0.05); vertical-align: middle; }
            .badge-danger { background: rgba(239, 68, 68, 0.1); color: var(--danger); padding: 0.2rem 0.5rem; border-radius: 4px; font-size: 0.75rem; }
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/">📡 Live Stream</a>
            <a href="/review">📋 Review Queue</a>
            <a href="/management" class="active">👤 Management</a>
            <a href="/test">🧪 Test Lab</a>
        </div>
        <div class="container">
            <div class="column">
                <div class="card" style="margin-bottom: 2rem;">
                    <h2>🚗 Vehicle & Owner Registry</h2>
                    <p style="font-size: 0.8rem; color: var(--text-muted); margin-bottom: 1.5rem;">Register a plate and assign an owner in one step. If the owner is new, they will be created automatically.</p>
                    
                    <div class="form-group">
                        <label>License Plate</label>
                        <input type="text" id="plate-number" placeholder="e.g. ABC-1234" style="text-transform: uppercase; font-weight: 600; color: var(--success); font-size: 1.1rem;">
                    </div>
                    
                    <div class="form-group">
                        <label>Owner Full Name</label>
                        <input type="text" id="owner-input" list="owner-suggestions" placeholder="Type or select name...">
                        <datalist id="owner-suggestions"></datalist>
                    </div>

                    <div class="form-group">
                        <label>Owner Contact (Optional)</label>
                        <input type="text" id="owner-contact" placeholder="Phone, Email, etc.">
                    </div>
                    
                    <div class="form-group" style="display: flex; align-items: center; gap: 0.75rem; margin-top: 1rem; background: rgba(255,255,255,0.03); padding: 0.75rem; border-radius: 0.5rem; border: 1px solid rgba(255,255,255,0.05);">
                        <input type="checkbox" id="is-blacklisted" style="width: 1.2rem; height: 1.2rem; cursor: pointer;">
                        <label style="margin: 0; cursor: pointer; color: var(--text); font-weight: 500;">High-Alert / Blacklist</label>
                    </div>
                    
                    <button class="btn" onclick="registerEntry()" style="margin-top: 1.5rem;">Save Registration</button>
                </div>

                <div class="card">
                    <h2>👥 Registered Owners</h2>
                    <table class="list-table" id="owners-table">
                        <thead>
                            <tr>
                                <th>Name</th>
                                <th>Contact</th>
                                <th style="text-align: right;">Action</th>
                            </tr>
                        </thead>
                        <tbody></tbody>
                    </table>
                </div>
            </div>
            <div class="column">
                <div class="card" style="height: 100%; overflow-y: auto;">
                    <h2>📋 Registered Vehicles</h2>
                    <table class="list-table" id="vehicles-table">
                        <thead>
                            <tr>
                                <th>Plate</th>
                                <th>Owner</th>
                                <th>Status</th>
                                <th style="text-align: right;">Action</th>
                            </tr>
                        </thead>
                        <tbody>
                            <!-- Data -->
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
        <script>
            async function loadData() {
                // Load Owners
                const ownersResp = await fetch('/api/owners');
                const owners = await ownersResp.json();
                
                const datalist = document.getElementById('owner-suggestions');
                datalist.innerHTML = '';
                
                const ownersTable = document.getElementById('owners-table').getElementsByTagName('tbody')[0];
                ownersTable.innerHTML = '';
                
                owners.forEach(o => {
                    const opt = document.createElement('option');
                    opt.value = o.name;
                    datalist.appendChild(opt);
                    
                    const row = ownersTable.insertRow();
                    row.innerHTML = `
                        <td style="font-weight: 600;">${o.name}</td>
                        <td style="color: var(--text-muted); font-size: 0.85rem;">${o.contact || '-'}</td>
                        <td style="text-align: right;">
                            <button class="btn btn-danger" onclick="deleteOwner(${o.id}, '${o.name}')">Delete</button>
                        </td>
                    `;
                });

                // Load Vehicles
                const vehiclesResp = await fetch('/api/vehicles');
                const vehicles = await vehiclesResp.json();
                const table = document.getElementById('vehicles-table').getElementsByTagName('tbody')[0];
                table.innerHTML = '';
                vehicles.forEach(v => {
                    const row = table.insertRow();
                    row.innerHTML = `
                        <td style="font-weight: 600; color: var(--success); font-family: monospace; font-size: 1.1rem;">${v.plate_number}</td>
                        <td>${v.owner_name || '<span style="color: var(--danger)">Unknown</span>'}</td>
                        <td>${v.is_blacklisted ? '<span class="badge-danger">BLACKLIST</span>' : '<span style="color: var(--text-muted)">Verified</span>'}</td>
                        <td style="text-align: right;">
                            <button class="btn btn-danger" onclick="deleteVehicle('${v.plate_number}')">Delete</button>
                        </td>
                    `;
                });
            }

            async function deleteOwner(id, name) {
                if(!confirm(`Delete owner "${name}"? All associated vehicles will be unassigned.`)) return;
                const resp = await fetch(`/api/owners/${id}`, { method: 'DELETE' });
                if(resp.ok) loadData();
            }

            async function registerEntry() {
                const plate = document.getElementById('plate-number').value.toUpperCase().trim();
                const ownerName = document.getElementById('owner-input').value.trim();
                const contact = document.getElementById('owner-contact').value.trim();
                const isBlacklisted = document.getElementById('is-blacklisted').checked;
                
                if(!plate) return alert("License plate is required");
                
                const resp = await fetch('/api/vehicles/register', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        plate_number: plate, 
                        owner_name: ownerName, 
                        contact: contact,
                        is_blacklisted: isBlacklisted
                    })
                });
                
                if(resp.ok) {
                    document.getElementById('plate-number').value = '';
                    document.getElementById('owner-input').value = '';
                    document.getElementById('owner-contact').value = '';
                    document.getElementById('is-blacklisted').checked = false;
                    loadData();
                }
            }

            async function deleteVehicle(plate) {
                if(!confirm(`Delete registration for plate "${plate}"?`)) return;
                const resp = await fetch(`/api/vehicles/${plate}`, { method: 'DELETE' });
                if(resp.ok) loadData();
            }

            loadData();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=content)

@app.get("/api/owners")
async def api_get_owners():
    return await get_all_owners()

@app.post("/api/owners")
async def api_add_owner(data: dict):
    owner_id = await add_owner(data['name'], data.get('contact'))
    return {"status": "ok", "id": owner_id}

@app.get("/api/vehicles")
async def api_get_vehicles():
    return await get_registered_vehicles()

@app.post("/api/vehicles/register")
async def api_register_vehicle(data: dict):
    await register_vehicle(
        data['plate_number'], 
        data.get('owner_name'), 
        data.get('contact'),
        data.get('is_blacklisted', False)
    )
    return {"status": "ok"}

@app.delete("/api/vehicles/{plate}")
async def api_delete_vehicle(plate: str):
    await delete_vehicle(plate)
    return {"status": "ok"}

@app.delete("/api/owners/{id}")
async def api_delete_owner(id: int):
    await delete_owner(id)
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# POST /api/anpr/detect  — standard single-image ANPR endpoint
# ---------------------------------------------------------------------------
from pydantic import BaseModel as _BM

class ANPRRequest(_BM):
    image: str  # Base64-encoded image (JPEG or PNG)

@app.post("/api/anpr/detect", summary="Detect license plate in a base64 image")
async def anpr_detect(body: ANPRRequest):
    """
    Detect and read the license plate from a base64-encoded image.

    Body:
        { "image": "<base64 JPEG/PNG>" }

    Response (success):
        { "plate": "ABC-1234", "confidence": 0.91, "bbox": [x1,y1,x2,y2], "valid": true }

    Response (no plate found):
        { "plate": null, "confidence": 0.0, "bbox": null, "valid": false }
    """
    from fastapi import HTTPException
    if ai_processor is None:
        raise HTTPException(status_code=503, detail="AI processor not yet initialised")

    # Decode base64 image
    try:
        img_bytes = base64.b64decode(body.image)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")

    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image — unsupported format")

    # Detect plates
    raw_plates = parse_boxes(ai_processor.detector.detect_plates(frame))
    if not raw_plates:
        return {"plate": None, "confidence": 0.0, "bbox": None, "valid": False}

    # Use highest-confidence plate
    best = sorted(raw_plates, key=lambda p: p["conf"], reverse=True)[0]
    px1, py1, px2, py2 = map(int, best["bbox"])
    plate_crop = frame[py1:py2, px1:px2]

    if plate_crop.size == 0:
        return {"plate": None, "confidence": 0.0, "bbox": None, "valid": False}

    text, conf, _ = read_plate(plate_crop)

    # Persist crop for audit trail
    os.makedirs("detections_crops", exist_ok=True)
    crop_filename = f"api_{int(time.time()*1000)}.jpg"
    crop_path = os.path.join("detections_crops", crop_filename)
    cv2.imwrite(crop_path, plate_crop)

    if text:
        await log_detection_event(text, float(conf), crop_path, camera_id="API")

    return {
        "plate": text,
        "confidence": round(float(conf), 4) if text else 0.0,
        "bbox": [px1, py1, px2, py2] if text else None,
        "valid": text is not None,
        "crop_url": f"/api/image?path={crop_filename}"
    }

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

@app.get("/train")
async def training_lab_page():
    """Active Learning & Fine-tuning Dashboard with real-time logs."""
    content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ANPR | AI Training Lab</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&family=JetBrains+Mono&display=swap" rel="stylesheet">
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
                --warning: #f59e0b;
            }
            body { background: var(--bg); color: var(--text); font-family: 'Outfit', sans-serif; margin: 0; min-height: 100vh; display: flex; flex-direction: column; }
            .nav { background: rgba(30, 41, 59, 0.8); backdrop-filter: blur(12px); padding: 1rem 2rem; display: flex; justify-content: center; gap: 2rem; border-bottom: 1px solid rgba(255,255,255,0.05); position: sticky; top: 0; z-index: 100; }
            .nav a { color: var(--text-muted); text-decoration: none; font-weight: 500; transition: 0.2s; font-size: 0.9rem; }
            .nav a:hover, .nav a.active { color: var(--text); }
            .nav a.active { color: var(--primary); border-bottom: 2px solid var(--primary); padding-bottom: 4px; }
            
            .container { max-width: 1200px; margin: 2rem auto; padding: 0 1.5rem; display: grid; grid-template-columns: 350px 1fr; gap: 2rem; flex: 1; }
            
            .card { background: var(--card-bg); border-radius: 1rem; padding: 1.5rem; border: 1px solid rgba(255,255,255,0.05); box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1); }
            .card h2 { margin-top: 0; font-size: 1.25rem; display: flex; align-items: center; gap: 0.5rem; }
            
            .stats-grid { display: grid; grid-template-columns: 1fr; gap: 1rem; margin: 1.5rem 0; }
            .stat-box { background: rgba(15, 23, 42, 0.4); padding: 1rem; border-radius: 0.75rem; border: 1px solid rgba(255,255,255,0.05); text-align: center; }
            .stat-val { font-size: 2rem; font-weight: 600; color: var(--primary); display: block; }
            .stat-label { font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 1px; }
            
            .btn { background: var(--primary); color: white; border: none; padding: 0.75rem 1.5rem; border-radius: 0.5rem; cursor: pointer; font-weight: 600; width: 100%; transition: 0.2s; display: flex; align-items: center; justify-content: center; gap: 0.5rem; }
            .btn:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3); }
            .btn:disabled { opacity: 0.5; cursor: not-allowed; }
            .btn-danger { background: var(--danger); }
            .btn-success { background: var(--success); }
            
            .console-card { display: flex; flex-direction: column; overflow: hidden; }
            .console-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }
            .status-badge { padding: 0.25rem 0.75rem; border-radius: 2rem; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; }
            .status-idle { background: rgba(148, 163, 184, 0.1); color: var(--text-muted); }
            .status-training { background: rgba(59, 130, 246, 0.1); color: var(--primary); animation: pulse 2s infinite; }
            .status-completed { background: rgba(16, 185, 129, 0.1); color: var(--success); }
            .status-failed { background: rgba(239, 68, 68, 0.1); color: var(--danger); }
            
            @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.6; } 100% { opacity: 1; } }

            #console { 
                flex: 1; 
                background: #020617; 
                border-radius: 0.5rem; 
                padding: 1rem; 
                font-family: 'JetBrains Mono', monospace; 
                font-size: 0.85rem; 
                color: #cbd5e1; 
                overflow-y: auto; 
                white-space: pre-wrap; 
                border: 1px solid rgba(255,255,255,0.1);
                min-height: 400px;
                max-height: 600px;
            }
            .log-line { margin-bottom: 0.25rem; border-left: 2px solid transparent; padding-left: 0.5rem; }
            .log-info { border-color: var(--primary); }
            .log-err { border-color: var(--danger); color: #fca5a5; }
            .log-warn { border-color: var(--warning); color: #fcd34d; }
        </style>
    </head>
    <body>
        <div class="nav">
            <a href="/">📡 Live Stream</a>
            <a href="/review">📋 Review Queue</a>
            <a href="/management">👤 Management</a>
            <a href="/train" class="active">🧠 AI Lab</a>
            <a href="/test">🧪 Test Lab</a>
        </div>
        
        <div class="container">
            <div class="sidebar">
                <div class="card" style="margin-bottom: 1.5rem;">
                    <h2>📈 Dataset Status</h2>
                    <div class="stats-grid">
                        <div class="stat-box">
                            <span class="stat-val" id="total-samples">...</span>
                            <span class="stat-label">Approved Samples</span>
                        </div>
                    </div>
                    <p style="font-size: 0.8rem; color: var(--text-muted); line-height: 1.4;">
                        Fine-tuning requires at least 5 approved samples from the Review Queue. More samples lead to better accuracy.
                    </p>
                </div>
                
                <div class="card">
                    <h2>⚙️ Training Controls</h2>
                    <div style="display: flex; flex-direction: column; gap: 1rem; margin-top: 1rem;">
                        <button id="start-btn" class="btn" onclick="startTraining()">
                            🚀 Start Fine-tuning
                        </button>
                        <button id="stop-btn" class="btn btn-danger" onclick="stopTraining()" disabled>
                            🛑 Stop Process
                        </button>
                        <button id="activate-btn" class="btn btn-success" onclick="activateModel()" style="display:none; margin-top: 1rem;">
                            ✨ Activate New Model
                        </button>
                    </div>
                </div>
            </div>
            
            <div class="card console-card">
                <div class="console-header">
                    <h2>💻 Training Console</h2>
                    <div id="status-badge" class="status-badge status-idle">IDLE</div>
                </div>
                <div id="console">System ready. Waiting for user to start training...</div>
            </div>
        </div>

        <script>
            let isTraining = false;
            
            async function updateStatus() {
                const resp = await fetch('/api/train/status');
                const data = await resp.json();
                
                const badge = document.getElementById('status-badge');
                badge.innerText = data.status;
                badge.className = `status-badge status-${data.status}`;
                
                const consoleElem = document.getElementById('console');
                if (data.logs.length > 0) {
                    consoleElem.innerHTML = data.logs.map(line => {
                        let cls = 'log-info';
                        if (line.includes('ERROR') || line.includes('FAILED')) cls = 'log-err';
                        if (line.includes('WARN')) cls = 'log-warn';
                        return `<div class="log-line ${cls}">${line}</div>`;
                    }).join('');
                    consoleElem.scrollTop = consoleElem.scrollHeight;
                }
                
                isTraining = data.status === 'training';
                document.getElementById('start-btn').disabled = isTraining;
                document.getElementById('stop-btn').disabled = !isTraining;
                
                // Show activation button if completed
                document.getElementById('activate-btn').style.display = (data.status === 'completed') ? 'flex' : 'none';
            }

            async function updateStats() {
                const resp = await fetch('/api/dataset/stats');
                const data = await resp.json();
                document.getElementById('total-samples').innerText = data.total_samples;
            }

            async function startTraining() {
                if(!confirm("Starting training will consume CPU resources. Proceed?")) return;
                await fetch('/api/train/start', {method: 'POST'});
                updateStatus();
            }

            async function stopTraining() {
                if(!confirm("Stop training immediately? Progress will be lost.")) return;
                await fetch('/api/train/stop', {method: 'POST'});
            }

            async function activateModel() {
                if(!confirm("This will reload the AI engine with the new model weights. Live stream might stutter for a second. Proceed?")) return;
                const resp = await fetch('/api/model/reload?version=pak_plates_v2', {method: 'POST'});
                const data = await resp.json();
                if(data.status === 'reloaded') alert("Success! New model is now active.");
                else alert("Reload failed: " + data.message);
            }

            setInterval(updateStatus, 2000);
            setInterval(updateStats, 5000);
            updateStatus();
            updateStats();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=content)

@app.post("/api/train/start")
async def start_training_api():
    if training_manager.start():
        return {"status": "ok", "message": "Training started"}
    return {"status": "error", "message": "Training already in progress"}

@app.post("/api/train/stop")
async def stop_training_api():
    if training_manager.stop():
        return {"status": "ok", "message": "Training stopped"}
    return {"status": "error", "message": "No active training to stop"}

@app.get("/api/train/status")
async def get_training_status_api():
    return training_manager.get_status()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
