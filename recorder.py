import cv2
import threading
import queue
import time
import os
from logger_config import logger

class VideoRecorder:
    def __init__(self, output_dir="recordings", fps=20.0):
        self.output_dir = output_dir
        self.fps = fps
        self.running = True
        self.record_queue = queue.Queue()
        os.makedirs(output_dir, exist_ok=True)
        
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        logger.info("Video Recorder initialized.")

    def _worker(self):
        """Worker thread to handle video encoding without blocking the main stream."""
        while self.running:
            try:
                # Task: (filename, frames_list)
                filename, frames = self.record_queue.get(timeout=1.0)
                if not frames: continue
                
                path = os.path.join(self.output_dir, filename)
                h, w = frames[0].shape[:2]
                
                # Use XVID for high compatibility on Windows
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(path, fourcc, self.fps, (w, h))
                
                for frame in frames:
                    out.write(frame)
                
                out.release()
                logger.info(f"Clip saved successfully: {filename}")
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Recorder Error: {e}")

    def save_clip(self, filename, frames):
        """Schedule a clip to be saved."""
        if not self.record_queue.full():
            self.record_queue.put((filename, list(frames)))

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
