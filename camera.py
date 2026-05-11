import cv2
import os
import threading
import time
from vidgear.gears import CamGear
from logger_config import logger

class Camera:
    def __init__(self, source: str, width: int = 0, height: int = 0):
        """
        Initialize camera using VidGear's CamGear.
        Uses a shared-frame pattern with a lock to allow multiple threads (AI/UI)
        to access the latest frame safely without data races.
        """
        self.source = source
        self.width = width
        self.height = height
        
        self._frame = None
        self._frame_lock = threading.Lock()
        self.ret = False
        self.running = True
        self.frame_count = 0
        self.last_update = time.time()
        self.reconnect_cooldown = 5.0  # Seconds between reconnect attempts
        
        # Set TCP transport for RTSP stability
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        
        # VidGear options:
        # THREADED_QUEUE_MODE ensures frames are decoded in the background.
        options = {
            "CAP_PROP_BUFFERSIZE": 1,
            "THREADED_QUEUE_MODE": True,
        }
        
        try:
            logger.info(f"Initializing VidGear for source: {source[:30]}...")
            self.stream = CamGear(source=self.source, logging=False, **options).start()
            self.ret = True
        except Exception as e:
            logger.error(f"VidGear failed to initialize: {e}")
            self.stream = None
            self.ret = False

        # Start a dedicated thread to fetch frames and cache them
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    @property
    def frame(self):
        """Thread-safe access to the latest frame."""
        with self._frame_lock:
            return self._frame

    @frame.setter
    def frame(self, value):
        with self._frame_lock:
            self._frame = value

    def _update(self):
        """Internal worker to constantly pull the latest frame from the VidGear queue."""
        consecutive_failures = 0
        while self.running:
            if not self.stream:
                time.sleep(1)
                self._reconnect()
                continue

            new_frame = self.stream.read()
            if new_frame is not None:
                self.frame = new_frame  # Uses the property setter (locked)
                self.frame_count += 1
                self.last_update = time.time()
                self.ret = True
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures > 50:  # Roughly 2-5 seconds depending on latency
                    logger.warning("Camera stream stalled. Attempting reconnect...")
                    self._reconnect()
                    consecutive_failures = 0
                time.sleep(0.01)

    def _reconnect(self):
        """Restarts the VidGear stream."""
        if not self.running:
            return
        
        logger.info("Re-initializing camera stream...")
        try:
            if self.stream:
                self.stream.stop()
            
            options = {
                "CAP_PROP_BUFFERSIZE": 1,
                "THREADED_QUEUE_MODE": True,
            }
            self.stream = CamGear(source=self.source, logging=False, **options).start()
            self.ret = True
            logger.info("Camera stream re-initialized.")
        except Exception as e:
            logger.error(f"Failed to reconnect camera: {e}")
            self.ret = False
            time.sleep(self.reconnect_cooldown)

    def read(self):
        """Return the latest shared frame (thread-safe)."""
        return self.frame  # Uses the property getter (locked)

    def get_fresh_frame(self):
        """Return frame only if it has been updated recently, otherwise None."""
        static_threshold = 5.0  # If frame hasn't updated in 5s, it's stale
        if time.time() - self.last_update > static_threshold:
            return None
        return self.frame

    def stop(self):
        """Stop the stream and worker thread."""
        self.running = False
        if self.stream:
            self.stream.stop()
        logger.info("Camera capture stopped.")

