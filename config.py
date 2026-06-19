import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# CRITICAL: These must be set before ANY other imports (especially paddle/torch)
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"
os.environ["FLAGS_use_onednn"] = "0"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_onednn"] = "0"
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

# Force it into the environment for all child processes too
for key in ["FLAGS_enable_pir_api", "FLAGS_enable_pir_in_executor", "FLAGS_use_onednn"]:
    os.putenv(key, "0")

import torch
try:
    import paddle # type: ignore
except ImportError:
    # Fallback to help script find venv if launched incorrectly
    import sys
    import os
    venv_path = os.path.join(os.getcwd(), "venv", "Lib", "site-packages")
    if os.path.exists(venv_path) and venv_path not in sys.path:
        sys.path.append(venv_path)
    import paddle # type: ignore

try:
    paddle.set_device('cpu')
    paddle.enable_static()
    paddle.set_flags({
        "FLAGS_use_onednn": False, 
        "FLAGS_enable_pir_api": False,
        "FLAGS_enable_pir_in_executor": False
    })
except Exception as e:
    print(f"[WARN] Paddle init warning: {e}")

# Global Constants from .env
import json
SETTINGS_FILE = "settings.json"

# --- Camera Configuration ---
# Support for multiple cameras via a dictionary
CAMERAS = {
    "Camera_1": os.getenv("RTSP_URL_1", os.getenv("RTSP_URL"))
}

# No secondary mainstream streams
MAIN_STREAMS = {}

DATASET_DIR = "dataset"
for sub in ["images", "labels"]:
    os.makedirs(os.path.join(DATASET_DIR, sub), exist_ok=True)

_settings_cache = {}

def load_settings(camera_id="Camera_1", force_refresh=False):
    global _settings_cache
    if not force_refresh and camera_id in _settings_cache:
        return _settings_cache[camera_id]

    # Default values
    default_roi = [(0.01, 0.01), (0.99, 0.01), (0.99, 0.99), (0.01, 0.99)]
    default_enabled = True
    
    res = {"roi_zone": default_roi, "detection_enabled": default_enabled}
    
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
                camera_settings = data.get("cameras", {}).get(camera_id, {})
                res = {
                    "roi_zone": camera_settings.get("roi_zone", default_roi),
                    "detection_enabled": camera_settings.get("detection_enabled", default_enabled)
                }
        except Exception as e:
            print(f"[WARN] Could not load settings.json: {e}")
            
    _settings_cache[camera_id] = res
    return res

def save_settings(camera_id, roi_zone=None, detection_enabled=None):
    global _settings_cache
    data = {"cameras": {}}
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r") as f:
                data = json.load(f)
        except: pass
    
    if "cameras" not in data: data["cameras"] = {}
    if camera_id not in data["cameras"]: data["cameras"][camera_id] = {}
    
    if roi_zone is not None:
        data["cameras"][camera_id]["roi_zone"] = roi_zone
    if detection_enabled is not None:
        data["cameras"][camera_id]["detection_enabled"] = detection_enabled
    
    with open(SETTINGS_FILE, "w") as f:
        json.dump(data, f, indent=4)
        
    # Invalidate cache
    if camera_id in _settings_cache:
        del _settings_cache[camera_id]

# Initial ROI load for backwards compatibility if needed, 
# though main.py will now handle per-camera loading
ROI_ZONE = load_settings("Camera_1")["roi_zone"]
SHOW_ROI_OVERLAY = True
ROI_EDIT_MODE = False  # Set to True to enable mouse-based ROI selection

PLATE_MODEL_PATH = os.getenv("PLATE_MODEL_PATH", "model/combinedlicensebest.pt")
COCO_MODEL_PATH = os.getenv("COCO_MODEL_PATH", "yolov8n.pt")
DB_PATH = os.getenv("DB_PATH", "anpr_database.db")
DEBUG_MODE = os.getenv("DEBUG_MODE", "False").lower() == "true"

# --- ROI Configuration ---

print(f"[INIT] Core flags established. RTSP: {os.getenv('RTSP_URL', '')[:20]}...")
