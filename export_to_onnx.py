import os
import sys
import subprocess

# Monkey-patch torch.load before importing ultralytics to support PyTorch 2.6+ loading
try:
    import torch
    _original_torch_load = torch.load
    def _torch_load_allow_all(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return _original_torch_load(*args, **kwargs)
    torch.load = _torch_load_allow_all
except ImportError:
    pass


def install_dependencies():
    """Install onnx and onnxruntime if not already present."""
    try:
        import onnx
        import onnxruntime
        print("[INFO] ONNX and ONNX Runtime are already installed.")
    except ImportError:
        print("[INFO] ONNX/ONNX Runtime not found. Installing now...")
        python_exe = sys.executable
        try:
            subprocess.check_call([python_exe, "-m", "pip", "install", "onnx", "onnxruntime"])
            print("[INFO] Dependencies installed successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to install dependencies automatically: {e}")
            print("[INFO] Please run manually: venv\\Scripts\\pip install onnx onnxruntime")

def export_models():
    """Load and export YOLO models to ONNX format."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] 'ultralytics' package is not installed in this environment.")
        print("[INFO] Please run: venv\\Scripts\\pip install ultralytics")
        return

    # 1. Export Plate Detection Model
    plate_pt_path = os.path.join("model", "combinedlicensebest.pt")
    plate_onnx_path = os.path.join("model", "combinedlicensebest.onnx")
    
    if os.path.exists(plate_pt_path):
        print(f"\n[1/2] Loading Plate Detection Model from '{plate_pt_path}'...")
        try:
            model = YOLO(plate_pt_path)
            print("Exporting to ONNX (imgsz=640)...")
            # Export with imgsz=640
            model.export(format="onnx", imgsz=640)
            if os.path.exists(plate_onnx_path):
                print(f"[SUCCESS] Plate model exported to '{plate_onnx_path}'")
            else:
                print("[ERROR] Export finished but ONNX file was not found.")
        except Exception as e:
            print(f"[ERROR] Failed to export plate model: {e}")
    else:
        print(f"[WARN] Plate model not found at '{plate_pt_path}'. Skipping export.")

    # 2. Export Vehicle Detection/Tracking Model
    coco_pt_path = "yolov8n.pt"
    coco_onnx_path = "yolov8n.onnx"
    
    if os.path.exists(coco_pt_path):
        print(f"\n[2/2] Loading Vehicle Tracking Model from '{coco_pt_path}'...")
        try:
            model = YOLO(coco_pt_path)
            print("Exporting to ONNX (imgsz=480)...")
            # Export with imgsz=480 (optimized size used in detector.py tracking)
            model.export(format="onnx", imgsz=480)
            if os.path.exists(coco_onnx_path):
                print(f"[SUCCESS] Vehicle model exported to '{coco_onnx_path}'")
            else:
                print("[ERROR] Export finished but ONNX file was not found.")
        except Exception as e:
            print(f"[ERROR] Failed to export vehicle model: {e}")
    else:
        print(f"[WARN] Vehicle model not found at '{coco_pt_path}'. Skipping export.")

    print("\n" + "="*50)
    print("CONVERSION PROCESS COMPLETED")
    print("="*50)
    print("To use the ONNX models, please update your .env file:")
    print('  PLATE_MODEL_PATH="model/combinedlicensebest.onnx"')
    print('  COCO_MODEL_PATH="yolov8n.onnx"')
    print("="*50)

if __name__ == "__main__":
    install_dependencies()
    export_models()
