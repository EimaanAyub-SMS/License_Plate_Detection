import os
import shutil
import json
from datetime import datetime
from logger_config import logger

class ModelRegistry:
    """Manages OCR model versions and safe deployments."""
    def __init__(self, root_dir="models"):
        self.root_dir = root_dir
        self.metadata_file = os.path.join(root_dir, "registry.json")
        os.makedirs(root_dir, exist_ok=True)
        self.registry = self._load_registry()

    def _load_registry(self):
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {"active_version": "v1", "versions": {"v1": {"date": "initial", "accuracy": 0.0}}}

    def _save_registry(self):
        with open(self.metadata_file, 'w') as f:
            json.dump(self.registry, f, indent=4)

    def register_model(self, version_name, model_path, metrics=None):
        """Registers a new trained model version."""
        dest_path = os.path.join(self.root_dir, version_name)
        if os.path.exists(dest_path):
            logger.warning(f"Version {version_name} already exists. Overwriting.")
            shutil.rmtree(dest_path)
        
        shutil.copytree(model_path, dest_path)
        self.registry["versions"][version_name] = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "metrics": metrics or {}
        }
        self._save_registry()
        logger.info(f"Model {version_name} registered successfully.")

    def set_active(self, version_name):
        if version_name in self.registry["versions"]:
            self.registry["active_version"] = version_name
            self._save_registry()
            logger.info(f"Model {version_name} set as ACTIVE.")
            return True
        return False

    def get_active_path(self):
        version = self.registry.get("active_version", "v1")
        if version == "v1":
            # Fallback to default path if v1 isn't in registry folder
            return os.getenv("PLATE_MODEL_PATH")
        return os.path.join(self.root_dir, version)
