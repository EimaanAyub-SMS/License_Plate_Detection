"""
Fine-tuning Pipeline for ANPR PaddleOCR Recognition Model
==========================================================
Pulls approved corrections from the review DB, builds a PaddleOCR-format
dataset, and launches training using the cloned PaddleOCR source.

Usage:
    venv\\Scripts\\python.exe finetune.py

Output:
    output/pak_plates_v2/  <- trained model weights
    fine_tune_dataset/     <- training images + label lists
"""

import os
import sys
import shutil
import sqlite3
import random
import logging
import subprocess
import yaml

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH         = "anpr_database.db"
DATASET_DIR     = "fine_tune_dataset"
OUTPUT_DIR      = "output/pak_plates_v2"
PADDLEOCR_SRC   = "PaddleOCR_src"
CONFIG_PATH     = "config/pak_finetune.yml"
EPOCHS          = 100
BATCH_SIZE      = 8
VAL_SPLIT       = 0.15
CHAR_DICT       = os.path.join(PADDLEOCR_SRC, "ppocr", "utils", "en_dict.txt")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("finetune")


# ── Step 1: Pull approved samples from DB ─────────────────────────────────────
def build_dataset():
    """Extract approved plate crops from DB into a PaddleOCR-ready dataset."""
    con = sqlite3.connect(DB_PATH)
    rows = con.execute(
        "SELECT image_path, corrected_text FROM review_queue "
        "WHERE approved=1 AND corrected_text IS NOT NULL AND corrected_text != ''"
    ).fetchall()
    con.close()

    if not rows:
        log.error("No approved samples in DB. Visit /review and approve some first.")
        sys.exit(1)

    log.info(f"Found {len(rows)} approved samples in DB.")

    # Filter: only keep rows where the image exists on disk
    valid = [(p, t.upper().strip()) for p, t in rows if os.path.exists(p) and t.strip()]
    log.info(f"{len(valid)} images confirmed on disk.")

    if len(valid) < 5:
        log.error("Need at least 5 valid samples to train. Approve more in the Review Queue.")
        sys.exit(1)

    # Create directory structure
    train_img_dir = os.path.join(DATASET_DIR, "train")
    val_img_dir   = os.path.join(DATASET_DIR, "val")
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)

    # Shuffle and split
    random.shuffle(valid)
    split = int(len(valid) * (1 - VAL_SPLIT))
    train_set = valid[:split]
    val_set   = valid[split:]

    train_lines, val_lines = [], []

    def copy_sample(src, label, img_dir, lines):
        fname = os.path.basename(src)
        dst   = os.path.join(img_dir, fname)
        shutil.copy2(src, dst)
        # PaddleOCR format: filename\tlabel
        lines.append(f"{fname}\t{label}")

    for src, label in train_set:
        copy_sample(src, label, train_img_dir, train_lines)
    for src, label in val_set:
        copy_sample(src, label, val_img_dir, val_lines)

    train_list = os.path.join(DATASET_DIR, "train_list.txt")
    val_list   = os.path.join(DATASET_DIR, "val_list.txt")
    with open(train_list, "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines))
    with open(val_list, "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines))

    log.info(f"Dataset built: {len(train_lines)} train / {len(val_lines)} val")
    return train_img_dir, val_img_dir, train_list, val_list


# ── Step 2: Write training config ─────────────────────────────────────────────
def write_config(train_img_dir, val_img_dir, train_list, val_list):
    """Write a valid PaddleOCR YAML config using absolute paths."""

    abs_train_img = os.path.abspath(train_img_dir)
    abs_val_img   = os.path.abspath(val_img_dir)
    abs_train_lst = os.path.abspath(train_list)
    abs_val_lst   = os.path.abspath(val_list)
    abs_char      = os.path.abspath(CHAR_DICT)
    abs_output    = os.path.abspath(OUTPUT_DIR)

    config = {
        "Global": {
            "use_gpu": False,
            "epoch_num": EPOCHS,
            "log_smooth_window": 20,
            "print_batch_step": 10,
            "save_model_dir": abs_output,
            "save_epoch_step": 10,
            "eval_batch_step": [0, 50],
            "cal_metric_during_train": True,
            "pretrained_model": None,
            "checkpoints": None,
            "save_inference_dir": os.path.join(abs_output, "inference"),
            "use_visualdl": False,
            "character_dict_path": abs_char,
            "character_type": "en",
            "max_text_length": 12,
            "infer_mode": False,
            "use_space_char": False,
            "distributed": False,
        },
        "Optimizer": {
            "name": "Adam",
            "beta1": 0.9,
            "beta2": 0.999,
            "lr": {
                "learning_rate": 0.0005,
            },
        },
        "Architecture": {
            "model_type": "rec",
            "algorithm": "CRNN",
            "Transform": None,
            "Backbone": {
                "name": "MobileNetV3",
                "scale": 0.5,
                "model_name": "small",
            },
            "Head": {
                "name": "CTCHead",
            },
        },
        "Loss": {
            "name": "CTCLoss",
        },
        "PostProcess": {
            "name": "CTCLabelDecode",
        },
        "Metric": {
            "name": "RecMetric",
            "main_indicator": "acc",
        },
        "Train": {
            "dataset": {
                "name": "SimpleDataSet",
                "data_dir": abs_train_img,
                "label_file_list": [abs_train_lst],
                "transforms": [
                    {"DecodeImage": {"img_mode": "BGR", "channel_first": False}},
                    {"RecResizeImg": {"image_shape": [3, 48, 320]}},
                    {"KeepKeys": {"keep_keys": ["image", "label", "length"]}},
                ],
            },
            "loader": {
                "shuffle": True,
                "batch_size_per_card": BATCH_SIZE,
                "drop_last": True,
                "num_workers": 0,
            },
        },
        "Eval": {
            "dataset": {
                "name": "SimpleDataSet",
                "data_dir": abs_val_img,
                "label_file_list": [abs_val_lst],
                "transforms": [
                    {"DecodeImage": {"img_mode": "BGR", "channel_first": False}},
                    {"RecResizeImg": {"image_shape": [3, 48, 320]}},
                    {"KeepKeys": {"keep_keys": ["image", "label", "length"]}},
                ],
            },
            "loader": {
                "shuffle": False,
                "drop_last": False,
                "batch_size_per_card": BATCH_SIZE,
                "num_workers": 0,
            },
        },
    }

    os.makedirs("config", exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    log.info(f"Training config written to {CONFIG_PATH}")
    return CONFIG_PATH


# ── Step 3: Patch PaddleOCR logging bug ───────────────────────────────────────
def patch_paddleocr_logging():
    """Fix the RecursionError in PaddleOCR's logging on Python 3.11+/Windows.
    
    The bug: PaddleOCR's get_logger() adds a handler every time it is called,
    and on Windows + Python 3.11 the logging.Formatter enters infinite recursion
    when multiple handlers exist on the same logger.
    """
    logging_path = os.path.join(PADDLEOCR_SRC, "ppocr", "utils", "logging.py")
    if not os.path.exists(logging_path):
        log.warning(f"Cannot patch — file not found: {logging_path}")
        return

    with open(logging_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Only patch if not already patched
    if "# PATCHED: prevent duplicate handlers" not in content:
        # Insert handler deduplication right after logger is created
        old = "logger.propagate = False"
        new = (
            "logger.propagate = False\n"
            "    # PATCHED: prevent duplicate handlers causing RecursionError\n"
            "    if logger.handlers:\n"
            "        return logger"
        )
        patched = content.replace(old, new, 1)
        with open(logging_path, "w", encoding="utf-8") as f:
            f.write(patched)
        log.info("Patched PaddleOCR logging to prevent RecursionError.")
    else:
        log.info("PaddleOCR logging already patched.")


# ── Step 4: Launch training ───────────────────────────────────────────────────
def run_training(cfg_path):
    """Launch PaddleOCR training via the cloned source repo."""
    train_script = os.path.join(PADDLEOCR_SRC, "tools", "train.py")
    if not os.path.exists(train_script):
        log.error(f"Training script not found: {train_script}")
        log.error("Run: git clone --depth 1 --branch release/2.7 https://github.com/PaddlePaddle/PaddleOCR.git PaddleOCR_src")
        sys.exit(1)

    python = sys.executable  # Use the same Python that's running this script
    abs_cfg = os.path.abspath(cfg_path)
    abs_script = os.path.abspath(train_script)
    
    log.info("=" * 60)
    log.info(f"Launching training:")
    log.info(f"  Python:  {python}")
    log.info(f"  Script:  {abs_script}")
    log.info(f"  Config:  {abs_cfg}")
    log.info(f"  Epochs:  {EPOCHS}")
    log.info(f"  Batch:   {BATCH_SIZE}")
    log.info(f"  Output:  {OUTPUT_DIR}")
    log.info(f"  Best model -> {OUTPUT_DIR}/best_accuracy.*")
    log.info("=" * 60)
    
    result = subprocess.run(
        [python, abs_script, "-c", abs_cfg],
        cwd=os.getcwd()
    )
    return result.returncode


# ── Step 5: Show results ─────────────────────────────────────────────────────
def show_results():
    log.info("\n" + "=" * 60)
    log.info("TRAINING COMPLETE")
    
    best = os.path.join(OUTPUT_DIR, "best_accuracy.pdparams")
    latest = os.path.join(OUTPUT_DIR, "latest.pdparams")
    
    if os.path.exists(best):
        size_mb = os.path.getsize(best) / 1e6
        log.info(f"Best model: {os.path.abspath(best)} ({size_mb:.1f} MB)")
    elif os.path.exists(latest):
        log.info(f"Latest model: {os.path.abspath(latest)}")
    else:
        log.warning("No model files found. Training may have failed.")
        return

    log.info("")
    log.info("To load the new model in the running ANPR system:")
    log.info(f'  Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/model/reload?path={OUTPUT_DIR}"')
    log.info("=" * 60)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("=" * 60)
    log.info("ANPR Fine-tuning Pipeline")
    log.info("=" * 60)
    log.info(f"DB: {os.path.abspath(DB_PATH)}")
    log.info(f"PaddleOCR Source: {os.path.abspath(PADDLEOCR_SRC)}")

    # 1. Build dataset
    train_img_dir, val_img_dir, train_list, val_list = build_dataset()

    # 2. Write config
    cfg_path = write_config(train_img_dir, val_img_dir, train_list, val_list)

    # 3. Patch PaddleOCR logging bug (Windows + Python 3.11)
    patch_paddleocr_logging()

    # 4. Train
    exit_code = run_training(cfg_path)

    # 5. Show results
    if exit_code == 0:
        show_results()
    else:
        log.error(f"Training exited with code {exit_code}. Check the output above for errors.")
