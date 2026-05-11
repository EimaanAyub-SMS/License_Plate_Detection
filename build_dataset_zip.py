"""
Build a deduplicated, Colab-ready dataset zip from approved review samples.

Deduplication rule: For each unique corrected plate text, keep ONLY the
single sample with the highest OCR confidence. This prevents the model
from being biased toward frequently-seen plates like VT103 (25 samples)
while plates like GR3273 have only 1.
"""
import sqlite3
import os
import shutil
import random
import zipfile

DB = "anpr_database.db"
OUT = "anpr_finetune_dataset"
ZIP = "anpr_finetune_dataset.zip"
VAL_SPLIT = 0.15
SEED = 42


def build():
    # Clean start
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "train"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "val"), exist_ok=True)

    con = sqlite3.connect(DB)

    # Pull ALL approved samples with their confidence
    rows = con.execute(
        "SELECT image_path, corrected_text, confidence "
        "FROM review_queue "
        "WHERE approved=1 AND corrected_text IS NOT NULL AND corrected_text != ''"
    ).fetchall()
    con.close()

    print(f"Total approved rows in DB: {len(rows)}")

    # ── Deduplication: keep only the BEST sample per plate ────────────────
    # "Best" = highest confidence score. If confidence is identical, the
    # last one encountered wins (arbitrary but deterministic).
    best_per_plate = {}
    for img_path, label, conf in rows:
        label = label.strip().upper()
        if not label or not os.path.exists(img_path):
            continue
        conf = conf or 0.0
        if label not in best_per_plate or conf > best_per_plate[label][1]:
            best_per_plate[label] = (img_path, conf)

    # Build the deduplicated list: (image_path, label)
    valid = [(path, plate) for plate, (path, _) in best_per_plate.items()]

    print(f"After dedup: {len(valid)} unique plates (was {len(rows)} rows)")
    print(f"Plates: {sorted(best_per_plate.keys())}")

    # ── Train/Val split ───────────────────────────────────────────────────
    random.seed(SEED)
    random.shuffle(valid)
    split = int(len(valid) * (1 - VAL_SPLIT))
    train = valid[:split]
    val = valid[split:]

    train_lines, val_lines = [], []

    for src, label in train:
        fname = os.path.basename(src)
        shutil.copy2(src, os.path.join(OUT, "train", fname))
        train_lines.append(f"{fname}\t{label}")

    for src, label in val:
        fname = os.path.basename(src)
        shutil.copy2(src, os.path.join(OUT, "val", fname))
        val_lines.append(f"{fname}\t{label}")

    # Write label files
    with open(os.path.join(OUT, "train_list.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(train_lines))
    with open(os.path.join(OUT, "val_list.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(val_lines))

    # ── Zip ───────────────────────────────────────────────────────────────
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(OUT):
            for fn in files:
                full = os.path.join(root, fn)
                zf.write(full, os.path.relpath(full, "."))

    size_mb = os.path.getsize(ZIP) / 1e6
    print()
    print(f"Train: {len(train_lines)} samples")
    print(f"Val:   {len(val_lines)} samples")
    print(f"Zip:   {os.path.abspath(ZIP)} ({size_mb:.1f} MB)")

    # Show the final train list
    print("\n-- train_list.txt (deduplicated) --")
    for line in sorted(train_lines, key=lambda x: x.split("\t")[1]):
        print(f"  {line}")
    print("\n-- val_list.txt --")
    for line in sorted(val_lines, key=lambda x: x.split("\t")[1]):
        print(f"  {line}")


if __name__ == "__main__":
    build()
