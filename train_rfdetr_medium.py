"""
Train RF-DETR Medium model.
Dataset langsung dari YOLO format (dataset_file="yolo").
Best model & early stopping berdasarkan val mAP50.

Jalankan dari folder ini: python train_rfdetr_medium.py
"""

import os
from pathlib import Path

BASE_DIR   = Path(__file__).resolve().parent
SRC_DIR    = BASE_DIR / "dataset"
RFDETR_DIR = BASE_DIR / "dataset_rfdetr"
OUTPUT_DIR = str(BASE_DIR / "runs" / "rfdetr_medium")

EPOCHS     = 200
BATCH_SIZE = 2
GRAD_ACCUM = 8   # effective batch = 16
LR         = 1e-4
LR_ENCODER = 1.5e-4
PATIENCE   = 20

# Resume: set ke path checkpoint atau "last" untuk lanjut dari checkpoint terakhir.
# Set None untuk training dari awal.
RESUME     = None  # contoh: f"{OUTPUT_DIR}/last.ckpt" atau "last"

# rfdetr expects: dataset/train/images, dataset/train/labels, dst.
# Dataset kita: dataset/images/train, dataset/labels/train, dst.
# Buat symlink supaya struktur cocok.
SPLIT_MAP = {"train": "train", "val": "valid", "test": "test"}

def prepare_dataset():
    for yolo_split, rfdetr_split in SPLIT_MAP.items():
        for subdir in ("images", "labels"):
            src = SRC_DIR / subdir / yolo_split
            dst = RFDETR_DIR / rfdetr_split / subdir
            if dst.is_symlink() or dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src.resolve(), dst)
    yaml_dst = RFDETR_DIR / "data.yaml"
    if not yaml_dst.exists():
        os.symlink((SRC_DIR / "data.yaml").resolve(), yaml_dst)


prepare_dataset()

from rfdetr import RFDETRMedium

model = RFDETRMedium()

model.train(
    dataset_dir=str(RFDETR_DIR),
    dataset_file="yolo",
    output_dir=OUTPUT_DIR,
    epochs=EPOCHS,
    resume=RESUME,
    batch_size=BATCH_SIZE,
    grad_accum_steps=GRAD_ACCUM,
    lr=LR,
    lr_encoder=LR_ENCODER,
    lr_scheduler="cosine",
    warmup_epochs=3,
    use_ema=True,
    num_workers=4,
    early_stopping=True,
    early_stopping_patience=PATIENCE,
    early_stopping_min_delta=0.001,
    run_test=True,
    tensorboard=False,
    progress_bar="tqdm",
    project="rfdetr",
    run="medium",
)
