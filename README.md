# Train RF-DETR Medium

Script untuk fine-tune model **RF-DETR Medium** (object detection) memakai dataset
format YOLO (256 kelas produk minuman).

## Struktur folder

```
train_rfdetr/
├── README.md
├── requirements.txt
├── train_rfdetr_medium.py     # entry point training
└── dataset/                   # ISI SENDIRI (lihat "Menyiapkan dataset")
    ├── data.yaml               # sudah terisi (nc + nama 256 kelas)
    ├── images/
    │   ├── train/               # taruh file gambar training di sini
    │   ├── val/                 # taruh file gambar validasi di sini
    │   └── test/                # taruh file gambar test di sini
    └── labels/
        ├── train/                # taruh file label .txt (format YOLO) di sini
        ├── val/
        └── test/
```

Saat script dijalankan, folder `dataset_rfdetr/` dan `runs/` akan otomatis
dibuat di sebelah `train_rfdetr_medium.py` — tidak perlu dibuat manual.

## Menyiapkan dataset

Format yang dipakai adalah format YOLO standar:

- `dataset/images/<split>/` berisi file gambar (`.jpg`/`.png`, dst).
- `dataset/labels/<split>/` berisi file label `.txt` dengan nama yang sama
  persis dengan gambarnya (`gambar1.jpg` ↔ `gambar1.txt`), satu baris per
  bounding box: `class_id x_center y_center width height` (semua ternormalisasi 0–1).
- `dataset/data.yaml` sudah berisi daftar 256 kelas yang dipakai — **jangan
  diubah** kecuali dataset kalian memang memakai kelas yang berbeda.

`train`, `val`, `test` di folder ini saat ini kosong (hanya ada `.gitkeep`).
Isi ketiganya sebelum menjalankan training. Split `test` dipakai otomatis di
akhir training karena `run_test=True`.

Script akan membuat symlink dari `dataset/images|labels/<split>` ke struktur
yang diharapkan rfdetr (`dataset_rfdetr/<split>/images|labels`), jadi kalian
tidak perlu mengubah apa pun secara manual di sisi itu.

## Instalasi

Dikembangkan & diuji dengan Python 3.12 + CUDA 12.6.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Jika GPU/CUDA di environment kalian berbeda, sesuaikan versi `torch`/`torchvision`
mengikuti instruksi resmi di https://pytorch.org/get-started/locally/, lalu
`pip install rfdetr==1.8.3`.

## Menjalankan training

```bash
cd train_rfdetr
python train_rfdetr_medium.py
```

Progress & log akan tampil sebagai progress bar (`tqdm`). Checkpoint dan hasil
evaluasi akan tersimpan di `train_rfdetr/runs/rfdetr_medium/`.

## Konfigurasi

Semua parameter ada di bagian atas `train_rfdetr_medium.py`:

| Variabel | Default | Keterangan |
|---|---|---|
| `EPOCHS` | 200 | Jumlah epoch training |
| `BATCH_SIZE` | 2 | Batch size per step |
| `GRAD_ACCUM` | 8 | Gradient accumulation (effective batch = `BATCH_SIZE * GRAD_ACCUM` = 16) |
| `LR` | 1e-4 | Learning rate |
| `LR_ENCODER` | 1.5e-4 | Learning rate khusus untuk encoder |
| `PATIENCE` | 20 | Early stopping patience (berdasarkan val mAP50) |
| `RESUME` | `None` | Set ke path checkpoint (mis. `runs/rfdetr_medium/last.ckpt`) atau `"last"` untuk lanjut training, `None` untuk mulai dari awal |

Kalau VRAM GPU terbatas, turunkan `BATCH_SIZE` dan naikkan `GRAD_ACCUM`
secukupnya agar effective batch size tetap sama.

## Melanjutkan training yang terhenti

Ubah `RESUME = "last"` (atau isi path checkpoint spesifik) lalu jalankan
ulang script.
