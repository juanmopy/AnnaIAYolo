# YOLOv9 Mammography Lesion Detection

Complete implementation of YOLOv9 for detecting and classifying mammographic lesions (BENIGN/MALIGNANT) in the CBIS-DDSM dataset.

## 📁 Project Structure

```
Codigo2/
├── data/                           # Dataset handling
│   ├── dataset.py                  # CBIS-DDSM Dataset class
│   ├── preprocessing.py            # Augmentation pipeline
│   └── __init__.py
│
├── scripts/                        # Processing and training scripts
│   ├── prepare_dataset.py          # Initial dataset preparation
│   ├── validate_data.py            # Data validation
│   ├── generate_visualizations.py  # CRISP-DM visualizations
│   ├── prepare_yolo_boxes.py       # YOLO box preparation ⭐ NEW
│   ├── train_yolo.py               # YOLOv9 training ⭐ NEW
│   └── evaluate_yolo.py            # Model evaluation ⭐ NEW
│
├── training/                       # Documentation
│   └── README_YOLO.md              # YOLOv9 documentation ⭐ NEW
│
├── configs/                        # Configuration files
│   └── yolo_config.yaml            # YOLOv9 configuration ⭐ NEW
│
├── models/                         # Model implementations
│   └── yolo/                       # YOLOv9 related (future)
│
├── utils/                          # Utilities
│   └── visualization.py
│
├── logs/                           # Training and execution logs
├── data_preparation.sh             # Initial data pipeline
├── train_yolo.sh                   # YOLOv9 training pipeline ⭐ NEW
└── environment.yml                 # Conda environment

⭐ = New files for YOLOv9 implementation
```

## 🚀 Quick Start

### 1. Prepare YOLO Dataset

```bash
cd /data_HPC02/anna_ia/Codigo

python scripts/prepare_yolo_boxes.py \
    --data_root /data_HPC02/anna_ia/CBIS-DDSM \
    --output_dir /data_HPC02/anna_ia/yolo_dataset \
    --min_box_area 50 \
    --merge_iou_threshold 0.5 \
    --max_boxes_per_image 10 \
    --image_format png
```

**This step:**
- Extracts bounding boxes from ROI masks
- Filters noise boxes (area < 50px²)
- Merges fragmented boxes (IoU > 0.5)
- Reduces ~660 boxes/image → 1-5 boxes/image
- Converts to YOLO format
- **Time:** ~30-60 minutes

**Output:**
```
yolo_dataset/
├── images/
│   ├── train/  (PNG images)
│   ├── val/
│   └── test/
├── labels/
│   ├── train/  (YOLO .txt labels)
│   ├── val/
│   └── test/
├── dataset.yaml
└── box_preparation_stats.json
```

### 2. Train YOLOv9 Model (HPC)

```bash
# Submit SLURM job (from project root)
sbatch train_yolo.sh
```

**This will:**
1. Prepare YOLO boxes (if not done)
2. Train YOLOv9-e with transfer learning
3. Evaluate on test set
4. Generate comprehensive reports

**Resources:**
- 32 CPUs
- 160GB RAM
- **Time:** 3-5 days

**Output:**
```
yolo_output/YYYYMMDD_HHMMSS/
├── yolo_dataset/           (if prepared here)
├── training/
│   └── weights/
│       └── yolov9_mammography/
│           ├── weights/
│           │   ├── best.pt       ⭐ Best model
│           │   └── last.pt
│           ├── results.csv       (training metrics)
│           └── results.png
└── evaluation/
    ├── evaluation_report.json
    ├── evaluation_report.txt
    ├── confusion_matrix.png
    └── visualizations/          (50 predictions)
```

### 3. Evaluate Model (Separately)

```bash
python scripts/evaluate_yolo.py \
    --model /path/to/best.pt \
    --data_yaml /path/to/dataset.yaml \
    --output_dir /path/to/evaluation_output \
    --split test \
    --conf_thres 0.5 \
    --iou_thres 0.45 \
    --save_visualizations \
    --num_visualizations 50
```

## 📊 Dataset Statistics

**CBIS-DDSM:**
- Total samples: 3,568
  - Train: 2,283
  - Val: 581
  - Test: 704
- Classes: 2 (BENIGN, MALIGNANT)
- Class ratio: 1.4:1 (BENIGN:MALIGNANT)
- ROI coverage: 100% (3,565 masks)
- Original boxes: ~132k (660/image avg)
- After filtering: ~1-5 boxes/image

## 🎯 Model Architecture

**YOLOv9-e (Extended):**
- **Why YOLOv9 over YOLOv8?**
  - Better for small datasets (~3.5k samples)
  - PGI (Programmable Gradient Information) → better convergence
  - GELAN → more features with fewer parameters
  - Better detection of small objects (lesions)
  
- **Pre-trained:** COCO dataset
- **Image size:** 1280×1280 (resized from ~5000×3000)
- **Batch size:** 4
- **Optimizer:** AdamW
- **Learning rate:** 0.001 → 0.00001 (cosine decay)
- **Epochs:** 100 (early stopping patience=20)

## 📈 Expected Performance

**Target Metrics:**
- mAP@0.5: 85-90%
- mAP@0.75: 75-80%
- Precision: 85-90%
- Recall: 85-90%
- F1-Score: 85-90%

**Per-Class:**
- BENIGN: mAP@0.5 > 85%
- MALIGNANT: mAP@0.5 > 85%

## ⏱️ Timing Benchmarks

**On HPC (32 CPUs, 160GB RAM):**

| Task | Time | Notes |
|------|------|-------|
| Box preparation | 30-60 min | One-time |
| Training (100 epochs) | 3-5 days | Early stopping may reduce |
| Evaluation (test set) | 15-30 min | 704 images |
| Inference (1 image) | 2-5 sec | CPU inference |

## 🔧 Configuration

### `configs/yolo_config.yaml`

Key parameters:
```yaml
model:
  architecture: 'yolov9-e'
  imgsz: 1280
  nc: 2

training:
  epochs: 100
  batch_size: 4
  lr0: 0.001
  patience: 20

augmentation:
  flipud: 0.5
  fliplr: 0.5
  degrees: 10
  mosaic: 0.0  # Disabled for medical
```

## 📝 YOLO Label Format

Each label file (`.txt`) contains one box per line:
```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates normalized to [0, 1]:
- `class_id`: 0 (BENIGN) or 1 (MALIGNANT)
- `x_center, y_center`: Box center coordinates
- `width, height`: Box dimensions

Example:
```
1 0.523456 0.678912 0.124567 0.089234
0 0.312345 0.456789 0.089012 0.067890
```

## 🐛 Troubleshooting

### ultralytics not found
```bash
pip install ultralytics
```

### Out of memory
- Reduce `batch_size` in config (4 → 2)
- Reduce `imgsz` (1280 → 1024)
- Reduce `workers` (16 → 8)

### Training too slow
- Use more CPUs (increase `--cpus-per-task`)
- Enable `cache_images` if enough RAM
- Reduce `imgsz` (faster but less accurate)

### Poor mAP (<70%)
- Train longer (increase `epochs`)
- Increase `patience` (early stopping)
- Try YOLOv9-c (lighter model, less overfitting)
- Check data quality (box_preparation_stats.json)

## 📚 References

- **YOLOv9 Paper:** Wang et al. (2024) - "YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information"
- **Ultralytics:** https://github.com/ultralytics/ultralytics
- **CBIS-DDSM:** https://wiki.cancerimagingarchive.net/display/Public/CBIS-DDSM

## 🎓 Citation

```bibtex
@article{yolov9_2024,
  title={YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information},
  author={Wang, Chien-Yao and Liao, Hong-Yuan Mark},
  journal={arXiv preprint arXiv:2402.13616},
  year={2024}
}

@article{cbis_ddsm,
  title={A curated mammography data set for use in computer-aided detection and diagnosis research},
  author={Lee, Rebecca Sawyer and Gimenez, Francisco and Hoogi, Assaf and Miyake, Kanae Kawai and Gorovoy, Mia and Langlotz, Curtis P},
  journal={Scientific data},
  volume={4},
  pages={170177},
  year={2017}
}
```

## 📧 Contact

For questions or issues, please contact:
- Email: [your_email]
- HPC Support: [hpc_support]

---

**Last Updated:** October 22, 2025
