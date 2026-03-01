#!/bin/bash
#SBATCH --job-name=yolo_train
#SBATCH -p debug
#SBATCH -o yolo_train_%j.out
#SBATCH -e yolo_train_%j.err
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=256G

# Strict error handling
set -e
set -u

# ============================================================================
# CRITICAL FIX: Force single-threaded libraries
# ============================================================================
export MKL_INTERFACE_LAYER=""
export MPLBACKEND=Agg

# ✅ NUEVO: Forzar single-thread en TODAS las librerías
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OPENCV_NUM_THREADS=1  # ← CRÍTICO para Albumentations

#**********************************************************
# YOLOv8 Training for CBIS-DDSM Mammography Detection
# 
# Pipeline:
# 1. Prepare YOLO format bounding boxes from ROI masks
# 2. Train YOLOv8 model with transfer learning
# 3. Evaluate model on test set
# 4. Generate comprehensive reports
#
#**********************************************************

# Start timing
SCRIPT_START=$(date +%s)

# Paths configuration
PROJECT_DIR="/data_HPC02/anna_ia/Codigo"
DATA_DIR="/data_HPC02/anna_ia/CBIS-DDSM"
OUTPUT_BASE="/data_HPC02/anna_ia/yolo_output"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${OUTPUT_BASE}/${TIMESTAMP}"

# Create output directories
mkdir -p $OUTPUT_DIR
mkdir -p $PROJECT_DIR/logs

# Configuration files
YOLO_CONFIG="$PROJECT_DIR/configs/yolo_config.yaml"

echo "=========================================="
echo "YOLOv8 Mammography Detection Training"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: 256G"
echo "Start time: $(date)"
echo "=========================================="

# Matplotlib backend (necesario para plots)
export MPLBACKEND="Agg"
export MPLCONFIGDIR="/tmp/matplotlib-$USER-$SLURM_JOB_ID"
mkdir -p $MPLCONFIGDIR

# Prevent MKL unbound variable error (necesario para conda)
export MKL_INTERFACE_LAYER="GNU,LP64"

# Load conda environment
echo ""
echo "[INFO] Loading environment: annaia_cpu"
source /data_HPC02/miniconda3/etc/profile.d/conda.sh
conda activate annaia_cpu

# Verify ultralytics is installed
echo ""
echo "[INFO] Verifying ultralytics installation..."
python -c "import ultralytics; print(f'ultralytics version: {ultralytics.__version__}')" || {
    echo "[WARNING] ultralytics not found, installing..."
    pip install ultralytics
}

echo ""
echo "[INFO] Environment information:"
python --version
echo "Python executable: $(which python)"

echo ""
echo "[INFO] Paths:"
echo "  - Project: $PROJECT_DIR"
echo "  - Dataset: $DATA_DIR"
echo "  - Output: $OUTPUT_DIR"
echo "  - Config: $YOLO_CONFIG"

# Log file paths
PREP_LOG="$PROJECT_DIR/logs/yolo_prep_boxes_${SLURM_JOB_ID}_${TIMESTAMP}.log"
TRAIN_LOG="$PROJECT_DIR/logs/yolo_train_${SLURM_JOB_ID}_${TIMESTAMP}.log"
EVAL_LOG="$PROJECT_DIR/logs/yolo_eval_${SLURM_JOB_ID}_${TIMESTAMP}.log"

echo ""
echo "[INFO] Log files:"
echo "  - Box preparation: $PREP_LOG"
echo "  - Training: $TRAIN_LOG"
echo "  - Evaluation: $EVAL_LOG"

# =============================================================================
# STEP 1: Prepare YOLO Format Bounding Boxes
# =============================================================================

# Check for existing processed data to reuse
EXISTING_DATA_DIR="/data_HPC02/anna_ia/yolo_output/20251023_095319/yolo_dataset"
YOLO_DATASET_DIR="$OUTPUT_DIR/yolo_dataset"
REUSE_DATA=false

echo ""
echo "=========================================="
echo "Checking for existing processed data..."
echo "=========================================="

if [ -f "$EXISTING_DATA_DIR/dataset.yaml" ] && \
   [ -d "$EXISTING_DATA_DIR/images/train" ] && \
   [ -d "$EXISTING_DATA_DIR/labels/train" ]; then
    echo "[INFO] ✅ Found existing processed data!"
    echo "[INFO] Location: $EXISTING_DATA_DIR"
    echo "[INFO] Checking data integrity..."
    
    # Count files to verify data is complete
    TRAIN_IMAGES=$(find "$EXISTING_DATA_DIR/images/train" -type f 2>/dev/null | wc -l)
    TRAIN_LABELS=$(find "$EXISTING_DATA_DIR/labels/train" -type f 2>/dev/null | wc -l)
    
    echo "[INFO] Found $TRAIN_IMAGES training images"
    echo "[INFO] Found $TRAIN_LABELS training labels"
    
    if [ "$TRAIN_IMAGES" -gt 2000 ] && [ "$TRAIN_LABELS" -gt 2000 ]; then
        echo "[INFO] ✅ Data appears complete (>2000 files)"
        echo "[INFO] 🚀 REUSING existing processed data - SKIPPING Step 1"
        REUSE_DATA=true
    else
        echo "[WARNING] Data incomplete, will process from scratch"
        REUSE_DATA=false
    fi
else
    echo "[INFO] No existing processed data found"
    echo "[INFO] Will process data from scratch"
fi

echo ""

STEP1_START=$(date +%s)

if [ "$REUSE_DATA" = true ]; then
    # =============================================================================
    # STEP 1 (SKIPPED): Reusing Existing Data
    # =============================================================================
    echo "=========================================="
    echo "STEP 1: REUSING Existing YOLO Data (NO COPY)"
    echo "=========================================="
    echo "[INFO] ⚡ Using existing data directly (zero I/O overhead)"
    echo "[INFO] Location: $EXISTING_DATA_DIR"
    echo "[INFO] 🚀 Skipping data preparation entirely"
    echo ""
    
    # NO COPY - Just use the existing directory directly
    YOLO_DATASET_DIR="$EXISTING_DATA_DIR"
    
    # Log that we skipped this step
    echo "[SKIP] Step 1 skipped - reusing existing data" > "$PREP_LOG"
    echo "Data location: $EXISTING_DATA_DIR" >> "$PREP_LOG"
    echo "Files: $TRAIN_IMAGES images, $TRAIN_LABELS labels" >> "$PREP_LOG"
    
    echo "[SUCCESS] ✅ Data reuse configured!"
    echo "[INFO] Time saved: ~2-3 hours"
    echo "[INFO] I/O saved: Zero disk operations"
    echo ""
    
    STEP1_END=$(date +%s)
    STEP1_TIME=$((STEP1_END - STEP1_START))
    
else
    # =============================================================================
    # STEP 1 (NORMAL): Prepare YOLO Format Bounding Boxes
    # =============================================================================
    echo "=========================================="
    echo "STEP 1: Preparing YOLO Bounding Boxes"
    echo "=========================================="
    echo "[INFO] This step:"
    echo "  - Loads ROI masks from CBIS-DDSM"
    echo "  - Extracts bounding boxes from masks"
    echo "  - Filters noise boxes (area < 50px²)"
    echo "  - Merges fragmented boxes (IoU > 0.5)"
    echo "  - Reduces ~660 boxes/image → 1-5 boxes/image"
    echo "  - Converts to YOLO format"
    echo ""

    time srun python -u scripts/prepare_yolo_boxes.py \
        --data_root $DATA_DIR \
        --output_dir $YOLO_DATASET_DIR \
        --min_box_area 50 \
        --merge_iou_threshold 0.5 \
        --max_boxes_per_image 10 \
        --image_format png \
        2>&1 | tee "$PREP_LOG"

    STEP1_END=$(date +%s)
    STEP1_TIME=$((STEP1_END - STEP1_START))

    if [ $? -eq 0 ]; then
        echo ""
        echo "[SUCCESS] Box preparation completed in ${STEP1_TIME}s ($((STEP1_TIME/60))min)"
    else
        echo ""
        echo "[ERROR] Box preparation failed!"
        exit 1
    fi
fi

# Verify dataset.yaml exists (either copied or newly created)
DATASET_YAML="$YOLO_DATASET_DIR/dataset.yaml"
if [ ! -f "$DATASET_YAML" ]; then
    echo "[ERROR] dataset.yaml not found at $DATASET_YAML"
    exit 1
fi

echo "[INFO] Dataset YAML: $DATASET_YAML"

# =============================================================================
# STEP 2: Train YOLOv8 Model
# =============================================================================
echo ""
echo "=========================================="
echo "STEP 2: Training YOLOv8 Model"
echo "=========================================="
echo "[INFO] This step:"
echo "  - Loads YOLOv8x pre-trained weights (COCO)"
echo "  - Fine-tunes on mammography dataset"
echo "  - Uses 256 CPUs for parallel data loading"
echo "  - Expected time: 1-2 days"
echo ""

STEP2_START=$(date +%s)

TRAIN_OUTPUT_DIR="$OUTPUT_DIR/training"

time srun python -u scripts/train_yolo.py \
    "$DATASET_YAML" \
    yolov8n.pt \
    2>&1 | tee "$TRAIN_LOG"

STEP2_END=$(date +%s)
STEP2_TIME=$((STEP2_END - STEP2_START))

if [ $? -eq 0 ]; then
    echo ""
    echo "[SUCCESS] Training completed in ${STEP2_TIME}s ($((STEP2_TIME/3600))h)"
else
    echo ""
    echo "[ERROR] Training failed!"
    exit 1
fi

# Find best model weights
BEST_WEIGHTS=$(find $TRAIN_OUTPUT_DIR -name "best.pt" -type f | head -n 1)

if [ -z "$BEST_WEIGHTS" ]; then
    echo "[WARNING] best.pt not found, looking for last.pt..."
    BEST_WEIGHTS=$(find $TRAIN_OUTPUT_DIR -name "last.pt" -type f | head -n 1)
fi

if [ -z "$BEST_WEIGHTS" ]; then
    echo "[ERROR] No model weights found in $TRAIN_OUTPUT_DIR"
    exit 1
fi

echo "[INFO] Best model weights: $BEST_WEIGHTS"

# =============================================================================
# STEP 3: Evaluate Model on Test Set
# =============================================================================
echo ""
echo "=========================================="
echo "STEP 3: Evaluating Model on Test Set"
echo "=========================================="
echo "[INFO] This step:"
echo "  - Evaluates model on test set"
echo "  - Computes mAP@0.5, mAP@0.75"
echo "  - Generates confusion matrix"
echo "  - Creates prediction visualizations"
echo ""

STEP3_START=$(date +%s)

EVAL_OUTPUT_DIR="$OUTPUT_DIR/evaluation"

time srun python -u scripts/evaluate_yolo.py \
    --model $BEST_WEIGHTS \
    --data_yaml $DATASET_YAML \
    --output_dir $EVAL_OUTPUT_DIR \
    --split test \
    --conf_thres 0.5 \
    --iou_thres 0.45 \
    --max_det 10 \
    --save_visualizations \
    --num_visualizations 50 \
    --device cpu \
    2>&1 | tee "$EVAL_LOG"

STEP3_END=$(date +%s)
STEP3_TIME=$((STEP3_END - STEP3_START))

if [ $? -eq 0 ]; then
    echo ""
    echo "[SUCCESS] Evaluation completed in ${STEP3_TIME}s ($((STEP3_TIME/60))min)"
else
    echo ""
    echo "[WARNING] Evaluation completed with warnings"
fi

# =============================================================================
# Final Summary
# =============================================================================
SCRIPT_END=$(date +%s)
TOTAL_TIME=$((SCRIPT_END - SCRIPT_START))

echo ""
echo "=========================================="
echo "Job Summary"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "End time: $(date)"
echo ""
echo "Timing Breakdown:"
echo "  - Box preparation: ${STEP1_TIME}s ($((STEP1_TIME/60))min)"
echo "  - Training: ${STEP2_TIME}s ($((STEP2_TIME/3600))h)"
echo "  - Evaluation: ${STEP3_TIME}s ($((STEP3_TIME/60))min)"
echo "  - Total: ${TOTAL_TIME}s ($((TOTAL_TIME/3600))h)"
echo ""
echo "Output Directory: $OUTPUT_DIR"
echo "  - Dataset: $YOLO_DATASET_DIR"
echo "  - Training: $TRAIN_OUTPUT_DIR"
echo "  - Evaluation: $EVAL_OUTPUT_DIR"
echo ""
echo "Model Weights: $BEST_WEIGHTS"
echo ""
echo "Log Files:"
echo "  - $PREP_LOG"
echo "  - $TRAIN_LOG"
echo "  - $EVAL_LOG"
echo "=========================================="

echo ""
echo "[SUCCESS] YOLOv8 training pipeline completed!"