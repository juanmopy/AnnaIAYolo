#!/bin/bash
#SBATCH --job-name=cbis_prep
#SBATCH -p debug
#SBATCH -o cbis_prep_%j.out
#SBATCH -e cbis_prep_%j.err
#SBATCH --time=00:30:00                
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16             
#SBATCH --mem=64G                      

# Strict error handling
set -e
set -u
set -o pipefail

#**********************************************************
# CBIS-DDSM Data Preparation 
# No image resizing 
#**********************************************************

echo "=========================================="
echo "CBIS-DDSM Data Preparation"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "Memory: 64GB"
echo "Start time: $(date)"
echo "=========================================="
echo ""

#**********************************************************
# CPU Optimization Environment Variables
#**********************************************************
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TORCH_NUM_THREADS=16
export TORCH_NUM_INTEROP_THREADS=4

# Matplotlib backend and config directory
export MPLBACKEND="Agg"
export MPLCONFIGDIR="/tmp/matplotlib-$USER-$SLURM_JOB_ID"
mkdir -p $MPLCONFIGDIR

echo "[INFO] CPU optimization:"
echo "  - OMP threads: $OMP_NUM_THREADS"
echo "  - MKL threads: $MKL_NUM_THREADS"
echo "  - PyTorch threads: $TORCH_NUM_THREADS"
echo "  - Matplotlib config: $MPLCONFIGDIR"
echo ""

#**********************************************************
# Initialize CONDA Environment
#**********************************************************
export PATH="/data_HPC02/miniconda3/bin:$PATH"
source /data_HPC02/miniconda3/etc/profile.d/conda.sh
conda activate annaia_env

echo "[INFO] Environment: $CONDA_DEFAULT_ENV"
echo ""

#**********************************************************
# Set Project Paths
#**********************************************************
PROJECT_DIR="/data_HPC02/anna_ia/Codigo"
DATA_DIR="/data_HPC02/anna_ia/CBIS-DDSM"
OUTPUT_DIR="/data_HPC02/anna_ia/processed_data"

echo "[INFO] Paths:"
echo "  - Project: $PROJECT_DIR"
echo "  - Dataset: $DATA_DIR"
echo "  - Output: $OUTPUT_DIR"
echo ""

# Create directories
mkdir -p $OUTPUT_DIR "$OUTPUT_DIR/visualizations" "$OUTPUT_DIR/statistics" "$PROJECT_DIR/logs"

cd $PROJECT_DIR

#**********************************************************
# Setup Log Files
#**********************************************************
LOG_DIR="$PROJECT_DIR/logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
PREP_LOG="$LOG_DIR/prepare_dataset_${SLURM_JOB_ID}_${TIMESTAMP}.log"
VAL_LOG="$LOG_DIR/validate_data_${SLURM_JOB_ID}_${TIMESTAMP}.log"
VIS_LOG="$LOG_DIR/generate_visualizations_${SLURM_JOB_ID}_${TIMESTAMP}.log"

echo "[INFO] Log files:"
echo "  - Preparation: $PREP_LOG"
echo "  - Validation: $VAL_LOG"
echo "  - Visualization: $VIS_LOG"
echo ""

#**********************************************************
# Data Preparation Pipeline
#**********************************************************
NUM_WORKERS=8  

echo "=========================================="
echo "Starting Data Preparation"
echo "=========================================="
echo "[INFO] Workers: $NUM_WORKERS (optimized)"
echo "[INFO] Batch size: 4"
echo "[INFO] Processing at FULL RESOLUTION (no resizing)"
echo ""

time srun python -u scripts/prepare_dataset.py \
    --data_root $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    --num_workers $NUM_WORKERS \
    --batch_size 4 \
    --validate \
    --save_stats \
    --no_resize \
    --cpu_only \
    2>&1 | tee "$PREP_LOG"

echo ""
echo "[SUCCESS] Data preparation completed"
echo ""

#**********************************************************
# Validate Data
#**********************************************************
echo "=========================================="
echo "Validating Preprocessed Data"
echo "=========================================="
echo ""

time srun python -u scripts/validate_data.py \
    --output_dir $OUTPUT_DIR \
    --data_root $DATA_DIR \
    --check_shapes \
    --check_labels \
    --num_samples 10 \
    2>&1 | tee "$VAL_LOG"

echo ""
echo "[SUCCESS] Validation completed"
echo ""

# ============================================================
# STEP 3: Generate CRISP-DM Visualizations
# ============================================================
echo ""
echo "=========================================="
echo "[INFO] Generating CRISP-DM Visualizations"
echo "=========================================="
echo ""

time srun python -u scripts/generate_visualizations.py \
    --data_root $DATA_DIR \
    --output_dir $OUTPUT_DIR \
    --num_samples 200 \
    --save_examples 20 \
    2>&1 | tee "$VIS_LOG"

echo ""
echo "[SUCCESS] Visualizations completed"
echo ""

#**********************************************************
# Job Summary
#**********************************************************
echo "=========================================="
echo "Job Summary"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "End time: $(date)"
echo "Duration: $SECONDS seconds"
echo "=========================================="
echo ""
echo "[INFO] Log files saved to:"
echo "  - $PREP_LOG"
echo "  - $VAL_LOG"
echo "  - $VIS_LOG"
echo ""
echo "[SUCCESS] CPU-optimized data preparation completed!"
echo "All images processed at FULL RESOLUTION"
echo ""

exit 0
