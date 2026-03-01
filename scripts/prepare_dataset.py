"""
CBIS-DDSM Dataset Preparation Script (CPU-Optimized)
Prepares the dataset for training without resizing images.
"""

import os
import sys
import argparse
import logging
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import numpy as np
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import CBISDDSMDataset
from data.preprocessing import get_train_transforms, get_val_transforms

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Prepare CBIS-DDSM dataset for CPU-only training (no resizing)'
    )
    
    # Required arguments
    parser.add_argument(
        '--data_root',
        type=str,
        required=True,
        help='Root directory of CBIS-DDSM dataset'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help='Output directory for processed data and statistics'
    )
    
    # Optional arguments
    parser.add_argument(
        '--num_workers',
        type=int,
        default=32,
        help='Number of workers for data loading (default: 32 for CPU)'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=4,
        help='Batch size (default: 4 for full-size images)'
    )
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Run validation after preparation'
    )
    parser.add_argument(
        '--save_stats',
        action='store_true',
        help='Save dataset statistics'
    )
    parser.add_argument(
        '--no_resize',
        action='store_true',
        help='Do not resize images (keep original size)'
    )
    parser.add_argument(
        '--cpu_only',
        action='store_true',
        help='Force CPU-only processing (no GPU)'
    )
    
    return parser.parse_args()


def setup_cpu_optimization():
    """Setup CPU optimization settings."""
    import os
    
    # Set environment variables for CPU optimization
    os.environ['OMP_NUM_THREADS'] = '64'
    os.environ['MKL_NUM_THREADS'] = '64'
    os.environ['OPENBLAS_NUM_THREADS'] = '64'
    
    # PyTorch CPU settings
    torch.set_num_threads(64)
    torch.set_num_interop_threads(8)
    
    logger.info(f"✓ CPU threads: {torch.get_num_threads()}")
    logger.info(f"✓ Interop threads: {torch.get_num_interop_threads()}")


def validate_dataset_paths(data_root: str) -> bool:
    """Validate that dataset paths exist."""
    data_root = Path(data_root)
    
    required_files = [
        'calc_train.csv',
        'mass_train.csv',
        'calc_test.csv',
        'mass_test.csv'
    ]
    
    logger.info("Validating dataset structure...")
    
    missing_files = []
    for file in required_files:
        file_path = data_root / file
        if not file_path.exists():
            missing_files.append(file)
            logger.error(f"✗ Missing: {file}")
        else:
            logger.info(f"✓ Found: {file}")
    
    if missing_files:
        logger.error(f"Missing {len(missing_files)} required CSV files")
        return False
    
    logger.info("✓ All required files found")
    return True


def create_output_directories(output_dir: str):
    """Create output directory structure."""
    output_dir = Path(output_dir)
    
    subdirs = [
        'statistics',
        'visualizations',
        'checkpoints'
    ]
    
    for subdir in subdirs:
        dir_path = output_dir / subdir
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"✓ Created: {dir_path}")


def prepare_dataset(args):
    """Main dataset preparation function."""
    
    logger.info("="*60)
    logger.info("CBIS-DDSM Dataset Preparation (CPU-Only, No Resizing)")
    logger.info("="*60)
    logger.info(f"Data root: {args.data_root}")
    logger.info(f"Output dir: {args.output_dir}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Num workers: {args.num_workers}")
    logger.info(f"No resize: {args.no_resize}")
    logger.info(f"CPU only: {args.cpu_only}")
    logger.info("="*60)
    logger.info("")
    
    # 1. Setup CPU optimization
    setup_cpu_optimization()
    
    # 2. Validate paths
    if not validate_dataset_paths(args.data_root):
        logger.error("Dataset validation failed!")
        return False
    
    # 3. Create output directories
    create_output_directories(args.output_dir)
    
    # 4. Create datasets
    logger.info("")
    logger.info("Creating datasets...")
    
    try:
        # Train dataset
        train_dataset = CBISDDSMDataset(
            root_dir=args.data_root,
            split='train',
            transform=get_train_transforms(
                image_size=None if args.no_resize else (640, 640),
                mode='detection',
                no_resize=args.no_resize
            ),
            mode='detection'
        )
        logger.info(f"✓ Train dataset: {len(train_dataset)} samples")
        
        # Validation dataset
        val_dataset = CBISDDSMDataset(
            root_dir=args.data_root,
            split='val',
            transform=get_val_transforms(
                image_size=None if args.no_resize else (640, 640),
                mode='detection',
                no_resize=args.no_resize
            ),
            mode='detection'
        )
        logger.info(f"✓ Val dataset: {len(val_dataset)} samples")
        
        # Test dataset
        test_dataset = CBISDDSMDataset(
            root_dir=args.data_root,
            split='test',
            transform=get_val_transforms(
                image_size=None if args.no_resize else (640, 640),
                mode='detection',
                no_resize=args.no_resize
            ),
            mode='detection'
        )
        logger.info(f"✓ Test dataset: {len(test_dataset)} samples")
        
    except Exception as e:
        logger.error(f"Failed to create datasets: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 5. Get class distribution
    logger.info("")
    logger.info("Computing class distributions...")
    
    train_dist = train_dataset.get_class_distribution()
    val_dist = val_dataset.get_class_distribution()
    test_dist = test_dataset.get_class_distribution()
    
    logger.info(f"Train: {train_dist}")
    logger.info(f"Val: {val_dist}")
    logger.info(f"Test: {test_dist}")
    
    # 6. Sample data loading test
    logger.info("")
    logger.info("Testing data loading...")
    
    try:
        # Test a few samples
        num_test_samples = min(5, len(train_dataset))
        
        for i in range(num_test_samples):
            image, target = train_dataset[i]
            logger.info(f"Sample {i}: Image shape={image.shape}, Label={target['label']}")
            
            if 'boxes' in target and target['boxes'] is not None:
                logger.info(f"  Boxes: {target['boxes'].shape}")
        
        logger.info("✓ Data loading test passed")
        
    except Exception as e:
        logger.error(f"Data loading test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. Save statistics
    if args.save_stats:
        logger.info("")
        logger.info("Saving statistics...")
        
        stats = {
            'dataset_info': {
                'data_root': args.data_root,
                'no_resize': args.no_resize,
                'cpu_only': args.cpu_only
            },
            'splits': {
                'train': {
                    'total_samples': len(train_dataset),
                    'class_distribution': train_dist
                },
                'val': {
                    'total_samples': len(val_dataset),
                    'class_distribution': val_dist
                },
                'test': {
                    'total_samples': len(test_dataset),
                    'class_distribution': test_dist
                }
            }
        }
        
        stats_file = Path(args.output_dir) / 'overall_stats.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"✓ Statistics saved to {stats_file}")
    
    # 8. Validation
    if args.validate:
        logger.info("")
        logger.info("Running validation...")
        
        # Basic shape validation
        try:
            sample_image, sample_target = train_dataset[0]
            
            # Check image
            assert len(sample_image.shape) == 3, f"Expected 3D image, got {sample_image.shape}"
            assert sample_image.shape[0] == 3, f"Expected 3 channels, got {sample_image.shape[0]}"
            
            # Check label
            assert sample_target['label'] in [0, 1], f"Invalid label: {sample_target['label']}"
            
            logger.info("✓ Validation passed")
            
        except AssertionError as e:
            logger.error(f"Validation failed: {e}")
            return False
    
    logger.info("")
    logger.info("="*60)
    logger.info("Dataset preparation completed successfully!")
    logger.info("="*60)
    
    return True


def main():
    """Main entry point."""
    args = parse_args()
    
    start_time = time.time()
    
    success = prepare_dataset(args)
    
    elapsed = time.time() - start_time
    
    logger.info("")
    logger.info(f"Total time: {elapsed:.2f} seconds ({elapsed/60:.2f} minutes)")
    
    if success:
        logger.info("✓ SUCCESS")
        sys.exit(0)
    else:
        logger.error("✗ FAILED")
        sys.exit(1)


if __name__ == '__main__':
    main()
