"""
Prepare YOLO format bounding boxes from ROI masks

This script:
1. Loads ROI masks from CBIS-DDSM dataset
2. Extracts bounding boxes from masks using connected components
3. Filters out noise boxes (area < threshold)
4. Merges overlapping/fragmented boxes (IoU > threshold)
5. Converts to YOLO format: <class_id> <x_center> <y_center> <width> <height>
6. Saves labels in YOLO directory structure

Reduces ~660 boxes/image → 1-5 meaningful boxes/image
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import pydicom
from tqdm import tqdm
import json
import logging
from typing import List, Tuple, Dict
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import CBISDDSMDataset

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Prepare YOLO Format Bounding Boxes')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Root directory of CBIS-DDSM dataset')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for YOLO dataset')
    parser.add_argument('--min_box_area', type=int, default=50,
                        help='Minimum box area in pixels (filter noise)')
    parser.add_argument('--merge_iou_threshold', type=float, default=0.5,
                        help='IoU threshold for merging fragmented boxes')
    parser.add_argument('--max_boxes_per_image', type=int, default=10,
                        help='Maximum boxes to keep per image (keep top by area)')
    parser.add_argument('--image_format', type=str, default='png', choices=['png', 'jpg'],
                        help='Output image format')
    return parser.parse_args()


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute IoU between two boxes
    
    Args:
        box1, box2: [x1, y1, x2, y2] format
    
    Returns:
        IoU score between 0 and 1
    """
    # Intersection area
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    
    if x2_inter < x1_inter or y2_inter < y1_inter:
        return 0.0
    
    inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
    
    # Union area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0


def merge_boxes(boxes: np.ndarray, iou_threshold: float = 0.5) -> np.ndarray:
    """
    Merge overlapping/fragmented boxes using IoU threshold
    
    Args:
        boxes: Array of boxes in [x1, y1, x2, y2] format, shape (N, 4)
        iou_threshold: Threshold for merging (0.5 = 50% overlap)
    
    Returns:
        Merged boxes array, shape (M, 4) where M <= N
    """
    if len(boxes) == 0:
        return boxes
    
    # Sort by area (largest first)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    sorted_indices = np.argsort(areas)[::-1]
    boxes = boxes[sorted_indices]
    
    merged = []
    used = np.zeros(len(boxes), dtype=bool)
    
    for i in range(len(boxes)):
        if used[i]:
            continue
        
        current_box = boxes[i].copy()
        boxes_to_merge = [current_box]
        used[i] = True
        
        # Find all boxes that overlap with current box
        for j in range(i + 1, len(boxes)):
            if used[j]:
                continue
            
            iou = compute_iou(current_box, boxes[j])
            if iou >= iou_threshold:
                boxes_to_merge.append(boxes[j])
                used[j] = True
        
        # Merge all overlapping boxes by taking bounding box of all
        if len(boxes_to_merge) > 0:
            all_boxes = np.array(boxes_to_merge)
            merged_box = np.array([
                all_boxes[:, 0].min(),  # x1
                all_boxes[:, 1].min(),  # y1
                all_boxes[:, 2].max(),  # x2
                all_boxes[:, 3].max()   # y2
            ])
            merged.append(merged_box)
    
    return np.array(merged) if merged else np.empty((0, 4))


def extract_boxes_from_mask(mask: np.ndarray, min_area: int = 50) -> np.ndarray:
    """
    Extract bounding boxes from binary mask using connected components
    
    Args:
        mask: Binary mask (H, W)
        min_area: Minimum area to consider as valid box
    
    Returns:
        Array of boxes in [x1, y1, x2, y2] format, shape (N, 4)
    """
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    
    boxes = []
    for i in range(1, num_labels):  # Skip background (label 0)
        x, y, w, h, area = stats[i]
        
        # Filter small noise boxes
        if area < min_area:
            continue
        
        # Box in [x1, y1, x2, y2] format
        boxes.append([x, y, x + w, y + h])
    
    return np.array(boxes) if boxes else np.empty((0, 4))


def boxes_to_yolo_format(boxes: np.ndarray, img_width: int, img_height: int, 
                         class_id: int) -> List[str]:
    """
    Convert boxes to YOLO format
    
    Args:
        boxes: Array of boxes in [x1, y1, x2, y2] format, shape (N, 4)
        img_width, img_height: Image dimensions for normalization
        class_id: Class ID (0 for BENIGN, 1 for MALIGNANT)
    
    Returns:
        List of YOLO format strings: "<class> <x_center> <y_center> <width> <height>"
        All coordinates normalized to [0, 1]
    """
    yolo_labels = []
    
    for box in boxes:
        x1, y1, x2, y2 = box
        
        # Convert to YOLO format (center x, center y, width, height)
        x_center = (x1 + x2) / 2.0 / img_width
        y_center = (y1 + y2) / 2.0 / img_height
        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height
        
        # Clamp to [0, 1]
        x_center = np.clip(x_center, 0, 1)
        y_center = np.clip(y_center, 0, 1)
        width = np.clip(width, 0, 1)
        height = np.clip(height, 0, 1)
        
        # Format: <class> <x> <y> <w> <h>
        yolo_labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
    
    return yolo_labels


def load_dicom_image(dicom_path: Path) -> np.ndarray:
    """Load DICOM image and normalize to 0-255 range"""
    dcm = pydicom.dcmread(str(dicom_path))
    image = dcm.pixel_array.astype(np.float32)
    
    # Normalize to 0-255
    image = (image - image.min()) / (image.max() - image.min() + 1e-8) * 255
    return image.astype(np.uint8)


def process_split(data_root: Path, split: str, output_dir: Path, args) -> Dict:
    """
    Process one split (train/val/test)
    
    Returns:
        Statistics dictionary
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing {split.upper()} split")
    logger.info(f"{'='*60}")
    
    start_time = time.time()
    
    # Load metadata CSVs
    if split == 'test':
        calc_df = pd.read_csv(data_root / 'calc_test.csv')
        mass_df = pd.read_csv(data_root / 'mass_test.csv')
    else:
        calc_df = pd.read_csv(data_root / 'calc_train.csv')
        mass_df = pd.read_csv(data_root / 'mass_train.csv')
        
        # Split train into train/val (80/20)
        if split == 'train':
            calc_df = calc_df.sample(frac=0.8, random_state=42)
            mass_df = mass_df.sample(frac=0.8, random_state=42)
        else:  # val
            calc_df = calc_df.drop(calc_df.sample(frac=0.8, random_state=42).index)
            mass_df = mass_df.drop(mass_df.sample(frac=0.8, random_state=42).index)
    
    df = pd.concat([calc_df, mass_df], ignore_index=True)
    logger.info(f"Total samples: {len(df)}")
    
    # Create output directories
    images_dir = output_dir / 'images' / split
    labels_dir = output_dir / 'labels' / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    stats = {
        'total_samples': 0,
        'samples_with_boxes': 0,
        'samples_without_boxes': 0,
        'total_boxes_before': 0,
        'total_boxes_after': 0,
        'boxes_per_image': [],
        'processing_times': []
    }
    
    # Process each sample
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {split}"):
        sample_start = time.time()
        
        try:
            # Get image path
            raw_image_path = row['image_file_path'].replace('\\', '/')
            # Remove redundant CBIS-DDSM prefix if present (data_root already includes it)
            if raw_image_path.startswith('CBIS-DDSM/'):
                raw_image_path = raw_image_path[len('CBIS-DDSM/'):]
            image_path = data_root / raw_image_path
            
            # If path is a directory, search for DICOM file inside
            if image_path.exists() and image_path.is_dir():
                dcm_files = list(image_path.glob('**/*.dcm'))
                if dcm_files:
                    image_path = dcm_files[0]
                else:
                    logger.warning(f"No DICOM files found in directory: {image_path}")
                    continue
            elif not image_path.exists():
                logger.warning(f"Image path not found: {image_path}")
                continue
            
            # Load DICOM image
            image = load_dicom_image(image_path)
            img_height, img_width = image.shape[:2]
            
            # Get class label
            pathology = str(row['pathology']).upper()
            class_id = 1 if 'MALIGNANT' in pathology else 0
            class_name = 'MALIGNANT' if class_id == 1 else 'BENIGN'
            
            # Extract boxes from ROI mask if available
            boxes = np.empty((0, 4))
            if pd.notna(row.get('roi_mask_file_path')):
                raw_roi_path = row['roi_mask_file_path'].replace('\\', '/')
                # Remove redundant CBIS-DDSM prefix if present
                if raw_roi_path.startswith('CBIS-DDSM/'):
                    raw_roi_path = raw_roi_path[len('CBIS-DDSM/'):]
                roi_path = data_root / raw_roi_path
                
                # If path is a directory, search for DICOM file inside
                if roi_path.exists() and roi_path.is_dir():
                    dcm_files = list(roi_path.glob('**/*.dcm'))
                    if dcm_files:
                        roi_path = dcm_files[0]
                    else:
                        roi_path = None
                elif not roi_path.exists():
                    roi_path = None
                
                if roi_path:
                    # Load ROI mask
                    roi_mask = load_dicom_image(roi_path)
                    
                    # Binarize mask
                    _, binary_mask = cv2.threshold(roi_mask, 127, 255, cv2.THRESH_BINARY)
                    
                    # Extract boxes from mask
                    boxes = extract_boxes_from_mask(binary_mask, min_area=args.min_box_area)
                    stats['total_boxes_before'] += len(boxes)
                    
                    # Merge overlapping boxes
                    if len(boxes) > 0:
                        boxes = merge_boxes(boxes, iou_threshold=args.merge_iou_threshold)
                    
                    # Keep only top N boxes by area
                    if len(boxes) > args.max_boxes_per_image:
                        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                        top_indices = np.argsort(areas)[::-1][:args.max_boxes_per_image]
                        boxes = boxes[top_indices]
            
            # Save image
            image_filename = f"{split}_{idx:06d}.{args.image_format}"
            image_path_out = images_dir / image_filename
            
            if args.image_format == 'png':
                cv2.imwrite(str(image_path_out), image)
            else:
                cv2.imwrite(str(image_path_out), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            # Save YOLO labels
            label_filename = f"{split}_{idx:06d}.txt"
            label_path_out = labels_dir / label_filename
            
            if len(boxes) > 0:
                yolo_labels = boxes_to_yolo_format(boxes, img_width, img_height, class_id)
                with open(label_path_out, 'w') as f:
                    f.write('\n'.join(yolo_labels))
                
                stats['samples_with_boxes'] += 1
                stats['total_boxes_after'] += len(boxes)
                stats['boxes_per_image'].append(len(boxes))
            else:
                # Create empty label file
                label_path_out.touch()
                stats['samples_without_boxes'] += 1
                stats['boxes_per_image'].append(0)
            
            stats['total_samples'] += 1
            stats['processing_times'].append(time.time() - sample_start)
            
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            continue
    
    elapsed_time = time.time() - start_time
    
    # Log statistics
    logger.info(f"\n{split.upper()} Statistics:")
    logger.info(f"  Total samples processed: {stats['total_samples']}")
    logger.info(f"  Samples with boxes: {stats['samples_with_boxes']}")
    logger.info(f"  Samples without boxes: {stats['samples_without_boxes']}")
    logger.info(f"  Total boxes before filtering: {stats['total_boxes_before']}")
    logger.info(f"  Total boxes after filtering: {stats['total_boxes_after']}")
    if stats['boxes_per_image']:
        logger.info(f"  Boxes per image (avg): {np.mean(stats['boxes_per_image']):.2f}")
        logger.info(f"  Boxes per image (std): {np.std(stats['boxes_per_image']):.2f}")
        logger.info(f"  Boxes per image (max): {np.max(stats['boxes_per_image'])}")
    logger.info(f"  Processing time: {elapsed_time:.2f}s ({elapsed_time/60:.2f}min)")
    if stats['processing_times']:
        logger.info(f"  Avg time per sample: {np.mean(stats['processing_times']):.3f}s")
    
    return stats


def create_dataset_yaml(output_dir: Path, stats: Dict):
    """Create YOLO dataset.yaml configuration file"""
    yaml_content = f"""# CBIS-DDSM Mammography Lesion Detection Dataset
# YOLOv9 format

# Paths (relative to dataset root)
path: {output_dir}
train: images/train
val: images/val
test: images/test

# Classes
nc: 2  # Number of classes
names: ['BENIGN', 'MALIGNANT']

# Dataset statistics
train_samples: {stats['train']['total_samples']}
val_samples: {stats['val']['total_samples']}
test_samples: {stats['test']['total_samples']}

# Box statistics
avg_boxes_per_image: {(stats['train']['total_boxes_after'] + stats['val']['total_boxes_after']) / max(1, stats['train']['total_samples'] + stats['val']['total_samples']):.2f}
"""
    
    yaml_path = output_dir / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    logger.info(f"\n✓ Created dataset.yaml at {yaml_path}")


def main():
    args = parse_args()
    
    logger.info("="*60)
    logger.info("YOLO Bounding Box Preparation")
    logger.info("="*60)
    logger.info(f"Data root: {args.data_root}")
    logger.info(f"Output dir: {args.output_dir}")
    logger.info(f"Min box area: {args.min_box_area} pixels²")
    logger.info(f"Merge IoU threshold: {args.merge_iou_threshold}")
    logger.info(f"Max boxes per image: {args.max_boxes_per_image}")
    logger.info(f"Image format: {args.image_format}")
    logger.info("="*60)
    
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    total_start_time = time.time()
    
    # Process each split
    all_stats = {}
    for split in ['train', 'val', 'test']:
        all_stats[split] = process_split(data_root, split, output_dir, args)
    
    # Create dataset.yaml
    create_dataset_yaml(output_dir, all_stats)
    
    # Save detailed statistics
    stats_file = output_dir / 'box_preparation_stats.json'
    with open(stats_file, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        stats_serializable = {}
        for split, stats in all_stats.items():
            stats_serializable[split] = {
                k: v.tolist() if isinstance(v, np.ndarray) else 
                   [float(x) for x in v] if isinstance(v, list) else v
                for k, v in stats.items()
            }
        json.dump(stats_serializable, f, indent=2)
    
    total_time = time.time() - total_start_time
    
    logger.info("\n" + "="*60)
    logger.info("✓ YOLO Box Preparation Complete!")
    logger.info("="*60)
    logger.info(f"Total processing time: {total_time:.2f}s ({total_time/60:.2f}min)")
    logger.info(f"Dataset saved to: {output_dir}")
    logger.info(f"Statistics saved to: {stats_file}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
