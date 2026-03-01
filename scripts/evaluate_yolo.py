"""
Evaluate YOLOv9 detection model

This script evaluates a trained YOLOv9 model on the test set,
computing detection metrics and generating visualizations.

Metrics:
- mAP@0.5 and mAP@0.75
- Precision, Recall, F1
- Per-class metrics
- Confusion matrix
- Detection visualizations
"""

import argparse
import sys
from pathlib import Path
import time
import yaml
import json
import logging
from datetime import datetime
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate YOLOv9 Detection Model')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model weights (.pt file)')
    parser.add_argument('--data_yaml', type=str, required=True,
                        help='Path to dataset.yaml file')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for evaluation results')
    parser.add_argument('--split', type=str, default='test', choices=['val', 'test'],
                        help='Dataset split to evaluate on')
    parser.add_argument('--conf_thres', type=float, default=0.5,
                        help='Confidence threshold for detections')
    parser.add_argument('--iou_thres', type=float, default=0.45,
                        help='IoU threshold for NMS')
    parser.add_argument('--max_det', type=int, default=10,
                        help='Maximum detections per image')
    parser.add_argument('--save_visualizations', action='store_true',
                        help='Save prediction visualizations')
    parser.add_argument('--num_visualizations', type=int, default=50,
                        help='Number of visualizations to save')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to use (cpu or cuda)')
    return parser.parse_args()


def load_model(model_path: Path):
    """Load trained YOLOv9 model"""
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics library not found. Install with: pip install ultralytics")
        sys.exit(1)
    
    logger.info(f"Loading model from: {model_path}")
    model = YOLO(str(model_path))
    return model


def evaluate_model(model, data_yaml: Path, args) -> dict:
    """
    Evaluate model on test/val set
    
    Returns:
        Dictionary with evaluation metrics
    """
    logger.info("\n" + "="*80)
    logger.info("Running Model Evaluation")
    logger.info("="*80)
    logger.info(f"Split: {args.split}")
    logger.info(f"Confidence threshold: {args.conf_thres}")
    logger.info(f"IoU threshold: {args.iou_thres}")
    logger.info(f"Max detections: {args.max_det}")
    logger.info("="*80)
    
    start_time = time.time()
    
    # Run validation
    results = model.val(
        data=str(data_yaml),
        split=args.split,
        conf=args.conf_thres,
        iou=args.iou_thres,
        max_det=args.max_det,
        device=args.device,
        plots=True,
        save_json=True,
        verbose=True
    )
    
    eval_time = time.time() - start_time
    
    # Extract metrics
    metrics = {
        'evaluation_time_seconds': eval_time,
        'evaluation_time_minutes': eval_time / 60,
        'split': args.split,
        'confidence_threshold': args.conf_thres,
        'iou_threshold': args.iou_thres,
        'max_detections': args.max_det
    }
    
    # Box metrics (overall)
    if hasattr(results, 'box'):
        box = results.box
        metrics['map50'] = float(box.map50) if hasattr(box, 'map50') else 0.0
        metrics['map75'] = float(box.map75) if hasattr(box, 'map75') else 0.0
        metrics['map50_95'] = float(box.map) if hasattr(box, 'map') else 0.0
        metrics['precision'] = float(box.mp) if hasattr(box, 'mp') else 0.0
        metrics['recall'] = float(box.mr) if hasattr(box, 'mr') else 0.0
        
        # Per-class metrics
        if hasattr(box, 'maps'):
            metrics['per_class_map50'] = {
                'BENIGN': float(box.maps[0]) if len(box.maps) > 0 else 0.0,
                'MALIGNANT': float(box.maps[1]) if len(box.maps) > 1 else 0.0
            }
    
    logger.info("\n" + "="*80)
    logger.info("Evaluation Results")
    logger.info("="*80)
    logger.info(f"Evaluation time: {eval_time:.2f}s ({eval_time/60:.2f}min)")
    logger.info(f"\nOverall Metrics:")
    logger.info(f"  mAP@0.5: {metrics.get('map50', 0):.4f}")
    logger.info(f"  mAP@0.75: {metrics.get('map75', 0):.4f}")
    logger.info(f"  mAP@0.5:0.95: {metrics.get('map50_95', 0):.4f}")
    logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
    logger.info(f"  Recall: {metrics.get('recall', 0):.4f}")
    
    if 'per_class_map50' in metrics:
        logger.info(f"\nPer-Class mAP@0.5:")
        logger.info(f"  BENIGN: {metrics['per_class_map50']['BENIGN']:.4f}")
        logger.info(f"  MALIGNANT: {metrics['per_class_map50']['MALIGNANT']:.4f}")
    
    logger.info("="*80)
    
    return metrics


def generate_visualizations(model, data_yaml: Path, output_dir: Path, args):
    """Generate prediction visualizations"""
    if not args.save_visualizations:
        return
    
    logger.info("\n" + "="*80)
    logger.info("Generating Visualizations")
    logger.info("="*80)
    
    vis_dir = output_dir / 'visualizations'
    vis_dir.mkdir(parents=True, exist_ok=True)
    
    # Load dataset info
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    # Get images path
    dataset_root = Path(data_config['path'])
    if args.split == 'test':
        images_path = dataset_root / data_config['test']
    else:
        images_path = dataset_root / data_config['val']
    
    # Get list of images
    image_files = list(images_path.glob('*.png')) + list(images_path.glob('*.jpg'))
    
    if len(image_files) == 0:
        logger.warning(f"No images found in {images_path}")
        return
    
    # Select random images
    import random
    random.seed(42)
    num_vis = min(args.num_visualizations, len(image_files))
    selected_images = random.sample(image_files, num_vis)
    
    logger.info(f"Generating {num_vis} visualizations...")
    
    start_time = time.time()
    
    # Run predictions and save visualizations
    for i, img_path in enumerate(selected_images):
        try:
            results = model.predict(
                source=str(img_path),
                conf=args.conf_thres,
                iou=args.iou_thres,
                max_det=args.max_det,
                device=args.device,
                save=True,
                project=str(vis_dir),
                name=f'prediction_{i:04d}',
                exist_ok=True
            )
        except Exception as e:
            logger.warning(f"Failed to process {img_path.name}: {e}")
            continue
    
    vis_time = time.time() - start_time
    
    logger.info(f"Saved {num_vis} visualizations to: {vis_dir}")
    logger.info(f"Visualization time: {vis_time:.2f}s ({vis_time/num_vis:.3f}s per image)")
    logger.info("="*80)


def compute_confusion_matrix(model, data_yaml: Path, output_dir: Path, args):
    """Compute and save confusion matrix"""
    logger.info("\n" + "="*80)
    logger.info("Computing Confusion Matrix")
    logger.info("="*80)
    
    try:
        # Run validation with confusion matrix
        results = model.val(
            data=str(data_yaml),
            split=args.split,
            conf=args.conf_thres,
            iou=args.iou_thres,
            plots=True,
            save_json=False,
            device=args.device
        )
        
        # Confusion matrix is automatically plotted by ultralytics
        logger.info("✓ Confusion matrix computed and saved")
        
    except Exception as e:
        logger.warning(f"Could not compute confusion matrix: {e}")
    
    logger.info("="*80)


def save_evaluation_report(metrics: dict, output_dir: Path, args):
    """Save comprehensive evaluation report"""
    report_file = output_dir / 'evaluation_report.json'
    
    # Add metadata
    report = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': str(args.model),
        'dataset': str(args.data_yaml),
        'split': args.split,
        'parameters': {
            'conf_threshold': args.conf_thres,
            'iou_threshold': args.iou_thres,
            'max_detections': args.max_det,
            'device': args.device
        },
        'metrics': metrics
    }
    
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"\n✓ Evaluation report saved to: {report_file}")
    
    # Also save as text
    report_txt = output_dir / 'evaluation_report.txt'
    with open(report_txt, 'w') as f:
        f.write("="*80 + "\n")
        f.write("YOLOv9 Mammography Detection - Evaluation Report\n")
        f.write("="*80 + "\n\n")
        f.write(f"Timestamp: {report['timestamp']}\n")
        f.write(f"Model: {report['model']}\n")
        f.write(f"Dataset: {report['dataset']}\n")
        f.write(f"Split: {report['split']}\n\n")
        
        f.write("Parameters:\n")
        f.write(f"  Confidence threshold: {report['parameters']['conf_threshold']}\n")
        f.write(f"  IoU threshold: {report['parameters']['iou_threshold']}\n")
        f.write(f"  Max detections: {report['parameters']['max_detections']}\n")
        f.write(f"  Device: {report['parameters']['device']}\n\n")
        
        f.write("Metrics:\n")
        f.write(f"  mAP@0.5: {metrics.get('map50', 0):.4f}\n")
        f.write(f"  mAP@0.75: {metrics.get('map75', 0):.4f}\n")
        f.write(f"  mAP@0.5:0.95: {metrics.get('map50_95', 0):.4f}\n")
        f.write(f"  Precision: {metrics.get('precision', 0):.4f}\n")
        f.write(f"  Recall: {metrics.get('recall', 0):.4f}\n\n")
        
        if 'per_class_map50' in metrics:
            f.write("Per-Class mAP@0.5:\n")
            f.write(f"  BENIGN: {metrics['per_class_map50']['BENIGN']:.4f}\n")
            f.write(f"  MALIGNANT: {metrics['per_class_map50']['MALIGNANT']:.4f}\n\n")
        
        f.write(f"Evaluation time: {metrics['evaluation_time_seconds']:.2f}s ")
        f.write(f"({metrics['evaluation_time_minutes']:.2f}min)\n")
        f.write("="*80 + "\n")
    
    logger.info(f"✓ Text report saved to: {report_txt}")


def main():
    args = parse_args()
    
    # Verify inputs
    model_path = Path(args.model)
    data_yaml = Path(args.data_yaml)
    output_dir = Path(args.output_dir)
    
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        sys.exit(1)
    
    if not data_yaml.exists():
        logger.error(f"Dataset YAML not found: {data_yaml}")
        sys.exit(1)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("="*80)
    logger.info("YOLOv9 Model Evaluation")
    logger.info("="*80)
    logger.info(f"Model: {model_path}")
    logger.info(f"Dataset: {data_yaml}")
    logger.info(f"Output: {output_dir}")
    logger.info("="*80)
    
    total_start = time.time()
    
    # Load model
    model = load_model(model_path)
    
    # Evaluate model
    metrics = evaluate_model(model, data_yaml, args)
    
    # Generate visualizations
    generate_visualizations(model, data_yaml, output_dir, args)
    
    # Compute confusion matrix
    compute_confusion_matrix(model, data_yaml, output_dir, args)
    
    # Save report
    save_evaluation_report(metrics, output_dir, args)
    
    total_time = time.time() - total_start
    
    logger.info("\n" + "="*80)
    logger.info("✓ Evaluation Complete!")
    logger.info("="*80)
    logger.info(f"Total time: {total_time:.2f}s ({total_time/60:.2f}min)")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("="*80)


if __name__ == "__main__":
    main()
