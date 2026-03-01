"""
Validate preprocessed data
"""

import argparse
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import CBISDDSMDataset
from data.preprocessing import get_train_transforms, get_val_transforms


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Validate Preprocessed Data')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory containing processed data')
    parser.add_argument('--data_root', type=str, 
                        help='Root directory of CBIS-DDSM dataset')
    parser.add_argument('--check_shapes', action='store_true',
                        help='Check tensor shapes')
    parser.add_argument('--check_labels', action='store_true',
                        help='Check label validity')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of samples to check')
    return parser.parse_args()


def check_shapes(dataset, num_samples=10):
    """Check if tensor shapes are correct"""
    print("\n[CHECK] Validating tensor shapes...")
    
    errors = []
    shapes_seen = []
    
    for i in range(min(num_samples, len(dataset))):
        try:
            image, target = dataset[i]
            
            # Determine if detection or classification mode
            is_detection = isinstance(target, dict) and 'boxes' in target
            
            # Check image type
            if not isinstance(image, torch.Tensor):
                errors.append(f"Sample {i}: Image is not a tensor, type: {type(image)}")
            else:
                # For no-resize mode, just check it has 3 channels
                if image.shape[0] != 3:
                    errors.append(f"Sample {i}: Expected 3 channels, got {image.shape[0]}")
                shapes_seen.append(image.shape)
            
            # Check target type (can be dict in detection mode or int in classification)
            if is_detection:
                if not isinstance(target, dict):
                    errors.append(f"Sample {i}: Expected dict target in detection mode, got {type(target)}")
                elif 'labels' not in target:
                    errors.append(f"Sample {i}: Target dict missing 'labels' key")
                elif 'boxes' not in target:
                    errors.append(f"Sample {i}: Target dict missing 'boxes' key")
            else:
                if not isinstance(target, (int, torch.Tensor)):
                    errors.append(f"Sample {i}: Invalid label type: {type(target)}")
                
        except Exception as e:
            errors.append(f"Sample {i}: Error loading - {str(e)}")
    
    if errors:
        print(f"  ❌ Found {len(errors)} errors:")
        for error in errors[:10]:  # Show first 10
            print(f"    - {error}")
        if len(errors) > 10:
            print(f"    ... and {len(errors)-10} more errors")
        return False
    else:
        print(f"  ✅ All {num_samples} samples have correct shapes")
        # Show shape variety for no-resize mode
        if shapes_seen:
            unique_shapes = set([tuple(s) for s in shapes_seen])
            min_shape = min(shapes_seen, key=lambda x: x[1]*x[2])
            max_shape = max(shapes_seen, key=lambda x: x[1]*x[2])
            print(f"    - Image shapes range: {tuple(min_shape)} to {tuple(max_shape)}")
            print(f"    - Total unique shapes: {len(unique_shapes)}")
        return True


def check_labels(dataset, num_samples=10):
    """Check if labels are valid"""
    print("\n[CHECK] Validating labels...")
    
    errors = []
    valid_labels = {0, 1}  # benign=0, malignant=1
    
    for i in range(min(num_samples, len(dataset))):
        try:
            _, target = dataset[i]
            
            # Determine if detection or classification mode
            is_detection = isinstance(target, dict) and 'labels' in target
            
            # Extract label from target
            if is_detection:
                labels = target['labels']
                if isinstance(labels, torch.Tensor):
                    if labels.numel() > 0:
                        label = labels[0].item()
                    else:
                        # Empty labels tensor is OK (no ROI detected)
                        continue
                else:
                    errors.append(f"Sample {i}: Invalid labels type in dict: {type(labels)}")
                    continue
            else:
                label = target
                # Convert to int if tensor
                if isinstance(label, torch.Tensor):
                    label = label.item()
            
            # Check if label is valid
            if label not in valid_labels:
                errors.append(f"Sample {i}: Invalid label {label}, expected 0 or 1")
                
        except Exception as e:
            errors.append(f"Sample {i}: Error loading - {str(e)}")
    
    if errors:
        print(f"  ❌ Found {len(errors)} errors:")
        for error in errors[:10]:  # Show first 10
            print(f"    - {error}")
        if len(errors) > 10:
            print(f"    ... and {len(errors)-10} more errors")
        return False
    else:
        print(f"  ✅ All {num_samples} samples have valid labels")
        return True


def validate_dataloader(dataset, split_name):
    """Validate that DataLoader works correctly"""
    print(f"\n[CHECK] Validating DataLoader for {split_name} split...")
    
    try:
        # Import collate_fn from dataset module
        from data.dataset import collate_fn
        
        dataloader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=0,  # Use 0 for validation to avoid multiprocessing issues
            collate_fn=collate_fn
        )
        
        # Try to get one batch
        batch = next(iter(dataloader))
        
        # Handle different return formats
        if len(batch) == 2:
            images, labels = batch
            print(f"  ✅ DataLoader working correctly")
            if isinstance(images, list):
                print(f"    - Batch size: {len(images)} (variable-size images)")
                print(f"    - Sample shapes: {[img.shape for img in images[:2]]}")
            else:
                print(f"    - Batch shape: {images.shape}")
            print(f"    - Labels: {labels}")
        elif len(batch) == 3:
            images, labels, boxes = batch
            print(f"  ✅ DataLoader working correctly (detection mode)")
            print(f"    - Batch size: {len(images)} (variable-size images)")
            print(f"    - Sample shapes: {[img.shape for img in images[:2]]}")
            print(f"    - Labels: {labels}")
            print(f"    - Boxes: {len(boxes)} boxes")
        else:
            print(f"  ✅ DataLoader working correctly")
            print(f"    - Batch has {len(batch)} elements")
        
        return True
        
    except Exception as e:
        print(f"  ❌ DataLoader error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function"""
    args = parse_args()
    
    print("="*60)
    print("Data Validation")
    print("="*60)
    print(f"Output directory: {args.output_dir}")
    print(f"Number of samples to check: {args.num_samples}")
    print("="*60)
    
    # Require data_root argument
    if not args.data_root:
        print("[ERROR] --data_root argument is required")
        return
    
    data_root = args.data_root
    print(f"Data root: {data_root}")
    
    all_passed = True
    
    # Validate each split
    for split in ['train', 'val', 'test']:
        print(f"\n{'='*60}")
        print(f"Validating {split.upper()} split")
        print(f"{'='*60}")
        
        try:
            # Create dataset with no_resize parameter
            is_training = (split == 'train')
            from data.preprocessing import get_train_transforms, get_val_transforms
            
            if is_training:
                transform = get_train_transforms(image_size=None, no_resize=True)
            else:
                transform = get_val_transforms(image_size=None, no_resize=True)
            
            dataset = CBISDDSMDataset(
                root_dir=data_root,
                split=split,
                transform=transform,
                mode='detection'
            )
            
            print(f"Dataset loaded: {len(dataset)} samples")
            
            # Run checks
            if args.check_shapes:
                passed = check_shapes(dataset, args.num_samples)
                all_passed = all_passed and passed
            
            if args.check_labels:
                passed = check_labels(dataset, args.num_samples)
                all_passed = all_passed and passed
            
            # Always validate DataLoader
            passed = validate_dataloader(dataset, split)
            all_passed = all_passed and passed
            
        except Exception as e:
            print(f"\n[ERROR] Failed to validate {split} split: {str(e)}")
            import traceback
            traceback.print_exc()
            all_passed = False
    
    # Final summary
    print("\n" + "="*60)
    if all_passed:
        print("✅ ALL VALIDATION CHECKS PASSED")
    else:
        print("❌ SOME VALIDATION CHECKS FAILED")
    print("="*60)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
