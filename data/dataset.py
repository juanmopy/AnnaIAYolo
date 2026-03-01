"""
CBIS-DDSM Dataset Loader for Mammographic Lesion Detection

This module provides PyTorch Dataset classes for loading and processing
the CBIS-DDSM (Curated Breast Imaging Subset of DDSM) dataset for
lesion detection and classification tasks.
"""

import os
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pydicom
from sklearn.model_selection import train_test_split, StratifiedKFold
import logging

logger = logging.getLogger(__name__)


class CBISDDSMDataset(Dataset):
    """
    CBIS-DDSM Dataset for mammographic lesion detection.
    
    Args:
        root_dir: Root directory containing CBIS-DDSM dataset
        split: 'train', 'val', or 'test'
        transform: Transformations to apply to images
        target_transform: Transformations to apply to targets
        mode: 'classification' or 'detection'
        fold: Cross-validation fold number (optional)
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        transform=None,
        target_transform=None,
        mode: str = 'detection',
        fold: Optional[int] = None
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.mode = mode
        self.fold = fold
        
        # Cache for DICOM file paths to speed up loading
        self._dicom_cache = {}
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.samples = self._prepare_samples()
        
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_metadata(self) -> pd.DataFrame:
        """Load CBIS-DDSM metadata CSV files."""
        # Map split to CSV files - prioritize _clean.csv files
        if self.split in ['train', 'val']:
            # Both train and val use the training CSV (will split later)
            csv_patterns = [
                'calc_train.csv',
                'mass_train.csv'
            ]
        else:  # test
            csv_patterns = [
                'calc_test.csv',
                'mass_test.csv'
            ]
        
        dataframes = []
        for pattern in csv_patterns:
            csv_file = self.root_dir / pattern
            if csv_file.exists():
                df = pd.read_csv(csv_file)
                df['lesion_type'] = 'mass' if 'mass' in pattern else 'calc'
                dataframes.append(df)
        
        if not dataframes:
            raise FileNotFoundError(
                f"No metadata CSV files found in {self.root_dir} for split '{self.split}'"
            )
        
        metadata = pd.concat(dataframes, ignore_index=True)
        
        # Clean and standardize columns
        metadata.columns = metadata.columns.str.strip().str.lower().str.replace(' ', '_')
        
        return metadata
    
    def _prepare_samples(self) -> List[Dict]:
        """Prepare samples based on split and fold."""
        samples = []
        
        # Debug counters
        total_rows = 0
        found_images = 0
        missing_images = 0
        
        # Log first path being searched for debugging
        first_search_logged = False
        
        for idx, row in self.metadata.iterrows():
            total_rows += 1
            
            image_path = self._get_image_path(row)
            
            # Log first search attempt for debugging
            if not first_search_logged and idx == 0:
                first_search_logged = True
                logger.info(f"First row search - raw path: {row.get('image_file_path', 'N/A')}")
                logger.info(f"Root dir: {self.root_dir}")
            
            if image_path and os.path.exists(image_path):
                found_images += 1
                sample = {
                    'image_path': image_path,
                    'roi_path': self._get_roi_path(row),
                    'pathology': self._get_pathology(row),
                    'assessment': self._get_assessment(row),
                    'lesion_type': row.get('lesion_type', 'unknown'),
                    'patient_id': row.get('patient_id', f'patient_{idx}'),
                    'view': row.get('image_view', 'unknown'),
                    'laterality': row.get('left_or_right_breast', 'unknown')
                }
                samples.append(sample)
            else:
                missing_images += 1
                # Log first few missing paths for debugging
                if missing_images <= 3:
                    logger.warning(f"Missing image for row {idx}: {row.get('image_file_path', 'NO PATH')}")
        
        logger.info(f"Dataset preparation: Total rows={total_rows}, Found={found_images}, Missing={missing_images}")
        
        if not samples:
            logger.warning(f"No valid samples found for split '{self.split}'")
            return []
        
        # Split data if needed
        if self.split in ['train', 'val'] and self.fold is None:
            samples = self._split_data(samples)
        
        return samples
    
    def _get_image_path(self, row) -> Optional[str]:
        """Extract image path from metadata row with caching."""
        possible_columns = [
            'image_file_path',
            'cropped_image_file_path', 
            'image_path',
        ]
        
        for col in possible_columns:
            if col in row and pd.notna(row[col]):
                raw_path = str(row[col]).strip()
                
                # Check cache first
                if raw_path in self._dicom_cache:
                    return self._dicom_cache[raw_path]
                
                # Fix Windows-style backslashes to Unix-style forward slashes
                raw_path_clean = raw_path.replace('\\', '/')
                
                # Remove redundant CBIS-DDSM prefix if present
                # CSV paths are like: CBIS-DDSM/Calc-Training_P_00005_RIGHT_CC/...
                # But root_dir is already: /data_HPC02/anna_ia/CBIS-DDSM
                if raw_path_clean.startswith('CBIS-DDSM/'):
                    raw_path_clean = raw_path_clean[len('CBIS-DDSM/'):]
                
                full_path = self.root_dir / raw_path_clean
                
                # Debug logging for first search
                if not hasattr(self, '_logged_first_search'):
                    logger.info(f"Searching for DICOM in: {full_path}")
                    logger.info(f"Path exists: {full_path.exists()}, Is dir: {full_path.is_dir() if full_path.exists() else 'N/A'}")
                    self._logged_first_search = True
                
                result = None
                # Check if path exists as directory
                if full_path.exists() and full_path.is_dir():
                    # Search for DICOM files in this directory and subdirectories
                    dcm_files = list(full_path.glob('**/*.dcm'))
                    if dcm_files:
                        result = str(dcm_files[0])
                        if not hasattr(self, '_logged_first_found'):
                            logger.info(f"Found DICOM file: {result}")
                            self._logged_first_found = True
                # Check if it's a direct file path
                elif full_path.exists() and full_path.is_file():
                    result = str(full_path)
                
                # Cache the result (even if None)
                self._dicom_cache[raw_path] = result
                
                if result:
                    return result
        
        return None
    
    def _get_roi_path(self, row) -> Optional[str]:
        """Extract ROI mask path from metadata row."""
        possible_columns = [
            'roi_mask_file_path', 
            'mask_file_path', 
            'roi_path'
        ]
        
        for col in possible_columns:
            if col in row and pd.notna(row[col]):
                raw_path = str(row[col]).strip()
                
                # Check cache first
                cache_key = f"roi_{raw_path}"
                if cache_key in self._dicom_cache:
                    return self._dicom_cache[cache_key]
                
                # Fix Windows-style backslashes to Unix-style forward slashes
                raw_path_clean = raw_path.replace('\\', '/')
                
                # Remove redundant CBIS-DDSM prefix if present
                if raw_path_clean.startswith('CBIS-DDSM/'):
                    raw_path_clean = raw_path_clean[len('CBIS-DDSM/'):]
                
                full_path = self.root_dir / raw_path_clean
                
                result = None
                # Check if path exists as directory
                if full_path.exists() and full_path.is_dir():
                    # Search for DICOM files (ROI masks are also in DICOM format)
                    dcm_files = list(full_path.glob('**/*.dcm'))
                    if dcm_files:
                        result = str(dcm_files[0])
                # Check if it's a direct file path
                elif full_path.exists() and full_path.is_file():
                    result = str(full_path)
                
                # Cache the result (even if None)
                self._dicom_cache[cache_key] = result
                
                if result:
                    return result
        
        return None
    
    def _get_pathology(self, row) -> str:
        """Get pathology label (BENIGN/MALIGNANT)."""
        if 'pathology' in row:
            pathology = str(row['pathology']).upper()
            if 'MALIGNANT' in pathology:
                return 'MALIGNANT'
            elif 'BENIGN' in pathology:
                return 'BENIGN'
        return 'BENIGN_WITHOUT_CALLBACK'
    
    def _get_assessment(self, row) -> int:
        """Get BI-RADS assessment category."""
        if 'assessment' in row:
            try:
                return int(row['assessment'])
            except:
                pass
        return 0
    
    def _split_data(self, samples: List[Dict]) -> List[Dict]:
        """Split data into train/val/test sets."""
        # If using k-fold cross-validation
        if self.fold is not None:
            return self._k_fold_split(samples)
        
        # For test split, use all samples from test CSV (no additional split)
        if self.split == 'test':
            return samples
        
        # For train/val splits, split the training CSV
        # Group by patient to avoid data leakage
        patient_ids = list(set([s['patient_id'] for s in samples]))
        
        # Create labels per patient (one label per patient_id)
        patient_labels = {}
        for s in samples:
            if s['patient_id'] not in patient_labels:
                patient_labels[s['patient_id']] = self._get_binary_label(s['pathology'])
        
        labels = [patient_labels[pid] for pid in patient_ids]
        
        # Split training data into train and validation
        train_patients, val_patients = train_test_split(
            patient_ids, test_size=0.20, random_state=42,  # 20% for validation (aumentado)
            stratify=labels
        )
        
        if self.split == 'train':
            return [s for s in samples if s['patient_id'] in train_patients]
        else:  # val
            return [s for s in samples if s['patient_id'] in val_patients]
    
    def _k_fold_split(self, samples: List[Dict]) -> List[Dict]:
        """Perform k-fold cross-validation split."""
        patient_ids = list(set([s['patient_id'] for s in samples]))
        labels = np.array([self._get_binary_label(
            next(s['pathology'] for s in samples if s['patient_id'] == pid)
        ) for pid in patient_ids])
        
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(kfold.split(patient_ids, labels))
        
        if self.split == 'train':
            train_idx, _ = splits[self.fold]
            train_patients = [patient_ids[i] for i in train_idx]
            return [s for s in samples if s['patient_id'] in train_patients]
        else:  # val
            _, val_idx = splits[self.fold]
            val_patients = [patient_ids[i] for i in val_idx]
            return [s for s in samples if s['patient_id'] in val_patients]
    
    def _get_binary_label(self, pathology: str) -> int:
        """Convert pathology to binary label (0=benign, 1=malignant)."""
        return 1 if pathology == 'MALIGNANT' else 0
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        """
        Get a sample from the dataset.
        
        Returns:
            image: Tensor of shape (C, H, W)
            target: Dictionary containing labels, boxes, etc.
        """
        sample = self.samples[idx]
        
        # Load image
        image = self._load_image(sample['image_path'])
        
        # Load ROI mask if available
        roi_mask = None
        if sample['roi_path']:
            roi_mask = self._load_image(sample['roi_path'])
        
        # Prepare target
        target = {
            'label': self._get_binary_label(sample['pathology']),
            'pathology': sample['pathology'],
            'assessment': sample['assessment'],
            'lesion_type': sample['lesion_type'],
            'patient_id': sample['patient_id']
        }
        
        # Apply transformations
        if self.transform:
            if self.mode == 'detection':
                # For detection mode, always pass boxes (even if empty)
                if roi_mask is not None:
                    boxes = self._extract_boxes_from_mask(roi_mask)
                    labels = np.array([target['label']] * len(boxes))
                else:
                    boxes = []
                    labels = []
                
                # Transform returns (image, boxes, labels)
                image, boxes, labels = self.transform(image, boxes, labels)
                
                # Convert to tensors with correct shapes
                # Ensure boxes is always [N, 4] even when empty
                if len(boxes) == 0:
                    target['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
                    target['labels'] = torch.zeros((0,), dtype=torch.long)
                else:
                    target['boxes'] = torch.as_tensor(boxes, dtype=torch.float32)
                    target['labels'] = torch.as_tensor(labels, dtype=torch.long)
            else:
                # For classification mode, transform returns just the image
                image = self.transform(image)
        
        if self.target_transform:
            target = self.target_transform(target)
        
        return image, target
    
    def _load_image(self, image_path: str) -> np.ndarray:
        """Load image from DICOM or standard image format."""
        if image_path.endswith('.dcm'):
            # Load DICOM
            dcm = pydicom.dcmread(image_path)
            image = dcm.pixel_array.astype(np.float32)
        else:
            # Load standard image
            image = np.array(Image.open(image_path).convert('L'), dtype=np.float32)
        
        return image
    
    def _extract_boxes_from_mask(self, mask: np.ndarray) -> torch.Tensor:
        """
        Extract bounding boxes from ROI mask.
        Filters out degenerate boxes (width=0 or height=0).
        """
        # Find connected components
        from scipy import ndimage
        
        labeled_mask, num_features = ndimage.label(mask > 0)
        boxes = []
        
        # Minimum box size to avoid degenerate boxes
        min_box_size = 5  # At least 5 pixels width/height
        
        for i in range(1, num_features + 1):
            component = (labeled_mask == i)
            rows, cols = np.where(component)
            
            if len(rows) > 0:
                x_min, x_max = cols.min(), cols.max()
                y_min, y_max = rows.min(), rows.max()
                
                # Validate box dimensions
                width = x_max - x_min
                height = y_max - y_min
                
                # Only add if box has valid dimensions
                if width >= min_box_size and height >= min_box_size:
                    boxes.append([x_min, y_min, x_max, y_max])
        
        if not boxes:
            # If no valid boxes found, create a small valid dummy box
            # Place it in center of image to avoid edge issues
            h, w = mask.shape
            center_x, center_y = w // 2, h // 2
            box_size = 50  # 50x50 pixel box
            boxes = [[
                max(0, center_x - box_size // 2),
                max(0, center_y - box_size // 2),
                min(w, center_x + box_size // 2),
                min(h, center_y + box_size // 2)
            ]]
            logger.warning(f"No valid boxes found in mask, created dummy box at center")
        
        return torch.tensor(boxes, dtype=torch.float32)
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get distribution of classes in the dataset."""
        distribution = {'BENIGN': 0, 'MALIGNANT': 0, 'BENIGN_WITHOUT_CALLBACK': 0}
        
        for sample in self.samples:
            pathology = sample['pathology']
            if pathology in distribution:
                distribution[pathology] += 1
        
        return distribution


class BalancedBatchSampler(torch.utils.data.Sampler):
    """
    Balanced batch sampler for handling class imbalance.
    Ensures each batch has roughly equal number of positive and negative samples.
    """
    
    def __init__(self, dataset: CBISDDSMDataset, batch_size: int):
        self.dataset = dataset
        self.batch_size = batch_size
        
        # Separate indices by class
        self.positive_indices = []
        self.negative_indices = []
        
        for idx, sample in enumerate(dataset.samples):
            label = dataset._get_binary_label(sample['pathology'])
            if label == 1:
                self.positive_indices.append(idx)
            else:
                self.negative_indices.append(idx)
        
        self.positive_indices = np.array(self.positive_indices)
        self.negative_indices = np.array(self.negative_indices)
        
        # Calculate number of batches
        self.num_samples = min(len(self.positive_indices), len(self.negative_indices)) * 2
        self.num_batches = self.num_samples // batch_size
    
    def __iter__(self):
        # Shuffle indices
        np.random.shuffle(self.positive_indices)
        np.random.shuffle(self.negative_indices)
        
        # Create balanced batches
        half_batch = self.batch_size // 2
        for i in range(self.num_batches):
            pos_batch = self.positive_indices[i * half_batch:(i + 1) * half_batch]
            neg_batch = self.negative_indices[i * half_batch:(i + 1) * half_batch]
            
            batch = np.concatenate([pos_batch, neg_batch])
            np.random.shuffle(batch)
            
            # Yield the entire batch as a list for batch_sampler
            yield batch.tolist()
    
    def __len__(self):
        return self.num_batches


def create_dataloaders(
    root_dir: str,
    batch_size: int = 16,
    num_workers: int = 4,
    mode: str = 'detection',
    balanced: bool = True,
    fold: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        root_dir: Root directory of CBIS-DDSM dataset
        batch_size: Batch size
        num_workers: Number of worker processes
        mode: 'classification' or 'detection'
        balanced: Whether to use balanced sampling
        fold: Cross-validation fold number
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from .preprocessing import get_train_transforms, get_val_transforms
    
    # Create datasets
    train_dataset = CBISDDSMDataset(
        root_dir=root_dir,
        split='train',
        transform=get_train_transforms(mode=mode),
        mode=mode,
        fold=fold
    )
    
    val_dataset = CBISDDSMDataset(
        root_dir=root_dir,
        split='val',
        transform=get_val_transforms(mode=mode),
        mode=mode,
        fold=fold
    )
    
    test_dataset = CBISDDSMDataset(
        root_dir=root_dir,
        split='test',
        transform=get_val_transforms(mode=mode),
        mode=mode,
        fold=None  # Always use standard test split
    )
    
    # Create dataloaders
    if balanced:
        train_sampler = BalancedBatchSampler(train_dataset, batch_size)
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collate_fn
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=collate_fn
        )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )
    
    logger.info(f"Created dataloaders - Train: {len(train_dataset)}, "
                f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    
    return train_loader, val_loader, test_loader


def collate_fn(batch):
    """
    Custom collate function for handling variable-sized images and bounding boxes.
    
    For CPU-only processing with no resizing, images can have different dimensions.
    This function handles batching by keeping images as a list instead of stacking.
    
    Returns a dictionary with batched tensors and lists.
    """
    images = []
    targets_list = []
    
    for image, target in batch:
        images.append(image)
        targets_list.append(target)
    
    # DO NOT stack images - keep as list due to variable sizes
    # Model must handle variable-sized inputs
    
    # Create batched target dictionary
    batch_targets = {
        'image': images,  # List of tensors with potentially different sizes
        'label': torch.tensor([t['label'] for t in targets_list], dtype=torch.long),
        'pathology': [t['pathology'] for t in targets_list],
        'assessment': torch.tensor([t['assessment'] for t in targets_list], dtype=torch.long),
        'lesion_type': [t['lesion_type'] for t in targets_list],
        'patient_id': [t['patient_id'] for t in targets_list],
        'image_shapes': [img.shape for img in images]  # Store original shapes
    }
    
    # Add boxes if present (for detection mode)
    if 'boxes' in targets_list[0]:
        batch_targets['boxes'] = [t['boxes'] for t in targets_list]
        batch_targets['labels'] = [t['labels'] for t in targets_list]
    
    return batch_targets
