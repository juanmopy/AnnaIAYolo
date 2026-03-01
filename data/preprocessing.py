"""
Preprocessing and Augmentation for Mammographic Images (CPU-Optimized)

Data augmentation strategies specifically designed for mammographic images.

Optimized for CPU-only processing with no image resizing to preserve
maximum image quality for clinical applications.
"""

import torch
import numpy as np
import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional, Tuple, Union, Dict, Any
import logging

logger = logging.getLogger(__name__)


class MammographyAugmentation:
    """
    CPU-optimized data augmentation pipeline for mammographic images.
    
    Uses Albumentations for efficient augmentation with proper
    handling of bounding boxes and masks.
    
    NO RESIZING - preserves original image dimensions.
    """
    
    def __init__(
        self,
        image_size: Optional[Tuple[int, int]] = None,
        augment: bool = True,
        mode: str = 'detection',
        no_resize: bool = True
    ):
        """
        Args:
            image_size: Target image size (ignored if no_resize=True)
            augment: Whether to apply augmentation
            mode: 'classification' or 'detection'
            no_resize: If True, skip resizing completely (recommended for CPU)
        """
        self.image_size = image_size if not no_resize else None
        self.augment = augment
        self.mode = mode
        self.no_resize = no_resize
        
        if augment:
            self.transform = self._get_train_transforms()
        else:
            self.transform = self._get_val_transforms()
        
        if self.no_resize:
            logger.info("Augmentation initialized with NO RESIZING - preserving original resolution")
    
    def _get_train_transforms(self) -> A.Compose:
        """Get training augmentation pipeline - NO RESIZING for full quality."""
        transforms = []
        
        # SKIP RESIZE - preserve original resolution
        # Only add resize if explicitly requested
        if self.image_size is not None and not self.no_resize:
            transforms.append(
                A.Resize(height=self.image_size[0], width=self.image_size[1])
            )
        
        # Geometric transformations (more conservative for full-size images)
        transforms.extend([
            A.Affine(
                scale=(0.95, 1.05),  # More conservative scaling
                translate_percent=(-0.03, 0.03),  # Smaller translation
                rotate=(-10, 10),  # Moderate rotation
                shear=0,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            ),
            A.HorizontalFlip(p=0.5),
            
            # Intensity transformations
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5
            ),
            A.RandomGamma(gamma_limit=(85, 115), p=0.3),
            
            # Noise and blur (lighter for large images)
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            
            # Elastic deformation (very subtle for medical images)
            A.ElasticTransform(
                alpha=0.5,
                sigma=30.0,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.2
            ),
            
            # Grid distortion (minimal)
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.05,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.15
            ),
            
            # Normalize and convert to tensor
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        
        if self.mode == 'detection':
            # Always add bbox_params in detection mode for consistency
            return A.Compose(
                transforms,
                bbox_params=A.BboxParams(
                    format='pascal_voc',
                    label_fields=['labels'],
                    min_visibility=0.3,
                    min_area=25.0  # Minimum 5x5 pixel box
                )
            )
        else:
            return A.Compose(transforms)
    
    def _get_val_transforms(self) -> A.Compose:
        """Get validation/test transforms (no augmentation) - NO RESIZING."""
        transforms = []
        
        # SKIP RESIZE - preserve original resolution
        if self.image_size is not None and not self.no_resize:
            transforms.append(
                A.Resize(height=self.image_size[0], width=self.image_size[1])
            )
        
        transforms.extend([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        
        # For validation/test with no_resize, we don't need bbox_params
        if self.mode == 'detection' and (self.image_size is not None or not self.no_resize):
            return A.Compose(
                transforms,
                bbox_params=A.BboxParams(
                    format='pascal_voc',
                    label_fields=['labels'],
                    min_visibility=0.3,
                    min_area=25.0
                )
            )
        else:
            return A.Compose(transforms)
    
    def __call__(
        self,
        image: np.ndarray,
        boxes: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None
    ):
        """
        Apply augmentation to image and optionally boxes.
        
        Args:
            image: Input image (H, W) or (H, W, C)
            boxes: Bounding boxes in pascal_voc format (N, 4)
            labels: Class labels (N,)
        
        Returns:
            Augmented image and optionally boxes/labels
        """
        # Convert grayscale to 3 channels if needed
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 1:
            image = np.concatenate([image] * 3, axis=-1)
        
        # Normalize to [0, 255] range if needed
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
        
        if self.mode == 'detection':
            # Always pass bboxes and labels for detection mode
            # Albumentations requires them even if empty when bbox_params is set
            if boxes is None or len(boxes) == 0:
                boxes = []
                labels = []
            
            try:
                transformed = self.transform(
                    image=image,
                    bboxes=boxes,
                    labels=labels
                )
                return transformed['image'], transformed['bboxes'], transformed['labels']
            except (KeyError, TypeError, ValueError) as e:
                # Fallback: return image without bbox transformations
                logger.warning(f"Transform failed: {e}, returning image without bbox transform")
                transformed = self.transform(image=image, bboxes=[], labels=[])
                return transformed['image'], boxes, labels
        else:
            transformed = self.transform(image=image)
            return transformed['image']


def get_train_transforms(
    image_size: Optional[Tuple[int, int]] = None,
    mode: str = 'detection',
    no_resize: bool = True
) -> MammographyAugmentation:
    """
    Get training transforms (CPU-optimized, no resizing by default).
    
    Args:
        image_size: Target image size (ignored if no_resize=True)
        mode: 'classification' or 'detection'
        no_resize: If True, preserve original image size (recommended for CPU)
    
    Returns:
        Transform pipeline
    """
    return MammographyAugmentation(
        image_size=image_size,
        augment=True,
        mode=mode,
        no_resize=no_resize
    )


def get_val_transforms(
    image_size: Optional[Tuple[int, int]] = None,
    mode: str = 'detection',
    no_resize: bool = True
) -> MammographyAugmentation:
    """
    Get validation/test transforms (CPU-optimized, no resizing by default).
    
    Args:
        image_size: Target image size (ignored if no_resize=True)
        mode: 'classification' or 'detection'
        no_resize: If True, preserve original image size (recommended for CPU)
    
    Returns:
        Transform pipeline
    """
    return MammographyAugmentation(
        image_size=image_size,
        augment=False,
        mode=mode,
        no_resize=no_resize
    )
