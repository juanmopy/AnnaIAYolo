"""
Data module for mammographic lesion detection.

This module provides dataset loaders, preprocessing, and augmentation
for the CBIS-DDSM dataset and other mammography datasets.
"""

from .dataset import (
    CBISDDSMDataset,
    BalancedBatchSampler,
    create_dataloaders,
    collate_fn
)

from .preprocessing import (
    get_train_transforms,
    get_val_transforms
)

__all__ = [
    'CBISDDSMDataset',
    'BalancedBatchSampler',
    'create_dataloaders',
    'collate_fn',
    'get_train_transforms',
    'get_val_transforms'
]
