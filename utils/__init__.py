"""
Utilities module for mammographic lesion detection.

This module provides utilities for:
- Evaluation metrics (AUC, mAP, precision, recall, etc.)
- Visualization (training curves, ROC, detection results)
- Logging and monitoring
"""

from .metrics import (
    MetricsCalculator,
    compute_auc,
    compute_map,
    compute_confusion_matrix,
    compute_sensitivity_specificity
)
from .visualization import (
    plot_training_curves,
    plot_roc_curve,
    plot_confusion_matrix,
    visualize_detections,
    plot_attention_maps
)
from .logger import (
    Logger,
    setup_logger
)

__all__ = [
    'MetricsCalculator',
    'compute_auc',
    'compute_map',
    'compute_confusion_matrix',
    'compute_sensitivity_specificity',
    'plot_training_curves',
    'plot_roc_curve',
    'plot_confusion_matrix',
    'visualize_detections',
    'plot_attention_maps',
    'Logger',
    'setup_logger'
]
