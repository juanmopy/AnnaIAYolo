"""
Visualization utilities for mammographic lesion detection.

Provides functions for visualizing:
- Training curves (loss, accuracy, metrics over epochs)
- ROC curves and confusion matrices
- Detection results with bounding boxes
- Attention maps from dual-domain attention
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import cv2
import torch
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import warnings

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    show: bool = True
):
    """
    Plot training and validation curves.
    
    Args:
        history: Dictionary with training history
                 Keys: 'train_loss', 'val_loss', 'train_acc', 'val_acc', etc.
        save_path: Path to save the plot
        show: Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    
    # Plot loss
    if 'train_loss' in history and 'val_loss' in history:
        axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss Curve')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Plot accuracy
    if 'train_acc' in history and 'val_acc' in history:
        axes[0, 1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
        axes[0, 1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Accuracy Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Plot AUC
    if 'train_auc' in history and 'val_auc' in history:
        axes[1, 0].plot(history['train_auc'], label='Train AUC', linewidth=2)
        axes[1, 0].plot(history['val_auc'], label='Val AUC', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].set_title('AUC Curve')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_ylim([0.5, 1.0])
    
    # Plot F1 score
    if 'train_f1' in history and 'val_f1' in history:
        axes[1, 1].plot(history['train_f1'], label='Train F1', linewidth=2)
        axes[1, 1].plot(history['val_f1'], label='Val F1', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('F1 Score')
        axes[1, 1].set_title('F1 Score Curve')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    auc: float,
    save_path: Optional[str] = None,
    show: bool = True,
    title: str = 'ROC Curve'
):
    """
    Plot ROC curve.
    
    Args:
        fpr: False positive rates
        tpr: True positive rates
        auc: Area under curve
        save_path: Path to save the plot
        show: Whether to display the plot
        title: Plot title
    """
    plt.figure(figsize=(10, 8))
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = ['Benign', 'Malignant'],
    save_path: Optional[str] = None,
    show: bool = True,
    normalize: bool = False,
    title: str = 'Confusion Matrix'
):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix
        class_names: Names of classes
        save_path: Path to save the plot
        show: Whether to display the plot
        normalize: Whether to normalize the matrix
        title: Plot title
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    plt.figure(figsize=(10, 8))
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'})
    
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def visualize_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: List[str] = ['Benign', 'Malignant'],
    score_threshold: float = 0.5,
    save_path: Optional[str] = None,
    show: bool = True,
    title: str = 'Detection Results'
):
    """
    Visualize detection results with bounding boxes.
    
    Args:
        image: Input image (H, W, C) or (H, W)
        boxes: Bounding boxes in format (x, y, w, h) normalized to [0, 1]
        scores: Detection scores
        labels: Class labels
        class_names: Names of classes
        score_threshold: Minimum score to display
        save_path: Path to save the visualization
        show: Whether to display the plot
        title: Plot title
    """
    # Prepare image
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    # Handle different image formats
    if len(image.shape) == 3 and image.shape[0] == 3:
        # CHW to HWC
        image = np.transpose(image, (1, 2, 0))
    
    if len(image.shape) == 2:
        # Grayscale to RGB
        image = np.stack([image] * 3, axis=-1)
    
    # Normalize to [0, 255]
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Make a copy for drawing
    vis_image = image.copy()
    h, w = vis_image.shape[:2]
    
    # Convert tensors to numpy
    if isinstance(boxes, torch.Tensor):
        boxes = boxes.cpu().numpy()
    if isinstance(scores, torch.Tensor):
        scores = scores.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # Define colors for each class
    colors = {
        0: (0, 255, 0),    # Green for benign
        1: (255, 0, 0)     # Red for malignant
    }
    
    # Draw each detection
    for box, score, label in zip(boxes, scores, labels):
        if score < score_threshold:
            continue
        
        # Convert normalized coordinates to pixel coordinates
        # Box format: (center_x, center_y, width, height)
        cx, cy, bw, bh = box
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        
        # Ensure coordinates are within image bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        # Get color for this class
        color = colors.get(int(label), (255, 255, 0))
        
        # Draw bounding box
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
        
        # Prepare label text
        class_name = class_names[int(label)] if int(label) < len(class_names) else f"Class {label}"
        label_text = f"{class_name}: {score:.2f}"
        
        # Draw label background
        label_size, _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(vis_image, (x1, y1 - label_size[1] - 10), 
                     (x1 + label_size[0], y1), color, -1)
        
        # Draw label text
        cv2.putText(vis_image, label_text, (x1, y1 - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Plot
    plt.figure(figsize=(12, 10))
    plt.imshow(vis_image)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Detection visualization saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_attention_maps(
    image: np.ndarray,
    freq_attention: np.ndarray,
    spatial_attention: np.ndarray,
    save_path: Optional[str] = None,
    show: bool = True,
    title: str = 'Dual Attention Maps'
):
    """
    Visualize frequency and spatial attention maps.
    
    Args:
        image: Original image
        freq_attention: Frequency attention map
        spatial_attention: Spatial attention map
        save_path: Path to save the visualization
        show: Whether to display the plot
        title: Plot title
    """
    # Prepare image
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    if len(image.shape) == 3 and image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    if len(image.shape) == 2:
        image = np.stack([image] * 3, axis=-1)
    
    # Normalize image
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    
    # Prepare attention maps
    if isinstance(freq_attention, torch.Tensor):
        freq_attention = freq_attention.cpu().numpy()
    if isinstance(spatial_attention, torch.Tensor):
        spatial_attention = spatial_attention.cpu().numpy()
    
    # Resize attention maps to match image size
    if freq_attention.shape != image.shape[:2]:
        freq_attention = cv2.resize(freq_attention, (image.shape[1], image.shape[0]))
    if spatial_attention.shape != image.shape[:2]:
        spatial_attention = cv2.resize(spatial_attention, (image.shape[1], image.shape[0]))
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # Original image
    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Frequency attention
    im1 = axes[0, 1].imshow(freq_attention, cmap='hot')
    axes[0, 1].set_title('Frequency Attention')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
    
    # Spatial attention
    im2 = axes[1, 0].imshow(spatial_attention, cmap='hot')
    axes[1, 0].set_title('Spatial Attention')
    axes[1, 0].axis('off')
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    # Combined attention overlay
    combined = (freq_attention + spatial_attention) / 2
    axes[1, 1].imshow(image)
    im3 = axes[1, 1].imshow(combined, cmap='jet', alpha=0.5)
    axes[1, 1].set_title('Combined Attention Overlay')
    axes[1, 1].axis('off')
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Attention maps saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_metrics_comparison(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    show: bool = True,
    title: str = 'Model Comparison'
):
    """
    Plot comparison of metrics across different models or configurations.
    
    Args:
        metrics_dict: Dictionary with model names as keys and metric dicts as values
        save_path: Path to save the plot
        show: Whether to display the plot
        title: Plot title
    """
    # Extract metric names
    metric_names = list(next(iter(metrics_dict.values())).keys())
    model_names = list(metrics_dict.keys())
    
    # Prepare data
    data = {metric: [] for metric in metric_names}
    for model_name in model_names:
        for metric_name in metric_names:
            data[metric_name].append(metrics_dict[model_name].get(metric_name, 0))
    
    # Create subplots
    n_metrics = len(metric_names)
    n_cols = 3
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, metric_name in enumerate(metric_names):
        row = idx // n_cols
        col = idx % n_cols
        
        ax = axes[row, col]
        x = np.arange(len(model_names))
        ax.bar(x, data[metric_name], color='steelblue', alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.set_ylabel(metric_name)
        ax.set_title(metric_name.replace('_', ' ').title())
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, v in enumerate(data[metric_name]):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Hide unused subplots
    for idx in range(n_metrics, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def save_sample_predictions(
    images: List[np.ndarray],
    predictions: List[Dict[str, Any]],
    ground_truths: List[Dict[str, Any]],
    save_dir: str,
    max_samples: int = 10,
    class_names: List[str] = ['Benign', 'Malignant']
):
    """
    Save visualizations of sample predictions.
    
    Args:
        images: List of images
        predictions: List of prediction dictionaries
        ground_truths: List of ground truth dictionaries
        save_dir: Directory to save visualizations
        max_samples: Maximum number of samples to save
        class_names: Names of classes
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for i, (image, pred, gt) in enumerate(zip(images[:max_samples], 
                                              predictions[:max_samples], 
                                              ground_truths[:max_samples])):
        # Create figure with 2 subplots
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        
        # Ground truth
        if 'boxes' in gt and len(gt['boxes']) > 0:
            visualize_detections(
                image, gt['boxes'], 
                np.ones(len(gt['boxes'])),  # All GT have score 1.0
                gt['labels'],
                class_names=class_names,
                show=False
            )
            axes[0].imshow(plt.imread(save_dir / f'temp_gt_{i}.png'))
        else:
            axes[0].imshow(image)
        axes[0].set_title('Ground Truth')
        axes[0].axis('off')
        
        # Predictions
        if 'boxes' in pred and len(pred['boxes']) > 0:
            visualize_detections(
                image, pred['boxes'], pred['scores'], pred['labels'],
                class_names=class_names,
                show=False
            )
            axes[1].imshow(plt.imread(save_dir / f'temp_pred_{i}.png'))
        else:
            axes[1].imshow(image)
        axes[1].set_title('Predictions')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_dir / f'sample_{i:03d}.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved sample {i+1}/{max_samples}")


if __name__ == '__main__':
    # Test visualization functions
    print("Testing visualization utilities...")
    
    # Test training curves
    history = {
        'train_loss': [0.8, 0.6, 0.5, 0.4, 0.35],
        'val_loss': [0.75, 0.65, 0.55, 0.5, 0.48],
        'train_acc': [0.7, 0.75, 0.8, 0.85, 0.87],
        'val_acc': [0.68, 0.73, 0.78, 0.82, 0.84],
        'train_auc': [0.75, 0.8, 0.85, 0.9, 0.92],
        'val_auc': [0.73, 0.78, 0.83, 0.88, 0.90]
    }
    
    plot_training_curves(history, show=False)
    print("✓ Training curves test passed")
    
    # Test ROC curve
    fpr = np.linspace(0, 1, 100)
    tpr = np.sqrt(fpr)
    plot_roc_curve(fpr, tpr, 0.85, show=False)
    print("✓ ROC curve test passed")
    
    # Test confusion matrix
    cm = np.array([[85, 15], [10, 90]])
    plot_confusion_matrix(cm, show=False)
    print("✓ Confusion matrix test passed")
    
    print("\nAll visualization tests passed!")
