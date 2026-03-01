"""
CBIS-DDSM Dataset Visualization Script - CRISP-DM Data Understanding Phase
Generates comprehensive visualizations for Exploratory Data Analysis (EDA).
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pydicom

import torch
from torch.utils.data import DataLoader

# Try to import scipy (optional)
try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    logger_temp = logging.getLogger(__name__)
    logger_temp.warning("scipy not available - bounding box analysis will be limited")

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import CBISDDSMDataset
from data.preprocessing import get_val_transforms

# Suppress warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate CRISP-DM visualizations for CBIS-DDSM dataset'
    )
    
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
        help='Output directory for visualizations'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=100,
        help='Number of samples to analyze in detail (default: 100)'
    )
    parser.add_argument(
        '--save_examples',
        type=int,
        default=20,
        help='Number of example images to save (default: 20)'
    )
    
    return parser.parse_args()


def load_csv_metadata(data_root: str) -> pd.DataFrame:
    """Load and combine all CSV metadata files."""
    logger.info("Loading CSV metadata...")
    
    data_root = Path(data_root)
    dfs = []
    
    # Los CSV están en el directorio del proyecto (2 niveles arriba del script)
    project_root = Path(__file__).parent.parent
    
    for csv_file in ['calc_train.csv', 'mass_train.csv', 'calc_test.csv', 'mass_test.csv']:
        # Buscar en múltiples ubicaciones posibles
        possible_paths = [
            data_root / csv_file,              # ✅ PRIMERA OPCIÓN: Dentro de data_root (como prepare_dataset.py)
            project_root / csv_file,           # Directorio del proyecto
            data_root.parent / csv_file,       # Padre de data_root
            Path(csv_file),                     # Directorio actual
        ]
        
        csv_path = None
        for path in possible_paths:
            if path.exists():
                csv_path = path
                break
        
        if csv_path and csv_path.exists():
            df = pd.read_csv(csv_path)
            df['source_file'] = csv_file
            df['lesion_type'] = 'calcification' if 'calc' in csv_file.lower() else 'mass'
            df['split'] = 'train' if 'train' in csv_file.lower() else 'test'
            dfs.append(df)
            logger.info(f"  ✓ Loaded {csv_file}: {len(df)} samples (from {csv_path})")
        else:
            logger.warning(f"  ⚠ CSV file not found: {csv_file}")
    
    if not dfs:
        raise FileNotFoundError(
            f"No CSV files found. Searched in:\n"
            f"  - {data_root}\n"
            f"  - {project_root}\n"
            f"  - {data_root.parent}\n"
            f"  - Current directory"
        )
    
    combined_df = pd.concat(dfs, ignore_index=True)
    logger.info(f"✓ Total samples: {len(combined_df)}")
    
    return combined_df


def plot_class_distribution(df: pd.DataFrame, output_dir: Path):
    """Plot class distribution (BENIGN vs MALIGNANT)."""
    logger.info("Generating class distribution plot...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Overall distribution
    class_counts = df['pathology'].value_counts()
    axes[0].bar(class_counts.index, class_counts.values, color=['#2ecc71', '#e74c3c'])
    axes[0].set_title('Overall Class Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Pathology')
    axes[0].set_ylabel('Count')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add percentage labels
    total = class_counts.sum()
    for i, (label, count) in enumerate(class_counts.items()):
        pct = (count / total) * 100
        axes[0].text(i, count + 20, f'{count}\n({pct:.1f}%)', 
                    ha='center', va='bottom', fontweight='bold')
    
    # By split
    split_class = pd.crosstab(df['split'], df['pathology'])
    split_class.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Class Distribution by Split', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Split')
    axes[1].set_ylabel('Count')
    axes[1].legend(title='Pathology')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=0)
    
    # By lesion type
    lesion_class = pd.crosstab(df['lesion_type'], df['pathology'])
    lesion_class.plot(kind='bar', ax=axes[2], color=['#2ecc71', '#e74c3c'])
    axes[2].set_title('Class Distribution by Lesion Type', fontsize=14, fontweight='bold')
    axes[2].set_xlabel('Lesion Type')
    axes[2].set_ylabel('Count')
    axes[2].legend(title='Pathology')
    axes[2].grid(axis='y', alpha=0.3)
    axes[2].tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / '01_class_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 01_class_distribution.png")


def plot_lesion_type_distribution(df: pd.DataFrame, output_dir: Path):
    """Plot lesion type distribution."""
    logger.info("Generating lesion type distribution plot...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Pie chart
    lesion_counts = df['lesion_type'].value_counts()
    colors = ['#3498db', '#e67e22']
    axes[0].pie(lesion_counts.values, labels=lesion_counts.index, autopct='%1.1f%%',
                startangle=90, colors=colors, textprops={'fontsize': 12, 'fontweight': 'bold'})
    axes[0].set_title('Lesion Type Distribution', fontsize=14, fontweight='bold')
    
    # By pathology
    lesion_path = pd.crosstab(df['lesion_type'], df['pathology'])
    lesion_path.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Lesion Type by Pathology', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Lesion Type')
    axes[1].set_ylabel('Count')
    axes[1].legend(title='Pathology')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / '02_lesion_type_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 02_lesion_type_distribution.png")


def plot_assessment_distribution(df: pd.DataFrame, output_dir: Path):
    """Plot assessment distribution (BI-RADS)."""
    logger.info("Generating assessment distribution plot...")
    
    if 'assessment' not in df.columns:
        logger.warning("  ⚠ 'assessment' column not found, skipping...")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Overall assessment
    assessment_counts = df['assessment'].value_counts().sort_index()
    axes[0].bar(range(len(assessment_counts)), assessment_counts.values, 
                color=sns.color_palette("RdYlGn_r", len(assessment_counts)))
    axes[0].set_xticks(range(len(assessment_counts)))
    axes[0].set_xticklabels(assessment_counts.index)
    axes[0].set_title('Assessment (BI-RADS) Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Assessment Score')
    axes[0].set_ylabel('Count')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Assessment by pathology
    assess_path = pd.crosstab(df['assessment'], df['pathology'])
    assess_path.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
    axes[1].set_title('Assessment by Pathology', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Assessment Score')
    axes[1].set_ylabel('Count')
    axes[1].legend(title='Pathology')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_assessment_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 03_assessment_distribution.png")


def analyze_image_properties(data_root: str, df: pd.DataFrame, num_samples: int, output_dir: Path):
    """Analyze image properties (size, pixel values, etc.)."""
    logger.info(f"Analyzing image properties from {num_samples} samples...")
    
    image_sizes = []
    pixel_means = []
    pixel_stds = []
    has_roi = []
    box_counts = []
    box_sizes = []
    
    data_root = Path(data_root)
    
    # Sample random images
    sample_df = df.sample(n=min(num_samples, len(df)), random_state=42)
    
    for idx, row in tqdm(sample_df.iterrows(), total=len(sample_df), desc="Analyzing images"):
        try:
            # Get image path
            img_path_series = row.get('image file path', row.get('image_file_path', None))
            if img_path_series is None:
                continue
                
            img_path = str(img_path_series).replace('\\', '/').replace('CBIS-DDSM/', '')
            img_full_path = data_root / img_path
            
            # Try to find DICOM file
            if img_full_path.exists() and img_full_path.is_dir():
                dicom_files = list(img_full_path.glob('**/*.dcm'))
                if dicom_files:
                    # Load DICOM
                    dcm = pydicom.dcmread(str(dicom_files[0]))
                    img_array = dcm.pixel_array
                    
                    # Store properties
                    image_sizes.append(img_array.shape)
                    pixel_means.append(img_array.mean())
                    pixel_stds.append(img_array.std())
                    
                    # Check for ROI
                    roi_path_series = row.get('roi_mask_file_path', row.get('ROI mask file path', row.get('cropped_image_file_path', None)))
                    if roi_path_series is not None and pd.notna(roi_path_series):
                        roi_path = str(roi_path_series).replace('\\', '/').replace('CBIS-DDSM/', '')
                        roi_full_path = data_root / roi_path
                        
                        if roi_full_path.exists() and roi_full_path.is_dir():
                            roi_files = list(roi_full_path.glob('**/*.dcm'))
                            if roi_files:
                                has_roi.append(True)
                                
                                # Load ROI and count boxes
                                roi_dcm = pydicom.dcmread(str(roi_files[0]))
                                roi_array = roi_dcm.pixel_array
                                
                                # Simple connected components (requires scipy)
                                if HAS_SCIPY:
                                    labeled, num_features = ndimage.label(roi_array > roi_array.mean())
                                    box_counts.append(num_features)
                                    
                                    # Calculate box sizes
                                    for label_id in range(1, num_features + 1):
                                        component = (labeled == label_id)
                                        rows, cols = np.where(component)
                                        if len(rows) > 0:
                                            h = rows.max() - rows.min()
                                            w = cols.max() - cols.min()
                                            box_sizes.append((h, w, h * w))
                                else:
                                    # Simple fallback: just count as 1 box
                                    box_counts.append(1)
                            else:
                                has_roi.append(False)
                        else:
                            has_roi.append(False)
                    else:
                        has_roi.append(False)
                        
        except Exception as e:
            logger.debug(f"Error processing sample {idx}: {e}")
            continue
    
    logger.info(f"  ✓ Successfully analyzed {len(image_sizes)} images")
    
    # Plot results
    plot_image_properties(image_sizes, pixel_means, pixel_stds, has_roi, 
                         box_counts, box_sizes, output_dir)
    
    return {
        'image_sizes': image_sizes,
        'pixel_means': pixel_means,
        'pixel_stds': pixel_stds,
        'has_roi': has_roi,
        'box_counts': box_counts,
        'box_sizes': box_sizes
    }


def plot_image_properties(image_sizes, pixel_means, pixel_stds, has_roi, 
                         box_counts, box_sizes, output_dir: Path):
    """Plot image property distributions."""
    logger.info("Generating image properties plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # Image size distribution
    heights = [s[0] for s in image_sizes]
    widths = [s[1] for s in image_sizes]
    
    axes[0, 0].hist(heights, bins=30, alpha=0.7, color='#3498db', edgecolor='black')
    axes[0, 0].set_title('Image Height Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Height (pixels)')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].axvline(np.mean(heights), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(heights):.0f}')
    axes[0, 0].legend()
    
    axes[0, 1].hist(widths, bins=30, alpha=0.7, color='#e67e22', edgecolor='black')
    axes[0, 1].set_title('Image Width Distribution', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Width (pixels)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].grid(axis='y', alpha=0.3)
    axes[0, 1].axvline(np.mean(widths), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(widths):.0f}')
    axes[0, 1].legend()
    
    # Scatter plot: height vs width
    axes[0, 2].scatter(widths, heights, alpha=0.5, color='#9b59b6')
    axes[0, 2].set_title('Image Dimensions', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Width (pixels)')
    axes[0, 2].set_ylabel('Height (pixels)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # Pixel intensity distributions
    axes[1, 0].hist(pixel_means, bins=30, alpha=0.7, color='#1abc9c', edgecolor='black')
    axes[1, 0].set_title('Pixel Mean Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Mean Pixel Value')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    axes[1, 1].hist(pixel_stds, bins=30, alpha=0.7, color='#e74c3c', edgecolor='black')
    axes[1, 1].set_title('Pixel Std Distribution', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Std Pixel Value')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # ROI coverage
    roi_counts = pd.Series(has_roi).value_counts()
    axes[1, 2].bar(['Without ROI', 'With ROI'], 
                   [roi_counts.get(False, 0), roi_counts.get(True, 0)],
                   color=['#95a5a6', '#2ecc71'])
    axes[1, 2].set_title('ROI Mask Coverage', fontsize=12, fontweight='bold')
    axes[1, 2].set_ylabel('Count')
    axes[1, 2].grid(axis='y', alpha=0.3)
    
    # Add percentage labels
    total_roi = len(has_roi)
    for i, count in enumerate([roi_counts.get(False, 0), roi_counts.get(True, 0)]):
        pct = (count / total_roi) * 100 if total_roi > 0 else 0
        axes[1, 2].text(i, count + 1, f'{count}\n({pct:.1f}%)', 
                       ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_image_properties.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 04_image_properties.png")
    
    # Bounding box analysis
    if box_sizes:
        plot_bounding_box_analysis(box_counts, box_sizes, output_dir)


def plot_bounding_box_analysis(box_counts, box_sizes, output_dir: Path):
    """Plot bounding box statistics."""
    logger.info("Generating bounding box analysis plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Box count per image
    axes[0, 0].hist(box_counts, bins=range(0, max(box_counts) + 2), 
                    alpha=0.7, color='#3498db', edgecolor='black')
    axes[0, 0].set_title('Bounding Boxes per Image', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Number of Boxes')
    axes[0, 0].set_ylabel('Count')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Box dimensions
    heights = [b[0] for b in box_sizes]
    widths = [b[1] for b in box_sizes]
    areas = [b[2] for b in box_sizes]
    
    axes[0, 1].scatter(widths, heights, alpha=0.5, color='#e67e22')
    axes[0, 1].set_title('Bounding Box Dimensions', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Width (pixels)')
    axes[0, 1].set_ylabel('Height (pixels)')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Box area distribution
    axes[1, 0].hist(areas, bins=50, alpha=0.7, color='#2ecc71', edgecolor='black')
    axes[1, 0].set_title('Bounding Box Area Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Area (pixels²)')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_xscale('log')
    
    # Aspect ratio
    aspect_ratios = [h / w if w > 0 else 0 for h, w in zip(heights, widths)]
    axes[1, 1].hist(aspect_ratios, bins=30, alpha=0.7, color='#9b59b6', edgecolor='black')
    axes[1, 1].set_title('Bounding Box Aspect Ratio', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Height / Width')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].grid(axis='y', alpha=0.3)
    axes[1, 1].axvline(1.0, color='red', linestyle='--', label='Square')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_bounding_box_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 05_bounding_box_analysis.png")


def plot_correlation_matrix(df: pd.DataFrame, output_dir: Path):
    """Plot correlation matrix of numerical features."""
    logger.info("Generating correlation matrix...")
    
    # Select numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Add encoded categorical variables
    df_encoded = df.copy()
    df_encoded['pathology_encoded'] = df['pathology'].map({'BENIGN': 0, 'MALIGNANT': 1})
    df_encoded['lesion_type_encoded'] = df['lesion_type'].map({'calcification': 0, 'mass': 1})
    
    # Select relevant columns for correlation
    corr_cols = ['pathology_encoded', 'lesion_type_encoded']
    if 'assessment' in df.columns:
        corr_cols.append('assessment')
    
    # Add any other numerical columns
    for col in numerical_cols:
        if col not in corr_cols and df[col].notna().sum() > 0:
            corr_cols.append(col)
    
    if len(corr_cols) < 2:
        logger.warning("  ⚠ Not enough numerical columns for correlation matrix")
        return
    
    # Calculate correlation
    corr_matrix = df_encoded[corr_cols].corr()
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(output_dir / '06_correlation_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("  ✓ Saved: 06_correlation_matrix.png")


def save_example_images(data_root: str, df: pd.DataFrame, num_examples: int, output_dir: Path):
    """Save example images from the dataset."""
    logger.info(f"Saving {num_examples} example images...")
    
    data_root = Path(data_root)
    examples_dir = output_dir / 'examples'
    examples_dir.mkdir(exist_ok=True)
    
    # Sample diverse examples (equal from each class and lesion type)
    benign_calc = df[(df['pathology'] == 'BENIGN') & (df['lesion_type'] == 'calcification')]
    benign_mass = df[(df['pathology'] == 'BENIGN') & (df['lesion_type'] == 'mass')]
    malignant_calc = df[(df['pathology'] == 'MALIGNANT') & (df['lesion_type'] == 'calcification')]
    malignant_mass = df[(df['pathology'] == 'MALIGNANT') & (df['lesion_type'] == 'mass')]
    
    samples_per_cat = num_examples // 4
    
    categories = [
        (benign_calc, 'BENIGN_calcification'),
        (benign_mass, 'BENIGN_mass'),
        (malignant_calc, 'MALIGNANT_calcification'),
        (malignant_mass, 'MALIGNANT_mass')
    ]
    
    saved_count = 0
    
    for cat_df, cat_name in categories:
        if len(cat_df) == 0:
            continue
            
        sample_df = cat_df.sample(n=min(samples_per_cat, len(cat_df)), random_state=42)
        
        for idx, (_, row) in enumerate(sample_df.iterrows()):
            try:
                # Get image path
                img_path_series = row.get('image file path', row.get('image_file_path', None))
                if img_path_series is None:
                    continue
                    
                img_path = str(img_path_series).replace('\\', '/').replace('CBIS-DDSM/', '')
                img_full_path = data_root / img_path
                
                if img_full_path.exists() and img_full_path.is_dir():
                    dicom_files = list(img_full_path.glob('**/*.dcm'))
                    if dicom_files:
                        # Load DICOM
                        dcm = pydicom.dcmread(str(dicom_files[0]))
                        img_array = dcm.pixel_array
                        
                        # Normalize for visualization
                        img_norm = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
                        
                        # Create figure
                        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
                        ax.imshow(img_norm, cmap='gray')
                        ax.set_title(f'{cat_name} - Sample {idx + 1}', fontsize=12, fontweight='bold')
                        ax.axis('off')
                        
                        # Save
                        save_path = examples_dir / f'{cat_name}_{idx + 1:02d}.png'
                        plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
                        plt.close()
                        
                        saved_count += 1
                        
            except Exception as e:
                logger.debug(f"Error saving example {cat_name}_{idx}: {e}")
                continue
    
    logger.info(f"  ✓ Saved {saved_count} example images to {examples_dir}")


def generate_summary_report(df: pd.DataFrame, image_props: Dict, output_dir: Path):
    """Generate a summary report with key statistics."""
    logger.info("Generating summary report...")
    
    report = []
    report.append("=" * 80)
    report.append("CBIS-DDSM DATASET ANALYSIS REPORT")
    report.append("=" * 80)
    report.append("")
    
    # Dataset Overview
    report.append("1. DATASET OVERVIEW")
    report.append("-" * 80)
    report.append(f"Total Samples: {len(df)}")
    report.append(f"Training Samples: {len(df[df['split'] == 'train'])}")
    report.append(f"Test Samples: {len(df[df['split'] == 'test'])}")
    report.append("")
    
    # Class Distribution
    report.append("2. CLASS DISTRIBUTION")
    report.append("-" * 80)
    class_counts = df['pathology'].value_counts()
    for pathology, count in class_counts.items():
        pct = (count / len(df)) * 100
        report.append(f"{pathology}: {count} ({pct:.2f}%)")
    report.append("")
    
    # Lesion Type Distribution
    report.append("3. LESION TYPE DISTRIBUTION")
    report.append("-" * 80)
    lesion_counts = df['lesion_type'].value_counts()
    for lesion_type, count in lesion_counts.items():
        pct = (count / len(df)) * 100
        report.append(f"{lesion_type}: {count} ({pct:.2f}%)")
    report.append("")
    
    # Image Properties
    if image_props['image_sizes']:
        report.append("4. IMAGE PROPERTIES")
        report.append("-" * 80)
        heights = [s[0] for s in image_props['image_sizes']]
        widths = [s[1] for s in image_props['image_sizes']]
        report.append(f"Image Height: {np.mean(heights):.0f} ± {np.std(heights):.0f} pixels")
        report.append(f"Image Width: {np.mean(widths):.0f} ± {np.std(widths):.0f} pixels")
        report.append(f"Mean Pixel Value: {np.mean(image_props['pixel_means']):.2f} ± {np.std(image_props['pixel_means']):.2f}")
        report.append(f"Pixel Std: {np.mean(image_props['pixel_stds']):.2f} ± {np.std(image_props['pixel_stds']):.2f}")
        report.append("")
    
    # ROI Coverage
    if image_props['has_roi']:
        report.append("5. ROI MASK COVERAGE")
        report.append("-" * 80)
        roi_count = sum(image_props['has_roi'])
        total = len(image_props['has_roi'])
        pct = (roi_count / total) * 100
        report.append(f"Images with ROI masks: {roi_count}/{total} ({pct:.2f}%)")
        report.append(f"Images without ROI masks: {total - roi_count}/{total} ({100 - pct:.2f}%)")
        report.append("")
    
    # Bounding Box Statistics
    if image_props['box_sizes']:
        report.append("6. BOUNDING BOX STATISTICS")
        report.append("-" * 80)
        heights = [b[0] for b in image_props['box_sizes']]
        widths = [b[1] for b in image_props['box_sizes']]
        areas = [b[2] for b in image_props['box_sizes']]
        report.append(f"Total Bounding Boxes: {len(image_props['box_sizes'])}")
        report.append(f"Boxes per Image: {np.mean(image_props['box_counts']):.2f} ± {np.std(image_props['box_counts']):.2f}")
        report.append(f"Box Height: {np.mean(heights):.0f} ± {np.std(heights):.0f} pixels")
        report.append(f"Box Width: {np.mean(widths):.0f} ± {np.std(widths):.0f} pixels")
        report.append(f"Box Area: {np.mean(areas):.0f} ± {np.std(areas):.0f} pixels²")
        report.append("")
    
    report.append("=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    # Save report
    report_path = output_dir / 'dataset_analysis_report.txt'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))
    
    logger.info(f"  ✓ Saved summary report to {report_path}")
    
    # Print to console
    print("\n" + "\n".join(report))


def main():
    """Main execution function."""
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("CBIS-DDSM Dataset Visualization - CRISP-DM Data Understanding")
    logger.info("=" * 80)
    logger.info("")
    
    # Create output directory
    output_dir = Path(args.output_dir) / 'visualizations'
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir}")
    logger.info("")
    
    # Load metadata
    df = load_csv_metadata(args.data_root)
    logger.info("")
    
    # Generate visualizations
    plot_class_distribution(df, output_dir)
    plot_lesion_type_distribution(df, output_dir)
    plot_assessment_distribution(df, output_dir)
    plot_correlation_matrix(df, output_dir)
    
    # Analyze image properties (this takes time)
    image_props = analyze_image_properties(args.data_root, df, args.num_samples, output_dir)
    
    # Save example images
    save_example_images(args.data_root, df, args.save_examples, output_dir)
    
    # Generate summary report
    generate_summary_report(df, image_props, output_dir)
    
    logger.info("")
    logger.info("=" * 80)
    logger.info("✓ All visualizations completed successfully!")
    logger.info(f"✓ Output saved to: {output_dir}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
