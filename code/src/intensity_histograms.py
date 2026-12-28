"""
Test Set Intensity Histograms

This script generates histograms of brain MRI intensities from the test set, including:
- Min/Max normalized intensities (0-1 range)
- Mean-centered intensities
- Aggregate histograms across all test data
"""

import os
import glob
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import nibabel as nib
import pandas as pd
from pathlib import Path

# Repo "Code" directory (one level up from this file).
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Set style
sns.set_theme(style='whitegrid')
plt.rcParams['figure.figsize'] = (14, 5)


def main():
    """Main function to generate intensity histograms."""
    
    # Section 2: Load Test Data
    test_data_dir = os.path.join(BASE_DIR, 'data_processed/test')
    
    # Get all test NIfTI files
    test_files = sorted(glob.glob(os.path.join(test_data_dir, '*.nii.gz')))
    
    print(f"Found {len(test_files)} test files")
    print("Sample files:")
    for f in test_files[:5]:
        print(f"  {os.path.basename(f)}")
    
    # Section 3: Compute Intensity Statistics
    intensity_stats = []
    all_intensities_normalized = []  # For aggregate histogram (min/max normalized)
    all_intensities_mean_centered = []  # For aggregate histogram (mean-centered)
    
    for file_path in test_files:
        # Load NIfTI file
        img = nib.load(file_path)
        data = img.get_fdata()
        
        # Flatten the 3D image
        intensities = data.flatten()
        
        # Remove any NaN or inf values
        intensities = intensities[np.isfinite(intensities)]
        
        # Compute statistics
        min_val = np.min(intensities)
        max_val = np.max(intensities)
        mean_val = np.mean(intensities)
        std_val = np.std(intensities)
        
        # Store statistics
        filename = os.path.basename(file_path)
        intensity_stats.append({
            'filename': filename,
            'min': min_val,
            'max': max_val,
            'mean': mean_val,
            'std': std_val,
            'n_voxels': len(intensities)
        })
        
        # Normalize intensities to 0-1 range (min/max normalization)
        if max_val != min_val:
            normalized = (intensities - min_val) / (max_val - min_val)
        else:
            normalized = np.zeros_like(intensities)
        
        # Mean-center intensities (subtract mean, so mean becomes 0)
        mean_centered = intensities - mean_val
        
        # Collect for aggregate histograms
        all_intensities_normalized.extend(normalized)
        all_intensities_mean_centered.extend(mean_centered)
    
    # Convert to arrays
    all_intensities_normalized = np.array(all_intensities_normalized)
    all_intensities_mean_centered = np.array(all_intensities_mean_centered)
    
    # Create DataFrame for easy viewing
    stats_df = pd.DataFrame(intensity_stats)
    print("Intensity Statistics Summary:")
    print(stats_df[['filename', 'min', 'max', 'mean', 'std']].head(10))
    print(f"\nTotal files: {len(stats_df)}")
    print(f"\nAggregate Statistics:")
    print(f"  Min values range: {stats_df['min'].min():.4f} to {stats_df['min'].max():.4f}")
    print(f"  Max values range: {stats_df['max'].min():.4f} to {stats_df['max'].max():.4f}")
    print(f"  Mean values range: {stats_df['mean'].min():.4f} to {stats_df['mean'].max():.4f}")
    
    # Section 4: Create Min/Max Intensity Histograms
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Min/Max Normalized Intensities - Sample Test Files', fontsize=14, fontweight='bold')
    
    sample_indices = np.linspace(0, len(test_files)-1, 6, dtype=int)
    
    for idx, ax_idx in enumerate(sample_indices):
        ax = axes[idx // 3, idx % 3]
        
        file_path = test_files[ax_idx]
        img = nib.load(file_path)
        data = img.get_fdata().flatten()
        data = data[np.isfinite(data)]
        
        # Min/Max normalize
        if data.max() != data.min():
            data_normalized = (data - data.min()) / (data.max() - data.min())
        else:
            data_normalized = np.zeros_like(data)
        
        ax.hist(data_normalized, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Normalized Intensity (0-1)')
        ax.set_ylabel('Frequency')
        ax.set_title(os.path.basename(file_path), fontsize=10, wrap=True)
        ax.set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_minmax_samples.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_minmax_samples.png")
    
    # Section 5: Create Mean Intensity Histograms
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Mean-Centered Intensities (Mean = 0) - Sample Test Files', fontsize=14, fontweight='bold')
    
    for idx, ax_idx in enumerate(sample_indices):
        ax = axes[idx // 3, idx % 3]
        
        file_path = test_files[ax_idx]
        img = nib.load(file_path)
        data = img.get_fdata().flatten()
        data = data[np.isfinite(data)]
        
        # Mean-center
        data_centered = data - np.mean(data)
        
        ax.hist(data_centered, bins=50, color='coral', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Intensity (Mean-Centered)')
        ax.set_ylabel('Frequency')
        ax.set_title(os.path.basename(file_path), fontsize=10, wrap=True)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Mean=0')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_meancentered_samples.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_meancentered_samples.png")
    
    # Section 6: Generate Combined Histogram for All Test Data
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Aggregate Intensity Distributions - All Test Data', fontsize=14, fontweight='bold')
    
    # Min/Max normalized histogram
    ax = axes[0]
    ax.hist(all_intensities_normalized, bins=100, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Normalized Intensity (0-1)')
    ax.set_ylabel('Frequency')
    ax.set_title('Min/Max Normalized Intensities')
    ax.set_xlim(0, 1)
    stats_normalized = {
        'mean': np.mean(all_intensities_normalized),
        'std': np.std(all_intensities_normalized),
        'median': np.median(all_intensities_normalized)
    }
    ax.text(0.98, 0.97, 
            f"Mean: {stats_normalized['mean']:.4f}\nStd: {stats_normalized['std']:.4f}\nMedian: {stats_normalized['median']:.4f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Mean-centered histogram
    ax = axes[1]
    ax.hist(all_intensities_mean_centered, bins=100, color='coral', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Intensity (Mean-Centered)')
    ax.set_ylabel('Frequency')
    ax.set_title('Mean-Centered Intensities (Mean = 0)')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Mean=0')
    stats_centered = {
        'mean': np.mean(all_intensities_mean_centered),
        'std': np.std(all_intensities_mean_centered),
        'median': np.median(all_intensities_mean_centered)
    }
    ax.text(0.98, 0.97,
            f"Mean: {stats_centered['mean']:.4f}\nStd: {stats_centered['std']:.4f}\nMedian: {stats_centered['median']:.4f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_aggregate_all_test_data.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_aggregate_all_test_data.png")
    
    # Summary Statistics
    print("\n" + "="*60)
    print("INTENSITY STATISTICS SUMMARY - ALL TEST DATA")
    print("="*60)
    
    print("\nMIN/MAX NORMALIZED INTENSITIES (0-1 range):")
    print(f"  Count: {len(all_intensities_normalized):,} voxels from {len(test_files)} files")
    print(f"  Mean:   {np.mean(all_intensities_normalized):.6f}")
    print(f"  Std:    {np.std(all_intensities_normalized):.6f}")
    print(f"  Median: {np.median(all_intensities_normalized):.6f}")
    print(f"  Min:    {np.min(all_intensities_normalized):.6f}")
    print(f"  Max:    {np.max(all_intensities_normalized):.6f}")
    print(f"  25th percentile: {np.percentile(all_intensities_normalized, 25):.6f}")
    print(f"  75th percentile: {np.percentile(all_intensities_normalized, 75):.6f}")
    
    print("\nMEAN-CENTERED INTENSITIES (mean = 0):")
    print(f"  Count: {len(all_intensities_mean_centered):,} voxels from {len(test_files)} files")
    print(f"  Mean:   {np.mean(all_intensities_mean_centered):.6f}")
    print(f"  Std:    {np.std(all_intensities_mean_centered):.6f}")
    print(f"  Median: {np.median(all_intensities_mean_centered):.6f}")
    print(f"  Min:    {np.min(all_intensities_mean_centered):.6f}")
    print(f"  Max:    {np.max(all_intensities_mean_centered):.6f}")
    print(f"  25th percentile: {np.percentile(all_intensities_mean_centered, 25):.6f}")
    print(f"  75th percentile: {np.percentile(all_intensities_mean_centered, 75):.6f}")
    
    print("\nPER-FILE STATISTICS:")
    print(stats_df[['filename', 'min', 'max', 'mean', 'std']].to_string())
    
    # Section 7: Create Min/Max Intensity Histograms (Excluding Zeros)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Min/Max Normalized Intensities (Excluding Zeros) - Sample Test Files', fontsize=14, fontweight='bold')
    
    for idx, ax_idx in enumerate(sample_indices):
        ax = axes[idx // 3, idx % 3]
        
        file_path = test_files[ax_idx]
        img = nib.load(file_path)
        data = img.get_fdata().flatten()
        data = data[np.isfinite(data)]
        
        # Min/Max normalize
        if data.max() != data.min():
            data_normalized = (data - data.min()) / (data.max() - data.min())
        else:
            data_normalized = np.zeros_like(data)
        
        # Exclude zeros
        data_normalized = data_normalized[data_normalized > 0]
        
        ax.hist(data_normalized, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Normalized Intensity (0-1)')
        ax.set_ylabel('Frequency')
        ax.set_title(os.path.basename(file_path), fontsize=10, wrap=True)
        ax.set_xlim(0, 1)
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_minmax_samples_no_zero.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_minmax_samples_no_zero.png")
    
    # Section 8: Create Mean Intensity Histograms (Excluding Zeros)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle('Mean-Centered Intensities (Excluding Zeros) - Sample Test Files', fontsize=14, fontweight='bold')
    
    for idx, ax_idx in enumerate(sample_indices):
        ax = axes[idx // 3, idx % 3]
        
        file_path = test_files[ax_idx]
        img = nib.load(file_path)
        data = img.get_fdata().flatten()
        data = data[np.isfinite(data)]
        
        # Mean-center
        data_centered = data - np.mean(data)
        
        # Exclude zeros from original data (to remove background)
        mask = data != 0
        data_centered = data_centered[mask]
        
        ax.hist(data_centered, bins=50, color='coral', edgecolor='black', alpha=0.7)
        ax.set_xlabel('Intensity (Mean-Centered)')
        ax.set_ylabel('Frequency')
        ax.set_title(os.path.basename(file_path), fontsize=10, wrap=True)
        ax.axvline(x=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='Mean=0')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_meancentered_samples_no_zero.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_meancentered_samples_no_zero.png")
    
    # Section 9: Generate Combined Histogram for All Test Data (Excluding Zeros)
    all_intensities_normalized_no_zero = all_intensities_normalized[all_intensities_normalized > 0]

    # Recompute mean-centered without zeros properly
    all_intensities_mean_centered_no_zero = []
    for file_path in test_files:
        img = nib.load(file_path)
        data = img.get_fdata().flatten()
        data = data[np.isfinite(data)]
        
        # Remove zeros first, then mean-center
        data = data[data != 0]
        if data.size == 0:
            continue

        mean_val = np.mean(data)
        data_centered = data - mean_val
        all_intensities_mean_centered_no_zero.extend(data_centered)
    
    all_intensities_mean_centered_no_zero = np.array(all_intensities_mean_centered_no_zero)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Aggregate Intensity Distributions (Excluding Zeros) - All Test Data', fontsize=14, fontweight='bold')
    
    # Min/Max normalized histogram (excluding zeros)
    ax = axes[0]
    ax.hist(all_intensities_normalized_no_zero, bins=100, color='steelblue', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Normalized Intensity (0-1)')
    ax.set_ylabel('Frequency')
    ax.set_title('Min/Max Normalized Intensities')
    ax.set_xlim(0, 1)
    stats_normalized_no_zero = {
        'mean': np.mean(all_intensities_normalized_no_zero),
        'std': np.std(all_intensities_normalized_no_zero),
        'median': np.median(all_intensities_normalized_no_zero)
    }
    ax.text(0.98, 0.97, 
            f"Mean: {stats_normalized_no_zero['mean']:.4f}\nStd: {stats_normalized_no_zero['std']:.4f}\nMedian: {stats_normalized_no_zero['median']:.4f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Mean-centered histogram (excluding zeros)
    ax = axes[1]
    ax.hist(all_intensities_mean_centered_no_zero, bins=100, color='coral', edgecolor='black', alpha=0.7)
    ax.set_xlabel('Intensity (Mean-Centered)')
    ax.set_ylabel('Frequency')
    ax.set_title('Mean-Centered Intensities (Mean = 0)')
    ax.axvline(x=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Mean=0')
    stats_centered_no_zero = {
        'mean': np.mean(all_intensities_mean_centered_no_zero),
        'std': np.std(all_intensities_mean_centered_no_zero),
        'median': np.median(all_intensities_mean_centered_no_zero)
    }
    ax.text(0.98, 0.97,
            f"Mean: {stats_centered_no_zero['mean']:.4f}\nStd: {stats_centered_no_zero['std']:.4f}\nMedian: {stats_centered_no_zero['median']:.4f}",
            transform=ax.transAxes, fontsize=10, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, 'plots/intensity_histogram_aggregate_all_test_data_no_zero.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print("Saved: intensity_histogram_aggregate_all_test_data_no_zero.png")
    
    # Summary statistics (excluding zeros)
    print("\n" + "="*60)
    print("INTENSITY STATISTICS SUMMARY - ALL TEST DATA (EXCLUDING ZEROS)")
    print("="*60)
    
    print("\nMIN/MAX NORMALIZED INTENSITIES (0-1 range, excluding zeros):")
    print(f"  Count: {len(all_intensities_normalized_no_zero):,} voxels from {len(test_files)} files")
    print(f"  Mean:   {np.mean(all_intensities_normalized_no_zero):.6f}")
    print(f"  Std:    {np.std(all_intensities_normalized_no_zero):.6f}")
    print(f"  Median: {np.median(all_intensities_normalized_no_zero):.6f}")
    print(f"  Min:    {np.min(all_intensities_normalized_no_zero):.6f}")
    print(f"  Max:    {np.max(all_intensities_normalized_no_zero):.6f}")
    print(f"  25th percentile: {np.percentile(all_intensities_normalized_no_zero, 25):.6f}")
    print(f"  75th percentile: {np.percentile(all_intensities_normalized_no_zero, 75):.6f}")
    
    print("\nMEAN-CENTERED INTENSITIES (mean = 0, excluding zeros):")
    print(f"  Count: {len(all_intensities_mean_centered_no_zero):,} voxels from {len(test_files)} files")
    print(f"  Mean:   {np.mean(all_intensities_mean_centered_no_zero):.6f}")
    print(f"  Std:    {np.std(all_intensities_mean_centered_no_zero):.6f}")
    print(f"  Median: {np.median(all_intensities_mean_centered_no_zero):.6f}")
    print(f"  Min:    {np.min(all_intensities_mean_centered_no_zero):.6f}")
    print(f"  Max:    {np.max(all_intensities_mean_centered_no_zero):.6f}")
    print(f"  25th percentile: {np.percentile(all_intensities_mean_centered_no_zero, 25):.6f}")
    print(f"  75th percentile: {np.percentile(all_intensities_mean_centered_no_zero, 75):.6f}")


if __name__ == '__main__':
    main()
