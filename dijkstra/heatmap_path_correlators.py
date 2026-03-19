#!/usr/bin/env python3
"""
heatmap_path_correlators.py

Create 2D heatmaps showing:
1. Correlator strength as function of (path_length, path_deviation)
2. Success rate (geodesic vs detour) as function of path properties
3. Detour opportunity landscape
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import RdYlGn, viridis, plasma
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path

class HeatmapVisualizer:
    """Create 2D heatmaps of correlator properties."""
    
    def __init__(self, data_file="flatspace_geodesic_correlator.dat"):
        """Initialize with data file."""
        self.data_file = data_file
        self.data = None
        self.load_data()
    
    def load_data(self):
        """Load geodesic data."""
        if not Path(self.data_file).exists():
            print(f"Warning: {self.data_file} not found")
            return False
        
        try:
            self.data = np.genfromtxt(self.data_file)
            if self.data.ndim == 1:
                self.data = self.data.reshape(1, -1)
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def create_2d_histogram(self, x_data, y_data, z_data, x_label, y_label, z_label,
                           title, filename, cmap='viridis', norm=None):
        """
        Create a 2D histogram heatmap.
        """
        # Create bins
        x_bins = np.linspace(x_data.min(), x_data.max(), 8)
        y_bins = np.linspace(y_data.min(), y_data.max(), 8)
        
        # 2D histogram
        H, xedges, yedges = np.histogram2d(x_data, y_data, bins=[x_bins, y_bins])
        
        # Calculate mean z values in each bin
        Z = np.zeros_like(H)
        for i in range(len(x_bins)-1):
            for j in range(len(y_bins)-1):
                mask = (x_data >= x_bins[i]) & (x_data < x_bins[i+1]) & \
                       (y_data >= y_bins[j]) & (y_data < y_bins[j+1])
                if mask.sum() > 0:
                    Z[i, j] = z_data[mask].mean()
                else:
                    Z[i, j] = np.nan
        
        # Create figure
        fig, ax = plt.subplots(figsize=(11, 9))
        
        # Plot heatmap
        im = ax.imshow(Z.T, aspect='auto', origin='lower', cmap=cmap, norm=norm,
                      extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]],
                      interpolation='nearest')
        
        # Labels and title
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')
        
        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label(z_label, fontsize=11)
        
        # Add grid
        for i, x in enumerate(x_bins):
            ax.axvline(x, color='white', linewidth=0.5, alpha=0.3)
        for j, y in enumerate(y_bins):
            ax.axhline(y, color='white', linewidth=0.5, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"✓ Saved: {filename}")
        plt.close()
    
    def plot_heatmap_correlator_vs_length_and_deviation(self):
        """
        Heatmap 1: Correlator strength vs path_length and path_deviation.
        Shows how correlators degrade as paths deviate from straight line.
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        total_sigma = self.data[:, 5]
        I_geo_norm = self.data[:, 11]
        
        # Deviation metric
        deviation = (total_sigma - steps) / steps * 100
        
        # Create heatmap
        self.create_2d_histogram(
            steps, deviation, I_geo_norm,
            'Path Length (steps)', 'Path Deviation (%)',
            'Normalized Correlator <I_src_norm>',
            'Correlator Strength vs Path Properties',
            'heatmap_correlator_vs_properties.png',
            cmap='RdYlBu_r'
        )
    
    def plot_heatmap_success_rate(self):
        """
        Heatmap 2: Geodesic success rate (win fraction) vs path properties.
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        total_sigma = self.data[:, 5]
        frac_beats_raw = self.data[:, 15]
        n_detours = self.data[:, 17]
        
        # Only include paths with valid detours
        valid = n_detours > 0
        
        if valid.sum() < 5:
            print("Not enough paths with valid detours for heatmap")
            return
        
        deviation = (total_sigma[valid] - steps[valid]) / steps[valid] * 100
        
        # Create heatmap
        self.create_2d_histogram(
            steps[valid], deviation, frac_beats_raw[valid],
            'Path Length (steps)', 'Path Deviation (%)',
            'Fraction where Geodesic Wins',
            'Geodesic Success Rate vs Path Properties',
            'heatmap_success_rate.png',
            cmap='RdYlGn',
            norm=Normalize(vmin=0, vmax=1)
        )
    
    def plot_heatmap_detour_count(self):
        """
        Heatmap 3: Number of valid one-site detours vs path properties.
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        total_sigma = self.data[:, 5]
        n_detours = self.data[:, 17]
        
        deviation = (total_sigma - steps) / steps * 100
        
        # Create heatmap
        self.create_2d_histogram(
            steps, deviation, n_detours,
            'Path Length (steps)', 'Path Deviation (%)',
            'Number of Valid Detours',
            'Detour Opportunities vs Path Properties',
            'heatmap_detour_count.png',
            cmap='viridis'
        )
    
    def plot_heatmap_raw_vs_normalized(self):
        """
        Heatmap 4: Raw vs normalized correlators.
        Shows how path length affects normalization.
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        I_geo_raw = self.data[:, 7]
        I_geo_norm = self.data[:, 11]
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Raw correlators
        x_bins = np.linspace(steps.min(), steps.max(), 8)
        y_bins = np.linspace(I_geo_raw.min(), I_geo_raw.max(), 8)
        
        H_raw, _, _ = np.histogram2d(steps, I_geo_raw, bins=[x_bins, y_bins])
        
        ax = axes[0]
        im = ax.imshow(H_raw.T, aspect='auto', origin='lower', cmap='plasma',
                      extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]])
        ax.set_xlabel('Path Length (steps)', fontsize=11)
        ax.set_ylabel('Raw Correlator I_src', fontsize=11)
        ax.set_title('Raw Correlator Distribution', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', fontsize=10)
        
        # Normalized correlators
        x_bins = np.linspace(steps.min(), steps.max(), 8)
        y_bins = np.linspace(I_geo_norm.min(), I_geo_norm.max(), 8)
        
        H_norm, _, _ = np.histogram2d(steps, I_geo_norm, bins=[x_bins, y_bins])
        
        ax = axes[1]
        im = ax.imshow(H_norm.T, aspect='auto', origin='lower', cmap='plasma',
                      extent=[x_bins[0], x_bins[-1], y_bins[0], y_bins[-1]])
        ax.set_xlabel('Path Length (steps)', fontsize=11)
        ax.set_ylabel('Normalized Correlator I_src_norm', fontsize=11)
        ax.set_title('Normalized Correlator Distribution', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Count', fontsize=10)
        
        plt.tight_layout()
        plt.savefig('heatmap_raw_vs_normalized.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: heatmap_raw_vs_normalized.png")
        plt.close()
    
    def plot_correlator_by_distance_bin(self):
        """
        Detailed plot: Correlator degradation as function of Manhattan distance
        (which should equal the straight-line path length for geodesics).
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        I_geo_norm = self.data[:, 11]
        I_geo_raw = self.data[:, 7]
        n_detours = self.data[:, 17]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Correlator Analysis by Path Distance', fontsize=14, fontweight='bold')
        
        # Bin by step count
        step_bins = np.arange(steps.min(), steps.max() + 1, max(1, (steps.max() - steps.min()) // 6))
        
        stats_raw = []
        stats_norm = []
        stats_detour = []
        bin_centers = []
        bin_counts = []
        
        for i in range(len(step_bins)-1):
            mask = (steps >= step_bins[i]) & (steps < step_bins[i+1])
            if mask.sum() > 0:
                stats_raw.append({
                    'mean': I_geo_raw[mask].mean(),
                    'std': I_geo_raw[mask].std(),
                    'sem': I_geo_raw[mask].std() / np.sqrt(mask.sum())
                })
                stats_norm.append({
                    'mean': I_geo_norm[mask].mean(),
                    'std': I_geo_norm[mask].std(),
                    'sem': I_geo_norm[mask].std() / np.sqrt(mask.sum())
                })
                stats_detour.append({
                    'mean': n_detours[mask].mean(),
                    'std': n_detours[mask].std()
                })
                bin_centers.append((step_bins[i] + step_bins[i+1]) / 2)
                bin_counts.append(mask.sum())
        
        # Plot 1: Raw correlator
        ax = axes[0, 0]
        means_raw = [s['mean'] for s in stats_raw]
        stds_raw = [s['sem'] for s in stats_raw]
        ax.errorbar(bin_centers, means_raw, yerr=stds_raw, fmt='o-', markersize=8,
                   capsize=5, linewidth=2, color='steelblue', label='Mean ± SEM')
        ax.fill_between(bin_centers, np.array(means_raw) - np.array(stds_raw),
                        np.array(means_raw) + np.array(stds_raw), alpha=0.3, color='steelblue')
        ax.set_xlabel('Distance to target (hops)')
        ax.set_ylabel('Raw Correlator <I_src>')
        ax.set_title('Raw Correlator vs Distance')
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Normalized correlator
        ax = axes[0, 1]
        means_norm = [s['mean'] for s in stats_norm]
        stds_norm = [s['sem'] for s in stats_norm]
        ax.errorbar(bin_centers, means_norm, yerr=stds_norm, fmt='s-', markersize=8,
                   capsize=5, linewidth=2, color='green', label='Mean ± SEM')
        ax.fill_between(bin_centers, np.array(means_norm) - np.array(stds_norm),
                        np.array(means_norm) + np.array(stds_norm), alpha=0.3, color='green')
        ax.set_xlabel('Distance to target (hops)')
        ax.set_ylabel('Normalized Correlator <I_src_norm>')
        ax.set_title('Normalized Correlator vs Distance')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Detour count
        ax = axes[1, 0]
        means_detour = [s['mean'] for s in stats_detour]
        stds_detour = [s['std'] for s in stats_detour]
        ax.errorbar(bin_centers, means_detour, yerr=stds_detour, fmt='^-', markersize=8,
                   capsize=5, linewidth=2, color='red')
        ax.set_xlabel('Distance to target (hops)')
        ax.set_ylabel('Number of Valid Detours')
        ax.set_title('Detour Opportunities vs Distance')
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Sample count per bin
        ax = axes[1, 1]
        ax.bar(bin_centers, bin_counts, width=step_bins[1]-step_bins[0], 
              alpha=0.7, color='orange', edgecolor='black', linewidth=1)
        ax.set_xlabel('Distance to target (hops)')
        ax.set_ylabel('Number of path pairs')
        ax.set_title('Sample Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('correlator_by_distance.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: correlator_by_distance.png")
        plt.close()

def main():
    """Generate all heatmap visualizations."""
    viz = HeatmapVisualizer()
    
    if viz.data is None:
        print("Could not load data. Make sure to run the C++ program first.")
        return
    
    print("\nGenerating heatmap visualizations...")
    print("-" * 70)
    
    viz.plot_heatmap_correlator_vs_length_and_deviation()
    viz.plot_heatmap_success_rate()
    viz.plot_heatmap_detour_count()
    viz.plot_heatmap_raw_vs_normalized()
    viz.plot_correlator_by_distance_bin()
    
    print("-" * 70)
    print("\n✓ All heatmap visualizations complete!")
    print("\nGenerated plots:")
    print("  1. heatmap_correlator_vs_properties.png")
    print("  2. heatmap_success_rate.png")
    print("  3. heatmap_detour_count.png")
    print("  4. heatmap_raw_vs_normalized.png")
    print("  5. correlator_by_distance.png")

if __name__ == "__main__":
    main()
