#!/usr/bin/env python3
"""
visualize_path_correlators.py

Create visualizations showing:
1. Path geometries overlaid on lattice
2. Correlator falloff as function of distance from straight line
3. Heatmaps of correlator strength vs. path properties
4. Comparison of geodesics vs detours
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import RdYlBu_r, viridis, plasma
import warnings
warnings.filterwarnings('ignore')

from pathlib import Path
import sys

class PathCorrelatorVisualizer:
    """Visualize geodesic paths and correlator properties."""
    
    def __init__(self, data_file="flatspace_geodesic_correlator.dat", lattice_size=16):
        """Initialize with data file and lattice parameters."""
        self.data_file = data_file
        self.lattice_size = lattice_size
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
            print(f"Loaded {len(self.data)} geodesic paths")
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def plot_path_geometry_verification(self):
        """
        Plot 1: Show histogram of path geometries.
        Verify that Dijkstra finds straight-line (shortest) paths.
        """
        if self.data is None:
            return
        
        total_sigma = self.data[:, 5]
        steps = self.data[:, 6]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Path Geometry Verification (Flat Space)', fontsize=14, fontweight='bold')
        
        # Plot 1a: Histogram of steps
        ax = axes[0, 0]
        ax.hist(steps, bins=20, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel('Number of hops (steps)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Path Lengths')
        ax.grid(True, alpha=0.3)
        
        # Plot 1b: Histogram of total_sigma
        ax = axes[0, 1]
        ax.hist(total_sigma, bins=20, alpha=0.7, color='green', edgecolor='black')
        ax.set_xlabel('Arc length (σ)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Arc Lengths')
        ax.grid(True, alpha=0.3)
        
        # Plot 1c: Scatter sigma vs steps
        ax = axes[1, 0]
        scatter = ax.scatter(steps, total_sigma, c=total_sigma/steps, 
                            cmap='RdYlGn_r', s=80, alpha=0.6, edgecolors='black', linewidth=1)
        
        # Perfect straight line: sigma = steps
        max_steps = steps.max()
        ax.plot([0, max_steps], [0, max_steps], 'r--', linewidth=2, label='Ideal straight line (σ=steps)')
        ax.set_xlabel('Steps (hops)')
        ax.set_ylabel('Arc length (σ)')
        ax.set_title('Arc Length vs Hop Count')
        ax.legend()
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('σ/steps ratio')
        ax.grid(True, alpha=0.3)
        
        # Plot 1d: Sigma/steps ratio
        ratio = total_sigma / steps
        ax = axes[1, 1]
        ax.hist(ratio, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax.axvline(1.0, color='red', linestyle='--', linewidth=2, label='Ideal (=1.0)')
        ax.set_xlabel('σ/steps ratio')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Path Efficiency (mean={ratio.mean():.4f}±{ratio.std():.4f})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('path_geometry_verification.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: path_geometry_verification.png")
        plt.close()
    
    def plot_correlator_hierarchy(self):
        """
        Plot 2: Compare geodesic vs detour correlators.
        Shows that straight-line paths maximize correlators.
        """
        if self.data is None:
            return
        
        # Column indices
        I_geo_raw = self.data[:, 7]
        I_det_raw = self.data[:, 9]
        I_geo_norm = self.data[:, 11]
        I_det_norm = self.data[:, 13]
        frac_beats_raw = self.data[:, 15]
        frac_beats_norm = self.data[:, 16]
        n_detours = self.data[:, 17]
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Correlator Hierarchy: Geodesic vs Detours', fontsize=14, fontweight='bold')
        
        valid = n_detours > 0

        # If we have no valid detours, show a placeholder note instead.
        if not valid.any():
            ax = fig.add_subplot(111)
            ax.axis('off')
            ax.text(0.5, 0.5,
                    'No valid one-site detours were found in this dataset.\n'
                    'Detour-based comparisons are not available.',
                    ha='center', va='center', fontsize=14)
            plt.tight_layout()
            plt.savefig('correlator_hierarchy.png', dpi=150, bbox_inches='tight')
            print("✓ Saved: correlator_hierarchy.png (no detours available)")
            plt.close()
            return

        # Plot 2a: Raw I_src scatter
        ax = axes[0, 0]
        ax.scatter(I_det_raw[valid], I_geo_raw[valid], s=100, alpha=0.6, 
                  edgecolors='black', linewidth=1, c='blue')
        
        # Diagonal: geodesic = detour
        lim = max(I_geo_raw[valid].max(), I_det_raw[valid].max())
        ax.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Geodesic = Detour')
        ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.2, color='green', 
                        label='Geodesic > Detour')
        ax.set_xlabel('Best detour I_src')
        ax.set_ylabel('Geodesic I_src')
        ax.set_title('Raw Integrated Correlator')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2b: Normalized I_src scatter
        ax = axes[0, 1]
        ax.scatter(I_det_norm[valid], I_geo_norm[valid], s=100, alpha=0.6,
                  edgecolors='black', linewidth=1, c='green')
        
        lim = max(I_geo_norm[valid].max(), I_det_norm[valid].max())
        ax.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Geodesic = Detour')
        ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.2, color='green',
                        label='Geodesic > Detour')
        ax.set_xlabel('Best detour I_src_norm')
        ax.set_ylabel('Geodesic I_src_norm')
        ax.set_title('Normalized Integrated Correlator')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2c: Fraction where geodesic beats detour
        ax = axes[1, 0]
        bins = np.linspace(0, 1, 11)
        ax.hist(frac_beats_raw[valid], bins=bins, alpha=0.7, color='blue', 
               edgecolor='black', label='frac_beats_raw')
        ax.hist(frac_beats_norm[valid], bins=bins, alpha=0.5, color='green',
               edgecolor='black', label='frac_beats_norm')
        ax.axvline(0.5, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('Fraction of configs where geodesic wins')
        ax.set_ylabel('Number of path pairs')
        ax.set_title('Geodesic Success Rate')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2d: Difference (geo - detour)
        ax = axes[1, 1]
        diff_raw = I_geo_raw[valid] - I_det_raw[valid]
        diff_norm = I_geo_norm[valid] - I_det_norm[valid]
        
        ax.hist(diff_raw, bins=20, alpha=0.7, color='blue', edgecolor='black', label='Raw')
        ax.hist(diff_norm, bins=20, alpha=0.5, color='green', edgecolor='black', label='Normalized')
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('I_geo - I_best_detour')
        ax.set_ylabel('Frequency')
        ax.set_title('Correlator Advantage of Geodesics')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('correlator_hierarchy.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: correlator_hierarchy.png")
        plt.close()
        
        # Plot 2a: Raw I_src scatter
        ax = axes[0, 0]
        ax.scatter(I_det_raw[valid], I_geo_raw[valid], s=100, alpha=0.6, 
                  edgecolors='black', linewidth=1, c='blue')
        
        # Diagonal: geodesic = detour
        lim = max(I_geo_raw[valid].max(), I_det_raw[valid].max())
        ax.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Geodesic = Detour')
        ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.2, color='green', 
                        label='Geodesic > Detour')
        ax.set_xlabel('Best detour I_src')
        ax.set_ylabel('Geodesic I_src')
        ax.set_title('Raw Integrated Correlator')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2b: Normalized I_src scatter
        ax = axes[0, 1]
        ax.scatter(I_det_norm[valid], I_geo_norm[valid], s=100, alpha=0.6,
                  edgecolors='black', linewidth=1, c='green')
        
        lim = max(I_geo_norm[valid].max(), I_det_norm[valid].max())
        ax.plot([0, lim], [0, lim], 'r--', linewidth=2, label='Geodesic = Detour')
        ax.fill_between([0, lim], [0, lim], [lim, lim], alpha=0.2, color='green',
                        label='Geodesic > Detour')
        ax.set_xlabel('Best detour I_src_norm')
        ax.set_ylabel('Geodesic I_src_norm')
        ax.set_title('Normalized Integrated Correlator')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2c: Fraction where geodesic beats detour
        ax = axes[1, 0]
        bins = np.linspace(0, 1, 11)
        ax.hist(frac_beats_raw[valid], bins=bins, alpha=0.7, color='blue', 
               edgecolor='black', label='frac_beats_raw')
        ax.hist(frac_beats_norm[valid], bins=bins, alpha=0.5, color='green',
               edgecolor='black', label='frac_beats_norm')
        ax.axvline(0.5, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('Fraction of configs where geodesic wins')
        ax.set_ylabel('Number of path pairs')
        ax.set_title('Geodesic Success Rate')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2d: Difference (geo - detour)
        ax = axes[1, 1]
        diff_raw = I_geo_raw[valid] - I_det_raw[valid]
        diff_norm = I_geo_norm[valid] - I_det_norm[valid]
        
        ax.hist(diff_raw, bins=20, alpha=0.7, color='blue', edgecolor='black', label='Raw')
        ax.hist(diff_norm, bins=20, alpha=0.5, color='green', edgecolor='black', label='Normalized')
        ax.axvline(0, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('I_geo - I_best_detour')
        ax.set_ylabel('Frequency')
        ax.set_title('Correlator Advantage of Geodesics')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('correlator_hierarchy.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: correlator_hierarchy.png")
        plt.close()
    
    def plot_correlator_vs_path_properties(self):
        """
        Plot 3: Heatmaps and scatter plots showing how correlators
        vary with path length and other properties.
        """
        if self.data is None:
            return
        
        steps = self.data[:, 6]
        I_geo_raw = self.data[:, 7]
        I_geo_norm = self.data[:, 11]
        n_detours = self.data[:, 17]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Correlators vs Path Properties', fontsize=14, fontweight='bold')
        
        # Plot 3a: Raw correlator vs steps
        ax = axes[0, 0]
        scatter = ax.scatter(steps, I_geo_raw, c=I_geo_raw, cmap='RdYlBu_r', 
                            s=100, alpha=0.6, edgecolors='black', linewidth=1)
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('I_src (raw)')
        ax.set_title('Raw Correlator vs Path Length')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('I_src')
        ax.grid(True, alpha=0.3)
        
        # Plot 3b: Normalized correlator vs steps
        ax = axes[0, 1]
        scatter = ax.scatter(steps, I_geo_norm, c=I_geo_norm, cmap='viridis',
                            s=100, alpha=0.6, edgecolors='black', linewidth=1)
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('I_src_norm (normalized)')
        ax.set_title('Normalized Correlator vs Path Length')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('I_src_norm')
        ax.grid(True, alpha=0.3)
        
        # Plot 3c: Correlator per hop vs steps
        ax = axes[1, 0]
        I_per_step = I_geo_raw / steps
        scatter = ax.scatter(steps, I_per_step, c=I_per_step, cmap='plasma',
                            s=100, alpha=0.6, edgecolors='black', linewidth=1)
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('I_src per step')
        ax.set_title('Correlator Density vs Path Length')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('I_src/steps')
        ax.grid(True, alpha=0.3)
        
        # Plot 3d: Detour count distribution by path length
        ax = axes[1, 1]
        
        # Bin by path length
        step_bins = np.linspace(steps.min(), steps.max(), 6)
        detour_means = []
        detour_stds = []
        bin_centers = []
        
        for i in range(len(step_bins)-1):
            mask = (steps >= step_bins[i]) & (steps < step_bins[i+1])
            if mask.sum() > 0:
                detour_means.append(n_detours[mask].mean())
                detour_stds.append(n_detours[mask].std())
                bin_centers.append((step_bins[i] + step_bins[i+1]) / 2)
        
        ax.errorbar(bin_centers, detour_means, yerr=detour_stds, fmt='o-', 
                   markersize=8, capsize=5, linewidth=2, color='blue')
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('Average number of valid detours')
        ax.set_title('Detour Opportunities vs Path Length')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('correlator_vs_path_properties.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: correlator_vs_path_properties.png")
        plt.close()
    
    def plot_deviation_analysis(self):
        """
        Plot 4: Analyze how correlators fall off when paths deviate from
        straight line (measured by σ/steps ratio > 1).
        """
        if self.data is None:
            return
        
        total_sigma = self.data[:, 5]
        steps = self.data[:, 6]
        I_geo_raw = self.data[:, 7]
        I_geo_norm = self.data[:, 11]
        
        # Deviation metric: how much longer is the path than ideal straight line
        deviation = (total_sigma - steps) / steps * 100  # percentage deviation
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Correlator Falloff with Path Deviation', fontsize=14, fontweight='bold')
        
        # Plot 4a: Scatter of deviation
        ax = axes[0, 0]
        scatter = ax.scatter(deviation, I_geo_raw, c=I_geo_raw, cmap='RdYlBu_r',
                            s=100, alpha=0.6, edgecolors='black', linewidth=1)
        ax.set_xlabel('Path deviation from straight line (%)')
        ax.set_ylabel('I_src (raw)')
        ax.set_title('Raw Correlator vs Path Deviation')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('I_src')
        ax.grid(True, alpha=0.3)
        
        # Plot 4b: Scatter of deviation (normalized)
        ax = axes[0, 1]
        scatter = ax.scatter(deviation, I_geo_norm, c=I_geo_norm, cmap='viridis',
                            s=100, alpha=0.6, edgecolors='black', linewidth=1)
        ax.set_xlabel('Path deviation from straight line (%)')
        ax.set_ylabel('I_src_norm (normalized)')
        ax.set_title('Normalized Correlator vs Path Deviation')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('I_src_norm')
        ax.grid(True, alpha=0.3)
        
        # Plot 4c: Histogram of deviation
        ax = axes[1, 0]
        ax.hist(deviation, bins=20, alpha=0.7, color='purple', edgecolor='black')
        ax.axvline(0, color='red', linestyle='--', linewidth=2, label='Ideal (0% deviation)')
        ax.set_xlabel('Path deviation (%)')
        ax.set_ylabel('Frequency')
        ax.set_title(f'Distribution of Path Deviations (mean={deviation.mean():.2f}%)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4d: Binned statistics
        ax = axes[1, 1]
        
        deviation_bins = np.linspace(deviation.min(), deviation.max(), 6)
        corr_means = []
        corr_stds = []
        bin_centers = []
        
        for i in range(len(deviation_bins)-1):
            mask = (deviation >= deviation_bins[i]) & (deviation < deviation_bins[i+1])
            if mask.sum() > 0:
                corr_means.append(I_geo_norm[mask].mean())
                corr_stds.append(I_geo_norm[mask].std())
                bin_centers.append((deviation_bins[i] + deviation_bins[i+1]) / 2)
        
        ax.errorbar(bin_centers, corr_means, yerr=corr_stds, fmt='o-',
                   markersize=8, capsize=5, linewidth=2, color='green')
        ax.set_xlabel('Path deviation from straight line (%)')
        ax.set_ylabel('Mean normalized correlator')
        ax.set_title('Correlator Degradation with Deviation')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('deviation_analysis.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: deviation_analysis.png")
        plt.close()
    
    def plot_summary_comparison(self):
        """
        Plot 5: Summary comparison dashboard.
        """
        if self.data is None:
            return
        
        fig = plt.figure(figsize=(16, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)
        fig.suptitle('Geodesic Path Analysis Summary Dashboard', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        # Extract data
        steps = self.data[:, 6]
        total_sigma = self.data[:, 5]
        I_geo_raw = self.data[:, 7]
        I_det_raw = self.data[:, 9]
        I_geo_norm = self.data[:, 11]
        I_det_norm = self.data[:, 13]
        frac_beats_raw = self.data[:, 15]
        n_detours = self.data[:, 17]
        valid = n_detours > 0
        
        # 1. Path length distribution
        ax = fig.add_subplot(gs[0, 0])
        ax.hist(steps, bins=15, alpha=0.7, color='steelblue', edgecolor='black')
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('Count')
        ax.set_title('Path Lengths')
        ax.grid(True, alpha=0.3)
        
        # 2. Sigma/steps ratio
        ax = fig.add_subplot(gs[0, 1])
        ratio = total_sigma / steps
        ax.hist(ratio, bins=15, alpha=0.7, color='orange', edgecolor='black')
        ax.axvline(1.0, color='red', linestyle='--', linewidth=2)
        ax.set_xlabel('σ/steps')
        ax.set_ylabel('Count')
        ax.set_title(f'Path Straightness (mean={ratio.mean():.4f})')
        ax.grid(True, alpha=0.3)
        
        # 3. Geodesic vs detour win rate
        ax = fig.add_subplot(gs[0, 2])
        if valid.any():
            win_rate = frac_beats_raw[valid].mean() * 100
            ax.bar(['Geodesic\nWins'], [win_rate], color='green', alpha=0.7, width=0.5)
            ax.bar(['Detour\nWins'], [100-win_rate], color='red', alpha=0.7, width=0.5)
            ax.set_ylabel('Percentage of configs (%)')
            ax.set_title('Geodesic Success Rate')
            ax.set_ylim([0, 100])
            for i, (label, val) in enumerate(zip(['Geodesic', 'Detour'], [win_rate, 100-win_rate])):
                ax.text(i, val/2, f'{val:.1f}%', ha='center', va='center', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
        else:
            ax.axis('off')
            ax.text(0.5, 0.5, 'No valid detours found.\nSuccess rate unavailable.',
                    ha='center', va='center', fontsize=12)
        
        # 4. Correlator scatter (raw)
        ax = fig.add_subplot(gs[1, 0])
        if valid.any():
            scatter = ax.scatter(I_det_raw[valid], I_geo_raw[valid], c=frac_beats_raw[valid],
                                cmap='RdYlGn', s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
            lim = max(I_geo_raw[valid].max(), I_det_raw[valid].max())
            ax.plot([0, lim], [0, lim], 'k--', linewidth=1, alpha=0.5)
            ax.set_xlabel('Best detour I_src')
            ax.set_ylabel('Geodesic I_src')
            ax.set_title('Raw Correlators')
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('P(geo wins)')
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.text(0.5, 0.5, 'No valid detours found.\nRaw correlator comparison unavailable.',
                    ha='center', va='center', fontsize=12)
        
        # 5. Correlator scatter (normalized)
        ax = fig.add_subplot(gs[1, 1])
        if valid.any():
            scatter = ax.scatter(I_det_norm[valid], I_geo_norm[valid], c=frac_beats_raw[valid],
                                cmap='RdYlGn', s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
            lim = max(I_geo_norm[valid].max(), I_det_norm[valid].max())
            ax.plot([0, lim], [0, lim], 'k--', linewidth=1, alpha=0.5)
            ax.set_xlabel('Best detour I_src_norm')
            ax.set_ylabel('Geodesic I_src_norm')
            ax.set_title('Normalized Correlators')
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('P(geo wins)')
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.text(0.5, 0.5, 'No valid detours found.\nNormalized comparison unavailable.',
                    ha='center', va='center', fontsize=12)
        
        # 6. Correlator advantage
        ax = fig.add_subplot(gs[1, 2])
        if valid.any():
            advantage_raw = (I_geo_raw[valid] - I_det_raw[valid]) / np.abs(I_det_raw[valid] + 1e-10) * 100
            advantage_norm = (I_geo_norm[valid] - I_det_norm[valid]) / np.abs(I_det_norm[valid] + 1e-10) * 100
            ax.hist(advantage_raw, bins=15, alpha=0.6, color='blue', label='Raw', edgecolor='black')
            ax.hist(advantage_norm, bins=15, alpha=0.6, color='green', label='Normalized', edgecolor='black')
            ax.axvline(0, color='red', linestyle='--', linewidth=2)
            ax.set_xlabel('Advantage (%)')
            ax.set_ylabel('Count')
            ax.set_title('Geodesic Advantage')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.text(0.5, 0.5, 'No valid detours found.\nAdvantage analysis unavailable.',
                    ha='center', va='center', fontsize=12)
        
        # 7. Correlator per hop vs length
        ax = fig.add_subplot(gs[2, 0])
        I_per_step = I_geo_raw / steps
        scatter = ax.scatter(steps, I_per_step, c=frac_beats_raw, cmap='RdYlGn',
                            s=80, alpha=0.6, edgecolors='black', linewidth=0.5)
        ax.set_xlabel('Path length (steps)')
        ax.set_ylabel('I_src per hop')
        ax.set_title('Correlator Density')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('P(geo wins)')
        ax.grid(True, alpha=0.3)
        
        # 8. Number of valid detours
        ax = fig.add_subplot(gs[2, 1])
        if valid.any():
            ax.scatter(steps[valid], n_detours[valid], s=80, alpha=0.6, 
                      color='purple', edgecolors='black', linewidth=0.5)
            ax.set_xlabel('Path length (steps)')
            ax.set_ylabel('Number of valid detours')
            ax.set_title('Detour Opportunities')
            ax.grid(True, alpha=0.3)
        else:
            ax.axis('off')
            ax.text(0.5, 0.5, 'No valid detours found in this dataset.',
                    ha='center', va='center', fontsize=12)
        
        # 9. Summary statistics
        ax = fig.add_subplot(gs[2, 2])
        ax.axis('off')
        if valid.any():
            detour_mean = I_det_raw[valid].mean()
            win_rate_text = f"{frac_beats_raw[valid].mean()*100:.1f}%"
        else:
            detour_mean = float('nan')
            win_rate_text = "N/A"

        summary_text = f"""
        Dataset Summary:
        
        Total paths: {len(self.data)}
        Paths with detours: {valid.sum()}
        
        Straight-line check:
        • σ/steps mean: {ratio.mean():.4f}
        • σ/steps std:  {ratio.std():.4f}
        
        Correlator heights:
        • <I_geo_raw>: {I_geo_raw.mean():.6f}
        • <I_det_raw>: {detour_mean:.6f}
        
        Success rate:
        • Raw: {win_rate_text}
        """
        ax.text(0.1, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.savefig('summary_dashboard.png', dpi=150, bbox_inches='tight')
        print("✓ Saved: summary_dashboard.png")
        plt.close()

def main():
    """Generate all visualizations."""
    viz = PathCorrelatorVisualizer()
    
    if viz.data is None:
        print("Could not load data. Make sure to run the C++ program first.")
        return
    
    print("\nGenerating visualizations...")
    print("-" * 70)
    
    viz.plot_path_geometry_verification()
    viz.plot_correlator_hierarchy()
    viz.plot_correlator_vs_path_properties()
    viz.plot_deviation_analysis()
    viz.plot_summary_comparison()
    
    print("-" * 70)
    print("\n✓ All visualizations complete!")
    print("\nGenerated plots:")
    print("  1. path_geometry_verification.png")
    print("  2. correlator_hierarchy.png")
    print("  3. correlator_vs_path_properties.png")
    print("  4. deviation_analysis.png")
    print("  5. summary_dashboard.png")

if __name__ == "__main__":
    main()
