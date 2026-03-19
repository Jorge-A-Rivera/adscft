#!/usr/bin/env python3
"""
analyze_geodesic_paths.py

Analyze and visualize geodesic paths from the Dijkstra algorithm output.
Verifies that straight-line paths in flat space maximize integrated correlators.

Outputs:
  - Statistics on geodesic properties
  - Visualization of path geometry
  - Correlator distribution analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from pathlib import Path
import sys

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 10)

class GeodesicAnalyzer:
    """Analyzes geodesic paths and correlators from MC output."""
    
    def __init__(self, data_file="flatspace_geodesic_correlator.dat"):
        """Load geodesic correlator data."""
        self.data_file = data_file
        self.data = None
        self.load_data()
    
    def load_data(self):
        """Load data from output file."""
        if not Path(self.data_file).exists():
            print(f"Error: {self.data_file} not found")
            print("Run ising_geodesic_flatspace first to generate data.")
            return False
        
        try:
            # File format: [0] lattice_size, [1] n_sites, [2] beta, [3] src, [4] dst,
            #              [5] total_sigma, [6] steps, [7] I_geo, [8] err_geo, ...
            self.data = np.genfromtxt(self.data_file)
            if self.data.ndim == 1:
                self.data = self.data.reshape(1, -1)
            print(f"Loaded {len(self.data)} path pairs from {self.data_file}")
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def analyze_straight_line_property(self):
        """
        Verify that straight-line paths are detected.
        For a flat rectangular lattice:
          - Euclidean distance = steps (no detours)
          - In straight line, minimum steps = |Δx| + |Δy| (Manhattan distance)
          - Optimal path should have no "extra" length
        """
        if self.data is None:
            return False
        
        # Extract relevant columns
        total_sigma = self.data[:, 5]
        steps = self.data[:, 6]
        
        # For flat space with unit weighting, total_sigma should equal steps
        sigma_to_steps = total_sigma / steps
        
        print("\n" + "="*70)
        print("STRAIGHT-LINE PATH VERIFICATION")
        print("="*70)
        print(f"Total paths analyzed: {len(self.data)}")
        print(f"\nPath length statistics:")
        print(f"  steps (hop count):              {steps.mean():.2f} ± {steps.std():.2f}")
        print(f"  total_sigma (arc length):       {total_sigma.mean():.2f} ± {total_sigma.std():.2f}")
        print(f"  sigma/steps ratio:              {sigma_to_steps.mean():.4f} ± {sigma_to_steps.std():.4f}")
        
        if np.allclose(sigma_to_steps, 1.0, atol=0.01):
            print(f"\n  ✓ PASS: Paths are straight lines (sigma ≈ steps)")
        else:
            print(f"\n  ✗ FAIL: Paths deviate from straight lines")
        
        return sigma_to_steps
    
    def analyze_correlator_hierarchy(self):
        """
        Verify that geodesics beat detours.
        Compare I_src (raw) and I_src_norm (normalized) between geodesics and detours.
        """
        if self.data is None:
            return False
        
        # Column indices
        I_geo_raw = self.data[:, 7]
        I_det_raw = self.data[:, 9]
        I_geo_norm = self.data[:, 11]
        I_det_norm = self.data[:, 13]
        frac_beats_raw = self.data[:, 15]
        frac_beats_norm = self.data[:, 16]
        n_detours = self.data[:, 17]
        
        print("\n" + "="*70)
        print("CORRELATOR HIERARCHY VERIFICATION")
        print("="*70)
        
        # Filter for paths with valid detours
        valid = n_detours > 0
        print(f"Paths with valid one-site detours: {valid.sum()}/{len(self.data)}")
        
        if valid.sum() > 0:
            print(f"\nRaw I_src (geodesic vs best detour):")
            print(f"  Geodesic:      {I_geo_raw[valid].mean():.8f} ± {I_geo_raw[valid].std():.8f}")
            print(f"  Best detour:   {I_det_raw[valid].mean():.8f} ± {I_det_raw[valid].std():.8f}")
            print(f"  Geodesic wins: {frac_beats_raw[valid].mean()*100:.1f}% of configurations")
            
            print(f"\nNormalized I_src (geodesic vs best detour):")
            print(f"  Geodesic:      {I_geo_norm[valid].mean():.8f} ± {I_geo_norm[valid].std():.8f}")
            print(f"  Best detour:   {I_det_norm[valid].mean():.8f} ± {I_det_norm[valid].std():.8f}")
            print(f"  Geodesic wins: {frac_beats_norm[valid].mean()*100:.1f}% of configurations")
            
            # Statistical test
            geo_beats_frac = (frac_beats_raw[valid] > 0.5).sum() / valid.sum()
            print(f"\nPath-level results (frac_beats_raw > 0.5): {geo_beats_frac*100:.1f}%")
            if geo_beats_frac > 0.8:
                print("  ✓ PASS: Geodesics consistently beat detours")
            else:
                print("  ✗ FAIL: Detours occasionally beat geodesics")
    
    def analyze_correlator_magnitude(self):
        """
        Analyze how correlator magnitude varies with path properties.
        """
        if self.data is None:
            return False
        
        steps = self.data[:, 6]
        I_geo_raw = self.data[:, 7]
        I_geo_norm = self.data[:, 11]
        
        print("\n" + "="*70)
        print("CORRELATOR MAGNITUDE ANALYSIS")
        print("="*70)
        
        # Correlator per step
        I_per_step = I_geo_raw / steps
        
        print(f"Raw I_src:              {I_geo_raw.mean():.8f} ± {I_geo_raw.std():.8f}")
        print(f"Normalized I_src:       {I_geo_norm.mean():.8f} ± {I_geo_norm.std():.8f}")
        print(f"I_src per step:         {I_per_step.mean():.8f} ± {I_per_step.std():.8f}")
        
        return {
            'I_geo_raw': I_geo_raw,
            'I_geo_norm': I_geo_norm,
            'I_per_step': I_per_step,
            'steps': steps
        }

def main():
    analyzer = GeodesicAnalyzer()
    
    if analyzer.data is None:
        print("Failed to load data. Exiting.")
        return
    
    # Run analyses
    sigma_ratio = analyzer.analyze_straight_line_property()
    analyzer.analyze_correlator_hierarchy()
    corr_data = analyzer.analyze_correlator_magnitude()
    
    print("\n" + "="*70)
    print("Analysis complete. Run visualization scripts for plots.")
    print("="*70)

if __name__ == "__main__":
    main()
