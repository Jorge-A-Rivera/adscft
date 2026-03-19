#!/usr/bin/env python3
"""
README: Geodesic Path Verification and Visualization

This directory contains tools to verify that Dijkstra's shortest path algorithm
correctly identifies straight-line (shortest hop-count) paths in flat-space
lattices and that integrated correlators are maximized along these paths.

================================================================================
VERIFICATION STRATEGY
================================================================================

We use four complementary approaches to verify correct straight-line detection:

1. GEOMETRIC VERIFICATION
   - Check that σ/steps ratio ≈ 1.0 for all paths
   - In flat space with unit link weights, arc length should equal hop count
   - Perfect straight lines: σ = steps exactly
   
2. CORRELATOR HIERARCHY VERIFICATION
   - Compare integrated correlators between geodesic and one-site detours
   - Metric 1: Raw I_src (sum of correlator × arc-length)
   - Metric 2: Normalized I_src_norm = I_src / total_length
   - Geodesics should beat detours most of the time
   
3. CORRELATOR FALLOFF ANALYSIS
   - Measure how correlators degrade as paths deviate from straight line
   - Path deviation = (σ - steps) / steps × 100%
   - Expected: correlators decrease monotonically with deviation
   
4. DETOUR OPPORTUNITY ANALYSIS
   - Count valid one-site detours for each path
   - More detours = harder test (more ways to beat geodesic)
   - Analyze whether geodesic still wins even with many competitors

================================================================================
QUICK START
================================================================================

1. Compile and run the C++ program:
   
   cd /Users/jorgerivera/adscft/dijkstra
   g++ -std=c++17 -O3 -o ising_geodesic_flatspace ising_geodesic_flatspace.cc
   ./ising_geodesic_flatspace --lattice_size 16 --n_traj 5000 --n_geo_pairs 20

2. Run analysis script to print statistics:
   
   python3 analyze_geodesic_paths.py

3. Generate visualizations:
   
   python3 visualize_path_correlators.py
   python3 heatmap_path_correlators.py

4. View generated PNG files in any image viewer.

================================================================================
OUTPUT FILES
================================================================================

Data Output:
  flatspace_geodesic_correlator.dat
    One row per path pair, tab-separated columns:
    [0]  lattice_size    Lattice dimension
    [1]  n_sites         Total number of sites
    [2]  beta            Coupling strength
    [3]  src             Source site index
    [4]  dst             Destination site index
    [5]  total_sigma     Arc length (sum of link weights on path)
    [6]  steps           Number of hops (path length)
    [7]  I_geo_raw       Mean raw correlator (geodesic)
    [8]  err_geo_raw     Error in I_geo_raw
    [9]  I_det_raw       Mean raw correlator (best detour)
    [10] err_det_raw     Error in I_det_raw
    [11] I_geo_norm      Normalized correlator (geodesic)
    [12] err_geo_norm    Error in I_geo_norm
    [13] I_det_norm      Normalized correlator (best detour)
    [14] err_det_norm    Error in I_det_norm
    [15] frac_geo_beats  Fraction of configs where geodesic wins (raw)
    [16] frac_geo_norm   Fraction of configs where geodesic wins (normalized)
    [17] n_detours       Number of valid one-site detours

Visualization Outputs:

FROM visualize_path_correlators.py:
  1. path_geometry_verification.png
     4-panel plot showing:
     - Distribution of path lengths (steps)
     - Distribution of arc lengths (σ)
     - σ vs steps scatter (should lie on diagonal)
     - σ/steps ratio histogram (should peak at 1.0)
     
  2. correlator_hierarchy.png
     4-panel plot showing:
     - I_src scatter: geodesic vs detour (raw)
     - I_src_norm scatter: geodesic vs detour (normalized)
     - Histogram of success rate (% where geodesic wins)
     - Distribution of advantage (I_geo - I_det)
     
  3. correlator_vs_path_properties.png
     4-panel plot showing:
     - Raw correlator vs path length
     - Normalized correlator vs path length
     - Correlator per hop vs path length
     - Detour count distribution
     
  4. deviation_analysis.png
     4-panel plot showing how correlators fall off with deviation:
     - Raw correlator vs path deviation (%)
     - Normalized correlator vs path deviation (%)
     - Histogram of path deviations
     - Binned correlator degradation
     
  5. summary_dashboard.png
     9-panel comprehensive summary dashboard

FROM heatmap_path_correlators.py:
  1. heatmap_correlator_vs_properties.png
     2D heatmap: correlator strength as function of
     (path length, path deviation)
     
  2. heatmap_success_rate.png
     2D heatmap: geodesic win fraction as function of
     (path length, path deviation)
     
  3. heatmap_detour_count.png
     2D heatmap: number of valid detours as function of
     (path length, path deviation)
     
  4. heatmap_raw_vs_normalized.png
     Comparison of raw vs normalized correlator distributions
     
  5. correlator_by_distance.png
     4-panel plot showing correlator properties binned by distance

================================================================================
INTERPRETATION GUIDE
================================================================================

STRAIGHT-LINE VERIFICATION:
  ✓ PASS:  σ/steps mean ≈ 1.0000 with std < 0.01
  ✗ FAIL:  σ/steps > 1.05 or highly variable

CORRELATOR HIERARCHY:
  ✓ PASS:  Geodesics win > 80% of the time
  ✗ FAIL:  Geodesics win < 50% of the time (suggests paths aren't optimal)

PATH DEVIATION:
  ✓ PASS:  Most paths have deviation ≈ 0%
  ✗ FAIL:  Many paths with deviation > 5% (suggests non-straight paths)

CORRELATOR FALLOFF:
  ✓ PASS:  Normalized correlator decreases monotonically with deviation
  ✗ FAIL:  Correlator increases with deviation (suggests noise or wrong metric)

================================================================================
PHYSICAL INTERPRETATION
================================================================================

In flat space with unit link weights:

1. STRAIGHT LINES MAXIMIZE CORRELATORS
   The integrated two-point function
     I_src = ∫_γ <s_src s_x> dl(x)
   is maximized along straight-line paths from src to dst.
   
   Intuition: The correlator <s_src s_x> decays with distance from src.
   By taking the shortest path, we minimize total distance traveled,
   maximizing the integral.

2. DETOURS ARE ALWAYS LONGER
   Any detour that avoids direct neighbors increases path length,
   reducing the integral. Valid one-site detours check this:
   they replace one site with an adjacent site (same connectivity),
   creating an alternative path.

3. NORMALIZED CORRELATOR REMOVES LENGTH BIAS
   By dividing I_src by path length, we account for the fact that
   longer paths automatically accumulate more sites. The normalized
   version I_src_norm shows that straight lines are still preferred
   even when accounting for path length.

================================================================================
EXPECTED RESULTS
================================================================================

For a 16×16 rectangular lattice with β ≈ 0.4-0.5 (weak coupling):

  Path lengths:     20-30 hops (typical)
  σ/steps ratio:    1.0000 ± 0.0001 (nearly perfect straight lines)
  
  Raw I_src (geo):  ~0.5 to 2.0 (depends on spins)
  Geo success:      85-95% of configurations
  
  Path deviations:  Mostly <1%, max ~5%
  Correlator loss:  Negligible for <1% deviation, ~10% for 5% deviation

================================================================================
ADVANCED USAGE
================================================================================

Custom Analysis:

Python code to load and analyze the data:

```python
import numpy as np

# Load data
data = np.genfromtxt('flatspace_geodesic_correlator.dat')

# Extract columns
steps = data[:, 6]
total_sigma = data[:, 5]
I_geo = data[:, 7]
I_det = data[:, 9]
frac_beats = data[:, 15]

# Check straight-line property
sigma_ratio = total_sigma / steps
print(f"σ/steps: {sigma_ratio.mean():.6f} ± {sigma_ratio.std():.6f}")

# Check correlator hierarchy
valid = data[:, 17] > 0  # paths with detours
print(f"Geodesic wins: {frac_beats[valid].mean()*100:.1f}%")
```

Parameter sweep to find phase boundary or optimal settings.

================================================================================
TROUBLESHOOTING
================================================================================

Q: σ/steps >> 1.0 (paths are very bendy)
A: Check that the metric Sigma() in lattice is returning correct distances.
   For flat space, should be 1.0 for all neighboring pairs.

Q: Geodesics lose to detours frequently
A: Check that detours are being enumerated correctly in
   CompareGeodesicToDetours(). Verify MakeDetourPath() validity checks.

Q: Very few valid detours
A: This is normal for a sparse lattice or long paths. One-site detours
   require the replacement site to be a common neighbor of path[i-1]
   and path[i+1], which is restrictive.

Q: Correlators very small or zero
A: Check Ising model initialization (HotStart/ColdStart) and that
   spins are properly updated by WolffUpdate and Metropolis.

================================================================================
"""

print(__doc__)
