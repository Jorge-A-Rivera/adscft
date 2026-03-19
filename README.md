# adscft

Numerical studies of the AdS/CFT correspondence using lattice field theory, focusing on Ising model simulations on flat-space and hyperbolic (AdS2) lattices.

## Structure

```
adscft/
├── dijkstra/    — Dijkstra geodesic path finder + Ising correlator validation
└── Evan/        — AdS2/AdS3 lattice code (original reference implementation)
```

---

## `dijkstra/`

Implements Dijkstra's algorithm to find geodesic paths on lattices, then uses those paths to compute integrated two-point correlators of the Ising model. The key physics question: does the geodesic path (shortest path) maximise the integrated correlator compared to longer, deviated paths?

### Files

| File | Description |
|------|-------------|
| `lattice.h` | Base lattice class (`QfeLattice`) with virtual `Sigma()` metric |
| `ising.h` | Ising model with Wolff cluster + Metropolis updates |
| `geodesic.h` | Dijkstra path finder, path observables, deviation path generators, serialisation |
| `ads2.h` | AdS2 (Poincaré disk) lattice with hyperbolic `Sigma()` |
| `rng.h` / `statistics.h` | RNG and jackknife/autocorrelation statistics |
| `ising_geodesic_flatspace.cc` | Flat-space Ising MC + geometric verification |
| `ising_geodesic_ads2.cc` | AdS2 Ising MC + geometric verification |
| `Makefile` | Builds both executables |

### Building

```bash
cd dijkstra
make
```

Requires a C++17 compiler (tested with `g++`).

### Running

**Flat-space (rectangular lattice):**
```bash
./ising_geodesic_flatspace --lattice_size 16 --beta 0.4 --n_traj 20000 --n_geo_pairs 10
```

**AdS2 (Poincaré disk):**
```bash
./ising_geodesic_ads2 --n_layers 4 --q 8 --beta 0.116 --n_traj 20000 --n_geo_pairs 10
```

### Geometric verification

Before running any MC, both programs print a geometry table that verifies Dijkstra is finding true geodesics — no statistics needed:

```
=== GEOMETRY VERIFICATION (no MC needed) ===
pair  src  dst  L_geodesic  L_waypoint  L_worstWalk  ratio_wpt  ratio_walk
   0  150  106    9.171426   21.399993  912.556839     2.3333    99.5000
...
All pairs satisfy L_waypoint  > L_geodesic: YES
All pairs satisfy L_worstWalk > L_geodesic: YES
```

Two anti-geodesic path families are compared against the Dijkstra result:

- **MaxDeviationPath** — routes src→dst via the waypoint `w` that maximises `Sigma(src,w) + Sigma(w,dst)`. Guaranteed longer by the triangle inequality; the ratio is large for strongly off-path waypoints.
- **GreedyWorstPath** — at each step picks the neighbor farthest from `dst` (excluding the geodesic's recommended next node), falling back to Dijkstra to guarantee arrival. On the hyperbolic AdS2 lattice, ratios of 90–226× are typical.

### Output files

| File | Contents |
|------|----------|
| `flatspace_geodesic_correlator.dat` | MC correlator results, one row per pair per run |
| `ads2_geodesic_correlator.dat` | Same for AdS2 |
| `flatspace_geodesic_paths.dat` | Serialised geodesic paths (ASCII, readable in Python) |
| `ads2_geodesic_paths.dat` | Same for AdS2 |

Path file format: one header line `src dst n_sites total_len`, then `n_sites` lines of `site_index seg_len`.

---

## `Evan/`

Original reference implementation by Evan. Contains:

- `ads2.h` / `ads3.h` — AdS2 and AdS3 lattice construction
- `ising_ads2.cc` / `ising_geodesic.cc` — Ising model on AdS2 with geodesic correlators
- `ising_ads3_crit.cc` / `phi4_ads3_crit.cc` — Critical point studies on AdS3
- Various Python scripts for plotting and analysis

---

## Physics background

The lattice is a discretisation of the Poincaré disk for AdS2, built following [Brower et al., Phys. Rev. D 103, 094507 (2021)](https://arxiv.org/abs/1912.07606). The geodesic distance between two sites at complex coordinates `z1`, `z2` on the disk is:

```
Sigma(z1, z2) = log((|1 - z1* z2| + |z1 - z2|) / (|1 - z1* z2| - |z1 - z2|))
```

The flat-space limit uses `Sigma = 1` per hop (unit weights), reducing geodesics to shortest lattice paths.
