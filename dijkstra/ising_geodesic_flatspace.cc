// ising_geodesic_flatspace.cc
//
// Ising model on flat-space lattice with geodesic correlator validation
// using Dijkstra's shortest path algorithm.
//
// OUTPUT FILE: flatspace_geodesic_correlator.dat  (one row per pair per run)
// Columns:
//   [0]  lattice_size (Nx or N for triangular)
//   [1]  n_sites
//   [2]  beta
//   [3]  src
//   [4]  dst
//   [5]  total_sigma   (geodesic arc-length / hop-count)
//   [6]  steps         (number of lattice hops)
//   [7]  <I_src_geo>        [8]  err
//   [9]  <I_src_best_det>   [10] err
//   [11] <I_src_norm_geo>   [12] err
//   [13] <I_src_norm_det>   [14] err
//   [15] frac_geo_beats_raw
//   [16] frac_geo_beats_norm
//   [17] n_detours
//
// NOTE: For flat-space lattices, Sigma(s1, s2) = 1.0 (unit distance per hop).
//       This validates Dijkstra's algorithm against the baseline of a geodesic
//       being the straight-line (shortest hop-count) path.
//
// GEOMETRY TABLE (no MC needed):
//   pair  src  dst  L_geodesic  L_waypoint  L_worst_walk  deviation  ratio_wpt  ratio_walk
// Expected: deviation <= 0.5 for all pairs; ratio_wpt > 1 for non-trivial pairs.
//
// Additional output: flatspace_geodesic_paths.dat — serialised geodesic paths.

#include <getopt.h>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshorten-64-to-32"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "statistics.h"
#pragma GCC diagnostic pop

#include "geodesic.h"
#include "ising.h"
#include "lattice.h"

// ---------------------------------------------------------------------------
// StraightLineDeviation
// ---------------------------------------------------------------------------
// Maximum perpendicular distance (in lattice units) from any path site to the
// straight line connecting src and dst, using integer (x,y) coordinates:
//   x = s % Nx,  y = s / Nx.
// Returns 0 if the path has fewer than 2 sites or src == dst.

static double StraightLineDeviation(const QfeGeodesicPath& path, int Nx) {
  if (static_cast<int>(path.sites.size()) < 2) return 0.0;
  const int sx = path.src % Nx, sy = path.src / Nx;
  const int dx = path.dst % Nx, dy = path.dst / Nx;
  const double vx = static_cast<double>(dx - sx);
  const double vy = static_cast<double>(dy - sy);
  const double len = std::sqrt(vx * vx + vy * vy);
  if (len < 1e-10) return 0.0;

  double max_dev = 0.0;
  for (int s : path.sites) {
    double px = static_cast<double>(s % Nx - sx);
    double py = static_cast<double>(s / Nx - sy);
    // |cross product| = |vx*py - vy*px|
    double dev = std::fabs(vx * py - vy * px) / len;
    if (dev > max_dev) max_dev = dev;
  }
  return max_dev;
}

// ---------------------------------------------------------------------------
// PairStats
// ---------------------------------------------------------------------------
// Accumulates per-configuration estimators for one src/dst pair.
// QfeMeasReal::Mean() gives the MC estimate of the true thermodynamic quantity.

struct PairStats {
  int src       = -1;
  int dst       = -1;
  int n_detours = 0;

  QfeMeasReal I_src_geo;               // raw src-pinned, geodesic
  QfeMeasReal I_src_best_detour;       // raw src-pinned, best one-site detour
  QfeMeasReal I_src_norm_geo;          // length-normalised, geodesic
  QfeMeasReal I_src_norm_best_detour;  // length-normalised, best detour

  // Indicator variables: 1 if geo >= best detour this step, else 0.
  // Mean = fraction of configurations where geodesic wins.
  QfeMeasReal geo_beats_raw;
  QfeMeasReal geo_beats_norm;
};

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {

  int    lattice_size = 16;       // Nx for rectangular, N for triangular
  int    lattice_type = 0;        // 0=rectangular, 1=triangular
  double beta         = 0.4;
  int    n_therm      = 2000;
  int    n_traj       = 20000;
  int    n_skip       = 20;
  int    n_wolff      = 2;
  int    n_metropolis = 4;
  int    n_geo_pairs  = 10;

  const struct option long_options[] = {
    { "lattice_size", required_argument, 0, 'L' },
    { "lattice_type", required_argument, 0, 't' },
    { "beta",         required_argument, 0, 'b' },
    { "n_therm",      required_argument, 0, 'h' },
    { "n_traj",       required_argument, 0, 'n' },
    { "n_skip",       required_argument, 0, 's' },
    { "n_wolff",      required_argument, 0, 'w' },
    { "n_metropolis", required_argument, 0, 'e' },
    { "n_geo_pairs",  required_argument, 0, 'g' },
    { 0, 0, 0, 0 }
  };
  const char* short_options = "L:t:b:h:n:s:w:e:g:";

  while (true) {
    int o = 0;
    int c = getopt_long(argc, argv, short_options, long_options, &o);
    if (c == -1) break;
    switch (c) {
      case 'L': lattice_size = atoi(optarg);      break;
      case 't': lattice_type = atoi(optarg);      break;
      case 'b': beta         = std::stod(optarg); break;
      case 'h': n_therm      = atoi(optarg);      break;
      case 'n': n_traj       = atoi(optarg);      break;
      case 's': n_skip       = atoi(optarg);      break;
      case 'w': n_wolff      = atoi(optarg);      break;
      case 'e': n_metropolis = atoi(optarg);      break;
      case 'g': n_geo_pairs  = atoi(optarg);      break;
      default: break;
    }
  }

  printf("Flat-space Ising model with Dijkstra geodesic validation\n");
  printf("n_therm:       %d\n", n_therm);
  printf("n_traj:        %d\n", n_traj);
  printf("n_skip:        %d\n", n_skip);
  printf("n_wolff:       %d\n", n_wolff);
  printf("n_metropolis:  %d\n", n_metropolis);
  printf("n_geo_pairs:   %d\n", n_geo_pairs);

  // Initialize lattice
  QfeLattice lattice;
  if (lattice_type == 0) {
    // rectangular lattice
    printf("\nInitializing rectangular lattice Nx=Ny=%d...\n", lattice_size);
    lattice.InitRect(lattice_size, lattice_size, 1.0, 1.0);
  } else {
    // triangular lattice
    printf("\nInitializing triangular lattice N=%d...\n", lattice_size);
    lattice.InitTriangle(lattice_size, 1.0, 1.0, 1.0);
  }

  printf("lattice_size:   %d\n", lattice_size);
  printf("total sites:    %d\n", lattice.n_sites);
  printf("total links:    %d\n", lattice.n_links);

  // Initialize Ising field
  QfeIsing field(&lattice, beta);
  field.HotStart();
  printf("beta:           %.4f\n", field.beta);
  printf("initial action: %.12f\n", field.Action());

  // Initialize geodesic solver
  QfeGeodesic geo(&lattice);

  // Pre-compute geodesic paths for random pairs
  const int n_sites = lattice.n_sites;
  std::vector<QfeGeodesicPath> geo_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<QfeGeodesicPath> wpt_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<QfeGeodesicPath> walk_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<PairStats>       pair_stats(static_cast<std::size_t>(n_geo_pairs));

  printf("\nPre-computing %d geodesic paths...\n", n_geo_pairs);
  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);
    int src, dst;
    do {
      src = lattice.rng.RandInt(0, n_sites - 1);
      dst = lattice.rng.RandInt(0, n_sites - 1);
    } while (src == dst);

    geo_paths[ip]  = geo.ShortestPath(src, dst);
    wpt_paths[ip]  = geo.MaxDeviationPath(src, dst);
    walk_paths[ip] = geo.GreedyWorstPath(geo_paths[ip]);

    pair_stats[ip].src = src;
    pair_stats[ip].dst = dst;

    // Count valid detours from geometry (spin-independent; fixed for this path).
    QfeCorrelatorResult tmp = geo.CompareGeodesicToDetours(geo_paths[ip], field);
    pair_stats[ip].n_detours = tmp.n_detours;

    printf("  pair %2d: src=%4d dst=%4d  steps=%3d  arc_len=%.6f  n_detours=%d\n",
           p, src, dst,
           static_cast<int>(geo_paths[ip].sites.size()) - 1,
           geo_paths[ip].total_len,
           tmp.n_detours);
  }

  // ------------------------------------------------------------------
  // GEOMETRY VERIFICATION TABLE (no MC needed)
  // ------------------------------------------------------------------
  printf("\n=== GEOMETRY VERIFICATION (no MC needed) ===\n");
  printf("%-4s %4s %4s  %10s  %10s  %10s  %9s  %9s  %9s\n",
         "pair", "src", "dst",
         "L_geodesic", "L_waypoint", "L_worstWalk",
         "deviation", "ratio_wpt", "ratio_walk");

  bool all_wpt_ok  = true;
  bool all_walk_ok = true;

  // Save geodesic paths
  FILE* path_file = fopen("flatspace_geodesic_paths.dat", "w");
  fprintf(path_file,
          "# Flat-space geodesic paths: n_pairs=%d  lattice_size=%d  type=%d\n",
          n_geo_pairs, lattice_size, lattice_type);
  fprintf(path_file, "# Format per path: header=src dst n_sites total_len; "
                     "then n_sites lines of: site_index seg_len\n");

  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);
    double L_geo  = geo_paths[ip].total_len;
    double L_wpt  = wpt_paths[ip].total_len;
    double L_walk = walk_paths[ip].total_len;
    double dev    = StraightLineDeviation(geo_paths[ip], lattice_size);
    double r_wpt  = (L_geo > 0.0) ? L_wpt  / L_geo : 0.0;
    double r_walk = (L_geo > 0.0) ? L_walk / L_geo : 0.0;

    if (L_wpt  <= L_geo) all_wpt_ok  = false;
    if (L_walk <= L_geo) all_walk_ok = false;

    printf("%4d %4d %4d  %10.4f  %10.4f  %10.4f  %9.4f  %9.4f  %9.4f\n",
           p, pair_stats[ip].src, pair_stats[ip].dst,
           L_geo, L_wpt, L_walk, dev, r_wpt, r_walk);

    SaveGeodesicPath(path_file, geo_paths[ip]);
  }
  fclose(path_file);

  printf("\nAll pairs satisfy L_waypoint  > L_geodesic: %s\n",
         all_wpt_ok  ? "YES" : "NO");
  printf("All pairs satisfy L_worstWalk > L_geodesic: %s\n",
         all_walk_ok ? "YES" : "NO");
  printf("Geodesic paths written to flatspace_geodesic_paths.dat\n");

  // Standard MC observables
  std::vector<double> spin_meas;
  std::vector<double> action_meas;
  QfeMeasReal cluster_size;
  QfeMeasReal accept_metropolis;

  printf("\nStarting MC run (%d + %d steps)...\n", n_therm, n_traj);
  for (int n = 0; n < (n_traj + n_therm); n++) {

    int cluster_size_sum = 0;
    for (int j = 0; j < n_wolff; j++)
      cluster_size_sum += field.WolffUpdate();

    double metropolis_sum = 0.0;
    for (int j = 0; j < n_metropolis; j++)
      metropolis_sum += field.Metropolis();

    cluster_size.Measure(
        static_cast<double>(cluster_size_sum) / static_cast<double>(lattice.n_sites));
    accept_metropolis.Measure(metropolis_sum);

    if (n % n_skip || n < n_therm) continue;

    // Standard observables
    double spin_sum = 0.0;
    for (int s = 0; s < lattice.n_sites; s++)
      spin_sum += field.spin[static_cast<std::size_t>(s)]
                * lattice.sites[static_cast<std::size_t>(s)].wt;
    spin_meas.push_back(spin_sum / static_cast<double>(lattice.n_sites));
    action_meas.push_back(field.Action());

    // Geodesic correlator measurement.
    for (int p = 0; p < n_geo_pairs; p++) {
      const std::size_t ip = static_cast<std::size_t>(p);
      QfeCorrelatorResult res =
          geo.CompareGeodesicToDetours(geo_paths[ip], field);

      pair_stats[ip].I_src_geo.Measure(res.geo_I_src);
      pair_stats[ip].I_src_norm_geo.Measure(res.geo_I_src_norm);

      // When no detours exist, record the geodesic value to keep the
      // accumulator populated without biasing the comparison.
      double best_raw  = (res.n_detours > 0)
                         ? res.best_detour_I_src      : res.geo_I_src;
      double best_norm = (res.n_detours > 0)
                         ? res.best_detour_I_src_norm : res.geo_I_src_norm;
      pair_stats[ip].I_src_best_detour.Measure(best_raw);
      pair_stats[ip].I_src_norm_best_detour.Measure(best_norm);

      pair_stats[ip].geo_beats_raw.Measure(
          res.GeodesicBeatsDetoursRaw()  ? 1.0 : 0.0);
      pair_stats[ip].geo_beats_norm.Measure(
          res.GeodesicBeatsDetoursNorm() ? 1.0 : 0.0);
    }

    if ((n - n_therm) % (n_skip * 100) == 0 && n >= n_therm)
      printf("%06d  S=%.6f  acc=%.4f  clust=%.4f\n",
             n, action_meas.back(),
             accept_metropolis.last, cluster_size.last);
  }

  // Standard MC summary
  printf("\nMC Summary:\n");
  printf("cluster_size/V:    %.4f\n", cluster_size.Mean());
  printf("accept_metropolis: %.4f\n",   accept_metropolis.Mean());

  const int n_meas = static_cast<int>(spin_meas.size());
  std::vector<double> mag_abs(static_cast<std::size_t>(n_meas));
  std::vector<double> mag2(static_cast<std::size_t>(n_meas));
  std::vector<double> mag4(static_cast<std::size_t>(n_meas));
  for (int i = 0; i < n_meas; i++) {
    double m  = spin_meas[static_cast<std::size_t>(i)];
    double m2 = m * m;
    mag_abs[static_cast<std::size_t>(i)] = fabs(m);
    mag2[static_cast<std::size_t>(i)]    = m2;
    mag4[static_cast<std::size_t>(i)]    = m2 * m2;
  }

  printf("m:   %+.6e (%.6e)  tau=%.2f\n",
         Mean(spin_meas), JackknifeMean(spin_meas), AutocorrTime(spin_meas));
  printf("m^2: %.6e (%.6e)  tau=%.2f\n",
         Mean(mag2), JackknifeMean(mag2), AutocorrTime(mag2));
  printf("U4:  %.6e (%.6e)\n",
         U4(mag2, mag4), JackknifeU4(mag2, mag4));

  // Geodesic correlator summary
  printf("\n===== GEODESIC CORRELATOR SUMMARY =====\n");
  printf("Observable: I_src = integral_gamma G(src,x) dl(x)  [src-pinned]\n");
  printf("Estimator per config: spin[src]*spin[x_k] (single-config)\n");
  printf("MC mean converges to true integrated two-point function.\n");
  printf("Expected result: GEODESIC = STRAIGHT LINE (shortest path)\n");
  printf("Detour family: valid one-site lattice swaps only.\n\n");

  double grand_geo_raw  = 0.0, grand_det_raw  = 0.0;
  double grand_geo_norm = 0.0, grand_det_norm = 0.0;
  double grand_beats_raw = 0.0, grand_beats_norm = 0.0;
  int    grand_n = 0;

  FILE* geo_file = fopen("flatspace_geodesic_correlator.dat", "a");

  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);

    double I_geo_raw   = pair_stats[ip].I_src_geo.Mean();
    double I_det_raw   = pair_stats[ip].I_src_best_detour.Mean();
    double I_geo_norm  = pair_stats[ip].I_src_norm_geo.Mean();
    double I_det_norm  = pair_stats[ip].I_src_norm_best_detour.Mean();
    double f_raw       = pair_stats[ip].geo_beats_raw.Mean();
    double f_norm      = pair_stats[ip].geo_beats_norm.Mean();
    double arc_len     = geo_paths[ip].total_len;
    int    steps       = static_cast<int>(geo_paths[ip].sites.size()) - 1;

    printf("pair %2d  src=%4d dst=%4d  arc_len=%.5f  steps=%3d  n_detours=%d\n",
           p, pair_stats[ip].src, pair_stats[ip].dst,
           arc_len, steps, pair_stats[ip].n_detours);
    printf("  <I_src>:      geo=%+.8f  best_detour=%+.8f  delta=%+.3e\n",
           I_geo_raw, I_det_raw, I_geo_raw - I_det_raw);
    printf("  <I_src_norm>: geo=%+.8f  best_detour=%+.8f  delta=%+.3e\n",
           I_geo_norm, I_det_norm, I_geo_norm - I_det_norm);
    printf("  frac_geo_beats_raw=%.4f  frac_geo_beats_norm=%.4f\n",
           f_raw, f_norm);
    if (pair_stats[ip].n_detours == 0) {
      printf("  (no valid one-site detours; comparison not meaningful)\n");
    } else {
      printf("  -> raw:  %s\n",
             I_geo_raw >= I_det_raw
               ? "geodesic (straight) beats all tested one-site detours on average"
               : "a tested one-site detour exceeds the geodesic on average");
      printf("  -> norm: %s\n",
             I_geo_norm >= I_det_norm
               ? "geodesic (straight) beats all tested one-site detours on average"
               : "a tested one-site detour exceeds the geodesic on average");
    }

    grand_geo_raw   += I_geo_raw;
    grand_det_raw   += I_det_raw;
    grand_geo_norm  += I_geo_norm;
    grand_det_norm  += I_det_norm;
    grand_beats_raw  += f_raw;
    grand_beats_norm += f_norm;
    grand_n++;

    fprintf(geo_file, "%d %d %.6f", lattice_size, lattice.n_sites, beta);
    fprintf(geo_file, " %d %d %.8f %d",
            pair_stats[ip].src, pair_stats[ip].dst, arc_len, steps);
    fprintf(geo_file, " %.10e %.10e",
            I_geo_raw,  pair_stats[ip].I_src_geo.Error());
    fprintf(geo_file, " %.10e %.10e",
            I_det_raw,  pair_stats[ip].I_src_best_detour.Error());
    fprintf(geo_file, " %.10e %.10e",
            I_geo_norm, pair_stats[ip].I_src_norm_geo.Error());
    fprintf(geo_file, " %.10e %.10e",
            I_det_norm, pair_stats[ip].I_src_norm_best_detour.Error());
    fprintf(geo_file, " %.6f %.6f %d",
            f_raw, f_norm, pair_stats[ip].n_detours);
    fprintf(geo_file, "\n");
  }
  fclose(geo_file);

  if (grand_n > 0) {
    const double gn = static_cast<double>(grand_n);
    printf("\nGrand average over %d pairs:\n", grand_n);
    printf("  <I_src>   geo=%.8f  best_detour=%.8f  delta=%+.3e\n",
           grand_geo_raw / gn, grand_det_raw / gn,
           (grand_geo_raw - grand_det_raw) / gn);
    printf("  <I_norm>  geo=%.8f  best_detour=%.8f  delta=%+.3e\n",
           grand_geo_norm / gn, grand_det_norm / gn,
           (grand_geo_norm - grand_det_norm) / gn);
    printf("  frac_geo_beats_raw=%.4f  frac_geo_beats_norm=%.4f\n",
           grand_beats_raw / gn, grand_beats_norm / gn);
  }

  printf("\nResults written to flatspace_geodesic_correlator.dat\n");
  return 0;
}
