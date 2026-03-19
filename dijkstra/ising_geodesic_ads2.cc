// ising_geodesic_ads2.cc
//
// Ising model on the AdS2 (Poincaré disk) lattice with:
//   (1) Pure-geometry verification that Dijkstra finds true geodesics, using
//       MaxDeviationPath (waypoint) and GreedyWorstPath (random walk).
//   (2) MC-averaged src-pinned correlator integrated along geodesic vs detour.
//
// GEOMETRY TABLE (no MC needed):
//   pair  src  dst  L_geodesic  L_waypoint  L_worst_walk  ratio_wpt  ratio_walk
// Expected: ratio_wpt >> 1, ratio_walk > 1 for every pair.
//
// OUTPUT FILES:
//   ads2_geodesic_correlator.dat  — one row per pair per run (MC correlators)
//   ads2_geodesic_paths.dat       — serialised geodesic paths (all pairs)
//
// Columns of ads2_geodesic_correlator.dat:
//   [0]  n_layers
//   [1]  n_sites
//   [2]  beta
//   [3]  src
//   [4]  dst
//   [5]  total_sigma   (geodesic arc-length)
//   [6]  steps         (number of lattice hops)
//   [7]  <I_src_geo>        [8]  err
//   [9]  <I_src_best_det>   [10] err
//   [11] <I_src_norm_geo>   [12] err
//   [13] <I_src_norm_det>   [14] err
//   [15] frac_geo_beats_raw
//   [16] frac_geo_beats_norm
//   [17] n_detours

#include <getopt.h>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshorten-64-to-32"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "ads2.h"
#include "statistics.h"
#pragma GCC diagnostic pop

#include "geodesic.h"

// ---------------------------------------------------------------------------
// PairStats
// ---------------------------------------------------------------------------

struct PairStats {
  int src       = -1;
  int dst       = -1;
  int n_detours = 0;

  QfeMeasReal I_src_geo;
  QfeMeasReal I_src_best_detour;
  QfeMeasReal I_src_norm_geo;
  QfeMeasReal I_src_norm_best_detour;

  QfeMeasReal geo_beats_raw;
  QfeMeasReal geo_beats_norm;
};

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {

  int    n_layers     = 3;
  int    q            = 8;
  double beta         = 0.116;
  int    n_therm      = 2000;
  int    n_traj       = 20000;
  int    n_skip       = 20;
  int    n_wolff      = 2;
  int    n_metropolis = 4;
  int    n_geo_pairs  = 10;

  const struct option long_options[] = {
    { "n_layers",     required_argument, 0, 'N' },
    { "q",            required_argument, 0, 'q' },
    { "beta",         required_argument, 0, 'b' },
    { "n_therm",      required_argument, 0, 'h' },
    { "n_traj",       required_argument, 0, 't' },
    { "n_skip",       required_argument, 0, 's' },
    { "n_wolff",      required_argument, 0, 'w' },
    { "n_metropolis", required_argument, 0, 'e' },
    { "n_geo_pairs",  required_argument, 0, 'g' },
    { 0, 0, 0, 0 }
  };
  const char* short_options = "N:q:b:h:t:s:w:e:g:";

  while (true) {
    int o = 0;
    int c = getopt_long(argc, argv, short_options, long_options, &o);
    if (c == -1) break;
    switch (c) {
      case 'N': n_layers     = atoi(optarg);      break;
      case 'q': q            = atoi(optarg);      break;
      case 'b': beta         = std::stod(optarg); break;
      case 'h': n_therm      = atoi(optarg);      break;
      case 't': n_traj       = atoi(optarg);      break;
      case 's': n_skip       = atoi(optarg);      break;
      case 'w': n_wolff      = atoi(optarg);      break;
      case 'e': n_metropolis = atoi(optarg);      break;
      case 'g': n_geo_pairs  = atoi(optarg);      break;
      default: break;
    }
  }

  printf("AdS2 Ising model with Dijkstra geodesic verification\n");
  printf("n_therm:      %d\n", n_therm);
  printf("n_traj:       %d\n", n_traj);
  printf("n_skip:       %d\n", n_skip);
  printf("n_wolff:      %d\n", n_wolff);
  printf("n_metropolis: %d\n", n_metropolis);
  printf("n_geo_pairs:  %d\n", n_geo_pairs);

  QfeLatticeAdS2 lattice(n_layers, q);
  printf("\nn_layers:       %d\n", lattice.n_layers);
  printf("q:              %d\n", lattice.q);
  printf("total sites:    %d\n", lattice.n_sites);
  printf("bulk sites:     %d\n", lattice.n_bulk);
  printf("boundary sites: %d\n", lattice.n_boundary);

  QfeIsing field(&lattice, beta);
  field.HotStart();
  printf("beta:           %.4f\n", field.beta);
  printf("initial action: %.12f\n", field.Action());

  QfeGeodesic geo(&lattice);

  // Pre-compute geodesic paths (bulk sites only: boundary lives at rho->inf).
  const int n_bulk = static_cast<int>(lattice.bulk_sites.size());
  std::vector<QfeGeodesicPath> geo_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<QfeGeodesicPath> wpt_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<QfeGeodesicPath> walk_paths(static_cast<std::size_t>(n_geo_pairs));
  std::vector<PairStats>       pair_stats(static_cast<std::size_t>(n_geo_pairs));

  printf("\nPre-computing %d geodesic paths...\n", n_geo_pairs);
  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);
    int src, dst;
    do {
      src = lattice.bulk_sites[static_cast<std::size_t>(
              lattice.rng.RandInt(0, n_bulk - 1))];
      dst = lattice.bulk_sites[static_cast<std::size_t>(
              lattice.rng.RandInt(0, n_bulk - 1))];
    } while (src == dst);

    geo_paths[ip]  = geo.ShortestPath(src, dst);
    wpt_paths[ip]  = geo.MaxDeviationPath(src, dst);
    walk_paths[ip] = geo.GreedyWorstPath(geo_paths[ip]);

    pair_stats[ip].src = src;
    pair_stats[ip].dst = dst;

    QfeCorrelatorResult tmp = geo.CompareGeodesicToDetours(geo_paths[ip], field);
    pair_stats[ip].n_detours = tmp.n_detours;

    printf("  pair %2d: src=%4d dst=%4d  steps=%3d  sigma=%.6f  n_detours=%d\n",
           p, src, dst,
           static_cast<int>(geo_paths[ip].sites.size()) - 1,
           geo_paths[ip].total_len,
           tmp.n_detours);
  }

  // ------------------------------------------------------------------
  // GEOMETRY VERIFICATION TABLE (pure geometry, no MC)
  // ------------------------------------------------------------------
  printf("\n=== GEOMETRY VERIFICATION (no MC needed) ===\n");
  printf("%-4s %4s %4s  %10s  %10s  %10s  %9s  %9s\n",
         "pair", "src", "dst",
         "L_geodesic", "L_waypoint", "L_worstWalk",
         "ratio_wpt", "ratio_walk");

  bool all_wpt_ok  = true;
  bool all_walk_ok = true;

  // Save geodesic paths to file
  FILE* path_file = fopen("ads2_geodesic_paths.dat", "w");
  fprintf(path_file, "# AdS2 geodesic paths: n_pairs=%d  n_layers=%d  q=%d\n",
          n_geo_pairs, n_layers, q);
  fprintf(path_file, "# Format per path: header=src dst n_sites total_len; "
                     "then n_sites lines of: site_index seg_len\n");

  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);
    double L_geo  = geo_paths[ip].total_len;
    double L_wpt  = wpt_paths[ip].total_len;
    double L_walk = walk_paths[ip].total_len;
    double r_wpt  = (L_geo > 0.0) ? L_wpt  / L_geo : 0.0;
    double r_walk = (L_geo > 0.0) ? L_walk / L_geo : 0.0;

    if (L_wpt  <= L_geo) all_wpt_ok  = false;
    if (L_walk <= L_geo) all_walk_ok = false;

    printf("%4d %4d %4d  %10.6f  %10.6f  %10.6f  %9.4f  %9.4f\n",
           p, pair_stats[ip].src, pair_stats[ip].dst,
           L_geo, L_wpt, L_walk, r_wpt, r_walk);

    SaveGeodesicPath(path_file, geo_paths[ip]);
  }
  fclose(path_file);

  printf("\nAll pairs satisfy L_waypoint  > L_geodesic: %s\n",
         all_wpt_ok  ? "YES" : "NO");
  printf("All pairs satisfy L_worstWalk > L_geodesic: %s\n",
         all_walk_ok ? "YES" : "NO");
  printf("Geodesic paths written to ads2_geodesic_paths.dat\n");

  // ------------------------------------------------------------------
  // MC RUN
  // ------------------------------------------------------------------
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

    // Geodesic correlator measurement
    for (int p = 0; p < n_geo_pairs; p++) {
      const std::size_t ip = static_cast<std::size_t>(p);
      QfeCorrelatorResult res = geo.CompareGeodesicToDetours(geo_paths[ip], field);

      pair_stats[ip].I_src_geo.Measure(res.geo_I_src);
      pair_stats[ip].I_src_norm_geo.Measure(res.geo_I_src_norm);

      double best_raw  = (res.n_detours > 0) ? res.best_detour_I_src      : res.geo_I_src;
      double best_norm = (res.n_detours > 0) ? res.best_detour_I_src_norm : res.geo_I_src_norm;
      pair_stats[ip].I_src_best_detour.Measure(best_raw);
      pair_stats[ip].I_src_norm_best_detour.Measure(best_norm);

      pair_stats[ip].geo_beats_raw.Measure(res.GeodesicBeatsDetoursRaw()  ? 1.0 : 0.0);
      pair_stats[ip].geo_beats_norm.Measure(res.GeodesicBeatsDetoursNorm() ? 1.0 : 0.0);
    }

    if ((n - n_therm) % (n_skip * 100) == 0 && n >= n_therm)
      printf("%06d  S=%.6f  acc=%.4f  clust=%.4f\n",
             n, action_meas.back(),
             accept_metropolis.last, cluster_size.last);
  }

  // ------------------------------------------------------------------
  // MC SUMMARY
  // ------------------------------------------------------------------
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

  // ------------------------------------------------------------------
  // GEODESIC CORRELATOR SUMMARY
  // ------------------------------------------------------------------
  printf("\n===== GEODESIC CORRELATOR SUMMARY =====\n");
  printf("Observable: I_src = integral_gamma G(src,x) dl(x)  [src-pinned]\n");
  printf("Estimator per config: spin[src]*spin[x_k] (single-config)\n");
  printf("MC mean converges to true integrated two-point function.\n");
  printf("Detour family: valid one-site lattice swaps only.\n\n");

  double grand_geo_raw  = 0.0, grand_det_raw  = 0.0;
  double grand_geo_norm = 0.0, grand_det_norm = 0.0;
  double grand_beats_raw = 0.0, grand_beats_norm = 0.0;
  int    grand_n = 0;

  FILE* geo_file = fopen("ads2_geodesic_correlator.dat", "a");

  for (int p = 0; p < n_geo_pairs; p++) {
    const std::size_t ip = static_cast<std::size_t>(p);

    double I_geo_raw   = pair_stats[ip].I_src_geo.Mean();
    double I_det_raw   = pair_stats[ip].I_src_best_detour.Mean();
    double I_geo_norm  = pair_stats[ip].I_src_norm_geo.Mean();
    double I_det_norm  = pair_stats[ip].I_src_norm_best_detour.Mean();
    double f_raw       = pair_stats[ip].geo_beats_raw.Mean();
    double f_norm      = pair_stats[ip].geo_beats_norm.Mean();
    double sigma       = geo_paths[ip].total_len;
    int    steps       = static_cast<int>(geo_paths[ip].sites.size()) - 1;

    printf("pair %2d  src=%4d dst=%4d  sigma=%.5f  steps=%3d  n_detours=%d\n",
           p, pair_stats[ip].src, pair_stats[ip].dst,
           sigma, steps, pair_stats[ip].n_detours);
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
               ? "geodesic beats all tested one-site detours on average (raw)"
               : "a tested one-site detour exceeds the geodesic on average (raw)");
      printf("  -> norm: %s\n",
             I_geo_norm >= I_det_norm
               ? "geodesic beats all tested one-site detours on average (norm)"
               : "a tested one-site detour exceeds the geodesic on average (norm)");
    }

    grand_geo_raw    += I_geo_raw;
    grand_det_raw    += I_det_raw;
    grand_geo_norm   += I_geo_norm;
    grand_det_norm   += I_det_norm;
    grand_beats_raw  += f_raw;
    grand_beats_norm += f_norm;
    grand_n++;

    fprintf(geo_file, "%d %d %.6f", lattice.n_layers, lattice.n_sites, beta);
    fprintf(geo_file, " %d %d %.8f %d",
            pair_stats[ip].src, pair_stats[ip].dst, sigma, steps);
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

  printf("\nResults written to ads2_geodesic_correlator.dat\n");
  return 0;
}
