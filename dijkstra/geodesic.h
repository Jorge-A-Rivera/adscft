// geodesic.h
//
// Dijkstra geodesic path finder for the flat-space lattice, plus path-based
// observables for the Ising two-point function.
//
// ---------------------------------------------------------------------------
// OBSERVABLE DEFINITIONS
// ---------------------------------------------------------------------------
//
// Let path = (x_0=src, x_1, ..., x_N=dst), seg_len[k] = Sigma(x_k, x_{k+1}).
//
// (1) Src-pinned estimator  [PRIMARY]
//
//       I_src = sum_{k=0}^{N-1}  seg_len[k] * spin[src] * spin[x_k]
//
//     spin[src]*spin[x_k] estimates G(src, x_k) = <s_src s_{x_k}> on one
//     configuration.  Weighted sum over arc-lengths discretises
//       integral_gamma G(src,x) dl(x).
//     MC average converges to the true integral.
//     k=0 term: path.sites[0]=src so spin[src]^2=1, contributing seg_len[0].
//
// (2) Length-normalised  [SECONDARY]
//
//       I_src_norm = I_src / total_len    (0 if total_len == 0)
//
//     Removes path-length bias from geodesic vs detour comparison.
//
// (3) Link-based  [REFERENCE ONLY — different physics]
//
//       I_link = sum_{k=0}^{N-1}  seg_len[k] * spin[x_k] * spin[x_{k+1}]
//
//     Local bond strength.  NOT G(src,x).  NOT used in geo/detour comparison.
//
// ---------------------------------------------------------------------------
// DETOUR INTERPRETATION
// ---------------------------------------------------------------------------
// If a detour beats the geodesic for I_src, that does NOT automatically
// indicate a geometry defect: it may reflect MC noise, finite-size effects,
// or the limited one-site detour family.
//
// ---------------------------------------------------------------------------
// FUTURE: MC-AVERAGED CORRELATOR
// ---------------------------------------------------------------------------
// IntegrateSrcPinnedFromCorr(path, corr) accepts corr[i] = <s_src s_i>
// already MC-averaged.  No other code needs to change.

#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <queue>
#include <vector>

// Suppress sign-conversion warnings from pre-existing headers that we do
// not own and cannot modify.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-conversion"
#pragma GCC diagnostic ignored "-Wshorten-64-to-32"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include "lattice.h"
#include "ising.h"
#pragma GCC diagnostic pop

// ---------------------------------------------------------------------------
// Helper: safe cast from non-negative int to size_t for vector indexing.
// The assert fires in debug builds if an index is ever negative.
// ---------------------------------------------------------------------------
static inline std::size_t sidx(int i) {
  assert(i >= 0);
  return static_cast<std::size_t>(i);
}

// ===========================================================================
// QfeGeodesicPath
// ===========================================================================

/// Ordered lattice path approximating a bulk geodesic.
/// Geometry (sites, seg_len, total_len) is fixed once built by ShortestPath().
/// Only field.spin changes across MC steps.
struct QfeGeodesicPath {
  std::vector<int>    sites;      // site indices: sites[0]=src, sites[N]=dst
  std::vector<double> seg_len;    // seg_len[k] = Sigma(sites[k], sites[k+1])
  double              total_len;  // sum of seg_len; 0 if fewer than 2 sites
  int                 src;        // source site index
  int                 dst;        // destination site index
};

// ===========================================================================
// QfePathObservables
// ===========================================================================

/// All three path estimators evaluated on a single MC configuration.
/// These are per-configuration estimators, NOT MC averages.
struct QfePathObservables {
  double I_src;       // src-pinned raw     (primary)
  double I_src_norm;  // I_src / total_len  (length-normalised)
  double I_link;      // link-based         (reference, different physics)
};

// ===========================================================================
// QfeCorrelatorResult
// ===========================================================================

/// Result of CompareGeodesicToDetours() for one path, one configuration.
/// "best" detour = valid one-site detour with the largest I_src.
struct QfeCorrelatorResult {
  double geo_I_src;
  double geo_I_src_norm;

  double best_detour_I_src;
  double best_detour_I_src_norm;

  double mean_detour_I_src;  // mean over all valid detours (diagnostics)

  int n_detours;  // 0 if path has <3 sites or topology admits no valid swap

  bool GeodesicBeatsDetoursRaw()  const {
    return n_detours == 0 || geo_I_src      >= best_detour_I_src;
  }
  bool GeodesicBeatsDetoursNorm() const {
    return n_detours == 0 || geo_I_src_norm >= best_detour_I_src_norm;
  }

  void Print() const {
    if (n_detours == 0) {
      printf("  No valid one-site detours (path too short or no valid swap).\n");
      printf("  geo I_src=%.8f  geo I_src_norm=%.8f\n",
             geo_I_src, geo_I_src_norm);
      return;
    }
    printf("  I_src (raw):  geo=%+.8f  best_detour=%+.8f  delta=%+.3e\n",
           geo_I_src, best_detour_I_src, geo_I_src - best_detour_I_src);
    printf("    -> %s\n", GeodesicBeatsDetoursRaw()
           ? "geodesic beats all tested one-site detours for this observable"
           : "a tested one-site detour exceeds the geodesic for this observable");
    printf("  I_src (norm): geo=%+.8f  best_detour=%+.8f  delta=%+.3e\n",
           geo_I_src_norm, best_detour_I_src_norm,
           geo_I_src_norm - best_detour_I_src_norm);
    printf("    -> %s\n", GeodesicBeatsDetoursNorm()
           ? "geodesic beats all tested one-site detours for this observable"
           : "a tested one-site detour exceeds the geodesic for this observable");
    printf("  mean_detour_I_src=%.8f  n_detours=%d\n",
           mean_detour_I_src, n_detours);
  }
};

// ===========================================================================
// QfeGeodesic
// ===========================================================================

class QfeGeodesic {
 public:
  explicit QfeGeodesic(QfeLattice* lattice);

  // ---- path finding --------------------------------------------------------
  QfeGeodesicPath ShortestPath(int src, int dst) const;
  void            RebuildPathMetrics(QfeGeodesicPath& path) const;
  double          PathLength(const QfeGeodesicPath& path) const {
    return path.total_len;
  }

  // ---- single-configuration path observables -------------------------------

  /// PRIMARY: I_src = sum_k seg_len[k] * spin[src] * spin[path.sites[k]]
  double IntegrateSrcPinned(const QfeGeodesicPath& path,
                             const QfeIsing&        field) const;

  /// FUTURE HOOK: supply precomputed corr[i] = <s_src s_i> instead of spins.
  double IntegrateSrcPinnedFromCorr(const QfeGeodesicPath&    path,
                                    const std::vector<double>& corr) const;

  /// REFERENCE: I_link = sum_k seg_len[k] * spin[x_k] * spin[x_{k+1}]
  /// Different physics from I_src.  Not used in geo/detour comparison.
  double IntegrateLinkBased(const QfeGeodesicPath& path,
                             const QfeIsing&        field) const;

  /// Compute all three in one call.
  QfePathObservables AllObservables(const QfeGeodesicPath& path,
                                    const QfeIsing&        field) const;

  // ---- detour construction and comparison ----------------------------------

  /// Replace path.sites[idx] with replacement_site if the swap is valid.
  /// Returns empty path on failure.
  QfeGeodesicPath MakeDetourPath(const QfeGeodesicPath& path,
                                 int idx,
                                 int replacement_site) const;

  /// Enumerate all valid one-site detours; compare I_src to geodesic.
  QfeCorrelatorResult CompareGeodesicToDetours(const QfeGeodesicPath& path,
                                               const QfeIsing&        field) const;

  // ---- geometric deviation paths (no MC needed) ----------------------------

  /// Route src→dst via the site w that maximises Sigma(src,w)+Sigma(w,dst).
  /// This is the "anti-geodesic via waypoint" path; its length is guaranteed
  /// >= geodesic length by the triangle inequality, and is much larger for a
  /// strongly off-path waypoint.
  QfeGeodesicPath MaxDeviationPath(int src, int dst) const;

  /// Build a "greedy worst" path: at each step pick the neighbor of the current
  /// site (excluding the geodesic's recommended next node) that is farthest
  /// from dst (maximises Sigma(neighbor, dst)).  Falls back to Dijkstra for the
  /// final segment to guarantee arrival.  Length > geodesic for any non-trivial
  /// geometry.
  QfeGeodesicPath GreedyWorstPath(const QfeGeodesicPath& geodesic) const;

  // ---- diagnostics ---------------------------------------------------------
  void PrintPath(const QfeGeodesicPath& path) const;
  void PrintPathWithCorrelator(const QfeGeodesicPath& path,
                               const QfeIsing&        field) const;

  QfeLattice* lattice;

 private:
  using PQEntry = std::pair<double, int>;

  // Is b in the neighbor list of a?  O(nn).
  bool IsNeighbor(int a, int b) const {
    const QfeSite& s = lattice->sites[sidx(a)];
    for (int i = 0; i < s.nn; i++)
      if (s.neighbors[i] == b) return true;
    return false;
  }

  // Is t present in path.sites?  O(path length).
  bool IsOnPath(const QfeGeodesicPath& path, int t) const {
    for (int ps : path.sites)
      if (ps == t) return true;
    return false;
  }
};

// ===========================================================================
// Implementation
// ===========================================================================

QfeGeodesic::QfeGeodesic(QfeLattice* lattice) : lattice(lattice) {}

// ---------------------------------------------------------------------------
// ShortestPath
// ---------------------------------------------------------------------------

QfeGeodesicPath QfeGeodesic::ShortestPath(int src, int dst) const {
  assert(src >= 0 && src < lattice->n_sites);
  assert(dst >= 0 && dst < lattice->n_sites);

  QfeGeodesicPath result;
  result.src       = src;
  result.dst       = dst;
  result.total_len = 0.0;

  if (src == dst) {
    result.sites.push_back(src);
    return result;
  }

  const int    N   = lattice->n_sites;
  const double INF = std::numeric_limits<double>::infinity();

  std::vector<double> dist(sidx(N), INF);
  std::vector<int>    prev(sidx(N), -1);

  std::priority_queue<PQEntry,
                      std::vector<PQEntry>,
                      std::greater<PQEntry>> pq;
  dist[sidx(src)] = 0.0;
  pq.push({0.0, src});

  while (!pq.empty()) {
    auto [d, s] = pq.top();
    pq.pop();

    if (d > dist[sidx(s)] + 1e-15) continue;  // stale heap entry
    if (s == dst) break;                        // early exit

    const QfeSite& site = lattice->sites[sidx(s)];
    for (int n = 0; n < site.nn; n++) {
      int    t  = site.neighbors[n];
      double nd = d + lattice->Sigma(s, t);
      if (nd < dist[sidx(t)]) {
        dist[sidx(t)] = nd;
        prev[sidx(t)] = s;
        pq.push({nd, t});
      }
    }
  }

  if (dist[sidx(dst)] == INF) return result;  // unreachable (should not happen)

  for (int s = dst; s != -1; s = prev[sidx(s)])
    result.sites.push_back(s);
  std::reverse(result.sites.begin(), result.sites.end());

  RebuildPathMetrics(result);
  return result;
}

// ---------------------------------------------------------------------------
// RebuildPathMetrics
// ---------------------------------------------------------------------------

void QfeGeodesic::RebuildPathMetrics(QfeGeodesicPath& path) const {
  path.seg_len.clear();
  path.total_len = 0.0;
  const int n = static_cast<int>(path.sites.size());
  if (n < 2) return;
  path.seg_len.reserve(sidx(n - 1));
  for (int i = 0; i + 1 < n; i++) {
    double seg = lattice->Sigma(path.sites[sidx(i)], path.sites[sidx(i + 1)]);
    path.seg_len.push_back(seg);
    path.total_len += seg;
  }
}

// ---------------------------------------------------------------------------
// IntegrateSrcPinned
// ---------------------------------------------------------------------------

double QfeGeodesic::IntegrateSrcPinned(const QfeGeodesicPath& path,
                                        const QfeIsing&        field) const {
  // I_src = sum_k  seg_len[k] * spin[src] * spin[path.sites[k]]
  //
  // spin[src]*spin[x_k]: single-config estimator of G(src, x_k).
  // Summed with arc-length weights: estimator of integral_gamma G(src,x) dl(x).
  // MC average of this estimator converges to the true path integral.
  // k=0: path.sites[0]=src, spin[src]^2=1, term = seg_len[0].

  const int    n        = static_cast<int>(path.sites.size());
  const double spin_src = field.spin[sidx(path.src)];
  double       integral = 0.0;

  for (int k = 0; k + 1 < n; k++)
    integral += path.seg_len[sidx(k)]
              * spin_src
              * field.spin[sidx(path.sites[sidx(k)])];

  return integral;
}

// ---------------------------------------------------------------------------
// IntegrateSrcPinnedFromCorr
// ---------------------------------------------------------------------------

double QfeGeodesic::IntegrateSrcPinnedFromCorr(
    const QfeGeodesicPath&    path,
    const std::vector<double>& corr) const {
  // corr[i] = <s_src s_i> precomputed from full MC run.
  // Replaces single-config spin product with MC-averaged correlator.
  const int  n        = static_cast<int>(path.sites.size());
  double     integral = 0.0;
  for (int k = 0; k + 1 < n; k++)
    integral += path.seg_len[sidx(k)] * corr[sidx(path.sites[sidx(k)])];
  return integral;
}

// ---------------------------------------------------------------------------
// IntegrateLinkBased
// ---------------------------------------------------------------------------

double QfeGeodesic::IntegrateLinkBased(const QfeGeodesicPath& path,
                                        const QfeIsing&        field) const {
  // I_link = sum_k  seg_len[k] * spin[x_k] * spin[x_{k+1}]
  // Local bond strength.  NOT G(src,x).  Kept for reference only.
  const int  n        = static_cast<int>(path.sites.size());
  double     integral = 0.0;
  for (int k = 0; k + 1 < n; k++)
    integral += path.seg_len[sidx(k)]
              * field.spin[sidx(path.sites[sidx(k)])]
              * field.spin[sidx(path.sites[sidx(k + 1)])];
  return integral;
}

// ---------------------------------------------------------------------------
// AllObservables
// ---------------------------------------------------------------------------

QfePathObservables QfeGeodesic::AllObservables(const QfeGeodesicPath& path,
                                                const QfeIsing&        field) const {
  QfePathObservables obs;
  obs.I_src      = IntegrateSrcPinned(path, field);
  obs.I_src_norm = (path.total_len > 0.0) ? obs.I_src / path.total_len : 0.0;
  obs.I_link     = IntegrateLinkBased(path, field);
  return obs;
}

// ---------------------------------------------------------------------------
// MakeDetourPath
// ---------------------------------------------------------------------------

QfeGeodesicPath QfeGeodesic::MakeDetourPath(const QfeGeodesicPath& path,
                                              int idx,
                                              int replacement_site) const {
  QfeGeodesicPath detour;
  const int n = static_cast<int>(path.sites.size());

  if (n < 3 || idx < 1 || idx >= n - 1) return detour;  // empty = invalid

  int s_prev = path.sites[sidx(idx - 1)];
  int s_next = path.sites[sidx(idx + 1)];
  int t      = replacement_site;

  // Three validity guards:
  // (a) t not already on path (no loops)
  // (b) edge s_prev--t must exist in the lattice graph
  // (c) edge t--s_next must exist in the lattice graph
  if (IsOnPath(path, t))      return detour;
  if (!IsNeighbor(s_prev, t)) return detour;
  if (!IsNeighbor(t, s_next)) return detour;

  detour.sites          = path.sites;
  detour.sites[sidx(idx)] = t;
  detour.src            = path.src;
  detour.dst            = path.dst;
  RebuildPathMetrics(detour);
  return detour;
}

// ---------------------------------------------------------------------------
// CompareGeodesicToDetours
// ---------------------------------------------------------------------------

QfeCorrelatorResult QfeGeodesic::CompareGeodesicToDetours(
    const QfeGeodesicPath& path,
    const QfeIsing&        field) const {

  QfeCorrelatorResult res;
  res.geo_I_src      = IntegrateSrcPinned(path, field);
  res.geo_I_src_norm = (path.total_len > 0.0)
                       ? res.geo_I_src / path.total_len : 0.0;
  res.best_detour_I_src      = 0.0;
  res.best_detour_I_src_norm = 0.0;
  res.mean_detour_I_src      = 0.0;
  res.n_detours              = 0;

  double detour_sum = 0.0;
  const int n = static_cast<int>(path.sites.size());

  for (int idx = 1; idx < n - 1; idx++) {
    int s_cur = path.sites[sidx(idx)];
    const QfeSite& site = lattice->sites[sidx(s_cur)];

    for (int nn = 0; nn < site.nn; nn++) {
      int t = site.neighbors[nn];

      QfeGeodesicPath detour = MakeDetourPath(path, idx, t);
      if (detour.sites.empty()) continue;

      // detour.src == path.src: source pin is unchanged on the detour.
      // Use distinct variable names to avoid shadowing.
      double det_I      = IntegrateSrcPinned(detour, field);
      double det_I_norm = (detour.total_len > 0.0)
                          ? det_I / detour.total_len : 0.0;

      detour_sum += det_I;

      if (res.n_detours == 0) {
        res.best_detour_I_src      = det_I;
        res.best_detour_I_src_norm = det_I_norm;
      } else {
        if (det_I      > res.best_detour_I_src)
          res.best_detour_I_src      = det_I;
        if (det_I_norm > res.best_detour_I_src_norm)
          res.best_detour_I_src_norm = det_I_norm;
      }
      res.n_detours++;
    }
  }

  if (res.n_detours > 0)
    res.mean_detour_I_src = detour_sum / static_cast<double>(res.n_detours);

  return res;
}

// ---------------------------------------------------------------------------
// PrintPath
// ---------------------------------------------------------------------------

void QfeGeodesic::PrintPath(const QfeGeodesicPath& path) const {
  printf("Geodesic: src=%d  dst=%d  steps=%d  total_sigma=%.8f\n",
         path.src, path.dst,
         static_cast<int>(path.sites.size()) - 1,
         path.total_len);
  const int n = static_cast<int>(path.sites.size());
  for (int i = 0; i < n; i++) {
    int s = path.sites[sidx(i)];
    printf("  [%3d] site=%4d", i, s);
    if (i + 1 < n)
      printf("  seg=%.6f", path.seg_len[sidx(i)]);
    printf("\n");
  }
}

// ---------------------------------------------------------------------------
// PrintPathWithCorrelator
// ---------------------------------------------------------------------------

void QfeGeodesic::PrintPathWithCorrelator(const QfeGeodesicPath& path,
                                           const QfeIsing&        field) const {
  PrintPath(path);
  // Single-configuration estimator only.  Meaningful physics requires
  // accumulating over many MC measurements.
  printf("Correlator comparison (single-configuration estimator):\n");
  QfeCorrelatorResult res = CompareGeodesicToDetours(path, field);
  res.Print();
}

// ---------------------------------------------------------------------------
// MaxDeviationPath
// ---------------------------------------------------------------------------

QfeGeodesicPath QfeGeodesic::MaxDeviationPath(int src, int dst) const {
  // Find the waypoint w (w != src, w != dst) that maximises
  // Sigma(src,w) + Sigma(w,dst), then return the concatenated path
  // src -> w -> dst via Dijkstra.
  double best_val = -1.0;
  int    best_w   = -1;
  for (int w = 0; w < lattice->n_sites; w++) {
    if (w == src || w == dst) continue;
    double d = lattice->Sigma(src, w) + lattice->Sigma(w, dst);
    if (d > best_val) {
      best_val = d;
      best_w   = w;
    }
  }

  if (best_w < 0) return ShortestPath(src, dst);  // degenerate (1-site lattice)

  QfeGeodesicPath p1 = ShortestPath(src, best_w);
  QfeGeodesicPath p2 = ShortestPath(best_w, dst);

  // Concatenate: p1 ends at best_w, p2 starts at best_w — skip duplicate.
  QfeGeodesicPath result;
  result.src   = src;
  result.dst   = dst;
  result.sites = p1.sites;
  for (std::size_t i = 1; i < p2.sites.size(); i++)
    result.sites.push_back(p2.sites[i]);
  RebuildPathMetrics(result);
  return result;
}

// ---------------------------------------------------------------------------
// GreedyWorstPath
// ---------------------------------------------------------------------------

QfeGeodesicPath QfeGeodesic::GreedyWorstPath(const QfeGeodesicPath& geodesic) const {
  // Build map: geodesic site -> its successor on the geodesic (-1 if absent).
  std::vector<int> geo_next(sidx(lattice->n_sites), -1);
  const int n_geo = static_cast<int>(geodesic.sites.size());
  for (int i = 0; i + 1 < n_geo; i++)
    geo_next[sidx(geodesic.sites[sidx(i)])] = geodesic.sites[sidx(i + 1)];

  const int dst = geodesic.dst;

  QfeGeodesicPath result;
  result.src = geodesic.src;
  result.dst = dst;
  result.sites.push_back(geodesic.src);

  std::vector<bool> visited(sidx(lattice->n_sites), false);
  visited[sidx(geodesic.src)] = true;

  int current        = geodesic.src;
  const int max_iter = 4 * lattice->n_sites;  // generous upper bound

  for (int iter = 0; iter < max_iter && current != dst; iter++) {
    const int forbidden = geo_next[sidx(current)];  // -1 if off geodesic

    const QfeSite& site = lattice->sites[sidx(current)];
    int    worst_nb = -1;
    double worst_d  = -1.0;

    for (int n = 0; n < site.nn; n++) {
      int nb = site.neighbors[n];
      if (nb == forbidden) continue;           // skip geodesic's recommended step
      if (visited[sidx(nb)] && nb != dst) continue;  // no revisits except dst

      double d = lattice->Sigma(nb, dst);
      if (d > worst_d) {
        worst_d  = d;
        worst_nb = nb;
      }
    }

    if (worst_nb < 0) break;  // stuck — fall through to Dijkstra fallback

    result.sites.push_back(worst_nb);
    visited[sidx(worst_nb)] = true;
    current = worst_nb;
  }

  // Guarantee arrival: if we haven't reached dst, append Dijkstra tail.
  if (current != dst) {
    QfeGeodesicPath tail = ShortestPath(current, dst);
    for (std::size_t i = 1; i < tail.sites.size(); i++)
      result.sites.push_back(tail.sites[i]);
  }

  RebuildPathMetrics(result);
  return result;
}

// ===========================================================================
// Path serialization (free functions)
// ===========================================================================

// ASCII format: one header line (src dst n_sites total_len), then one line per
// site (site_index seg_len_to_next); the last site's seg_len is written as 0.

inline void SaveGeodesicPath(FILE* f, const QfeGeodesicPath& path) {
  const int n = static_cast<int>(path.sites.size());
  fprintf(f, "%d %d %d %.15e\n", path.src, path.dst, n, path.total_len);
  for (int i = 0; i < n; i++) {
    double seg = (i + 1 < n) ? path.seg_len[sidx(i)] : 0.0;
    fprintf(f, "%d %.15e\n", path.sites[sidx(i)], seg);
  }
}

inline QfeGeodesicPath LoadGeodesicPath(FILE* f) {
  QfeGeodesicPath path;
  int n = 0;
  if (fscanf(f, "%d %d %d %lf", &path.src, &path.dst, &n, &path.total_len) != 4)
    return path;
  path.sites.resize(sidx(n));
  if (n > 1) path.seg_len.resize(sidx(n - 1));
  for (int i = 0; i < n; i++) {
    double seg = 0.0;
    if (fscanf(f, "%d %lf", &path.sites[sidx(i)], &seg) != 2) break;
    if (i + 1 < n) path.seg_len[sidx(i)] = seg;
  }
  return path;
}
