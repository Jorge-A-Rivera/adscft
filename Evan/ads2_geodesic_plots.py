"""
ads2_geodesic_plots.py
======================
Visualization for ads2_geodesic_correlator.dat from ising_geodesic.

Column layout (18 columns, space-separated, no header line):
  [0]  n_layers        [1]  n_sites         [2]  beta
  [3]  src             [4]  dst
  [5]  sigma           [6]  steps
  [7]  I_geo           [8]  I_geo_err
  [9]  I_best_det      [10] I_best_det_err
  [11] I_norm_geo      [12] I_norm_geo_err
  [13] I_norm_best_det [14] I_norm_best_det_err
  [15] frac_geo_beats_raw
  [16] frac_geo_beats_norm
  [17] n_detours

IMPORTANT NOTE ON THIS DATASET:
  The AdS2 lattice with q=8 is nearly tree-like. Valid one-site detours
  require a 4-cycle in the graph (two path-adjacent sites sharing a common
  neighbor off the path). These are topologically rare: most pairs have
  n_detours=0 (no comparison possible) and pairs with n_detours=1 are the
  scientifically interesting cases. min_detours defaults to 1 here.

USAGE:
  python3 ads2_geodesic_plots.py ads2_geodesic_correlator.dat \
      --n_layers 4 --beta 0.116

  All flags:
    --n_layers INT    filter to this n_layers (strongly recommended)
    --beta FLOAT      filter to this beta (strongly recommended)
    --min_steps INT   minimum path length in hops (default: 3)
    --min_detours INT minimum n_detours to include (default: 1)
    --min_sigma FLOAT minimum geodesic arc-length (default: 0)
    --out FILE        output PDF filename (default: ads2_geodesic_plots.pdf)

OUTPUT: a single multi-page PDF with 7 plots plus a text summary on stdout.
"""

import sys
import argparse
import warnings
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf
from matplotlib.colors import Normalize, TwoSlopeNorm


# ============================================================================
# 1.  Column names and loading
# ============================================================================

COL_NAMES = [
    "n_layers", "n_sites", "beta", "src", "dst",
    "sigma", "steps",
    "I_geo",      "I_geo_err",
    "I_best",     "I_best_err",
    "I_norm_geo", "I_norm_geo_err",
    "I_norm_best","I_norm_best_err",
    "frac_raw", "frac_norm",
    "n_detours",
]


def load_data(path):
    data = np.genfromtxt(path, names=COL_NAMES)
    if data.ndim == 0:
        data = data.reshape(1)
    return data


# ============================================================================
# 2.  Filtering
# ============================================================================

def filter_data(data, n_layers=None, beta=None,
                min_steps=3, min_detours=1, min_sigma=0.0):
    mask = np.ones(len(data), dtype=bool)

    if n_layers is not None:
        mask &= (data["n_layers"] == n_layers)
    if beta is not None:
        mask &= np.isclose(data["beta"], beta, atol=1e-5)

    mask &= (data["steps"]     >= min_steps)
    mask &= (data["n_detours"] >= min_detours)
    mask &= (data["sigma"]     >= min_sigma)

    for col in ["I_geo", "I_geo_err", "I_norm_geo", "I_norm_geo_err",
                "I_best", "I_best_err", "I_norm_best", "I_norm_best_err"]:
        mask &= np.isfinite(data[col])

    n_raw  = len(data)
    n_kept = int(mask.sum())

    print(f"\n{'='*55}")
    print(f"  File rows total:     {n_raw}")
    print(f"  After all filters:   {n_kept}")

    if n_kept == 0:
        print("\n  ERROR: No rows survived the filters.")
        print(f"  Unique betas:    {np.unique(np.round(data['beta'],6))}")
        print(f"  Unique n_layers: {np.unique(data['n_layers'].astype(int))}")
        det_u, det_c = np.unique(data["n_detours"].astype(int), return_counts=True)
        print(f"  n_detours dist:  {dict(zip(det_u, det_c))}")
        stp_u, stp_c = np.unique(data["steps"].astype(int), return_counts=True)
        print(f"  steps dist:      {dict(zip(stp_u, stp_c))}")
        print()
        print("  Try: --min_detours 0  or check --n_layers / --beta match file.")
        sys.exit(1)

    d = data[mask]
    delta_raw  = d["I_geo"]      - d["I_best"]
    delta_norm = d["I_norm_geo"] - d["I_norm_best"]
    err_raw    = np.sqrt(d["I_geo_err"]**2      + d["I_best_err"]**2)
    err_norm   = np.sqrt(d["I_norm_geo_err"]**2 + d["I_norm_best_err"]**2)

    return d, delta_raw, delta_norm, err_raw, err_norm


# ============================================================================
# 3.  Text summary
# ============================================================================

def print_summary(d, delta_raw, delta_norm, err_raw, err_norm):
    n         = len(d)
    beta_val  = float(np.unique(np.round(d["beta"], 6))[0])
    nl_val    = int(np.unique(d["n_layers"])[0])
    sigma     = d["sigma"]
    n_det     = d["n_detours"].astype(int)
    steps     = d["steps"].astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snr = np.abs(delta_norm) / np.where(err_norm > 0, err_norm, np.nan)

    print(f"\n{'='*55}")
    print(f"  n_layers : {nl_val}")
    print(f"  beta     : {beta_val}")
    print(f"  n_pairs  : {n}  (after filters)")
    print(f"  sigma    : [{sigma.min():.4f}, {sigma.max():.4f}]")
    print(f"  steps    : [{steps.min()}, {steps.max()}]")
    det_u, det_c = np.unique(n_det, return_counts=True)
    print(f"  n_detours: {dict(zip(det_u.tolist(), det_c.tolist()))}")
    print()
    print("  --- Normalised observable (primary) ---")
    print(f"  mean delta_norm       = {delta_norm.mean():+.6f}")
    print(f"  geo wins (delta>0)    = {(delta_norm>0).sum()}/{n}  "
          f"({100*(delta_norm>0).mean():.0f}%)")
    print(f"  mean frac_beats_norm  = {d['frac_norm'].mean():.4f}  "
          f"(0.5=random, 1.0=always)")
    print(f"  pairs SNR>1  = {int(np.sum(snr>1))}/{n}")
    print(f"  pairs SNR>2  = {int(np.sum(snr>2))}/{n}")
    print()
    print("  --- Raw observable ---")
    print(f"  mean delta_raw        = {delta_raw.mean():+.6f}")
    print(f"  geo wins (delta>0)    = {(delta_raw>0).sum()}/{n}  "
          f"({100*(delta_raw>0).mean():.0f}%)")
    print(f"  mean frac_beats_raw   = {d['frac_raw'].mean():.4f}")
    print()

    if beta_val < 0.01:
        print("  WARNING: beta~0 — infinite temperature. No physics content.")
        print("  Re-run with beta near beta_c (e.g. 0.116 for q=8).")
    elif n < 5:
        print("  Only a few pairs survived filters.")
        print("  Consider --min_detours 0, or increase n_geo_pairs in C++ run.")
    else:
        if d["frac_norm"].mean() > 0.6:
            print("  frac_beats_norm > 0.6: geodesic tends to win per-config.")
        elif d["frac_norm"].mean() < 0.45:
            print("  frac_beats_norm < 0.5: detours often winning.")
        else:
            print("  frac_beats_norm ~ 0.5: weak signal. Consider more n_traj")
            print("  or a beta more firmly in the ordered phase.")
        print()
        print("  NOTE: n_detours=1 is the generic non-trivial case on AdS2 q=8.")
        print("  The lattice is nearly tree-like; 4-cycles (needed for detours)")
        print("  are rare. Pairs with n_detours>1 are especially valuable.")
    print(f"{'='*55}\n")


# ============================================================================
# 4.  Utility
# ============================================================================

def _note(ax, text):
    ax.text(0.01, 0.01, text,
            transform=ax.transAxes, fontsize=6.5, color="dimgray", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.75))


# ============================================================================
# 5.  Plots
# ============================================================================

def make_plots(d, delta_raw, delta_norm, err_raw, err_norm, outfile):

    sigma     = d["sigma"]
    steps     = d["steps"].astype(int)
    n_det     = d["n_detours"].astype(int)
    frac_norm = d["frac_norm"]

    beta_val  = float(np.unique(np.round(d["beta"], 4))[0])
    nl_val    = int(np.unique(d["n_layers"])[0])
    hdr       = f"n_layers={nl_val}, beta={beta_val}, n_pairs={len(d)}"

    det_vals   = np.unique(n_det)
    det_norm_c = Normalize(vmin=det_vals.min(), vmax=max(det_vals.max(), 2))
    cmap_det   = plt.cm.plasma

    abs_max  = max(float(np.abs(delta_norm).max()), 1e-6)
    div_norm = TwoSlopeNorm(vmin=-abs_max, vcenter=0.0, vmax=abs_max)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snr = np.abs(delta_norm) / np.where(err_norm > 0, err_norm, np.nan)

    with matplotlib.backends.backend_pdf.PdfPages(outfile) as pdf:

        # ---- Page 1: delta_norm vs sigma  (MAIN RESULT) ----------------
        fig, ax = plt.subplots(figsize=(8, 5))
        sc = ax.scatter(sigma, delta_norm, c=n_det,
                        cmap=cmap_det, norm=det_norm_c,
                        s=80, zorder=3, edgecolors="white", linewidths=0.5)
        ax.errorbar(sigma, delta_norm, yerr=err_norm,
                    fmt="none", ecolor="gray", alpha=0.5, zorder=2, capsize=3)
        ax.axhline(0, color="black", lw=1.2, ls="--", label="delta=0 (tie)")
        for i in range(len(d)):
            if np.isfinite(snr[i]) and snr[i] > 1.5:
                ax.annotate(f"snr={snr[i]:.1f}", (sigma[i], delta_norm[i]),
                            fontsize=6, ha="left", va="bottom",
                            xytext=(4, 4), textcoords="offset points")
        fig.colorbar(sc, ax=ax).set_label("n_detours tested", fontsize=9)
        ax.set_xlabel("Geodesic arc-length sigma", fontsize=12)
        ax.set_ylabel("delta(norm) = mean(I_norm_geo) - mean(I_norm_best_det)",
                      fontsize=10)
        ax.set_title(f"MAIN RESULT: Normalised geodesic advantage vs path length\n{hdr}",
                     fontsize=10)
        ax.legend(fontsize=9)
        _note(ax,
              "Above zero: geodesic has larger normalised correlator than best detour.\n"
              "Below zero: a detour beat the geodesic.\n"
              "SNR label shown when |delta|/err > 1.5.")
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 2: frac_geo_beats_norm vs sigma ----------------------
        fig, ax = plt.subplots(figsize=(8, 5))
        sc = ax.scatter(sigma, frac_norm, c=n_det,
                        cmap=cmap_det, norm=det_norm_c,
                        s=80, zorder=3, edgecolors="white", linewidths=0.5)
        ax.axhline(0.5, color="red",   lw=1.2, ls="--",
                   label="0.5 (random, no signal)")
        ax.axhline(1.0, color="green", lw=0.8, ls=":",
                   label="1.0 (geo always wins)")
        ax.set_ylim(-0.05, 1.08)
        fig.colorbar(sc, ax=ax).set_label("n_detours", fontsize=9)
        ax.set_xlabel("Geodesic arc-length sigma", fontsize=12)
        ax.set_ylabel("Fraction of configs where geo >= best detour (norm)", fontsize=10)
        ax.set_title(f"Per-configuration win rate vs sigma\n{hdr}", fontsize=10)
        ax.legend(fontsize=9)
        _note(ax,
              "The y-value is the fraction of individual MC snapshots where\n"
              "the geodesic's I_norm_geo exceeded the best detour's I_norm.\n"
              "Near 0.5 = no detectable signal.")
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 3: I_norm_geo vs I_norm_best_det  (diagonal=tie) -----
        fig, ax = plt.subplots(figsize=(6, 6))
        sc = ax.scatter(d["I_norm_best"], d["I_norm_geo"],
                        c=sigma, cmap="viridis", s=80, zorder=3,
                        edgecolors="white", linewidths=0.5)
        ax.errorbar(d["I_norm_best"], d["I_norm_geo"],
                    xerr=d["I_norm_best_err"], yerr=d["I_norm_geo_err"],
                    fmt="none", ecolor="gray", alpha=0.4, zorder=2)
        lo = min(float(d["I_norm_best"].min()), float(d["I_norm_geo"].min())) - 0.03
        hi = max(float(d["I_norm_best"].max()), float(d["I_norm_geo"].max())) + 0.03
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y=x (tie)")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("mean(I_norm_best_detour)", fontsize=11)
        ax.set_ylabel("mean(I_norm_geo)", fontsize=11)
        ax.set_title(f"Pair-by-pair: geo vs best detour\n{hdr}\n"
                     "Above diagonal = geodesic wins", fontsize=10)
        fig.colorbar(sc, ax=ax).set_label("sigma (geodesic length)")
        ax.legend(fontsize=9)
        _note(ax,
              "Color = geodesic arc-length sigma.\n"
              "Points above the diagonal: geodesic beats best detour.\n"
              "Points below: a detour beat the geodesic.")
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 4: Histograms of delta_raw and delta_norm ------------
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, delta, label, short in [
            (axes[0], delta_raw,
             "delta(raw) = mean(I_geo) - mean(I_best_det)", "raw"),
            (axes[1], delta_norm,
             "delta(norm) = mean(I_norm_geo) - mean(I_norm_best)", "norm"),
        ]:
            bins = max(5, len(delta) // 3)
            n_pos = int((delta > 0).sum())
            n_neg = int((delta <= 0).sum())
            ax.hist(delta[delta > 0],  bins=bins, color="green",  alpha=0.7,
                    label=f"geo wins ({n_pos})")
            ax.hist(delta[delta <= 0], bins=bins, color="tomato", alpha=0.7,
                    label=f"detour wins/tied ({n_neg})")
            ax.axvline(0,            color="black", lw=1.2, ls="--")
            ax.axvline(delta.mean(), color="navy",  lw=1.5, ls="-",
                       label=f"mean={delta.mean():+.4f}")
            ax.set_xlabel(label, fontsize=8)
            ax.set_ylabel("Count", fontsize=10)
            ax.legend(fontsize=8)
            ax.set_title(f"Distribution of delta({short})\n"
                         "Right-skewed = geo consistently wins")
        fig.suptitle(f"Geodesic advantage histogram -- {hdr}", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 5: MC error diagnostics ------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

        axes[0].scatter(sigma, d["I_norm_geo_err"],  s=50, alpha=0.8,
                        color="steelblue", label="geo",         zorder=3)
        axes[0].scatter(sigma, d["I_norm_best_err"], s=50, alpha=0.8,
                        color="orange", marker="^", label="best detour", zorder=3)
        axes[0].set_xlabel("sigma", fontsize=11)
        axes[0].set_ylabel("MC error on I_norm", fontsize=11)
        axes[0].set_title("MC errors vs path length\n"
                          "(should shrink with more n_traj)", fontsize=10)
        axes[0].legend(fontsize=9)

        axes[1].scatter(sigma, snr, s=60, alpha=0.8, color="purple", zorder=3)
        axes[1].axhline(1, color="orange", ls="--", lw=1.2, label="SNR=1")
        axes[1].axhline(2, color="green",  ls="--", lw=1.2, label="SNR=2")
        axes[1].set_xlabel("sigma", fontsize=11)
        axes[1].set_ylabel("|delta_norm| / err(delta_norm)", fontsize=11)
        axes[1].set_title("Signal-to-noise of geodesic advantage\n"
                          "(SNR > 2 needed for confident conclusion)", fontsize=10)
        axes[1].legend(fontsize=9)
        _note(axes[1],
              "SNR < 1: effect buried in MC noise.\n"
              "Increase n_traj (or n_geo_pairs) to improve.")
        fig.suptitle(f"Error diagnostics -- {hdr}", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 6: n_detours breakdown --------------------------------
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

        counts = [int(np.sum(n_det == v)) for v in det_vals]
        colors = cmap_det(det_norm_c(det_vals.astype(float)))
        axes[0].bar(det_vals, counts, color=colors, edgecolor="white")
        axes[0].set_xlabel("n_detours", fontsize=11)
        axes[0].set_ylabel("Number of pairs", fontsize=11)
        axes[0].set_title("Detour count distribution\n"
                          "(n_det=1 is the typical non-trivial case on AdS2 q=8)",
                          fontsize=10)

        means_f = [float(frac_norm[n_det == v].mean()) for v in det_vals]
        sems_f  = [
            float(frac_norm[n_det == v].std())
            / max(1.0, float(np.sqrt((n_det == v).sum())))
            for v in det_vals
        ]
        axes[1].bar(det_vals, means_f, yerr=sems_f,
                    color=colors, edgecolor="white", capsize=5)
        axes[1].axhline(0.5, color="red", ls="--", lw=1.2, label="0.5 (random)")
        axes[1].set_ylim(0, 1.1)
        axes[1].set_xlabel("n_detours", fontsize=11)
        axes[1].set_ylabel("Mean frac_geo_beats_norm", fontsize=10)
        axes[1].set_title("Win rate grouped by detour count\n"
                          "(more detours = stricter test)", fontsize=10)
        axes[1].legend(fontsize=9)
        fig.suptitle(f"Detour availability -- {hdr}", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        # ---- Page 7: delta_norm in (sigma, steps) space ----------------
        fig, ax = plt.subplots(figsize=(8, 5))
        sc = ax.scatter(sigma, steps, c=delta_norm,
                        cmap="RdYlGn", norm=div_norm,
                        s=220, zorder=3,
                        edgecolors="gray", linewidths=0.5)
        cb = fig.colorbar(sc, ax=ax)
        cb.set_label("delta(norm)  [green=geo wins, red=detour wins]", fontsize=9)
        ax.set_xlabel("Geodesic arc-length sigma", fontsize=12)
        ax.set_ylabel("Steps (lattice hops)", fontsize=12)
        ax.set_title(f"delta(norm) in (sigma, steps) space\n"
                     f"{hdr}\n"
                     "Green = geodesic advantage; Red = detour beats geodesic",
                     fontsize=10)
        _note(ax,
              "Each point is one (src,dst) pair.\n"
              "The geodesic is expected to win (green) more consistently\n"
              "at larger sigma where the path is geometrically most distinct\n"
              "from any valid one-site detour.")
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

    print(f"\nSaved: {outfile}  (7 pages)")
    print()
    print("Page guide:")
    print("  1. delta_norm vs sigma        main physics result")
    print("  2. frac_geo_beats_norm vs σ   per-config win rate")
    print("  3. geo vs best_det scatter    pair-by-pair, diagonal=tie")
    print("  4. delta histograms           is the distribution right-skewed?")
    print("  5. MC error diagnostics       are error bars trustworthy?")
    print("  6. n_detours breakdown        how many alternatives were tested?")
    print("  7. delta_norm in (σ,steps)    2D structure / heatmap")


# ============================================================================
# 6.  Entry point
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize ads2_geodesic_correlator.dat")
    parser.add_argument("datafile")
    parser.add_argument("--n_layers",    type=int,   default=None)
    parser.add_argument("--beta",        type=float, default=None)
    parser.add_argument("--min_steps",   type=int,   default=3)
    parser.add_argument("--min_detours", type=int,   default=1)
    parser.add_argument("--min_sigma",   type=float, default=0.0)
    parser.add_argument("--out",         default="ads2_geodesic_plots.pdf")
    args = parser.parse_args()

    raw = load_data(args.datafile)
    d, delta_raw, delta_norm, err_raw, err_norm = filter_data(
        raw,
        n_layers    = args.n_layers,
        beta        = args.beta,
        min_steps   = args.min_steps,
        min_detours = args.min_detours,
        min_sigma   = args.min_sigma,
    )
    print_summary(d, delta_raw, delta_norm, err_raw, err_norm)
    make_plots(d, delta_raw, delta_norm, err_raw, err_norm, outfile=args.out)