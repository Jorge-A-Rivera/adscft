#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# 1. Load data from phi4_ads3_crit.dat
# ==========================================================

cols = [
    "n_layers", "vol", "msq", "lambda",
    "phi_mean", "phi_err",
    "phi2_mean", "phi2_err",
    "phi_abs_mean", "phi_abs_err",
    "phi_susc_mean", "phi_susc_err",
    "m2_mean", "m2_err",
    "m_mean", "m_err",
    "U4_mean", "U4_err",
    "m_susc_mean", "m_susc_err"
]

df = pd.read_csv("phi4_ads3_crit.dat", sep=r"\s+", names=cols)

# Clean up numerical artifacts
for col in ["phi_err", "phi2_err", "phi_abs_err",
            "phi_susc_err", "m2_err", "m_err",
            "U4_err", "m_susc_err"]:
    df[col] = np.abs(df[col])

# ==========================================================
# 2. Find critical μ² where susceptibility peaks for each layer
# ==========================================================

crit_vals = {}
for n_layers, group in df.groupby("n_layers"):
    idx_max = group["m_susc_mean"].idxmax()
    mu2_c = df.loc[idx_max, "msq"]
    crit_vals[n_layers] = mu2_c

print("Critical mass-squared values (μ_c²) per layer:")
for n, mu in crit_vals.items():
    print(f"  layers={n:>2d}:  μ_c² = {mu: .5f}")

# ==========================================================
# 3. Compute reduced temperature t = (μ² - μ_c²)/μ_c²
# ==========================================================

df["mu2c"] = df["n_layers"].map(crit_vals)
df["t"] = (df["msq"] - df["mu2c"]) / df["mu2c"]

# ==========================================================
# 4. Plot susceptibility χ(t)
# ==========================================================

plt.figure(figsize=(7,5))
for n_layers, group in df.groupby("n_layers"):
    plt.errorbar(group["t"], group["m_susc_mean"],
                 yerr=group["m_susc_err"],
                 marker="o", linestyle="-", label=f"{n_layers} layers")
plt.xlabel(r"Reduced temperature $t = (\mu^2 - \mu_c^2)/\mu_c^2$")
plt.ylabel(r"Magnetic susceptibility $\chi$")
plt.yscale("log")
plt.title(r"$\phi^4$ theory in AdS$_3$: Susceptibility vs $t$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("phi4_susceptibility_vs_t.png", dpi=300)

# ==========================================================
# 5. Plot Binder cumulant U4(t)
# ==========================================================

plt.figure(figsize=(7,5))
for n_layers, group in df.groupby("n_layers"):
    plt.errorbar(group["t"], group["U4_mean"],
                 yerr=group["U4_err"],
                 marker="o", linestyle="-", label=f"{n_layers} layers")
plt.xlabel(r"Reduced temperature $t = (\mu^2 - \mu_c^2)/\mu_c^2$")
plt.ylabel(r"Binder cumulant $U_4$")
plt.title(r"$\phi^4$ theory in AdS$_3$: Binder cumulant vs $t$")
plt.ylim(-0.1, 1.1)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("phi4_binder_vs_t.png", dpi=300)

plt.show()
