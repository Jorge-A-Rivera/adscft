#!/usr/bin/env python3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# User-controlled parameters
# ==============================

data_file = "phi4_ads3_crit.dat"

# Reference point for reduced temperature
# This is NOT fitted — you manually adjust it
mu0 = 0

# Scaling exponents used in the paper
y_T = 0.18
y_chi = 0.06

# ==============================
# Load data
# ==============================

df = pd.read_csv(data_file, delim_whitespace=True, header=None)

df.columns = [
    "L", "V", "msq", "lambda",
    "phi", "phi_err",
    "phi2", "phi2_err",
    "phi_abs", "phi_abs_err",
    "phi_susc", "phi_susc_err",
    "m2", "m2_err",
    "m", "m_err",
    "U4", "U4_err",
    "chi", "chi_err"
]

# Ensure data is sorted
df = df.sort_values(["L", "msq"])

volumes = sorted(df["L"].unique())

# ==============================
# Scaled variable
# ==============================

def scaled_temperature(msq, V):
    return (msq - mu0) * (V ** y_T)

# ==============================
# Plot Binder cumulant (scaled)
# ==============================

plt.figure(figsize=(7, 5))

for L in volumes:
    sub = df[df["L"] == L]
    x = scaled_temperature(sub["msq"], sub["V"])
    plt.errorbar(
        x, sub["U4"],
        yerr=sub["U4_err"],
        marker="o",
        linestyle="-",
        label=f"L={L}",
        alpha=0.85
    )

plt.axvline(0.0, color="k", linestyle="--", alpha=0.6)
plt.xlabel(r"$V^{y_T}(\mu^2 - \mu_0)$")
plt.ylabel(r"$U_4$")
plt.title(r"Binder cumulant scaling (adjust $\mu_0$)")
plt.legend()
plt.tight_layout()
plt.show()

# ==============================
# Plot scaled susceptibility
# ==============================

plt.figure(figsize=(7, 5))

for L in volumes:
    sub = df[df["L"] == L]
    x = scaled_temperature(sub["msq"], sub["V"])
    y = (sub["V"] ** (-y_chi)) * sub["chi"]
    yerr = (sub["V"] ** (-y_chi)) * sub["chi_err"]

    plt.errorbar(
        x, y,
        yerr=yerr,
        marker="o",
        linestyle="-",
        label=f"L={L}",
        alpha=0.85
    )

plt.axvline(0.0, color="k", linestyle="--", alpha=0.6)
plt.xlabel(r"$V^{y_T}(\mu^2 - \mu_0)$")
plt.ylabel(r"$V^{-y_\chi}\chi$")
plt.title(r"Susceptibility scaling (adjust $\mu_0$)")
plt.legend()
plt.tight_layout()
plt.show()
