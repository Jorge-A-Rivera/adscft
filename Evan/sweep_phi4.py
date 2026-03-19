#!/usr/bin/env python3
import os
import subprocess
import numpy as np

# Path to your executable (adjust if needed)
executable = "./phi4_ads3_crit"

# Parameter setup
lambda_val = 2.0
n_layers_list = [1, 2, 3, 4, 5]  # same as in the paper
msq_values = np.linspace(-1.10, -0.70, 25)  # scan range

# Simulation control (tweak for speed vs. accuracy)
n_therm = 10000
n_traj = 50000
n_skip = 20
n_wolff = 4
n_metropolis = 2

data_file = "phi4_ads3_crit.dat"


for n_layers in n_layers_list:
    for msq in msq_values:
        cmd = [
            executable,
            f"--n_layers={n_layers}",
            f"--lambda={lambda_val}",
            f"--msq={msq}",
            f"--n_therm={n_therm}",
            f"--n_traj={n_traj}",
            f"--n_skip={n_skip}",
            f"--n_wolff={n_wolff}",
            f"--n_metropolis={n_metropolis}"
        ]

        print(f"Running n_layers={n_layers}, msq={msq:.3f}")
        subprocess.run(cmd, check=True)
