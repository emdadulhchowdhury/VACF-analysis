#!/usr/bin/env python3
"""
Compute VACF from velocity.mat using an FFT-based autocorrelation.

Inputs:
- velocity.mat (with vxo, vyo, vzo shaped (nat, tsteps))
  or velocity.npz

Outputs:
- vacf.csv (time_fs, vacf)
- vacf.png (plot)

Sampling:
Velocities were dumped every 40 timesteps, with 0.25 fs per MD step.
So dt_fs = 40 * 0.25 = 10 fs. Adjust if needed.
"""

import os
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt

MAT_PATH = "velocity.mat"   # fallback to velocity.npz if not found
NPZ_PATH = "velocity.npz"

# Set your sampling parameters here
md_timestep_fs = 0.25           # fs per MD step
steps_between_dumps = 40        # saved every 40 MD steps
dt_fs = md_timestep_fs * steps_between_dumps  # 10 fs

# Trimming for speed if desired (set to None to keep full length)
MAX_TIME_STEPS = None  # e.g., 200000

def load_velocities():
    """Load vxo, vyo, vzo from .mat or .npz."""
    if os.path.exists(MAT_PATH):
        m = loadmat(MAT_PATH)
        vxo = np.array(m["vxo"])
        vyo = np.array(m["vyo"])
        vzo = np.array(m["vzo"])
    elif os.path.exists(NPZ_PATH):
        z = np.load(NPZ_PATH)
        vxo = z["vxo"]
        vyo = z["vyo"]
        vzo = z["vzo"]
    else:
        raise FileNotFoundError("velocity.mat or velocity.npz was not found.")
    return vxo, vyo, vzo

def autocorr_fft(x):
    """
    Fast autocorrelation along the last axis using FFT.
    x: (..., T)
    Returns first T lags, normalized by number of contributing samples per lag.
    """
    T = x.shape[-1]
    n = 1 << (2 * T - 1).bit_length()  # next power of two for 2T-1

    # Subtract mean along time for each series
    x = x - x.mean(axis=-1, keepdims=True)

    # FFT
    Xf = np.fft.rfft(x, n=n, axis=-1)
    Sxx = (Xf * np.conjugate(Xf)).real

    # IFFT to get autocorrelation
    ac_full = np.fft.irfft(Sxx, n=n, axis=-1)

    # Keep first T lags
    ac = ac_full[..., :T]

    # Unbiased normalization by number of samples contributing to each lag
    # shape (T,)
    norm = np.arange(T, 0, -1, dtype=np.float64)
    ac /= norm

    return ac

def main():
    print("Loading velocities...")
    vxo, vyo, vzo = load_velocities()  # shapes (nat, T)

    # Optionally trim time to speed up
    if MAX_TIME_STEPS is not None:
        vxo = vxo[:, :MAX_TIME_STEPS]
        vyo = vyo[:, :MAX_TIME_STEPS]
        vzo = vzo[:, :MAX_TIME_STEPS]

    nat, T = vxo.shape
    print(f"Data shape: nat={nat}, steps={T}, dt={dt_fs} fs")

    # Stack components as separate series: shape (nat*3, T)
    V = np.concatenate([vxo, vyo, vzo], axis=0)

    # Compute autocorrelation for each series
    ac = autocorr_fft(V)  # shape (nat*3, T)

    # Average across series
    vacf = ac.mean(axis=0)  # shape (T,)

    # Normalize by zero-lag value <v^2>
    c0 = vacf[0]
    if c0 != 0.0:
        vacf /= c0

    # Time axis in fs
    t_fs = np.arange(T) * dt_fs

    # Save CSV
    out_csv = "vacf.csv"
    np.savetxt(out_csv, np.column_stack([t_fs, vacf]), delimiter=",", header="time_fs,vacf", comments="")
    print(f"Wrote {out_csv}")

    # Plot
    plt.figure(figsize=(7,4.5))
    plt.plot(t_fs, vacf, linewidth=1.5)
    plt.xlabel("Time (fs)")
    plt.ylabel("VACF (normalized)")
    plt.title("Velocity Autocorrelation Function")
    plt.xlim(0, 700)   # limit x-axis to 0-700 fs for better visualization
    plt.tight_layout()
    plt.savefig("vacf.png", dpi=200)
    plt.close()
    print("Saved vacf.png")

if __name__ == "__main__":
    main()
