#!/usr/bin/env python3
"""
Extract Oxygen velocities from a LAMMPS 'dump.velocity' and save to velocity.mat.

Assumes dump style like:
ITEM: TIMESTEP
<step>
ITEM: NUMBER OF ATOMS
<N>
ITEM: BOX BOUNDS ...
<3 lines>
ITEM: ATOMS id type vx vy vz
<N rows>

The file is supposed to contain only O atoms already (group O).
It reads nat and number of frames automatically.
"""

import os
import re
import numpy as np
from scipy.io import savemat

DUMP_PATH = "dump.velocity"
OUT_MAT   = "velocity.mat"
OUT_NPZ   = "velocity.npz"

def count_frames_fast(path):
    """Count 'ITEM: TIMESTEP' occurrences to get total frames."""
    pat = re.compile(rb"ITEM:\s+TIMESTEP")
    count = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            count += len(pat.findall(chunk))
    return count

def read_nat_from_first_frame(path):
    """Read nat from the first frame."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        # Skip first 3 lines:
        # 1: ITEM: TIMESTEP
        # 2: <step>
        # 3: ITEM: NUMBER OF ATOMS
        for _ in range(3):
            f.readline()
        # Next line is nat
        nat_line = f.readline().strip()
        nat = int(float(nat_line))
    return nat

def extract_velocities(path, nat, tsteps):
    """
    Read vx, vy, vz for each frame. Shape (nat, tsteps).
    Skips 9 header lines per frame, then read 'nat' rows of 5 cols: id type vx vy vz.
    """
    vxo = np.zeros((nat, tsteps), dtype=np.float64)
    vyo = np.zeros((nat, tsteps), dtype=np.float64)
    vzo = np.zeros((nat, tsteps), dtype=np.float64)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for i in range(tsteps):
            # Skip 9 header lines
            # TIMESTEP, value,
            # NUMBER OF ATOMS, value,
            # BOX BOUNDS (1), (2), (3),
            # ATOMS header
            for _ in range(9):
                line = f.readline()
                if not line:
                    raise RuntimeError(f"Unexpected EOF while skipping header at frame {i+1}/{tsteps}")

            # Read nat lines of data
            # Columns: id type vx vy vz
            # We only need columns 3,4,5 -> vx, vy, vz
            vx = np.empty(nat, dtype=np.float64)
            vy = np.empty(nat, dtype=np.float64)
            vz = np.empty(nat, dtype=np.float64)
            for j in range(nat):
                line = f.readline()
                if not line:
                    raise RuntimeError(f"Unexpected EOF reading atom rows at frame {i+1}")
                parts = line.split()
                if len(parts) < 5:
                    raise RuntimeError(f"Bad atom line at frame {i+1}: {line}")
                # parts[2:5] are vx, vy, vz
                vx[j] = float(parts[2])
                vy[j] = float(parts[3])
                vz[j] = float(parts[4])

            # Store as-is (already oxygen only)
            vxo[:, i] = vx
            vyo[:, i] = vy
            vzo[:, i] = vz

    return vxo, vyo, vzo

def main():
    if not os.path.exists(DUMP_PATH):
        raise FileNotFoundError(f"{DUMP_PATH} not found in the current folder.")

    print(f"Analyzing {DUMP_PATH} to determine dimensions...")
    nat = read_nat_from_first_frame(DUMP_PATH)
    tsteps = count_frames_fast(DUMP_PATH)
    print(f"--> Found {nat} Oxygen atoms and {tsteps} time steps.")

    print("Reading velocity data...")
    vxo, vyo, vzo = extract_velocities(DUMP_PATH, nat, tsteps)
    print("Finished reading data.")

    print(f"Saving {OUT_MAT} and {OUT_NPZ} ...")
    # MATLAB v5 .mat (works in MATLAB; v7.3 not used here)
    savemat(OUT_MAT, {"vxo": vxo, "vyo": vyo, "vzo": vzo})
    # Also save a NumPy version for convenience
    np.savez_compressed(OUT_NPZ, vxo=vxo, vyo=vyo, vzo=vzo)

    print("Success!")
    print(f"Created {OUT_MAT} and {OUT_NPZ}")

if __name__ == "__main__":
    main()
