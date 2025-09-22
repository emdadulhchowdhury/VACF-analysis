This repository provides two Python scripts to replicate a common workflow used in molecular dynamics (MD) analysis:

	1. Extracting Oxygen atom velocities from a LAMMPS velocity dump file.

	2. Computing the Velocity Autocorrelation Function (VACF) using Fast Fourier Transform (FFT).

This workflow is typically applied to water systems where only oxygen atom velocities are tracked. The VACF is a useful statistical measure that connects microscopic dynamics with transport properties such as diffusion.

Files:

	1. extract_oxygen_velocities.py

	Reads a LAMMPS dump.velocity file. 
	Automatically detects the number of Oxygen atoms and the number of time steps. 
	Extracts velocity components (vx, vy, vz) of Oxygen atoms at each frame. 
	Saves the data into:

		velocity.mat (MATLAB v5 format)

		velocity.npz (NumPy format)

	2. vacf_fft.py

	Loads the velocity data from velocity.mat or velocity.npz.

	Computes the VACF using FFT-based autocorrelation.

	Normalizes the VACF by its zero-lag value.

	Saves results to:

		vacf.csv (time in fs and normalized VACF values)

		vacf.png (plot of VACF vs time, limited to 0-700 fs on the x-axis)