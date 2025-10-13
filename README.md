# NOSB Peridynamic Toy

This project simulates a toy non-ordinary state-based peridynamic in Python.

## Setup Instructions

### 1. Create the Conda Environment

Make sure you have [Anaconda](https://www.anaconda.com/products/distribution) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed.

Open a terminal (cmd on Windows) and navigate to the project directory.

Create the environment using the provided `environment.yml` file:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate nosb_toy
```

### 2. Run the Simulation

Once the environment is activated, run the main script:

```bash
python nosb.py
```

### 3. Output Files

Simulation output files will be saved in the `output/` directory as `.xyz` files. These files can be visualized using ovito.

## Problem Description

This models the elastic deformation of a cube. The system begins with a cube stretched along the x-axis. The cube returns to it's undeformed state.

<div align="center">
    <img src="figures/nosb_toy.gif" alt="Stretched cube returning to undeformed state">
</div>

With no damping, the cube oscillates indefinitely.

<div align="center">
    <img src="figures/nosb_toy_nodamping.gif" alt="Stretch cube oscillating indefinitely">
</div>

With less exaggeration:

<div align="center">
    <img src="figures/nosb_toy_nodamping_less_exaggeration.gif" alt="Stretch cube subtly oscillating indefinitely">
</div>