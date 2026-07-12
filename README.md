[README.md](https://github.com/user-attachments/files/29944866/README.md)
# fd-modesolver

Full-vector finite-difference mode solver for 2-D waveguide cross sections,
in a single Python file. Computes the complex effective indices and field
profiles of structures that are invariant along the propagation direction —
dielectric waveguides (strip, rib, buried) as well as plasmonic structures
with lossy, dispersive metals.

## Features

- Vector eigenmode analysis on a Yee grid (transverse-E formulation),
  sparse shift-invert eigensolver — only the modes near a chosen index
  guess are computed
- Boundary conditions per axis: Bloch-periodic (with transverse Bloch
  vector `ky`), stretched-coordinate PML, or PEC — so both isolated
  waveguides and periodic gratings / lattices are handled
- Composable geometry: background + slabs, rectangles, circles, or
  arbitrary masks
- Materials as plain functions of wavelength; constructors for constants,
  tabulated data, and refractiveindex.info CSV exports; complex (lossy)
  indices supported throughout
- Mode tracking by field overlap for wavelength sweeps and Bloch-vector
  (dispersion) sweeps, with a per-step confidence report
- Complex `neff` with the 1/e propagation length reported per mode; leaky
  modes (e.g. above a high-index substrate) handled through the PML

## Requirements

numpy, scipy, matplotlib. No compiled extensions.

```
pip install numpy scipy matplotlib
```

## Quick start

```python
from modesolver import CrossSection, ModeSolver, AIR, silica, silicon

# 500 x 220 nm silicon strip on oxide, air-clad
xs = CrossSection(Ly=2600, Lz=2200, dy=20, dz=20, background=AIR,
                  y_boundary="pml", z_boundary="pml", t_pml=400)
xs.add_slab(0, 900, silica)
xs.add_rect(1050, 1550, 900, 1120, silicon)

modes = ModeSolver(xs).solve(lam_nm=1550, neff_guess=2.8, n_modes=4)
modes.plot_gallery()          # inspect and pick the physical modes
```

`mode_analysis.ipynb` walks through this example and a periodic plasmonic
grating, including wavelength sweeps, group index, and the dispersion of a
grating mode across the Brillouin zone.

## Method

The solver discretizes the cross section on a 2-D Yee grid and solves the
standard transverse-E eigenproblem

```
P Q [Ey; Ez] = -neff^2 [Ey; Ez]
```

where `P` and `Q` contain the transverse curl operators and the (PML-
stretched) material tensors. Fields follow the physics convention
`exp(i(kx x - w t))`; absorption corresponds to `Im(eps) > 0` and
`Im(neff) > 0`. See e.g. Zhu & Brown, *Opt. Express* **10**, 853 (2002),
and Fallahkhair, Li & Murphy, *J. Lightwave Technol.* **26**, 1423 (2008)
for the formulation family.

## Validation

- Flat silver/air interface: surface-plasmon index matches the analytic
  dispersion `sqrt(eps_m/(eps_m+1))` to ~0.4% at a 1.25 nm grid.
- 500 x 220 nm air-clad SOI strip at 1550 nm: fundamental quasi-TE mode
  `neff = 2.39`, consistent with published benchmarks.
- Periodic silver gratings: mode indices and Brillouin-zone dispersion
  consistent with independent COMSOL mode analyses of the same structures.

Plasmonic modes converge slowly at metal corners (field singularities);
always confirm grid convergence for quantitative work.

## Data

`Hagemann.csv` contains silver n,k data (Hagemann, Gudat & Kunz, 1975;
refractiveindex.info export format, wavelength in microns) used by the
grating example. Any material in the same CSV format can be loaded with
`nk_from_csv`.

## License

MIT — see `LICENSE`.
