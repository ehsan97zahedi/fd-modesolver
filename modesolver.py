"""
modesolver.py -- full-vector finite-difference mode solver for 2-D
waveguide cross sections.

Solves for the guided/leaky eigenmodes of structures that are invariant
along the propagation direction x, on a Yee grid in the transverse (y, z)
plane. Works for dielectric waveguides (strip, rib, fiber-like) as well as
plasmonic structures with lossy metals.

The eigenproblem is the standard transverse-E formulation,

    P Q [Ey; Ez] = -neff^2 [Ey; Ez],

with fields ~ exp(i(kx*x - w*t)), kx = neff*k0. Loss corresponds to
Im(eps) > 0 and Im(neff) > 0; the 1/e intensity propagation length is
L = 1 / (2 k0 Im(neff)).

Boundary conditions
    y : 'bloch' (periodic with phase exp(i*ky*Ly)), 'pml', or 'pec'
    z : 'pml' or 'pec'
PML is implemented as stretched-coordinate (UPML-equivalent) absorbing
layers of thickness t_pml placed inside the computational window.

Dependencies: numpy, scipy, matplotlib.
"""

__version__ = "1.1"

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


# ======================================================================
# Materials
#
# A material is any callable n(lam_um) -> complex refractive index, with
# wavelength in microns. Three constructors are provided; anything else
# that matches the signature works too.
# ======================================================================

def const_index(n):
    """Wavelength-independent (complex) refractive index."""
    def f(lam_um):
        return complex(n)
    f.label = f"n={n}"
    return f


def table_index(wl_um, n, k=None):
    """Material from tabulated data; linear interpolation."""
    wl_um = np.asarray(wl_um, float)
    n = np.asarray(n, float)
    k = np.zeros_like(n) if k is None else np.asarray(k, float)
    order = np.argsort(wl_um)
    wl_um, n, k = wl_um[order], n[order], k[order]

    def f(lam_um):
        return np.interp(lam_um, wl_um, n) + 1j*np.interp(lam_um, wl_um, k)
    f.label = f"table ({wl_um.min():.2f}-{wl_um.max():.2f} um)"
    return f


def nk_from_csv(path):
    """
    Material from a refractiveindex.info-style CSV: a 'wl,n' block
    optionally followed by a 'wl,k' block, wavelengths in microns.
    """
    with open(path) as fh:
        text = fh.read().replace("\r", "")
    blocks, cur = {}, None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("wl,"):
            cur = line.lower().split(",")[1].strip()
            blocks[cur] = []
            continue
        if cur is not None:
            wl, val = line.split(",")[:2]
            blocks[cur].append((float(wl), float(val)))
    if "n" not in blocks:
        raise ValueError(f"no 'wl,n' block found in {path}")
    wn, nn = np.array(sorted(blocks["n"])).T
    if blocks.get("k"):
        wk, kk = np.array(sorted(blocks["k"])).T
    else:
        wk, kk = wn, np.zeros_like(nn)

    def f(lam_um):
        return np.interp(lam_um, wn, nn) + 1j*np.interp(lam_um, wk, kk)
    f.label = path
    return f


# A few common materials for convenience. Replace with your own data when
# accuracy matters; these are adequate for examples and quick estimates.

AIR = const_index(1.0)

# fused silica, Sellmeier (Malitson 1965), transparent range ~0.21-3.7 um
def silica(lam_um):
    l2 = np.asarray(lam_um, float)**2
    n2 = (1 + 0.6961663*l2/(l2 - 0.0684043**2)
            + 0.4079426*l2/(l2 - 0.1162414**2)
            + 0.8974794*l2/(l2 - 9.896161**2))
    return np.sqrt(n2) + 0j
silica.label = "SiO2 (Sellmeier)"

# crystalline silicon, coarse table after Green (2008); visible-NIR
silicon = table_index(
    [0.30, 0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55,
     0.60, 0.65, 0.70, 0.80, 1.00, 1.20, 1.55, 2.00],
    [5.00, 5.44, 6.06, 5.57, 5.06, 4.67, 4.42, 4.29, 4.08,
     3.94, 3.85, 3.78, 3.69, 3.57, 3.52, 3.48, 3.45],
    [4.17, 2.99, 1.20, 0.387, 0.235, 0.148, 0.079, 0.045, 0.028,
     0.016, 0.010, 0.006, 0.003, 0.000, 0.0, 0.0, 0.0])
silicon.label = "c-Si (Green 2008, coarse)"


# ======================================================================
# Cross-section geometry
# ======================================================================

class CrossSection:
    """
    Waveguide cross section on a rectangular window, built from a uniform
    background plus a stack of primitives (later entries override earlier
    ones). All lengths in nanometers.

    Parameters
    ----------
    Ly, Lz     : window size along y and z. With y-boundary 'bloch',
                 Ly is the lattice period.
    dy, dz     : target grid steps (snapped so the window divides evenly).
    background : material callable filling the window initially.
    y_boundary : 'bloch' | 'pml' | 'pec'
    z_boundary : 'pml' | 'pec'
    t_pml      : PML thickness (applies to every 'pml' boundary; the PML
                 occupies the outermost t_pml of the window on that side).

    Coordinates: y in [0, Ly], z in [0, Lz]. Helper methods accept
    coordinates in this frame.
    """

    def __init__(self, Ly, Lz, dy=5.0, dz=5.0, background=AIR,
                 y_boundary="bloch", z_boundary="pml", t_pml=150.0):
        if y_boundary not in ("bloch", "pml", "pec"):
            raise ValueError("y_boundary must be 'bloch', 'pml' or 'pec'")
        if z_boundary not in ("pml", "pec"):
            raise ValueError("z_boundary must be 'pml' or 'pec'")
        self.Ly, self.Lz = float(Ly), float(Lz)
        self.Ny = max(int(round(Ly/dy)), 4)
        self.Nz = max(int(round(Lz/dz)), 4)
        self.dy, self.dz = Ly/self.Ny, Lz/self.Nz
        self.y = (np.arange(self.Ny) + 0.5)*self.dy   # cell centers
        self.z = (np.arange(self.Nz) + 0.5)*self.dz
        self.background = background
        self.y_bc, self.z_bc = y_boundary, z_boundary
        self.t_pml = float(t_pml)
        self._shapes = []            # list of (mask_fn, material)

    # ---- primitives --------------------------------------------------
    def add_rect(self, y0, y1, z0, z1, material):
        """Axis-aligned rectangle [y0,y1] x [z0,z1]."""
        self._shapes.append(
            (lambda Y, Z: (Y >= y0) & (Y < y1) & (Z >= z0) & (Z < z1),
             material))
        return self

    def add_slab(self, z0, z1, material):
        """Layer spanning the full window in y (e.g. a substrate)."""
        return self.add_rect(-np.inf, np.inf, z0, z1, material)

    def add_circle(self, yc, zc, r, material):
        """Circular inclusion of radius r centered at (yc, zc)."""
        self._shapes.append(
            (lambda Y, Z: (Y - yc)**2 + (Z - zc)**2 < r**2, material))
        return self

    def add_custom(self, mask_fn, material):
        """Arbitrary region: mask_fn(Y, Z) -> boolean array."""
        self._shapes.append((mask_fn, material))
        return self

    # ---- sampling ----------------------------------------------------
    def eps(self, Y, Z, lam_um):
        """Complex relative permittivity at points (Y, Z)."""
        out = np.full(np.broadcast(Y, Z).shape,
                      self.background(lam_um)**2, dtype=complex)
        for mask_fn, mat in self._shapes:
            m = mask_fn(Y, Z)
            out[m] = mat(lam_um)**2
        return out

    def _s(self, coord, L, active, smax=4.0, p=3):
        """Stretched-coordinate PML factor along one axis."""
        s = np.ones(np.shape(coord), dtype=complex)
        if not active:
            return s
        d = self.t_pml
        lo, hi = coord < d, coord > L - d
        s[lo] += 1j*smax*((d - coord[lo])/d)**p
        s[hi] += 1j*smax*((coord[hi] - (L - d))/d)**p
        return s

    def sy(self, Y):
        return self._s(Y, self.Ly, self.y_bc == "pml")

    def sz(self, Z):
        return self._s(Z, self.Lz, self.z_bc == "pml")


# ======================================================================
# Mode container
# ======================================================================

class ModeSet:
    """Modes returned by one call to ModeSolver.solve()."""

    def __init__(self, xs, lam_nm, ky, neff, fields):
        self.xs = xs
        self.lam_nm = lam_nm
        self.ky = ky
        self.neff = np.asarray(neff)
        self.fields = fields         # list of dicts with Ex, Ey, Ez arrays

    def prop_length_um(self, i):
        """1/e intensity propagation length of mode i, in microns."""
        k0 = 2*np.pi/self.lam_nm
        im = self.neff[i].imag
        return np.inf if im <= 0 else 1e-3/(2*k0*im)

    def __repr__(self):
        head = f"{len(self.neff)} modes at lambda = {self.lam_nm:g} nm"
        if self.xs.y_bc == "bloch":
            head += f", ky = {self.ky:.5g} rad/nm"
        lines = [head]
        for i, n in enumerate(self.neff):
            lines.append(f"  [{i}]  neff = {n.real:8.4f} {n.imag:+.4f}i"
                         f"   L = {self.prop_length_um(i):8.2f} um")
        return "\n".join(lines)

    # ---- plotting ----------------------------------------------------
    def _outline(self, ax):
        """Material boundaries (white) and PML extents (dotted)."""
        xs = self.xs
        er = xs.eps(*np.meshgrid(xs.y, xs.z), self.lam_nm*1e-3).real
        vals = np.unique(np.round(er, 3))
        if len(vals) > 1:
            levels = 0.5*(vals[:-1] + vals[1:])
            ax.contour(xs.y, xs.z, er, levels=levels,
                       colors="w", linewidths=0.7)
        if xs.z_bc == "pml":
            for zb in (xs.t_pml, xs.Lz - xs.t_pml):
                ax.axhline(zb, color="w", ls=":", lw=0.7)
        if xs.y_bc == "pml":
            for yb in (xs.t_pml, xs.Ly - xs.t_pml):
                ax.axvline(yb, color="w", ls=":", lw=0.7)

    def _get(self, i, what):
        f = self.fields[i]
        if what == "|E|":
            return np.sqrt(sum(np.abs(f[c])**2 for c in ("Ex", "Ey", "Ez")))
        return f[what[3:5]].real          # 'Re(Ey)' -> 'Ey'

    def plot_gallery(self, what="|E|", figwidth=13, show=False):
        """One panel per mode; use it to identify the physical modes.
        With show=False the figure is returned without being displayed,
        e.g. for saving: fig.savefig('modes.pdf', dpi=600)."""
        n = len(self.neff)
        nc = min(n, 4)
        nr = int(np.ceil(n/nc))
        fig, axes = plt.subplots(nr, nc, figsize=(figwidth, 3.2*nr),
                                 squeeze=False)
        for i in range(nr*nc):
            ax = axes[i//nc][i % nc]
            if i >= n:
                ax.axis("off")
                continue
            ax.pcolormesh(self.xs.y, self.xs.z, self._get(i, what),
                          cmap="inferno", shading="auto", rasterized=True)
            self._outline(ax)
            ax.set_title(f"[{i}]  {self.neff[i].real:.4f}"
                         f"{self.neff[i].imag:+.4f}i", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlabel("y (nm)")
            if i % nc == 0:
                ax.set_ylabel("z (nm)")
        fig.suptitle(f"{what}, lambda = {self.lam_nm:g} nm")
        fig.tight_layout()
        if show:
            plt.show()
        return fig

    def plot_mode(self, i, show=False):
        """|E| and the real parts of the three E components for mode i.
        With show=False the figure is returned without being displayed."""
        fig, axes = plt.subplots(1, 4, figsize=(15, 4))
        for ax, what in zip(axes, ("|E|", "Re(Ey)", "Re(Ez)", "Re(Ex)")):
            F = self._get(i, what)
            if what == "|E|":
                ax.pcolormesh(self.xs.y, self.xs.z, F, cmap="inferno",
                              shading="auto")
            else:
                v = np.abs(F).max()
                ax.pcolormesh(self.xs.y, self.xs.z, F, cmap="RdBu_r",
                              vmin=-v, vmax=v, shading="auto",
                              rasterized=True)
            self._outline(ax)
            ax.set_title(what)
            ax.set_aspect("equal")
            ax.set_xlabel("y (nm)")
        axes[0].set_ylabel("z (nm)")
        fig.suptitle(f"mode [{i}]:  neff = {self.neff[i].real:.4f}"
                     f"{self.neff[i].imag:+.4f}i,  "
                     f"L = {self.prop_length_um(i):.2f} um,  "
                     f"lambda = {self.lam_nm:g} nm")
        fig.tight_layout()
        if show:
            plt.show()
        return fig


def mode_overlap(f1, f2):
    """Normalized field overlap |<E1|E2>|; used to track a mode in sweeps."""
    num = sum(np.vdot(f1[c], f2[c]) for c in ("Ex", "Ey", "Ez"))
    d1 = sum(np.vdot(f1[c], f1[c]).real for c in ("Ex", "Ey", "Ez"))
    d2 = sum(np.vdot(f2[c], f2[c]).real for c in ("Ex", "Ey", "Ez"))
    return abs(num)/np.sqrt(d1*d2)


# ======================================================================
# Solver
# ======================================================================

class ModeSolver:
    """
    Vector finite-difference mode solver on a CrossSection.

    Typical use:
        xs  = CrossSection(...); xs.add_rect(...)
        sol = ModeSolver(xs)
        ms  = sol.solve(lam_nm=1550, n_modes=6, neff_guess=2.5)
        ms.plot_gallery()
    """

    def __init__(self, xs: CrossSection):
        self.xs = xs

    # ---- 1-D difference operators -------------------------------------
    @staticmethod
    def _diff(N, d, wrap):
        """Forward/backward first differences. wrap=None gives Dirichlet
        ends; a complex number gives periodic wrap with that phase."""
        e = np.ones(N, dtype=complex)
        Df = sp.diags([-e, e[:-1]], [0, 1], (N, N), format="lil")
        Db = sp.diags([e, -e[:-1]], [0, -1], (N, N), format="lil")
        if wrap is not None:
            Df[-1, 0] = wrap
            Db[0, -1] = -1.0/wrap
        return (Df/d).tocsr(), (Db/d).tocsr()

    def _operators(self, k0, ky):
        xs = self.xs
        wrap = np.exp(1j*ky*xs.Ly) if xs.y_bc == "bloch" else None
        DyE1, DyH1 = self._diff(xs.Ny, xs.dy*k0, wrap)
        DzE1, DzH1 = self._diff(xs.Nz, xs.dz*k0, None)
        Iy = sp.identity(xs.Ny)
        Iz = sp.identity(xs.Nz)
        # flattened index: i = iz*Ny + iy
        return (sp.kron(Iz, DyE1, format="csr"),
                sp.kron(Iz, DyH1, format="csr"),
                sp.kron(DzE1, Iy, format="csr"),
                sp.kron(DzH1, Iy, format="csr"))

    def _materials(self, lam_um):
        """Permittivity/permeability diagonals at the Yee locations,
        including the PML stretch factors (UPML equivalent):
            eps_x -> eps_x sy sz,  eps_y -> eps_y sz/sy,  eps_z -> eps_z sy/sz
        and the same pattern for mu (mu = 1 everywhere).
        Yee offsets, cell (iy, iz) centered on (y, z):
            Ex (y-dy/2, z-dz/2)   Ey (y, z-dz/2)   Ez (y-dy/2, z)
            Hx (y, z)             Hy (y-dy/2, z)   Hz (y, z-dz/2)
        """
        xs = self.xs
        y, z, dy, dz = xs.y, xs.z, xs.dy, xs.dz
        Yn, Zn = np.meshgrid(y - dy/2, z - dz/2)
        Yy, Zy = np.meshgrid(y,        z - dz/2)
        Yz, Zz = np.meshgrid(y - dy/2, z)
        Yh, Zh = np.meshgrid(y,        z)

        ex = xs.eps(Yn, Zn, lam_um)*xs.sy(Yn)*xs.sz(Zn)
        ey = xs.eps(Yy, Zy, lam_um)*xs.sz(Zy)/xs.sy(Yy)
        ez = xs.eps(Yz, Zz, lam_um)*xs.sy(Yz)/xs.sz(Zz)
        mx = xs.sy(Yh)*xs.sz(Zh)
        my = xs.sz(Zz)/xs.sy(Yz)
        mz = xs.sy(Yy)/xs.sz(Zy)
        return [a.ravel() for a in (ex, ey, ez, mx, my, mz)]

    # ---- eigen-solve ---------------------------------------------------
    def solve(self, lam_nm, ky=0.0, neff_guess=None, n_modes=6,
              verbose=True):
        """
        Find n_modes eigenmodes with neff closest to neff_guess.

        Parameters
        ----------
        lam_nm     : free-space wavelength (nm)
        ky         : Bloch wavevector along y (rad/nm); only meaningful
                     when the y-boundary is 'bloch' (zone edge = pi/Ly)
        neff_guess : where the eigensolver looks. Defaults to the largest
                     real material index in the window, which targets the
                     most-confined modes. For surface plasmons a guess
                     just above the dielectric index usually works better.
        """
        xs = self.xs
        if xs.y_bc != "bloch" and ky != 0.0:
            raise ValueError("ky is only meaningful with y_boundary='bloch'")
        lam_um = lam_nm*1e-3
        k0 = 2*np.pi/lam_nm
        if neff_guess is None:
            er = xs.eps(*np.meshgrid(xs.y, xs.z), lam_um).real
            neff_guess = np.sqrt(er.max())*0.98

        DyE, DyH, DzE, DzH = self._operators(k0, ky)
        ex, ey, ez, mx, my, mz = self._materials(lam_um)
        iex, imx = sp.diags(1/ex), sp.diags(1/mx)
        EY, EZ = sp.diags(ey), sp.diags(ez)
        MY, MZ = sp.diags(my), sp.diags(mz)

        # gamma [Ey;Ez] = P [Hy;Hz],  gamma [Hy;Hz] = Q [Ey;Ez],
        # gamma = i*neff  =>  P Q et = -neff^2 et
        P = sp.bmat([[-DyE @ iex @ DzH,        MZ + DyE @ iex @ DyH],
                     [-(MY + DzE @ iex @ DzH), DzE @ iex @ DyH]], "csr")
        Q = sp.bmat([[-DyH @ imx @ DzE,        EZ + DyH @ imx @ DyE],
                     [-(EY + DzH @ imx @ DzE), DzH @ imx @ DyE]], "csr")
        A = (P @ Q).tocsc()

        vals, vecs = spla.eigs(A, k=n_modes, sigma=-(neff_guess**2))
        neff = np.sqrt(-vals + 0j)
        # choose the forward-propagating branch: decaying (Im > 0), and for
        # (nearly) lossless modes where Im ~ 0, positive real part
        neff = np.where(neff.imag < 0, -neff, neff)
        tiny = np.abs(neff.imag) < 1e-8 + 1e-6*np.abs(neff.real)
        neff = np.where((neff.real < 0) & tiny, -neff, neff)

        order = np.argsort(-neff.real)
        neff, vecs = neff[order], vecs[:, order]

        N = xs.Ny*xs.Nz
        fields = []
        for m in range(len(neff)):
            et = vecs[:, m]
            ht = Q @ et/(1j*neff[m])
            f = {"Ey": et[:N], "Ez": et[N:],
                 "Ex": (DyH @ ht[N:] - DzH @ ht[:N])/ex}
            f = {c: v.reshape(xs.Nz, xs.Ny) for c, v in f.items()}
            scale = max(np.abs(f[c]).max() for c in f)
            fields.append({c: v/scale for c, v in f.items()})

        ms = ModeSet(xs, lam_nm, ky, neff, fields)
        if verbose:
            print(ms)
        return ms

    # ---- sweeps ---------------------------------------------------------
    def _track(self, points, solve_kw_fn, ref_field, neff_start,
               n_modes, verbose):
        """Shared engine for the two sweeps: at each point, solve and pick
        the mode with the largest field overlap with the previous step."""
        ref, guess = ref_field, neff_start
        neffs, sets = [], []
        for pt in points:
            kw = solve_kw_fn(pt, guess)
            ms = self.solve(n_modes=n_modes, verbose=False, **kw)
            ov = [mode_overlap(ref, f) for f in ms.fields]
            j = int(np.argmax(ov))
            ref, guess = ms.fields[j], ms.neff[j].real
            neffs.append(ms.neff[j])
            sets.append(ms)
            if verbose:
                warn = "" if ov[j] > 0.5 else "   ** low overlap, check **"
                print(f"  {pt:>10.4g}  ->  neff = {neffs[-1].real:8.4f}"
                      f"{neffs[-1].imag:+.4f}i   (mode [{j}], "
                      f"overlap {ov[j]:.2f}){warn}")
        return np.array(neffs), sets

    def sweep_wavelength(self, wavelengths, track, verbose=True):
        """
        neff(lambda) for one mode, tracked by field overlap.

        track : (ModeSet, index) -- the mode to follow, from a previous
                solve. The sweep keeps the same ky as that ModeSet.
        """
        ms0, i0 = track
        return self._track(
            np.atleast_1d(wavelengths),
            lambda lam, g: dict(lam_nm=lam, ky=ms0.ky, neff_guess=g),
            ms0.fields[i0], ms0.neff[i0].real,
            n_modes=max(len(ms0.neff), 6), verbose=verbose)

    def sweep_ky(self, ky_values, track, verbose=True):
        """
        Dispersion neff(ky) for one mode (Bloch boundary only), tracked by
        field overlap. ky in rad/nm; the Brillouin-zone edge is pi/Ly.
        """
        if self.xs.y_bc != "bloch":
            raise ValueError("sweep_ky requires y_boundary='bloch'")
        ms0, i0 = track
        return self._track(
            np.atleast_1d(ky_values),
            lambda ky, g: dict(lam_nm=ms0.lam_nm, ky=ky, neff_guess=g),
            ms0.fields[i0], ms0.neff[i0].real,
            n_modes=max(len(ms0.neff), 6), verbose=verbose)


def export(fig, basename, formats=("pdf", "svg", "png"), dpi=600):
    """Save a figure for publication: vector pdf/svg (field maps embedded
    as high-dpi raster), png for web use. Example: export(fig, "te0")."""
    for ext in formats:
        fig.savefig(f"{basename}.{ext}", dpi=dpi, bbox_inches="tight")
    print("saved: " + ", ".join(f"{basename}.{ext}" for ext in formats))
