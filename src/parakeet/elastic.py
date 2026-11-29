#
# parakeet.elastic.py
#
# Copyright (C) 2026 Diamond Light Source and Rosalind Franklin Institute
#
# This code is distributed under the GPLv3 license, a copy of
# which is included in the root directory of this package.
#
"""
Elastic scattering that a multislice grid cannot hold.

A grid of spacing dx holds spatial frequencies only to its Nyquist frequency
q_N = 1/(2 dx), that is scattering angles to theta_g = lambda q_N (6.56 mrad at
300 kV and 1.5 A/px). A material scatters beyond that as well, and with the
band-limited potential (MULTEM_BANDLIMITED_POTENTIAL=1) the engine also
attenuates what it does draw, by its window W(q): flat to q_N/2, a raised
cosine to zero at q_N. Kinematically the simulation therefore scatters
W(q)^2 dsigma/dOmega below q_N and nothing above, and every electron the real
material would scatter beyond that is kept in the exit wave instead.

This module gives, per material, the cross-section the simulation leaves out,
split by the objective aperture's acceptance q_acc = beta / lambda:

    lost:  int_{q > q_acc} (1 - w(q)) dsigma    (outside the aperture)
    band:  int_{q < q_acc} (1 - w(q)) dsigma    (inside it; displaced, not lost)

with w(q) = W(q)^2 below q_N and 0 above. With no aperture, q_acc is infinite
and everything is band.

The cross-section is that of independent atoms. The default model, "iam",
uses the five-Gaussian electron scattering factors of International Tables
for Crystallography Vol. C, Table 4.3.2.2 (Peng et al. 1996, Acta Cryst A52,
257), as gemmi ships them, with the relativistic factor gamma^2:
dsigma/dOmega = gamma^2 |f(s)|^2, s = theta / (2 lambda) = q / 2. The fit is
valid to s = 2 1/A; beyond it the Gaussians fall faster than the real
theta^-4 tail, so the cross-section there is underestimated
(`tail_fraction` reports how much lies there). "lenz" is the screened
Rutherford form (Egerton, Electron Energy-Loss Spectroscopy in the Electron
Microscope, 3rd edn, sec. 3.1), the analytic check.

A material may carry an MD/IAM ratio table (`ratio_table`, from the
material's sq_ratio setting): R(q) then multiplies the independent-atom
dsigma/dq, and the missing cross-sections are integrated numerically. Without
a table nothing changes.

Stated approximations: atoms scatter independently (S(q) = 1; the
intermolecular structure factor and bonding are left out), except where a
ratio table is given; the part inside
the grid is taken to be what the material's random field already draws, which
holds for a texture calibrated to the material (the water presets) and not
for a placeholder; scattering is single and kinematic, and losses multiply.

"""

import math

import numpy as np

__all__ = [
    "wavelength",
    "gamma",
    "grid_q",
    "window",
    "cross_section",
    "missing_cross_sections",
    "water_number_density",
    "tail_fraction",
    "band_rings",
    "halo",
    "ratio_table",
    "RatioTable",
    "MODELS",
]

MODELS = ("iam", "lenz")

# Physical constants (CODATA 2018)
ELECTRON_REST_ENERGY_KEV = 510.99895
BOHR_RADIUS_A = 0.529177210903
AVOGADRO = 6.02214076e23
WATER_MOLAR_MASS = 18.01528  # g/mol

# The upper limit of validity of the Table 4.3.2.2 fit, s = sin(theta)/lambda
PENG_S_MAX = 2.0  # 1/A

# With no aperture the halo's rings are sampled to this q; the weight beyond is
# far below band_rings' default tail cut
HALO_Q_MAX = 16.0  # 1/A

# The halo's coarse canvas, padded for the widest ring that can land, is at
# most this many coarse pixels across
MAX_HALO_CANVAS = 4096

ATOMIC_NUMBER = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "Na": 11,
    "Mg": 12,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "K": 19,
    "Ca": 20,
    "Fe": 26,
    "Zn": 30,
    "Au": 79,
}


def wavelength(energy_kev):
    """The relativistic electron wavelength (A) at a beam energy (keV)"""
    v = energy_kev * 1e3
    return 12.2643247 / math.sqrt(v * (1 + 0.978476e-6 * v))


def gamma(energy_kev):
    """The relativistic mass factor m/m0 at a beam energy (keV)"""
    return 1 + energy_kev / ELECTRON_REST_ENERGY_KEV


def grid_q(pixel_size):
    """The grid's Nyquist frequency q_N = 1/(2 dx) (1/A)"""
    return 0.5 / pixel_size


def window(q, pixel_size):
    """
    The band-limited potential's window W(q) (python-multem README): 1 to
    q_N/2, a raised cosine to 0 at q_N, 0 beyond

    """
    q = np.asarray(q, dtype="float64")
    qn = grid_q(pixel_size)
    q1 = 0.5 * qn
    w = np.where(q <= q1, 1.0, 0.5 * (1 + np.cos(np.pi * (q - q1) / (qn - q1))))
    return np.where(q >= qn, 0.0, w)


def _peng(element):
    import gemmi

    c = gemmi.Element(element).c4322
    a, b = np.asarray(c.a, dtype="float64"), np.asarray(c.b, dtype="float64")
    if not np.any(a):
        raise ValueError(
            "no electron scattering factors (Table 4.3.2.2) for element %r" % element
        )
    return a, b


def _iam_closed(element, lam, g, q_lo, q_hi):
    """int_{q_lo}^{q_hi} gamma^2 f(s)^2 dOmega, closed form (A^2)"""
    a, b = _peng(element)
    s_lo = 0.5 * q_lo
    B = b[:, None] + b[None, :]
    aa = a[:, None] * a[None, :]
    term_lo = np.exp(-B * s_lo**2) / (2 * B)
    term_hi = 0.0 if not np.isfinite(q_hi) else np.exp(-B * (0.5 * q_hi) ** 2) / (2 * B)
    # dOmega = 2 pi theta dtheta = 2 pi lam^2 q dq = 8 pi lam^2 s ds
    return float(8 * np.pi * lam**2 * g**2 * np.sum(aa * (term_lo - term_hi)))


def _lenz_closed(element, lam, g, q_lo, q_hi):
    """The Lenz (screened Rutherford) cross-section between q_lo and q_hi (A^2)"""
    Z = ATOMIC_NUMBER[element]
    k0 = 2 * np.pi / lam
    theta0 = Z ** (1.0 / 3.0) / (k0 * BOHR_RADIUS_A)
    pre = 4 * np.pi * g**2 * Z**2 / (BOHR_RADIUS_A**2 * k0**4)
    t_lo = lam * q_lo
    hi = 0.0 if not np.isfinite(q_hi) else 1.0 / ((lam * q_hi) ** 2 + theta0**2)
    return float(pre * (1.0 / (t_lo**2 + theta0**2) - hi))


def _dsigma_dq(element, lam, g, q, model):
    """dsigma/dq (A^2 A), for the numerical part"""
    q = np.asarray(q, dtype="float64")
    if model == "iam":
        a, b = _peng(element)
        s = 0.5 * q
        f = np.sum(a[:, None] * np.exp(-b[:, None] * s[None, :] ** 2), axis=0)
        return g**2 * f**2 * 2 * np.pi * lam**2 * q
    Z = ATOMIC_NUMBER[element]
    k0 = 2 * np.pi / lam
    theta0 = Z ** (1.0 / 3.0) / (k0 * BOHR_RADIUS_A)
    pre = 4 * g**2 * Z**2 / (BOHR_RADIUS_A**2 * k0**4)
    theta = lam * q
    return pre / (theta**2 + theta0**2) ** 2 * 2 * np.pi * lam**2 * q


def cross_section(element, energy_kev, q_lo, q_hi=np.inf, model="iam"):
    """
    The elastic cross-section of one atom between spatial frequencies q_lo and
    q_hi (1/A; scattering angle theta = lambda q), A^2

    Args:
        element: The element symbol
        energy_kev: The beam energy (keV)
        q_lo, q_hi: The limits (q_hi may be inf)
        model: "iam" (Table 4.3.2.2 scattering factors) or "lenz"

    """
    if model not in MODELS:
        raise ValueError("elastic model must be one of %s" % (MODELS,))
    if not (0 <= q_lo <= q_hi):
        raise ValueError("cross_section needs 0 <= q_lo <= q_hi")
    lam = wavelength(energy_kev)
    g = gamma(energy_kev)
    closed = _iam_closed if model == "iam" else _lenz_closed
    return closed(element, lam, g, q_lo, q_hi)


def _windowed_part(element, lam, g, q_lo, q_hi, pixel_size, model, n=256):
    """int over [q_lo, q_hi] within the window's slope of W(q)^2 dsigma (A^2)"""
    qn = grid_q(pixel_size)
    q1 = 0.5 * qn
    lo, hi = max(q_lo, q1), min(q_hi, qn)
    flat_hi = min(q_hi, q1)
    total = 0.0
    if flat_hi > q_lo:  # W = 1 below q_N/2
        closed = _iam_closed if model == "iam" else _lenz_closed
        total += closed(element, lam, g, q_lo, flat_hi)
    if hi > lo:
        x, w = np.polynomial.legendre.leggauss(n)
        q = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
        total += float(
            0.5
            * (hi - lo)
            * np.sum(
                w * window(q, pixel_size) ** 2 * _dsigma_dq(element, lam, g, q, model)
            )
        )
    return total


def missing_cross_sections(
    number_density, energy_kev, pixel_size, q_acc=np.inf, model="iam", ratio=None
):
    """
    The inverse mean free paths (1/A) of the elastic scattering a band-limited
    multislice simulation of a material leaves out, outside and inside an
    aperture

    Args:
        number_density: Element -> atoms per A^3
        energy_kev: The beam energy (keV)
        pixel_size: The simulation's grid spacing (A)
        q_acc: The aperture's acceptance beta / lambda (1/A); inf with none
        model: "iam" or "lenz"
        ratio: An MD/IAM ratio table (`RatioTable`) multiplying the
            independent-atom dsigma/dq; None (the default) for independent atoms

    Returns:
        (mu_lost, mu_band): 1/lambda for scattering beyond q_acc and below it

    """
    if model not in MODELS:
        raise ValueError("elastic model must be one of %s" % (MODELS,))
    if not q_acc > 0:
        raise ValueError("the aperture's acceptance must be positive")
    if ratio is not None:
        return _missing_with_ratio(
            number_density, energy_kev, pixel_size, q_acc, model, ratio
        )
    lam = wavelength(energy_kev)
    g = gamma(energy_kev)
    closed = _iam_closed if model == "iam" else _lenz_closed
    mu_lost = 0.0
    mu_band = 0.0
    for element, n in number_density.items():
        if n < 0:
            raise ValueError("negative number density for %s" % element)
        if n == 0:
            continue
        # What the simulation draws itself (W^2 dsigma below q_N) it scatters
        # itself, and below q_acc Parakeet's aperture mask removes its share
        if np.isfinite(q_acc):
            mu_lost += n * (
                closed(element, lam, g, q_acc, np.inf)
                - _windowed_part(element, lam, g, q_acc, np.inf, pixel_size, model)
            )
        mu_band += n * (
            closed(element, lam, g, 0.0, q_acc)
            - _windowed_part(element, lam, g, 0.0, q_acc, pixel_size, model)
        )
    return mu_lost, mu_band


def tail_fraction(number_density, energy_kev, q_lo, model="iam"):
    """
    The share of the cross-section above q_lo that lies beyond the Table
    4.3.2.2 fit's validity (s > 2 1/A, q > 4 1/A), where the fit
    underestimates it. Weighted by the number density.

    """
    q_max = 2 * PENG_S_MAX
    above = 0.0
    beyond = 0.0
    for element, n in number_density.items():
        above += n * cross_section(element, energy_kev, q_lo, np.inf, model)
        beyond += n * cross_section(
            element, energy_kev, max(q_lo, q_max), np.inf, model
        )
    return beyond / above if above > 0 else 0.0


def water_number_density(density):
    """H2O at a mass density (g/cm^3): element -> atoms per A^3"""
    n = density * AVOGADRO / WATER_MOLAR_MASS * 1e-24
    return {"H": 2 * n, "O": n}


def band_rings(
    number_density,
    energy_kev,
    pixel_size,
    q_acc,
    c_10,
    c_30_A,
    model="iam",
    n=4000,
    keep=1 - 1e-5,
    ratio=None,
):
    """
    Where the band's electrons land: the scattering the aperture passes but
    the grid cannot hold, as rings about the pixel it left. An electron
    scattered to q is displaced, in geometric optics, by the gradient of the
    aberration function, r(q) = lambda q |c_10 + C_s lambda^2 q^2| (Parakeet's
    chi = -(pi lambda c_10 q^2 + pi/2 lambda^3 C_s q^4)); its weight is the
    material's (1 - W(q)^2) dsigma/dq.

    Args:
        number_density: Element -> atoms per A^3
        energy_kev: The beam energy (keV)
        pixel_size: The grid spacing (A)
        q_acc: The aperture's acceptance (1/A); inf with none
        c_10: The frame's defocus (A, Parakeet's sign)
        c_30_A: The spherical aberration (A)
        model: "iam" or "lenz"
        n: The number of q samples
        keep: The share of the band's weight to resolve; the rest, the far
            tail, is reported and treated as lost
        ratio: An MD/IAM ratio table (`RatioTable`) multiplying dsigma/dq;
            None (the default) for independent atoms

    Returns:
        (r, w, record): ring radii (A) and weights (1/A, summing to mu_band
        less the tail), and the q range and tail share

    """
    lam = wavelength(energy_kev)
    g = gamma(energy_kev)
    qn = grid_q(pixel_size)
    q_lo = 0.5 * qn  # W = 1 below: nothing missing there
    q_hi = q_acc if np.isfinite(q_acc) else HALO_Q_MAX
    if q_hi <= q_lo:
        return np.zeros(0), np.zeros(0), {"q": [q_lo, q_hi], "tail_share": 0.0}
    q = np.geomspace(q_lo, q_hi, n + 1)
    dq = np.diff(q)
    qc = 0.5 * (q[1:] + q[:-1])
    dens = np.zeros_like(qc)
    for element, nd in number_density.items():
        dens += nd * _dsigma_dq(element, lam, g, qc, model)
    if ratio is not None:
        dens = dens * ratio(qc)
    w = dens * (1 - window(qc, pixel_size) ** 2) * dq
    _, total = missing_cross_sections(
        number_density, energy_kev, pixel_size, q_acc, model, ratio=ratio
    )
    if total <= 0 or w.sum() <= 0:
        return np.zeros(0), np.zeros(0), {"q": [q_lo, q_hi], "tail_share": 0.0}
    # Rescale the quadrature to the closed form, then cut the far tail
    w *= total / w.sum()
    c = np.cumsum(w) / total
    m = int(np.searchsorted(c, keep)) + 1
    r = lam * qc[:m] * np.abs(c_10 + c_30_A * lam**2 * qc[:m] ** 2)
    record = {
        "q": [float(q_lo), float(qc[m - 1])],
        "r_A": [float(r.min()), float(r.max())],
        "tail_share": float(1 - w[:m].sum() / total),
    }
    return r, w[:m], record


# ---------------------------------------------------------------------------
# MD/IAM ratio tables (isotropic orientation)

RATIO_AXES = ("x", "y", "z")

# s = <sin^2 theta_n> for an isotropic material: R_eff is then the equal
# three-axis mean of the projection entries
ISOTROPIC_S = 2.0 / 3.0

# A projection entry from a slab of thickness t is a pure q-perpendicular
# section only for q >> 1/t; the table is trusted for q >= RATIO_Q_MIN_FACTOR / t
RATIO_Q_MIN_FACTOR = 4.0

# Gauss-Legendre points per interval between breakpoints (knots, q_N/2, q_N,
# q_acc): R is linear there and dsigma (1 - W^2) smooth
_RATIO_GL_POINTS = 8


def _axis_function(q_knots, r_knots):
    """R(q) of one axis: linear between knots, the first knot's value held
    below it, 1 above the last (S -> 1 at large q)"""
    qk = np.asarray(q_knots, dtype="float64")
    rk = np.asarray(r_knots, dtype="float64")

    def f(q):
        return np.interp(np.asarray(q, dtype="float64"), qk, rk, left=rk[0], right=1.0)

    return f


def effective_ratio(e_x, e_y, e_z, s):
    """
    R_eff = E_z + s (E_xy - E_z), E_xy = (E_x + E_y) / 2, for projection
    entries (axis a = slab normal = beam): E_z is the face-on spectrum and
    E_x, E_y the edge-on ones; s = <sin^2 theta_n> over the material's volume
    (2/3 isotropic). Equal entries give E_z exactly, whatever s

    """
    e_xy = 0.5 * (e_x + e_y)
    return e_z + s * (e_xy - e_z)


class RatioTable:
    """
    A material's MD/IAM ratio table: projection entries per axis (x, y in the
    plane of a membrane, z its normal), q in 1/A (q = 1/d, no 2 pi). Called
    with q, it returns R_eff(q) for its orientation weight s

    """

    def __init__(self, axes, dz_eff_A, s=ISOTROPIC_S, provenance=None):
        missing = [a for a in RATIO_AXES if a not in axes]
        if missing:
            raise ValueError("ratio table: axes %s missing" % ", ".join(missing))
        self.axes = {}
        for a in RATIO_AXES:
            q = np.asarray(axes[a]["q"], dtype="float64")
            r = np.asarray(axes[a]["R"], dtype="float64")
            if q.ndim != 1 or q.shape != r.shape or len(q) < 2:
                raise ValueError(
                    "ratio table: axis %s needs q and R of one length >= 2" % a
                )
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(r))):
                raise ValueError("ratio table: axis %s has non-finite values" % a)
            if q[0] <= 0 or np.any(np.diff(q) <= 0):
                raise ValueError(
                    "ratio table: axis %s q must start above 0 and increase" % a
                )
            if np.any(r < 0):
                raise ValueError("ratio table: axis %s R must not be negative" % a)
            self.axes[a] = (q, r)
        self.dz_eff_A = {a: float(dz_eff_A[a]) for a in RATIO_AXES}
        if min(self.dz_eff_A.values()) <= 0:
            raise ValueError("ratio table: dz_eff_A must be positive")
        self.s = float(s)
        self.provenance = dict(provenance or {})
        self._f = {a: _axis_function(*self.axes[a]) for a in RATIO_AXES}
        self.q_min = RATIO_Q_MIN_FACTOR / min(self.dz_eff_A.values())
        self.q_last = max(q[-1] for q, _ in self.axes.values())
        self.knots = np.unique(np.concatenate([q for q, _ in self.axes.values()]))

    def __call__(self, q):
        return effective_ratio(
            self._f["x"](q), self._f["y"](q), self._f["z"](q), self.s
        )

    def anisotropy(self, q):
        """E_xy - E_z: how much s can move R_eff at q"""
        return 0.5 * (self._f["x"](q) + self._f["y"](q)) - self._f["z"](q)

    def record(self, number_density, energy_kev, pixel_size, q_acc, model="iam"):
        """Provenance and the band-integrated effect of the table"""
        qn = grid_q(pixel_size)
        lo = 0.5 * qn
        lost_r, band_r = _missing_with_ratio(
            number_density, energy_kev, pixel_size, q_acc, model, self
        )
        lost_i, band_i = missing_cross_sections(
            number_density, energy_kev, pixel_size, q_acc, model
        )
        hi_band = q_acc if np.isfinite(q_acc) else np.inf
        aniso = _ratio_integral(
            number_density,
            energy_kev,
            pixel_size,
            0.0,
            hi_band,
            model,
            self.anisotropy,
            self,
        )
        first = {a: float(self.axes[a][0][0]) for a in RATIO_AXES}
        return {
            "orientation_s": self.s,
            "q_units": "inv_angstrom (q = 1/d)",
            "entries": "projection",
            "dz_eff_A": self.dz_eff_A,
            "q_min": self.q_min,
            "band_lower_edge_q": lo,
            "band_below_q_min": bool(lo < self.q_min),
            "first_knot_q": first,
            "held_below_first_knot": {a: [lo, q] for a, q in first.items() if q > lo},
            "last_knot_q": {a: float(self.axes[a][0][-1]) for a in RATIO_AXES},
            "last_knot_R_minus_1": {
                a: float(self.axes[a][1][-1] - 1) for a in RATIO_AXES
            },
            "band_ratio": band_r / band_i if band_i > 0 else None,
            "lost_ratio": lost_r / lost_i if lost_i > 0 else None,
            "band_anisotropy_xy_minus_z": aniso / band_i if band_i > 0 else None,
            "iam_basis": "the ratio multiplies Table 4.3.2.2 (Peng) dsigma/dq; "
            "its denominator is the IAM of the table's source",
            "provenance": self.provenance,
        }


def ratio_table(setting, s=None):
    """
    A `RatioTable` from a material's sq_ratio setting (a dict, as the config
    validates it). For `orientation: isotropic` s is 2/3; for `region_normal`
    s must be given (the frame's orientation weight,
    parakeet.sample._regions.orientation_weight), and the table's z axis must
    be the membrane normal (normal_axis z)

    """
    if setting is None:
        return None
    if setting.get("entries") != "projection":
        raise ValueError("sq_ratio: entries must be 'projection'")
    if setting.get("q_units") != "inv_angstrom":
        raise ValueError("sq_ratio: q_units must be 'inv_angstrom' (q = 1/d)")
    orientation = setting.get("orientation")
    if orientation == "isotropic":
        if s is not None and s != ISOTROPIC_S:
            raise ValueError("sq_ratio: an isotropic table takes s = 2/3, not %r" % s)
        s = ISOTROPIC_S
    elif orientation == "region_normal":
        if setting.get("normal_axis") != "z":
            raise ValueError(
                "sq_ratio: orientation region_normal needs normal_axis z (got %r)"
                % setting.get("normal_axis")
            )
        if s is None:
            # checked at load; the frame's s is given when the table is used
            s = ISOTROPIC_S
        elif not (np.isfinite(s) and 0.0 <= s <= 1.0):
            raise ValueError("sq_ratio: s must be in [0, 1], not %r" % s)
    else:
        raise ValueError("sq_ratio: orientation %r is not supported" % orientation)
    provenance = {
        k: setting.get(k)
        for k in (
            "file",
            "file_sha256",
            "normal_axis",
            "phase",
            "uncertainty",
            "source",
        )
        if setting.get(k) is not None
    }
    provenance["orientation"] = orientation
    return RatioTable(setting["axes"], setting["dz_eff_A"], s, provenance)


def _ratio_integral(
    number_density, energy_kev, pixel_size, q_lo, q_hi, model, func, table
):
    """
    sum_el n_el int_{q_lo}^{q_hi} func(q) (1 - W(q)^2) dsigma_el/dq dq (1/A),
    by Gauss-Legendre between breakpoints up to where the table ends; above
    that func is taken as the table's value there (1) and the rest is the
    closed form, W being 0 above q_N

    """
    if model != "iam":
        raise ValueError(
            "a ratio table multiplies the independent-atom model (iam) only"
        )
    lam = wavelength(energy_kev)
    g = gamma(energy_kev)
    qn = grid_q(pixel_size)
    lo = max(q_lo, 0.5 * qn)  # 1 - W^2 = 0 below q_N/2
    top = max(table.q_last, qn)  # beyond: W = 0 and R = 1
    num_hi = min(q_hi, top)
    total = 0.0
    if num_hi > lo:
        bp = np.concatenate([[lo, num_hi, 0.5 * qn, qn], table.knots])
        if np.isfinite(q_hi):
            bp = np.append(bp, q_hi)
        bp = np.unique(bp[(bp >= lo) & (bp <= num_hi)])
        x, w = np.polynomial.legendre.leggauss(_RATIO_GL_POINTS)
        a, b = bp[:-1], bp[1:]
        q = (0.5 * (b - a)[:, None] * x[None, :] + 0.5 * (b + a)[:, None]).ravel()
        wq = (0.5 * (b - a)[:, None] * w[None, :]).ravel()
        f = np.asarray(func(q), dtype="float64") * (1 - window(q, pixel_size) ** 2)
        for element, n in number_density.items():
            if n:
                total += n * float(
                    np.sum(wq * f * _dsigma_dq(element, lam, g, q, model))
                )
    if q_hi > top:
        tail = float(func(np.array([top * (1 + 1e-12)]))[0])  # 1 beyond the table
        for element, n in number_density.items():
            if n:
                total += n * tail * _iam_closed(element, lam, g, max(lo, top), q_hi)
    return total


def _missing_with_ratio(number_density, energy_kev, pixel_size, q_acc, model, table):
    """missing_cross_sections with a ratio table: (mu_lost, mu_band)"""
    for element, n in number_density.items():
        if n < 0:
            raise ValueError("negative number density for %s" % element)
    mu_lost = 0.0
    if np.isfinite(q_acc):
        mu_lost = _ratio_integral(
            number_density, energy_kev, pixel_size, q_acc, np.inf, model, table, table
        )
    mu_band = _ratio_integral(
        number_density, energy_kev, pixel_size, 0.0, q_acc, model, table, table
    )
    return mu_lost, mu_band


def halo(source, pixel_size, r, w, anchor=None, field=None):
    """
    The band's electrons put back: each pixel's removed intensity spread over
    its rings (`band_rings`), summed incoherently. The convolution is linear
    on a zero-padded canvas, so electrons whose rings leave the canvas are
    lost there (the specimen stops at its edge). It is computed on a coarse
    grid, a quarter of the smallest ring radius, and interpolated back.

    Two ways to lay the coarse grid:

    - anchor and field given (the default in the optics): the coarse lattice
      starts at the detector field's first pixel, ``anchor`` in the canvas,
      and the coarse pixel is sized from the detector field, so a wider
      margin moves nothing in the field. The interpolated halo is not
      rescaled: its sum against what landed is recorded as
      ``interpolation_conservation`` instead.
    - neither (the canvas grid): the lattice starts at the canvas corner and
      the interpolated halo is rescaled over the whole canvas to what landed,
      as before; then the field's values depend on the margin.

    Args:
        source: The intensity each pixel's band removes, (ny, nx), before the
            ring weights (the share of each pixel's band, summed to 1)
        pixel_size: The grid spacing (A)
        r, w: The ring radii (A) and their weights, normalised here
        anchor: (y0, x0), the detector field's first pixel in the canvas
        field: (ny, nx), the detector field's size in pixels

    Returns:
        (halo, record): the (ny, nx) intensity that lands, and the coarse
        pixel and the share of the source that leaves the canvas (and, on
        the field grid, the detector field, and how far from the field's
        edge a source pixel can still reach into it)

    """
    from scipy.ndimage import map_coordinates

    on_field = anchor is not None and field is not None
    ny, nx = source.shape
    total = float(source.sum())
    if len(r) == 0 or total == 0:
        out = {"coarse_binning": None, "left_field": 0.0}
        if on_field:
            out.update(left_canvas=0.0, left_detector_field=0.0, grid="field")
        return np.zeros_like(source), out
    r = np.asarray(r, dtype="float64")
    w = np.asarray(w, dtype="float64") / np.sum(w)

    # A ring wider than the canvas's diagonal lands outside it from anywhere
    diagonal = np.hypot(ny, nx) * pixel_size
    beyond = float(w[r > diagonal].sum())
    keep = r <= diagonal
    r, w = r[keep], w[keep]
    if len(r) == 0:
        out = {"coarse_binning": None, "left_field": 1.0}
        if on_field:
            out.update(left_canvas=1.0, left_detector_field=1.0, grid="field")
        return np.zeros_like(source), out

    # The coarse pixel: a quarter of the ring radius below which a tenth of
    # the weight lies (smaller rings fall in their own coarse pixel), and no
    # finer than keeps the padded canvas within MAX_HALO_CANVAS (sized from
    # the detector field on the field grid, so the margin cannot change it)
    order = np.argsort(r)
    r10 = r[order][np.searchsorted(np.cumsum(w[order]), 0.1 * w.sum())]
    extent = max(field) if on_field else max(ny, nx)
    a = max(
        pixel_size, 0.25 * r10, (extent * pixel_size + 2 * r.max()) / MAX_HALO_CANVAS
    )
    b = max(1, int(np.floor(a / pixel_size)))
    a = b * pixel_size  # the coarse pixel (A)
    # On the field grid, zeros before the canvas put a coarse boundary on the
    # field's first pixel; each coarse pixel holds the sum of its pixels
    oy, ox = ((-int(anchor[0])) % b, (-int(anchor[1])) % b) if on_field else (0, 0)
    cy, cx = -(-(ny + oy) // b), -(-(nx + ox) // b)
    s = np.zeros((cy * b, cx * b))
    s[oy : oy + ny, ox : ox + nx] = source
    coarse = s.reshape(cy, b, cx, b).sum(axis=(1, 3))

    # The kernel: each ring's weight spread over its circumference
    pad = int(np.ceil(r.max() / a)) + 1
    ky, kx = cy + 2 * pad, cx + 2 * pad
    fy, fx = 2 * ky, 2 * kx  # linear convolution
    yy = np.fft.fftfreq(fy, 1.0 / fy)[:, None] * a
    xx = np.fft.fftfreq(fx, 1.0 / fx)[None, :] * a
    rho = np.sqrt(yy**2 + xx**2)
    step = 0.25 * a
    edges = np.arange(0.0, r.max() + 2 * step, step)
    profile, _ = np.histogram(r, bins=edges, weights=w)
    centres = 0.5 * (edges[1:] + edges[:-1])
    density = profile / (2 * np.pi * np.maximum(centres, 1e-12) * step)  # per A^2
    kernel = np.interp(rho, centres, density, right=0.0) * a**2
    inner = w[r < 0.5 * a].sum()  # rings inside the centre pixel
    kernel[0, 0] = inner
    if kernel.sum() > 0:
        kernel *= 1.0 / kernel.sum()

    canvas = np.zeros((fy, fx))
    canvas[pad : pad + cy, pad : pad + cx] = coarse
    out = np.fft.irfft2(np.fft.rfft2(canvas) * np.fft.rfft2(kernel), s=(fy, fx))
    field_c = out[pad : pad + cy, pad : pad + cx]
    landed = float(field_c.sum())

    # Back onto the fine grid: the coarse density at each fine pixel's centre
    dens = field_c / b**2
    jy = (np.arange(ny) + oy + 0.5) / b - 0.5
    jx = (np.arange(nx) + ox + 0.5) / b - 0.5
    gy, gx = np.meshgrid(jy, jx, indexing="ij")
    fine = map_coordinates(dens, [gy, gx], order=1, mode="nearest")
    landed *= 1 - beyond
    if not on_field:
        if fine.sum() > 0:
            fine *= landed / fine.sum()
        return fine, {
            "coarse_binning": b,
            "coarse_pixel_A": a,
            "beyond_diagonal": beyond,
            "left_field": 1 - landed / total,
        }
    fine *= 1 - beyond
    # What landed on the canvas itself: each coarse pixel's share of what
    # landed on it, by the canvas pixels it holds (the zeros before and after
    # the canvas are not canvas), so the conservation ratio below measures the
    # interpolation alone
    cover = np.zeros((cy * b, cx * b))
    cover[oy : oy + ny, ox : ox + nx] = 1.0
    cover = cover.reshape(cy, b, cx, b).sum(axis=(1, 3)) / b**2
    on_canvas = float((field_c * cover).sum()) * (1 - beyond)
    # How far beyond the field's edge a source pixel can still feed it: the
    # bilinear stencil of a field pixel reaches a coarse centre half a coarse
    # pixel outside the field, the kernel reaches its farthest non-zero
    # centre distance from there, and the source coarse pixel holds pixels
    # up to half a coarse pixel beyond its centre
    support = float(rho[kernel > 0].max()) if (kernel > 0).any() else 0.0
    reach = support + a
    y0, x0 = int(anchor[0]), int(anchor[1])
    in_field = float(fine[y0 : y0 + field[0], x0 : x0 + field[1]].sum())
    return fine, {
        "grid": "field",
        "coarse_binning": b,
        "coarse_pixel_A": a,
        "coarse_offset_px": [oy, ox],
        "beyond_diagonal": beyond,
        "left_canvas": 1 - on_canvas / total,
        "left_field": 1 - on_canvas / total,  # the old name for left_canvas
        "left_detector_field": 1 - in_field / total,
        "interpolation_conservation": (
            float(fine.sum() / on_canvas) if on_canvas > 0 else None
        ),
        "kernel_support_A": support,
        "reach_A": reach,
        "reach_px": reach / pixel_size,
    }
