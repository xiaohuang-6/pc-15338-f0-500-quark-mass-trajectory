#!/usr/bin/env python3
"""65-digit outward-rounded python-flint Arb certification for PC-015338.

Uses the exact globally analytic two-loop SU(2) ChPT amplitude of Bijnens, Colangelo,
Ecker, Gasser & Sainio (1997, hep-ph/9707291, Nucl. Phys. B 508, 263, Eqs. (4.14)-(4.15)
and App. D), expressed solely via h(s), Jbar(s), K_1..K_4(s) which are holomorphic on
C \\ [4 M_pi^2, +inf).

Rigorous certification upgrades (Rev-1):
  - Interval-Newton certified Gauss-Legendre nodes & weights (GL_32, GL_48, GL_64).
  - Three-branch holomorphic loop evaluator (Taylor series in u = w/(w-4) with rigorous
    remainder balls near w = 0, atan form across (0, 4), log form elsewhere) with zero
    branch-cut ambiguity anywhere on C \\ [4, +inf).
  - Exact forward-mode jet arithmetic (Jet1: val, d1, d2) over arb/acb — ZERO
    finite-difference truncation error in mIAM subtraction constants at s_2 = 0.5,
    in complex Krawczyk derivatives, in collision 2D Krawczyk Jacobians, in threshold
    dD^I(4)/dm_pi, and in pole couplings.
  - Rigorous Bernstein-ellipse Gauss-Legendre quadrature error bounds
    |I(f) - Q_n(f)| <= 8 M / (rho^(2n - 1) * (rho - 1)) enclosed over each box on
    partial E_rho (with recursive arc bisection) for amplitudes AND derivatives.
  - Complex pole Krawczyk certification with Banach contraction check
    |1 - D'(X)/D'(z0)| < 1 and tightened contraction enclosure K_tight reported
    distinctly from the initial uniqueness search box.
  - Collision double zero (s*, m_pi^coll) certified via 2D Krawczyk on
    F(s, m_pi) = (g, g_s) = (0, 0), g = D^II / t_2^2, verifying weighted l_inf
    contraction, s* in (s_A, 4), s* > 0.5, g_ss != 0, g_m != 0, and g_ss * g_m < 0.
  - Threshold crossing m_pi^bind certified at EXACT s_d = 4 via closed-form loop
    limits (Jbar=2/N, K1=-pi^2/N^2, K2=-4/N^2, K3=pi^2/(2N^2), K4=(pi^2-24)/(36N^2);
    all zero at t=u=0) with ZERO projection quadrature, safe non-collapsing IVT
    bisection, and 1D Krawczyk uniqueness verification.
  - Doubly-cut slit-plane harmonic-measure bounds with explicit cut error budgets
    (eps_data, eps_lhc, M_high), Blaschke-factor accounting for interior Sheet-I poles,
    sensitivity scan over eps_lhc, and explicit pointwise holomorphic scope.
"""

if not __debug__:
    raise SystemExit("REFUSED: python3 -O disables assertions")

import json
import math
from pathlib import Path
from flint import arb, acb, ctx

DPS = 65
ctx.dps = DPS


def A(x):
    if isinstance(x, arb):
        return x
    return arb(str(x))


def C(x, y=0):
    if isinstance(x, acb):
        return x
    return acb(A(x), A(y))


def pi_arb():
    return arb.pi()


def interval_pair(x):
    return [float(x.lower()), float(x.upper())]


def _is_complex_scalar(x):
    return isinstance(x, acb)


def _err_ball(rad, is_complex):
    if is_complex:
        return acb(arb(0, rad), arb(0, rad))
    return arb(0, rad)


def _zero_like(x):
    return acb(0) if _is_complex_scalar(x) else arb(0)


def _one_like(x):
    return acb(1) if _is_complex_scalar(x) else arb(1)


def _to_scalar_like(c, ref):
    if _is_complex_scalar(ref):
        return c if isinstance(c, acb) else acb(c)
    if isinstance(c, acb):
        return c
    return c if isinstance(c, arb) else arb(c)


def _scalar_sqrt(x):
    return x.sqrt()


def _scalar_log(x):
    return x.log()


def _scalar_atan(x):
    return x.atan()


def _is_strictly_inside(inner, outer):
    if isinstance(inner, acb):
        return bool(
            (inner.real.lower() > outer.real.lower())
            and (inner.real.upper() < outer.real.upper())
            and (inner.imag.lower() > outer.imag.lower())
            and (inner.imag.upper() < outer.imag.upper())
        )
    return bool((inner.lower() > outer.lower()) and (inner.upper() < outer.upper()))


# ---- Compact exact univariate Jet (v, d1, d2) over arb or acb ----
class Jet:
    """Exact forward-mode Taylor jet v + d1*eps + (d2/2)*eps^2 over arb/acb."""

    __slots__ = ("v", "d1", "d2")

    def __init__(self, v, d1=None, d2=None):
        self.v = v
        self.d1 = _zero_like(v) if d1 is None else d1
        self.d2 = d2  # None means 1st-order jet only

    def is_order2(self):
        return self.d2 is not None

    def _lift(self, other):
        if isinstance(other, Jet):
            return other
        s = _to_scalar_like(other, self.v)
        z = _zero_like(s)
        return Jet(s, z, z if self.d2 is not None else None)

    def _out_d2(self, a, b, expr):
        if a.d2 is None and b.d2 is None:
            return None
        return expr()

    def __add__(self, other):
        b = self._lift(other)
        v = self.v + b.v
        d1 = self.d1 + b.d1
        if self.d2 is None and b.d2 is None:
            return Jet(v, d1, None)
        d2a = _zero_like(self.v) if self.d2 is None else self.d2
        d2b = _zero_like(b.v) if b.d2 is None else b.d2
        return Jet(v, d1, d2a + d2b)

    def __radd__(self, other):
        return self.__add__(other)

    def __neg__(self):
        return Jet(-self.v, -self.d1, None if self.d2 is None else -self.d2)

    def __sub__(self, other):
        b = self._lift(other)
        v = self.v - b.v
        d1 = self.d1 - b.d1
        if self.d2 is None and b.d2 is None:
            return Jet(v, d1, None)
        d2a = _zero_like(self.v) if self.d2 is None else self.d2
        d2b = _zero_like(b.v) if b.d2 is None else b.d2
        return Jet(v, d1, d2a - d2b)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __mul__(self, other):
        b = self._lift(other)
        v = self.v * b.v
        d1 = self.d1 * b.v + self.v * b.d1
        if self.d2 is None and b.d2 is None:
            return Jet(v, d1, None)
        d2a = _zero_like(self.v) if self.d2 is None else self.d2
        d2b = _zero_like(b.v) if b.d2 is None else b.d2
        d2 = d2a * b.v + 2 * self.d1 * b.d1 + self.v * d2b
        return Jet(v, d1, d2)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        b = self._lift(other)
        inv = 1 / b.v
        q = self.v * inv
        d1 = (self.d1 - q * b.d1) * inv
        if self.d2 is None and b.d2 is None:
            return Jet(q, d1, None)
        d2a = _zero_like(self.v) if self.d2 is None else self.d2
        d2b = _zero_like(b.v) if b.d2 is None else b.d2
        d2 = (d2a - 2 * d1 * b.d1 - q * d2b) * inv
        return Jet(q, d1, d2)

    def __rtruediv__(self, other):
        return self._lift(other).__truediv__(self)

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        if n == 0:
            z = _zero_like(self.v)
            return Jet(_one_like(self.v), z, z if self.d2 is not None else None)
        if n == 1:
            return self
        if n == 2:
            return self * self
        if n == 3:
            return self * self * self
        if n == 4:
            s2 = self * self
            return s2 * s2
        res = Jet(_one_like(self.v), _zero_like(self.v), _zero_like(self.v) if self.d2 is not None else None)
        base = self
        e = n
        while e:
            if e & 1:
                res = res * base
            e >>= 1
            if e:
                base = base * base
        return res

    def sqrt(self):
        r = _scalar_sqrt(self.v)
        d1 = self.d1 / (2 * r)
        if self.d2 is None:
            return Jet(r, d1, None)
        d2 = (self.d2 - 2 * d1 * d1) / (2 * r)
        return Jet(r, d1, d2)

    def log(self):
        inv = 1 / self.v
        d1 = self.d1 * inv
        if self.d2 is None:
            return Jet(_scalar_log(self.v), d1, None)
        d2 = self.d2 * inv - d1 * d1
        return Jet(_scalar_log(self.v), d1, d2)

    def atan(self):
        denom = 1 + self.v * self.v
        inv = 1 / denom
        d1 = self.d1 * inv
        if self.d2 is None:
            return Jet(_scalar_atan(self.v), d1, None)
        d2 = (self.d2 - 2 * self.v * d1 * self.d1) * inv
        return Jet(_scalar_atan(self.v), d1, d2)

    def add_err(self, e0, e1=None, e2=None):
        is_c = _is_complex_scalar(self.v)
        v = self.v + _err_ball(e0, is_c)
        d1 = self.d1 + (_err_ball(e1, is_c) if e1 is not None else 0)
        if self.d2 is None:
            return Jet(v, d1, None)
        d2 = self.d2 + (_err_ball(e2, is_c) if e2 is not None else 0)
        return Jet(v, d1, d2)


def _as_jet_const(c, ref):
    if isinstance(ref, Jet):
        return ref._lift(c)
    return _to_scalar_like(c, ref)


def _val(x):
    return x.v if isinstance(x, Jet) else x


# ---- Published LEC sets (mu = 0.770 GeV) ----
MU_DEFAULT = "0.770"
MPI_PHYS = "0.13957"
FPI_PHYS_PR10 = "0.0924"
FPI_PHYS_PDG26 = "0.09207"

GAMMA_L = (arb(1) / 3, arb(2) / 3, arb(-1) / 2, arb(2))

LEC_SETS = {
    "HPR08_NLO": {
        "order": 4,
        "fpi_phys": FPI_PHYS_PR10,
        "l1": "-3.7e-3", "l2": "5.0e-3", "l3": "0.8e-3", "l4": "6.2e-3",
        "r1": "0", "r2": "0", "r3": "0", "r4": "0", "r5": "0", "r6": "0", "rF_tilde": "0",
        "source": "arXiv:0801.2871v2 (Hanhart, Pelaez, Rios PRL 100, 152001 (2008))",
    },
    "PR10_FitA": {
        "order": 6,
        "fpi_phys": FPI_PHYS_PR10,
        "l1": "-5.0e-3", "l2": "1.7e-3", "l3": "0.82e-3", "l4": "6.5e-3",
        "r1": "-0.6e-4", "r2": "1.3e-4", "r3": "-1.7e-4", "r4": "2.0e-4", "r5": "2.0e-4", "r6": "-0.56e-4",
        "rF_tilde": "-3.4",
        "source": "arXiv:1010.6008v1 Table III Fit A (Pelaez & Rios PRD 82, 114002 (2010))",
    },
    "PR10_FitB": {
        "order": 6,
        "fpi_phys": FPI_PHYS_PR10,
        "l1": "-4.7e-3", "l2": "0.95e-3", "l3": "0.82e-3", "l4": "4.96e-3",
        "r1": "-1.0e-4", "r2": "1.3e-4", "r3": "-0.29e-4", "r4": "4.2e-4", "r5": "2.3e-4", "r6": "-0.98e-4",
        "rF_tilde": "-1.8",
        "source": "arXiv:1010.6008v1 Table III Fit B",
    },
    "PR10_FitC": {
        "order": 6,
        "fpi_phys": FPI_PHYS_PR10,
        "l1": "-5.0e-3", "l2": "1.7e-3", "l3": "-6.0e-3", "l4": "3.5e-3",
        "r1": "-0.7e-4", "r2": "3.7e-4", "r3": "2.7e-4", "r4": "2.8e-4", "r5": "2.0e-4", "r6": "-0.5e-4",
        "rF_tilde": "-2.3",
        "source": "arXiv:1010.6008v1 Table III Fit C",
    },
    "PR10_FitD": {
        "order": 6,
        "fpi_phys": FPI_PHYS_PR10,
        "l1": "-4.0e-3", "l2": "1.24e-3", "l3": "0.82e-3", "l4": "6.5e-3",
        "r1": "-0.6e-4", "r2": "1.5e-4", "r3": "-3.3e-4", "r4": "0.95e-4", "r5": "1.7e-4", "r6": "-0.7e-4",
        "rF_tilde": "-4.6",
        "source": "arXiv:1010.6008v1 Table III Fit D",
    },
    "CGL01_BE14_NNLO": {
        "order": 6,
        "fpi_phys": FPI_PHYS_PDG26,
        "l1": "-4.03e-3", "l2": "1.87e-3", "l3": "0.8e-3", "l4": "6.2e-3",
        "r1": "-0.6e-4", "r2": "1.3e-4", "r3": "-1.7e-4", "r4": "-1.0e-4", "r5": "1.1e-4", "r6": "0.3e-4",
        "rF_tilde": "0",
        "source": "arXiv:2303.02596v3 Sec. V.C (Bijnens & Ecker 2014 / Colangelo et al. 2001)",
    },
}


# ---- Interval-Newton certified Gauss-Legendre nodes/weights on [-1, 1] ----
def _legendre_p_dp(n, x):
    p0, p1 = arb(1), x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    dp = n * (x * p1 - p0) / (x * x - 1)
    return p1, dp


def make_gl_rule(n):
    old_dps = ctx.dps
    ctx.dps = max(old_dps, 110)
    try:
        pi = pi_arb()
        xs = [arb(0)] * n
        ws = [arb(0)] * n
        m = (n + 1) // 2
        for i in range(m):
            z = (pi * (arb(i) + arb("0.75")) / (arb(n) + arb("0.5"))).cos()
            for _ in range(35):
                p, dp = _legendre_p_dp(n, z)
                dz = (p / dp).mid()
                z = (z - dz).mid()
                if abs(dz) < arb("1e-70"):
                    break
            # Interval-Newton certification of the Legendre node P_n(z) = 0
            z0 = z.mid()
            box = arb(z0, arb("1e-40"))
            p0, dp0 = _legendre_p_dp(n, z0)
            _, dp_box = _legendre_p_dp(n, box)
            K = z0 - p0 / dp0 + (1 - dp_box / dp0) * (box - z0)
            assert _is_strictly_inside(K, box), f"GL node {i} (n={n}) failed Krawczyk: K={K}, box={box}"
            assert abs(1 - dp_box / dp0).upper() < 1.0, f"GL node {i} (n={n}) failed contraction"
            for _ in range(2):
                rm = K.rad() * 2
                if rm == 0:
                    break
                b2 = arb(K.mid(), rm)
                if not (b2.lower() >= box.lower() and b2.upper() <= box.upper()):
                    break
                pm, dpm = _legendre_p_dp(n, K.mid())
                _, dpb2 = _legendre_p_dp(n, b2)
                K2 = K.mid() - pm / dpm + (1 - dpb2 / dpm) * (b2 - K.mid())
                if _is_strictly_inside(K2, b2):
                    K = K2
                else:
                    break
            _, dp_cert = _legendre_p_dp(n, K)
            w = 2 / ((1 - K * K) * dp_cert * dp_cert)
            xs[i] = -K
            xs[n - 1 - i] = K
            ws[i] = w
            ws[n - 1 - i] = w
        return xs, ws
    finally:
        ctx.dps = old_dps


GL_32 = make_gl_rule(32)
GL_48 = make_gl_rule(48)
GL_64 = make_gl_rule(64)
GL_80 = make_gl_rule(80)


# ---- Exact F_pi(F, M_pi) to NNLO (generic for arb and Jet) ----
def fpi_from_F(F, mpi, lecs, order=6, mu=MU_DEFAULT, erratum_2l2=False):
    pi = pi_arb()
    N = 16 * pi**2
    lm = (mpi * mpi / (A(mu)**2)).log()
    x = mpi * mpi / (N * F * F)
    l1, l2, l3, l4 = A(lecs["l1"]), A(lecs["l2"]), A(lecs["l3"]), A(lecs["l4"])
    F4 = N * l4 - lm
    if order == 4:
        return F * (1 + F4 * x)
    c2 = A(2) if erratum_2l2 else A(4)
    F6 = (
        A(lecs["rF_tilde"])
        - N * (l2 + l1 / 2 + 32 * pi**2 * l3 * l4)
        - arb(13) / 192
        + (N * (7 * l1 + c2 * l2 - l4) + arb(29) / 12) * lm
        - arb(3) / 4 * lm * lm
    )
    return F * (1 + F4 * x + F6 * x * x)


def solve_chiral_F(lecs, order=6, mpi_phys=MPI_PHYS, mu=MU_DEFAULT, erratum_2l2=False):
    target = A(lecs["fpi_phys"])
    mpi = A(mpi_phys)
    pi = pi_arb()
    N = 16 * pi**2
    lm = (mpi**2 / A(mu)**2).log()
    l1, l2, l3, l4 = A(lecs["l1"]), A(lecs["l2"]), A(lecs["l3"]), A(lecs["l4"])
    F4 = N * l4 - lm
    a1 = F4 * mpi**2 / N
    if order == 4:
        a2 = arb(0)
    else:
        c2 = A(2) if erratum_2l2 else A(4)
        F6 = (
            A(lecs["rF_tilde"])
            - N * (l2 + l1 / 2 + 32 * pi**2 * l3 * l4)
            - arb(13) / 192
            + (N * (7 * l1 + c2 * l2 - l4) + arb(29) / 12) * lm
            - arb(3) / 4 * lm**2
        )
        a2 = F6 * (mpi**2 / N)**2
    F = arb("0.086")
    for _ in range(30):
        f = F + a1 / F + a2 / F**3 - target
        df = 1 - a1 / F**2 - 3 * a2 / F**4
        F_new = (F - f / df).mid()
        if abs(F_new - F) < arb("1e-56"):
            F = F_new
            break
        F = F_new
    box = arb(F.mid(), arb("1e-38"))
    f0 = box.mid() + a1 / box.mid() + a2 / box.mid()**3 - target
    df0 = 1 - a1 / box.mid()**2 - 3 * a2 / box.mid()**4
    dfb = 1 - a1 / box**2 - 3 * a2 / box**4
    K = box.mid() - f0 / df0 + (1 - dfb / df0) * (box - box.mid())
    assert _is_strictly_inside(K, box), "solve_chiral_F Krawczyk failed"
    assert abs(1 - dfb / df0).upper() < 1.0, "solve_chiral_F contraction failed"
    for _ in range(3):
        rm = K.rad() * 2
        if rm == 0:
            break
        b2 = arb(K.mid(), rm)
        if not (b2.lower() >= box.lower() and b2.upper() <= box.upper()):
            break
        fm = b2.mid() + a1 / b2.mid() + a2 / b2.mid()**3 - target
        dfm = 1 - a1 / b2.mid()**2 - 3 * a2 / b2.mid()**4
        dfb2 = 1 - a1 / b2**2 - 3 * a2 / b2**4
        K2 = b2.mid() - fm / dfm + (1 - dfb2 / dfm) * (b2 - b2.mid())
        if _is_strictly_inside(K2, b2):
            K = K2
        else:
            break
    return K


# ---- BCEGS97 loop functions (fast + 3-branch holomorphic Jet-ready + exact s=4) ----
def bcegs_loop_funcs(s):
    """Fast Jbar, K_1..K_4 for point evaluations during coarse scans (C \\ [4, +inf))."""
    pi = pi_arb()
    pi2 = pi**2
    N = 16 * pi2
    N2 = N * N
    z = 1 - 4 / s
    if z.imag.contains(0) and z.real < 0:
        sz = acb(0, (-z.real).sqrt())
    else:
        sz = z.sqrt()
    if z.imag.contains(0) and z.real < 0:
        tau = sz.imag
        h = acb(2 * (1 / tau).atan() / (N * tau), 0)
    elif z.imag.contains(0) and z.real > 1:
        h = acb(((sz.real - 1) / (sz.real + 1)).log() / (N * sz.real), 0)
    else:
        h = ((sz - 1) / (sz + 1)).log() / (N * sz)
    Jbar = z * h + 2 / N
    h2 = h * h
    h3 = h2 * h
    K1 = z * h2
    K2 = z * z * h2 - 4 / N2
    K3 = (N * z / s) * h3 + (pi2 / (N * s)) * h - pi2 / (2 * N2)
    K4 = (K1 / 2 + K3 / 3 + Jbar / N + (pi2 - 6) * s / (12 * N2)) / (s * z)
    return Jbar, K1, K2, K3, K4


def bcegs_loop_funcs_threshold():
    """EXACT closed-form limits of (Jbar, K_1, K_2, K_3, K_4) at s_d = 4."""
    pi = pi_arb()
    pi2 = pi**2
    N = 16 * pi2
    N2 = N * N
    return (
        arb(2) / N,
        -pi2 / N2,
        -arb(4) / N2,
        pi2 / (2 * N2),
        (pi2 - 24) / (36 * N2),
    )


def _series_tail_jet(u, K, offset):
    """Evaluate sum_{k=0}^{K-1} u^k / (2k + offset) with rigorous tail bounds for Jet or arb/acb."""
    is_jet = isinstance(u, Jet)
    uv = u.v if is_jet else u
    is_c = _is_complex_scalar(uv)
    s = _zero_like(uv)
    pw = _one_like(uv)
    for k in range(K):
        s += pw / (2 * k + offset)
        pw *= uv
    au = abs(uv).upper()
    assert au < 0.9, f"Series |u|={au} too large"
    au_a = arb(au)
    om = 1 - au_a
    r0 = (au_a**K) / ((2 * K + offset) * om)
    if not is_jet:
        return s + _err_ball(r0, is_c)
    # Exact derivative of sum_{k=0}^{K-1} u^k / (2k+offset)
    sd1 = _zero_like(uv)
    pw = _one_like(uv)
    for k in range(1, K):
        sd1 += pw * (arb(k) / (2 * k + offset))
        pw *= uv
    r1 = (au_a**(K - 1)) / (2 * om)
    s_v = s + _err_ball(r0, is_c)
    s_du = sd1 + _err_ball(r1, is_c)
    d1 = s_du * u.d1
    if not u.is_order2():
        return Jet(s_v, d1, None)
    sd2 = _zero_like(uv)
    pw = _one_like(uv)
    for k in range(2, K):
        sd2 += pw * (arb(k * (k - 1)) / (2 * k + offset))
        pw *= uv
    r2 = (au_a**(K - 2)) * (arb(K - 1) - arb(K - 2) * au_a) / (2 * om * om)
    s_duu = sd2 + _err_ball(r2, is_c)
    d2 = s_duu * u.d1 * u.d1 + s_du * u.d2
    return Jet(s_v, d1, d2)


def bcegs_loop_funcs_holo(w, K_series=150):
    """Rigorous 3-branch holomorphic (Jbar, K_1..K_4) for arb, acb, or Jet on C \\ [4, +inf).

    Returns None if the interval box w cannot be strictly separated from branch boundaries
    (signaling caller to bisect the Bernstein arc).
    """
    pi = pi_arb()
    pi2 = pi**2
    N = 16 * pi2
    N2 = N * N
    wv = _val(w)
    is_c = _is_complex_scalar(wv)
    wm4 = w - 4

    # Exclude branch cut [4, +inf)
    if is_c:
        if wv.imag.contains(0) and wv.real.upper() >= 4.0:
            return None
    else:
        if wv.upper() >= 4.0:
            return None

    # Region A: |u| = |w/(w-4)| <= 0.35 (covers w = 0 and [-2.15, 1.03] plus complex disk)
    u_val = wv / (wv - 4)
    if u_val.is_finite() and abs(u_val).upper() <= 0.35:
        u = w / wm4
        s1 = _series_tail_jet(u, K_series, 1)
        s3 = _series_tail_jet(u, K_series, 3)
        g = (-2 / N) * s1 / wm4
        Jbar = wm4 * g + 2 / N
        K1 = w * wm4 * g * g
        K2 = (Jbar - 4 / N) * Jbar
        K3 = N * w * wm4 * g * g * g - (pi2 / (2 * N2)) * u * (1 + 4 * s3 / wm4)
        K4 = (K1 / 2 + K3 / 3 + Jbar / N + (pi2 - 6) * w / (12 * N2)) / wm4
        return Jbar, K1, K2, K3, K4

    # Region B: Re(w) in (0.15, 4.0) and |Im(w)| < 3.0 (holomorphic atan form across (0, 4))
    w_re = wv.real if is_c else wv
    w_im = wv.imag if is_c else arb(0)
    if (w_re.lower() > 0.15) and (w_re.upper() < 4.0) and (abs(w_im).upper() < 3.0):
        tau = (4 / w - 1).sqrt()
        h = 2 * (1 / tau).atan() / (N * tau)
        z = 1 - 4 / w
        Jbar = z * h + 2 / N
        h2 = h * h
        K1 = z * h2
        K2 = z * z * h2 - 4 / N2
        K3 = (N * z / w) * h2 * h + (pi2 / (N * w)) * h - pi2 / (2 * N2)
        K4 = (K1 / 2 + K3 / 3 + Jbar / N + (pi2 - 6) * w / (12 * N2)) / wm4
        return Jbar, K1, K2, K3, K4

    # Region C: strictly off [0, 4] (log form; handles negative real, |Im(w)| > 0, Re(w) > 4 with Im != 0)
    if is_c:
        off_04 = not (wv.imag.contains(0) and wv.real.upper() >= 0.0 and wv.real.lower() <= 4.0)
    else:
        off_04 = bool(wv.upper() < 0.0)
    if off_04:
        z = 1 - 4 / w
        sz = z.sqrt()
        h = ((sz - 1) / (sz + 1)).log() / (N * sz)
        Jbar = z * h + 2 / N
        h2 = h * h
        K1 = z * h2
        K2 = z * z * h2 - 4 / N2
        K3 = (N * z / w) * h2 * h + (pi2 / (N * w)) * h - pi2 / (2 * N2)
        K4 = (K1 / 2 + K3 / 3 + Jbar / N + (pi2 - 6) * w / (12 * N2)) / wm4
        return Jbar, K1, K2, K3, K4

    return None


# ---- BCEGS97 App. A constants b_i (generic for arb and Jet in m_pi!) ----
def bcegs_b_coeffs(mpi, Fpi, lecs, mu=MU_DEFAULT):
    pi = pi_arb()
    N = 16 * pi**2
    L = (mpi * mpi / (A(mu)**2)).log() / N
    x2 = (mpi / Fpi) * (mpi / Fpi)
    l1, l2, l3, l4 = A(lecs["l1"]), A(lecs["l2"]), A(lecs["l3"]), A(lecs["l4"])
    r1, r2, r3 = A(lecs["r1"]), A(lecs["r2"]), A(lecs["r3"])
    r4, r5, r6 = A(lecs["r4"]), A(lecs["r5"]), A(lecs["r6"])
    g = GAMMA_L
    k1 = (4 * l1 - g[0] * L) * L
    k2 = (4 * l2 - g[1] * L) * L
    k3 = (4 * l3 - g[2] * L) * L
    k4 = (4 * l4 - g[3] * L) * L

    b1_4 = 8 * l1 + 2 * l3 - 2 * l4 + (arb(7) / 6) * L + arb(13) / (18 * N)
    b2_4 = -8 * l1 + 2 * l4 - (arb(2) / 3) * L - arb(2) / (9 * N)
    b3_4 = 2 * l1 + l2 / 2 - L / 2 - arb(7) / (12 * N)
    b4_4 = l2 / 2 - L / 6 - arb(5) / (36 * N)

    b1_6 = (
        ((arb(56) / 9) * l1 + (arb(80) / 9) * l2 + 15 * l3 + (arb(26) / 9) * l4
         + (arb(47) / 108) * L - arb(17) / 216 + arb(3509) / (1296 * N)) / N
        + (4 * k1 + 28 * k2 - 6 * k3 + 13 * k4) / 6
        + (32 * l1 + 12 * l3 - 5 * l4) * l4 - 8 * l3**2 + r1
    )
    b2_6 = (
        (-24 * l1 - (arb(166) / 9) * l2 - 18 * l3 - (arb(8) / 9) * l4
         - (arb(203) / 54) * L + arb(317) / 3456 - arb(1789) / (432 * N)) / N
        - (54 * k1 + 62 * k2 + 15 * k3 + 10 * k4) / 6
        - (32 * l1 + 4 * l3 - 5 * l4) * l4 + r2
    )
    b3_6 = (
        ((arb(178) / 9) * l1 + (arb(38) / 3) * l2 - (arb(7) / 3) * l4
         - (arb(365) / 216) * L - arb(311) / 6912 + arb(7063) / (864 * N)) / N
        + 2 * (4 * l1 + l2) * l4 + (38 * k1 + 30 * k2 - 3 * k4) / 6 + r3
    )
    b4_6 = (
        ((arb(10) / 9) * l1 + (arb(4) / 9) * l2 - (arb(5) / 9) * l4
         + (arb(47) / 216) * L + arb(17) / 3456 + arb(1655) / (2592 * N)) / N
        + 2 * l2 * l4 - (k1 + 4 * k2 + k4) / 6 + r4
    )
    b5_6 = (
        (-(arb(31) / 6) * l1 - (arb(145) / 36) * l2 + (arb(625) / 288) * L
         + arb(7) / 864 - arb(66029) / (20736 * N)) / N
        - (arb(21) / 16) * k1 - (arb(107) / 96) * k2 + r5
    )
    b6_6 = (
        (-(arb(7) / 18) * l1 - (arb(35) / 36) * l2 + (arb(257) / 864) * L
         + arb(1) / 432 - arb(11375) / (20736 * N)) / N
        - (arb(5) / 48) * k1 - (arb(25) / 96) * k2 + r6
    )
    return dict(x2=x2, b1_4=b1_4, b2_4=b2_4, b3_4=b3_4, b4_4=b4_4,
                b1_6=b1_6, b2_6=b2_6, b3_6=b3_6, b4_6=b4_6, b5_6=b5_6, b6_6=b6_6)


BASIS4_KEYS = ("c0", "b1_4", "b2_4", "b3_4", "b4_4")
BASIS6_KEYS = ("c0", "b1_4", "b2_4", "b3_4", "b4_4", "b1_6", "b2_6", "b3_6", "b4_6", "b5_6", "b6_6")


def _A_basis_of(sv, tv, uv, ls, lt, lu, order=6):
    """Exact affine decomposition of A_4 / x2^2 and A_6 / x2^3 in b_i coefficients."""
    pi = pi_arb()
    pi2 = pi**2
    N = 16 * pi2
    Js, K1s, K2s, K3s, _ = ls
    Jt, K1t, K2t, K3t, K4t = lt
    Ju, K1u, K2u, K3u, K4u = lu

    tmu = tv - uv
    tmu2 = tmu * tmu
    F1 = Js * (sv * sv - 1) / 2
    G1t = Jt * (14 - 4 * sv - 10 * tv + sv * tv + 2 * tv * tv) / 6
    G1u = Ju * (14 - 4 * sv - 10 * uv + sv * uv + 2 * uv * uv) / 6
    z0 = _as_jet_const(0, sv)
    o1 = _as_jet_const(1, sv)
    a4 = {
        "c0": F1 + G1t + G1u,
        "b1_4": o1,
        "b2_4": sv,
        "b3_4": sv * sv,
        "b4_4": tmu2,
    }
    if order == 4:
        return a4, {k: z0 for k in BASIS6_KEYS}

    def G2_parts(s_, t_, lv):
        J_, K1_, K2_, K3_, K4_ = lv
        c0 = (
            J_ * (
                (arb(412) / 27 - s_ * (t_ * t_ + 5 * t_ + 159) / 54
                 - t_ * (arb(267) / 216 * t_ * t_ - arb(727) / 108 * t_ + arb(1571) / 108)) / N
            )
            + K1_ * (174 + 8 * s_ - 10 * t_**3 + 72 * t_ * t_ - 185 * t_ - pi2 * (t_ - 4) * (3 * s_ - 8) / 16) / 36
            + K2_ * (1 + 4 * s_ + pi2 * t_ * (3 * s_ - 8) / 64) / 9
            + K3_ * (1 + 3 * s_ * t_ - s_ + 3 * t_ * t_ - 9 * t_) / 9
            + K4_ * (4 - 2 * s_ - t_) * arb(5) / 3
        )
        cb1 = J_ * (2 - t_)
        cb2 = J_ * (t_ - 4) * (2 * t_ + s_ - 5) / 3
        cb3 = -J_ * (t_ - 4) * (t_ - 4) * (3 * t_ + 2 * s_ - 8) / 6
        cb4 = J_ * (2 * s_ * (3 * t_ - 4) * (t_ - 4) - 32 * t_ + 40 * t_ * t_ - 11 * t_**3) / 6
        return c0, cb1, cb2, cb3, cb4

    gt = G2_parts(sv, tv, lt)
    gu = G2_parts(sv, uv, lu)
    sv2 = sv * sv
    sv3 = sv2 * sv
    F2_c0 = (
        Js * (arb(503) / 108 * sv3 - arb(929) / 54 * sv2 + arb(887) / 27 * sv - arb(140) / 9) / N
        + K1s * (20 * sv3 - 119 * sv2 + 210 * sv - 135 - arb(9) / 16 * pi2 * (sv - 4)) / 18
        + K2s * (sv * pi2 - 24) / 32
        + K3s * (3 * sv2 - 17 * sv + 9) / 9
    )
    a6 = {
        "c0": F2_c0 + gt[0] + gu[0],
        "b1_4": Js * (4 * sv - 3) + gt[1] + gu[1],
        "b2_4": Js * (sv2 + 4 * sv - 4) + gt[2] + gu[2],
        "b3_4": Js * (8 * sv3 - 21 * sv2 + 48 * sv - 32) / 3 + gt[3] + gu[3],
        "b4_4": Js * (16 * sv3 - 71 * sv2 + 112 * sv - 48) / 3 + gt[4] + gu[4],
        "b1_6": o1,
        "b2_6": sv,
        "b3_6": sv2,
        "b4_6": tmu2,
        "b5_6": sv3,
        "b6_6": sv * tmu2,
    }
    return a4, a6


def bcegs_A_parts(s, t, u, bc, order=6):
    """Fast (A2, A4, A6) for dimensionless s+t+u=4 (uses fast loop evaluator)."""
    x2 = bc["x2"]
    ls = bcegs_loop_funcs(s)
    lt = bcegs_loop_funcs(t)
    lu = bcegs_loop_funcs(u)

    def dot(a4b, a6b, sv):
        a2 = x2 * (sv - 1)
        a4 = (x2**2) * (
            a4b["c0"] + bc["b1_4"] * a4b["b1_4"] + bc["b2_4"] * a4b["b2_4"]
            + bc["b3_4"] * a4b["b3_4"] + bc["b4_4"] * a4b["b4_4"]
        )
        if order == 4:
            return a2, a4, acb(0)
        tot6 = a6b["c0"]
        for k in BASIS6_KEYS[1:]:
            tot6 += bc[k] * a6b[k]
        return a2, a4, (x2**3) * tot6

    a4_s, a6_s = _A_basis_of(s, t, u, ls, lt, lu, order=order)
    a4_t, a6_t = _A_basis_of(t, s, u, lt, ls, lu, order=order)
    a4_u, a6_u = _A_basis_of(u, t, s, lu, lt, ls, order=order)
    return dot(a4_s, a6_s, s), dot(a4_t, a6_t, t), dot(a4_u, a6_u, u)


def _eval_pw_integrand_holo(sd, x, ch, order, bc=None, basis_mode=False):
    """Evaluate partial-wave integrand at dimensionless (sd, x in E_rho) using 3-branch holo loops.

    Returns None if any loop argument touches a branch boundary / cut (caller bisects arc).
    """
    pi = pi_arb()
    zc = (x + 1) / 2
    half = (sd - 4) / 2
    t = -half * (1 - zc)
    u = -half * (1 + zc)
    ls = bcegs_loop_funcs_holo(sd)
    lt = bcegs_loop_funcs_holo(t)
    lu = bcegs_loop_funcs_holo(u)
    if ls is None or lt is None or lu is None:
        return None
    a4_s, a6_s = _A_basis_of(sd, t, u, ls, lt, lu, order=order)
    a4_t, a6_t = _A_basis_of(t, sd, u, lt, ls, lu, order=order)
    a4_u, a6_u = _A_basis_of(u, t, sd, lu, lt, ls, order=order)
    norm = 1 / (64 * pi)

    def comb(d_s, d_t, d_u, k):
        if ch == "00":
            return (3 * d_s[k] + d_t[k] + d_u[k]) * norm
        if ch == "20":
            return (d_t[k] + d_u[k]) * norm
        if ch == "11":
            return zc * (d_t[k] - d_u[k]) * norm
        raise ValueError(ch)

    if basis_mode:
        b4 = {k: comb(a4_s, a4_t, a4_u, k) for k in BASIS4_KEYS}
        b6 = {k: comb(a6_s, a6_t, a6_u, k) for k in BASIS6_KEYS}
        return b4, b6

    x2 = bc["x2"]
    t4 = comb(a4_s, a4_t, a4_u, "c0")
    for k in BASIS4_KEYS[1:]:
        t4 += bc[k] * comb(a4_s, a4_t, a4_u, k)
    t4 = (x2 * x2) * t4
    if order == 4:
        return t4, _as_jet_const(0, sd)
    t6 = comb(a6_s, a6_t, a6_u, "c0")
    for k in BASIS6_KEYS[1:]:
        t6 += bc[k] * comb(a6_s, a6_t, a6_u, k)
    t6 = (x2 * x2 * x2) * t6
    return t4, t6


def _bernstein_rho_max(sd_box):
    """Lower bound on Joukowsky rho of the nearest t=4 or u=4 singularity for z_c=(x+1)/2 in [0,1].

    t = (4 - s_d)/4 * (1 - x) = 4  =>  x_t =  1 + 16 / (s_d - 4)
    u = (4 - s_d)/4 * (x + 3) = 4  =>  x_u = -3 - 16 / (s_d - 4)
    """
    d = sd_box - 4
    def rho_of(xs):
        rad = (xs * xs - 1).sqrt()
        return float(max(abs(xs + rad).lower(), abs(xs - rad).lower()))
    return min(rho_of(1 + 16 / d), rho_of(-3 - 16 / d))


def _bernstein_factor(rho, n_gl):
    """Exact factor 8 / (rho^(2n - 1) * (rho - 1)) for |I(f) - Q_n(f)| <= M * factor."""
    r = arb(rho)
    return 8 / ((r**(2 * n_gl - 1)) * (r - 1))


def _ellipse_arc_point(rho, theta_box):
    r = arb(rho)
    ri = 1 / r
    return acb(((r + ri) / 2) * theta_box.cos(), ((r - ri) / 2) * theta_box.sin())


def _bound_on_ellipse(eval_arc_fn, rho, n_arcs, n_keys, max_depth=8, allow_real_symmetry=False):
    """Compute rigorous upper bounds M[0..n_keys-1] on partial E_rho with recursive arc bisection."""
    pi = pi_arb()
    hi_ang = pi if allow_real_symmetry else 2 * pi
    max_M = [arb(0)] * n_keys

    def visit(ta, tb, depth):
        tbox = (ta + tb) / 2
        tbox = arb(tbox.mid(), (tb - ta) / 2)
        x = _ellipse_arc_point(rho, tbox)
        vals = eval_arc_fn(x)
        if vals is None or any(not v.is_finite() for v in vals):
            if depth >= max_depth:
                raise RuntimeError(f"Bernstein ellipse arc failed to separate from cut at depth={depth}, rho={rho}")
            tm = (ta + tb) / 2
            visit(ta, tm, depth + 1)
            visit(tm, tb, depth + 1)
            return
        for i, v in enumerate(vals):
            uv = abs(v).upper()
            if uv > max_M[i]:
                max_M[i] = uv

    for j in range(n_arcs):
        ta = hi_ang * j / n_arcs
        tb = hi_ang * (j + 1) / n_arcs
        visit(ta, tb, 0)
    return max_M


def _flatten_jets(items, want_o2):
    out = []
    for it in items:
        if isinstance(it, Jet):
            out.append(it.v)
            out.append(it.d1)
            if want_o2:
                out.append(it.d2)
        else:
            out.append(it)
    return out


def _add_jet_bounds(items, bounds, factor, want_o2):
    res = []
    idx = 0
    for it in items:
        e0 = bounds[idx] * factor
        e1 = bounds[idx + 1] * factor
        if want_o2:
            e2 = bounds[idx + 2] * factor
            res.append(it.add_err(e0, e1, e2))
            idx += 3
        else:
            res.append(it.add_err(e0, e1))
            idx += 2
    return res


def bcegs_pw_with_bound(sd_jet, bc, order=6, ch="00", gl=GL_64, rho=None, n_arcs=64):
    """Exact GL quadrature of (t4, t6) as Jet(s) WITH rigorous Bernstein-ellipse error balls.

    sd_jet: Jet(sd_box, 1, 0) (order 2) or Jet(sd_box, 1) (order 1).
    """
    xs, ws = gl
    n_gl = len(xs)
    want_o2 = sd_jet.is_order2()
    is_c = _is_complex_scalar(sd_jet.v)
    if rho is None:
        rmax = _bernstein_rho_max(sd_jet.v if is_c else acb(sd_jet.v))
        assert rmax > 1.3, f"Bernstein ellipse too tight: rho_max={rmax}"
        rho = min(4.0, 0.25 + 0.75 * rmax)
    factor = _bernstein_factor(rho, n_gl)

    z = _zero_like(sd_jet.v)
    s4 = Jet(z, z, z if want_o2 else None)
    s6 = Jet(z, z, z if want_o2 else None)
    for x, w in zip(xs, ws):
        res = _eval_pw_integrand_holo(sd_jet, x, ch, order, bc=bc, basis_mode=False)
        assert res is not None, f"GL node x={x} hit branch boundary for sd={sd_jet.v}"
        s4 = s4 + w * res[0]
        s6 = s6 + w * res[1]

    # Rigorous max |f(x)| on partial E_rho (use complex box for sd if sd is real too, since x is complex!)
    sd_c = sd_jet if is_c else Jet(acb(sd_jet.v), acb(sd_jet.d1), acb(sd_jet.d2) if want_o2 else None)
    n_comp = 2 * (3 if want_o2 else 2)

    def eval_arc(x_box):
        res = _eval_pw_integrand_holo(sd_c, x_box, ch, order, bc=bc, basis_mode=False)
        if res is None:
            return None
        return _flatten_jets(res, want_o2)

    M = _bound_on_ellipse(eval_arc, rho, n_arcs, n_comp, allow_real_symmetry=not is_c)
    s4_b, s6_b = _add_jet_bounds([s4, s6], M, factor, want_o2)
    errs = {
        "rho": float(rho),
        "n_gl": n_gl,
        "err_t4": float((M[0] * factor).upper()),
        "err_dt4": float((M[1] * factor).upper()),
        "err_t6": float((M[3 if want_o2 else 2] * factor).upper()),
        "err_dt6": float((M[4 if want_o2 else 3] * factor).upper()),
    }
    return s4_b, s6_b, errs


def bcegs_pw_basis_with_bound(sd_val, ch="00", order=6, gl=GL_64, rho=4.5, n_arcs=96, want_o2=True):
    """Exact GL basis integrals (t4/x2^2, t6/x2^3 affine in b_i) as Jet(s) + Bernstein error balls."""
    xs, ws = gl
    n_gl = len(xs)
    is_c = _is_complex_scalar(sd_val)
    one = _one_like(sd_val)
    zero = _zero_like(sd_val)
    sd_jet = Jet(sd_val, one, zero if want_o2 else None)
    factor = _bernstein_factor(rho, n_gl)

    b4_sum = {k: Jet(zero, zero, zero if want_o2 else None) for k in BASIS4_KEYS}
    b6_sum = {k: Jet(zero, zero, zero if want_o2 else None) for k in BASIS6_KEYS}
    for x, w in zip(xs, ws):
        res = _eval_pw_integrand_holo(sd_jet, x, ch, order, basis_mode=True)
        assert res is not None, f"Basis GL node hit branch boundary at sd={sd_val}"
        for k in BASIS4_KEYS:
            b4_sum[k] = b4_sum[k] + w * res[0][k]
        for k in BASIS6_KEYS:
            b6_sum[k] = b6_sum[k] + w * res[1][k]

    sd_c = sd_jet if is_c else Jet(acb(sd_jet.v), acb(sd_jet.d1), acb(sd_jet.d2) if want_o2 else None)
    n_items = len(BASIS4_KEYS) + len(BASIS6_KEYS)
    stride = 3 if want_o2 else 2

    def eval_arc(x_box):
        res = _eval_pw_integrand_holo(sd_c, x_box, ch, order, basis_mode=True)
        if res is None:
            return None
        items = [res[0][k] for k in BASIS4_KEYS] + [res[1][k] for k in BASIS6_KEYS]
        return _flatten_jets(items, want_o2)

    M = _bound_on_ellipse(eval_arc, rho, n_arcs, n_items * stride, allow_real_symmetry=not is_c)
    raw_items = [b4_sum[k] for k in BASIS4_KEYS] + [b6_sum[k] for k in BASIS6_KEYS]
    bounded = _add_jet_bounds(raw_items, M, factor, want_o2)
    # Note: polynomial basis terms (b1_4..b4_4 in t4, b1_6..b6_6 in t6) are exact polynomials
    # integrated with zero GL error for n_gl >= 2; the Bernstein ball safely over-encloses 0.
    b4_out = {k: bounded[i] for i, k in enumerate(BASIS4_KEYS)}
    off = len(BASIS4_KEYS)
    b6_out = {k: bounded[off + i] for i, k in enumerate(BASIS6_KEYS)}
    return b4_out, b6_out


def bcegs_t_at_threshold(bc, order=6):
    """EXACT closed-form (t2, t4, t6) at s_d = 4, t = u = 0 (ZERO quadrature error!). Works for arb & Jet."""
    pi = pi_arb()
    x2 = bc["x2"]
    sd4 = _as_jet_const(arb(4), x2)
    t0 = _as_jet_const(arb(0), x2)
    ls = tuple(_as_jet_const(v, x2) for v in bcegs_loop_funcs_threshold())
    lt = (t0, t0, t0, t0, t0)
    lu = lt
    a4_s, a6_s = _A_basis_of(sd4, t0, t0, ls, lt, lu, order=order)
    a4_t, a6_t = _A_basis_of(t0, sd4, t0, lt, ls, lu, order=order)
    # T^0(4,0,0) = 3 A(4,0,0) + 2 A(0,4,0); (1/(64*pi)) * int_{-1}^1 dz = 1/(32*pi)
    norm = 1 / (32 * pi)
    t2 = 7 * x2 * norm
    tot4 = a4_s["c0"] * 3 + a4_t["c0"] * 2
    for k in BASIS4_KEYS[1:]:
        tot4 += bc[k] * (3 * a4_s[k] + 2 * a4_t[k])
    t4 = (x2 * x2) * tot4 * norm
    if order == 4:
        return t2, t4, t0
    tot6 = a6_s["c0"] * 3 + a6_t["c0"] * 2
    for k in BASIS6_KEYS[1:]:
        tot6 += bc[k] * (3 * a6_s[k] + 2 * a6_t[k])
    t6 = (x2 * x2 * x2) * tot6 * norm
    return t2, t4, t6


# Universal s_2 = 0.5 basis cache (computed once with GL_64 + Bernstein error balls, ZERO FD!)
_S2_BASIS_CACHE = {}


def get_s2_basis(ch="00"):
    if ch not in _S2_BASIS_CACHE:
        s2 = arb("0.5") if ch == "00" else arb(2)
        rmax = _bernstein_rho_max(acb(s2))
        if ch == "00":
            rho = min(2.45, 0.25 + 0.75 * rmax)
            gl_s2 = GL_80
        else:
            rho = min(6.0, 0.25 + 0.75 * rmax)
            gl_s2 = GL_64
        _S2_BASIS_CACHE[ch] = bcegs_pw_basis_with_bound(s2, ch=ch, order=6, gl=gl_s2, rho=rho, n_arcs=96, want_o2=True)
    return _S2_BASIS_CACHE[ch]


def _s2_coeffs_from_bc(bc, order, ch):
    """Exact (t4_s2, t4_p_s2, t4_pp_s2, t6_s2, t6_p_s2) from universal basis (works for arb & Jet in m_pi!)."""
    b4, b6 = get_s2_basis(ch)
    x2 = bc["x2"]
    x4 = x2 * x2

    def lin(basis, keys, scale):
        v = _as_jet_const(basis["c0"].v, x2)
        d1 = _as_jet_const(basis["c0"].d1, x2)
        d2 = _as_jet_const(basis["c0"].d2, x2)
        for k in keys[1:]:
            bk = bc[k]
            v = v + bk * _as_jet_const(basis[k].v, x2)
            d1 = d1 + bk * _as_jet_const(basis[k].d1, x2)
            d2 = d2 + bk * _as_jet_const(basis[k].d2, x2)
        return v * scale, d1 * scale, d2 * scale

    t4_0, t4_p, t4_pp = lin(b4, BASIS4_KEYS, x4)
    if order == 4:
        z = _as_jet_const(0, x2)
        return t4_0, t4_p, t4_pp, z, z
    t6_0, t6_p, _ = lin(b6, BASIS6_KEYS, x4 * x2)
    return t4_0, t4_p, t4_pp, t6_0, t6_p


def bcegs_partial_wave(s_dim, bc, order=6, ch="00", gl=GL_48):
    """Fast partial-wave projection (t2, t4, t6) for dimensionless s_dim = s / M_pi^2."""
    pi = pi_arb()
    xs, ws = gl
    s2 = acb(0)
    s4 = acb(0)
    s6 = acb(0)
    half = (s_dim - 4) / 2
    for x, w in zip(xs, ws):
        zc = (x + 1) / 2
        wt = w
        t = -half * (1 - zc)
        u = -half * (1 + zc)
        Astu, Atsu, Auts = bcegs_A_parts(s_dim, t, u, bc, order=order)
        if ch == "00":
            s2 += wt * (3 * Astu[0] + Atsu[0] + Auts[0])
            s4 += wt * (3 * Astu[1] + Atsu[1] + Auts[1])
            s6 += wt * (3 * Astu[2] + Atsu[2] + Auts[2])
        elif ch == "20":
            s2 += wt * (Atsu[0] + Auts[0])
            s4 += wt * (Atsu[1] + Auts[1])
            s6 += wt * (Atsu[2] + Auts[2])
        elif ch == "11":
            s2 += wt * zc * (Atsu[0] - Auts[0])
            s4 += wt * zc * (Atsu[1] - Auts[1])
            s6 += wt * zc * (Atsu[2] - Auts[2])
        else:
            raise ValueError(ch)
    norm = 1 / (64 * pi)
    return s2 * norm, s4 * norm, s6 * norm


def sig_uhp_dim(sd):
    """Phase space sigma(s_d) = sqrt(1 - 4/s_d) on UHP and subthreshold (0, 4); works for acb, arb, Jet."""
    if isinstance(sd, Jet):
        val = 1 - 4 / sd
        vv = val.v
        if _is_complex_scalar(vv):
            if vv.imag.contains(0) and vv.real.upper() < 0:
                return (4 / sd - 1).sqrt() * acb(0, 1)
            return val.sqrt()
        # Real subthreshold (0, 4): return pure imag Jet? Callers on real axis handle 2i*sig = -2*sqrt(4/s - 1)!
        return val.sqrt()
    val = 1 - 4 / sd
    if val.imag.contains(0) and val.real < 0:
        return acb(0, (-val.real).sqrt())
    return val.sqrt()


def eval_t2_dim(sd, bc, ch="00"):
    pi = pi_arb()
    x2 = bc["x2"]
    if ch == "00":
        return x2 * (2 * sd - 1) / (32 * pi)
    if ch == "20":
        return -x2 * (sd - 2) / (32 * pi)
    if ch == "11":
        return x2 * (sd - 4) / (96 * pi)
    raise ValueError(ch)


def _asub_from_terms(sd, s2, t2p, sA, t4_s2, t4_p_s2, t4_pp_s2, t6_s2, t6_p_s2, order):
    ds = sd - s2
    if order == 4:
        return t4_s2 - (s2 - sA) * ds * (t2p - t4_p_s2) / (sd - sA)
    return (
        t4_s2 - 2 * t4_s2 * t4_p_s2 / t2p
        - t4_s2 * t4_s2 / (t2p * ds)
        + t6_s2
        + (ds * (sA - s2) / (sd - sA)) * (
            t2p - t4_p_s2 - t6_p_s2
            + (t4_p_s2 * t4_p_s2 + t4_pp_s2 * t4_s2) / t2p
        )
    )


class MiamAmp:
    """1-loop or 2-loop mIAM in dimensionless s_d = s / M_pi^2 using exact BCEGS97 projection."""

    def __init__(self, mpi, F_chiral, lecs, order=6, mu=MU_DEFAULT, ch="00", modified=True, erratum_2l2=False, gl=GL_48):
        self.mpi = A(mpi)
        self.F_chiral = A(F_chiral)
        self.Fpi = fpi_from_F(self.F_chiral, self.mpi, lecs, order=order, mu=mu, erratum_2l2=erratum_2l2)
        self.lecs = lecs
        self.order = order
        self.mu = mu
        self.ch = ch
        self.modified = modified if ch in ("00", "20") else False
        self.gl = gl
        self.bc = bcegs_b_coeffs(self.mpi, self.Fpi, lecs, mu=mu)
        pi = pi_arb()
        if ch == "00":
            self.s2 = arb("0.5")
            self.t2p = self.bc["x2"] / (16 * pi)
        elif ch == "20":
            self.s2 = arb(2)
            self.t2p = -self.bc["x2"] / (32 * pi)
        else:
            self.s2 = arb(4)
            self.t2p = self.bc["x2"] / (96 * pi)

        if self.modified:
            t4_0, t4_p, t4_pp, t6_0, t6_p = _s2_coeffs_from_bc(self.bc, self.order, self.ch)
            self.t4_s2 = t4_0
            self.t4_p_s2 = t4_p
            self.t4_pp_s2 = t4_pp
            self.t6_s2 = t6_0
            self.t6_p_s2 = t6_p
            if self.order == 4:
                self.sA = self.s2 - self.t4_s2 / self.t2p
            else:
                s4_v = -self.t4_s2 / self.t2p
                s6_v = (self.t4_s2 * self.t4_p_s2 / self.t2p - self.t6_s2) / self.t2p
                self.sA = self.s2 + s4_v + s6_v

    def _A_sub(self, sd):
        if not self.modified:
            return _as_jet_const(0, sd)
        return _asub_from_terms(
            sd, self.s2, self.t2p, self.sA,
            self.t4_s2, self.t4_p_s2, self.t4_pp_s2, self.t6_s2, self.t6_p_s2, self.order,
        )

    def denom_I(self, sd):
        t2, t4, t6 = bcegs_partial_wave(sd, self.bc, order=self.order, ch=self.ch, gl=self.gl)
        As = self._A_sub(sd)
        if self.order == 4:
            return t2 - t4 + As
        return t2 - t4 + t4 * t4 / t2 - t6 + As

    def denom_II(self, sd):
        t2 = eval_t2_dim(sd, self.bc, self.ch)
        return self.denom_I(sd) + acb(0, 2) * sig_uhp_dim(sd) * t2 * t2

    def denom_jet1_with_bound(self, sd_box, sheet="II", gl=GL_64, rho=None, n_arcs=64):
        """Exact Jet1(D, D') over acb box sd_box WITH Bernstein-ellipse quadrature error balls."""
        sd_j = Jet(sd_box, acb(1))
        t2 = eval_t2_dim(sd_j, self.bc, self.ch)
        t4, t6, qerrs = bcegs_pw_with_bound(sd_j, self.bc, order=self.order, ch=self.ch, gl=gl, rho=rho, n_arcs=n_arcs)
        As = self._A_sub(sd_j)
        if self.order == 4:
            D = t2 - t4 + As
        else:
            D = t2 - t4 + t4 * t4 / t2 - t6 + As
        if sheet == "II":
            D = D + acb(0, 2) * sig_uhp_dim(sd_j) * t2 * t2
        return D, qerrs

    def t_I(self, sd):
        t2 = eval_t2_dim(sd, self.bc, self.ch)
        return t2 * t2 / self.denom_I(sd)

    def coupling_g_GeV(self, sd_pole, sheet="II"):
        """Exact forward-mode AD coupling |g| in GeV (zero finite-difference truncation error!)."""
        sd_c = sd_pole if isinstance(sd_pole, acb) else C(sd_pole)
        if sd_c.imag.contains(0) and sd_c.real.upper() < 4.0 and sd_c.real.lower() > 0.0:
            # Real subthreshold pole: evaluate pure real Jet1
            sd_j = Jet(sd_c.real, arb(1))
            t2 = eval_t2_dim(sd_j, self.bc, self.ch)
            t4, t6, _ = bcegs_pw_with_bound(sd_j, self.bc, order=self.order, ch=self.ch, gl=GL_48, n_arcs=48)
            As = self._A_sub(sd_j)
            D = (t2 - t4 + As) if self.order == 4 else (t2 - t4 + t4 * t4 / t2 - t6 + As)
            if sheet == "II":
                D = D - 2 * (4 / sd_j - 1).sqrt() * t2 * t2
            g2 = -16 * pi_arb() * (self.mpi**2) * (t2.v * t2.v / D.d1)
            return abs(g2).sqrt()
        D, _ = self.denom_jet1_with_bound(sd_c, sheet=sheet, gl=GL_48, n_arcs=48)
        t2 = eval_t2_dim(sd_c, self.bc, self.ch)
        g2 = -16 * pi_arb() * (self.mpi**2) * (t2 * t2 / D.d1)
        return abs(g2.sqrt())

    def ere_params_est(self):
        """Numerical diagnostic estimate of (a_0^0, r_0^0) in m_pi^{-1} units via small dk^2=1e-10."""
        # Exact threshold scattering length a_0^0 at s_d = 4 exact!
        t2_th, t4_th, t6_th = bcegs_t_at_threshold(self.bc, order=self.order)
        As_th = self._A_sub(arb(4))
        D_th = (t2_th - t4_th + As_th) if self.order == 4 else (t2_th - t4_th + t4_th * t4_th / t2_th - t6_th + As_th)
        a00_exact = (t2_th * t2_th) / D_th
        dk2 = arb("1e-10")
        def kc(k2v):
            sd = 4 + 4 * k2v
            t2 = eval_t2_dim(C(sd), self.bc, self.ch)
            inv_t = self.denom_I(C(sd)) / (t2 * t2)
            return (sd.sqrt() / 2) * inv_t.real
        f1, f2 = kc(dk2), kc(2 * dk2)
        slope = (f2 - f1) / dk2
        return a00_exact, 2 * slope


def find_complex_root(amp, z0, sheet="II", tol="1e-34", max_iter=50):
    z = acb(z0)
    tol_a = A(tol)
    for _ in range(max_iter):
        # Fast midpoint Newton with exact AD (no ellipse overhead during seed polishing)
        sd_j = Jet(z, acb(1))
        xs, ws = GL_48
        t2 = eval_t2_dim(sd_j, amp.bc, amp.ch)
        s4 = Jet(acb(0), acb(0))
        s6 = Jet(acb(0), acb(0))
        for x, w in zip(xs, ws):
            res = _eval_pw_integrand_holo(sd_j, x, amp.ch, amp.order, bc=amp.bc, basis_mode=False)
            if res is None:
                return z
            s4 = s4 + w * res[0]
            s6 = s6 + w * res[1]
        As = amp._A_sub(sd_j)
        D = (t2 - s4 + As) if amp.order == 4 else (t2 - s4 + s4 * s4 / t2 - s6 + As)
        if sheet == "II":
            D = D + acb(0, 2) * sig_uhp_dim(sd_j) * t2 * t2
        f, df = D.v, D.d1
        if abs(f) < tol_a:
            return acb(z.real.mid(), z.imag.mid())
        if abs(df).contains(0):
            break
        dz = f / df
        if abs(dz) > arb("1.5"):
            dz = dz * (arb("1.5") / abs(dz))
        z_new = acb(z.real.mid(), z.imag.mid()) - acb(dz.real.mid(), dz.imag.mid())
        if z_new.imag < 0:
            z_new = acb(z_new.real, -z_new.imag)
        if abs(z_new - z) < tol_a:
            return z_new
        z = z_new
    return acb(z.real.mid(), z.imag.mid())


def safe_bisect(fn_real, a, b, max_iter=48, tol="1e-15"):
    """Safe IVT bisection: NEVER collapses [a, b] when midpoint sign is uncertain!"""
    fa = fn_real(a)
    fb = fn_real(b)
    if fa.contains(0) or fb.contains(0) or not (fa * fb < 0):
        return a, b, False
    tol_a = A(tol)
    for _ in range(max_iter):
        if abs(b - a) < tol_a:
            break
        m = (a + b) / 2
        fm = fn_real(m)
        if fm.contains(0):
            # Keep uncollapsed strictly sign-bracketing interval [a, b]!
            break
        if fa * fm < 0:
            b, fb = m, fm
        else:
            a, fa = m, fm
    return a, b, True


def find_real_roots(fn_real, x_lo, x_hi, n_grid=32, skip_poles=True):
    roots = []
    xs = [x_lo + (x_hi - x_lo) * i / n_grid for i in range(n_grid + 1)]
    vals = []
    for x in xs:
        v = fn_real(x)
        vals.append(float(v.mid()) if v.is_finite() else float("nan"))
    for i in range(n_grid):
        v1, v2 = vals[i], vals[i + 1]
        if not (math.isfinite(v1) and math.isfinite(v2)):
            continue
        if v1 == 0.0:
            roots.append(xs[i])
        elif v1 * v2 < 0 and ((not skip_poles) or (abs(v1) < 1.0 and abs(v2) < 1.0)):
            a, b, ok = safe_bisect(fn_real, xs[i], xs[i + 1], max_iter=48, tol="1e-14")
            if ok:
                roots.append((a + b) / 2)
    return roots


def certify_complex_pole(amp, z_approx, sheet="II", box_rad="1e-6", n_gl=64):
    """Rigorous Krawczyk complex-pole certification with exact AD derivative + Bernstein GL bound."""
    gl = GL_64 if n_gl == 64 else GL_48
    r_init = A(box_rad)
    z0 = acb(z_approx.real.mid(), z_approx.imag.mid())
    box = acb(arb(z0.real, r_init), arb(z0.imag, r_init))
    if not (box.imag.lower() > 0):
        return {"certified": False, "reason": "box_touches_real_axis"}

    rmax = _bernstein_rho_max(box)
    rho = min(3.8, 0.25 + 0.75 * rmax)
    D_z0, _ = amp.denom_jet1_with_bound(z0, sheet=sheet, gl=gl, rho=rho, n_arcs=64)
    D_box, qerrs = amp.denom_jet1_with_bound(box, sheet=sheet, gl=gl, rho=rho, n_arcs=64)
    df0 = acb(D_z0.d1.real.mid(), D_z0.d1.imag.mid())
    if abs(df0).contains(0):
        return {"certified": False, "reason": "df0_contains_zero"}
    contraction_ball = 1 - D_box.d1 / df0
    contraction = float(abs(contraction_ball).upper())
    K = z0 - D_z0.v / df0 + contraction_ball * (box - z0)
    contained = _is_strictly_inside(K, box)
    certified = bool(contained and contraction < 1.0)

    # Iterative Krawczyk tightening inside the certified uniqueness box!
    K_tight = K
    if certified:
        for _ in range(4):
            r_re = K_tight.real.rad() * 2
            r_im = K_tight.imag.rad() * 2
            r_new = max(r_re, r_im, arb("1e-58"))
            zm = acb(K_tight.real.mid(), K_tight.imag.mid())
            b2 = acb(arb(zm.real, r_new), arb(zm.imag, r_new))
            # Ensure b2 stays inside initial uniqueness box
            if not (b2.real.lower() >= box.real.lower() and b2.real.upper() <= box.real.upper()
                    and b2.imag.lower() >= box.imag.lower() and b2.imag.upper() <= box.imag.upper()):
                break
            D_m, _ = amp.denom_jet1_with_bound(zm, sheet=sheet, gl=gl, rho=rho, n_arcs=64)
            D_b2, _ = amp.denom_jet1_with_bound(b2, sheet=sheet, gl=gl, rho=rho, n_arcs=64)
            dfm = acb(D_m.d1.real.mid(), D_m.d1.imag.mid())
            c2 = 1 - D_b2.d1 / dfm
            K2 = zm - D_m.v / dfm + c2 * (b2 - zm)
            if _is_strictly_inside(K2, b2) and float(abs(c2).upper()) < 1.0:
                if max(K2.real.rad(), K2.imag.rad()) < max(K_tight.real.rad(), K_tight.imag.rad()):
                    K_tight = K2
                else:
                    K_tight = K2
                    break
            else:
                break

    rs = K_tight.sqrt().conjugate() * amp.mpi * 1000
    rs_rad_mev = float(max(rs.real.rad(), rs.imag.rad()).upper())
    return {
        "K": K_tight,
        "certified": certified,
        "uniqueness_box_rad_sd": float(r_init),
        "final_K_rad_sd": float(max(K_tight.real.rad(), K_tight.imag.rad()).upper()),
        "final_K_rad_MeV": rs_rad_mev,
        "contraction_factor": contraction,
        "bernstein_rho": qerrs["rho"],
        "n_gl": qerrs["n_gl"],
        "quad_err_t4": qerrs["err_t4"],
        "quad_err_dt4": qerrs["err_dt4"],
        "quad_err_t6": qerrs["err_t6"],
        "quad_err_dt6": qerrs["err_dt6"],
        "Re_MeV": float(rs.real.mid()),
        "Im_MeV": float(rs.imag.mid()),
        "Re_interval_MeV": interval_pair(rs.real),
        "Im_interval_MeV": interval_pair(rs.imag),
    }


# ---- Exact 2D bivariate evaluation of g(s, m_pi) = D^II / t_2^2 and its derivatives ----
def _inv_t2_II_jet2(sd_box, mv_box, F_box, lecs, order, mu=MU_DEFAULT, gl=GL_48, n_arcs=64):
    """Exact (g, g_s, g_m, g_ss, g_sm) + sA(mv) + t2(sd, mv) with Bernstein GL error balls!

    Exploits exact factorization: dimensionless basis functions depend ONLY on s_d,
    while m_pi enters EXCLUSIVELY through bc(m_pi) and _S2_BASIS!
    """
    pi = pi_arb()
    mv_j = Jet(mv_box, arb(1))
    Fpi_j = fpi_from_F(F_box, mv_j, lecs, order=order, mu=mu)
    bc_j = bcegs_b_coeffs(mv_j, Fpi_j, lecs, mu=mu)
    bc_v = {k: v.v for k, v in bc_j.items()}
    bc_m = {k: v.d1 for k, v in bc_j.items()}

    # 1. Exact basis integrals at sd_box with GL + Bernstein ellipse bounds (order 2 in s_d!)
    rmax = _bernstein_rho_max(acb(sd_box))
    rho = min(6.0, 0.25 + 0.75 * rmax)
    b4_s, b6_s = bcegs_pw_basis_with_bound(sd_box, ch="00", order=order, gl=gl, rho=rho, n_arcs=n_arcs, want_o2=True)

    # Combine affine basis with bc_j -> (v, ds, dss, dm, dsm)
    def combine_pw(basis, keys, pwr):
        x2_j = bc_j["x2"]
        sc_j = x2_j * x2_j if pwr == 4 else x2_j * x2_j * x2_j
        # u(s, m) = sum_k b_k(m) * phi_k(s)
        u_v, u_s, u_ss = basis["c0"].v, basis["c0"].d1, basis["c0"].d2
        u_m, u_sm = arb(0), arb(0)
        for k in keys[1:]:
            bv, bm = bc_v[k], bc_m[k]
            pk = basis[k]
            u_v += bv * pk.v
            u_s += bv * pk.d1
            u_ss += bv * pk.d2
            u_m += bm * pk.v
            u_sm += bm * pk.d1
        sv, sm = sc_j.v, sc_j.d1
        return (sv * u_v, sv * u_s, sv * u_ss, sm * u_v + sv * u_m, sm * u_s + sv * u_sm)

    t4 = combine_pw(b4_s, BASIS4_KEYS, 4)
    t6 = combine_pw(b6_s, BASIS6_KEYS, 6) if order == 6 else (arb(0),) * 5

    # Helper ops on 5-tuples (v, s, ss, m, sm)
    def t_add(a, b):
        return tuple(x + y for x, y in zip(a, b))

    def t_sub(a, b):
        return tuple(x - y for x, y in zip(a, b))

    def t_mul(a, b):
        return (
            a[0] * b[0],
            a[1] * b[0] + a[0] * b[1],
            a[2] * b[0] + 2 * a[1] * b[1] + a[0] * b[2],
            a[3] * b[0] + a[0] * b[3],
            a[4] * b[0] + a[1] * b[3] + a[3] * b[1] + a[0] * b[4],
        )

    def t_div(a, b):
        inv = 1 / b[0]
        q = a[0] * inv
        qs = (a[1] - q * b[1]) * inv
        qm = (a[3] - q * b[3]) * inv
        qss = (a[2] - 2 * qs * b[1] - q * b[2]) * inv
        qsm = (a[4] - qs * b[3] - qm * b[1] - q * b[4]) * inv
        return (q, qs, qss, qm, qsm)

    def t_const_m(jet_m):
        return (jet_m.v, arb(0), arb(0), jet_m.d1, arb(0))

    # 2. Exact t2(s, m)
    x2_j = bc_j["x2"]
    lin_s = (2 * sd_box - 1) / (32 * pi)
    t2 = (x2_j.v * lin_s, x2_j.v / (16 * pi), arb(0), x2_j.d1 * lin_s, x2_j.d1 / (16 * pi))

    # 3. Exact _A_sub(s, m) from universal _S2_BASIS (with exact d/dm of t4_pp_s2 too!)
    s2 = arb("0.5")
    t2p_j = x2_j / (16 * pi)
    t4_0j, t4_pj, t4_ppj, t6_0j, t6_pj = _s2_coeffs_from_bc(bc_j, order, "00")
    if order == 4:
        sA_j = s2 - t4_0j / t2p_j
    else:
        sA_j = s2 + (-t4_0j / t2p_j) + (t4_0j * t4_pj / t2p_j - t6_0j) / t2p_j

    sd_t = (sd_box, arb(1), arb(0), arb(0), arb(0))
    ds_t = (sd_box - s2, arb(1), arb(0), arb(0), arb(0))
    sA_t = t_const_m(sA_j)
    t2p_t = t_const_m(t2p_j)
    if order == 4:
        As = t_sub(t_const_m(t4_0j), t_div(t_mul(t_mul(t_const_m(s2 - sA_j), ds_t), t_const_m(t2p_j - t4_pj)), t_sub(sd_t, sA_t)))
        D_I = t_add(t_sub(t2, t4), As)
    else:
        c_const = t_const_m(t4_0j - 2 * t4_0j * t4_pj / t2p_j + t6_0j)
        c_pole = t_const_m(t4_0j * t4_0j / t2p_j)
        c_fac = t_const_m((sA_j - s2) * (t2p_j - t4_pj - t6_pj + (t4_pj * t4_pj + t4_ppj * t4_0j) / t2p_j))
        As = t_add(t_sub(c_const, t_div(c_pole, ds_t)), t_div(t_mul(ds_t, c_fac), t_sub(sd_t, sA_t)))
        D_I = t_add(t_sub(t_add(t_sub(t2, t4), t_div(t_mul(t4, t4), t2)), t6), As)

    # 4. Exact g = D^II / t_2^2 = D^I / t_2^2 - 2 * sqrt(4/s_d - 1) on real s_d in (0, 4)!
    assert sd_box.lower() > 0.5 and sd_box.upper() < 4.0, f"sd_box={sd_box} outside (0.5, 4)"
    sd_j = Jet(sd_box, arb(1), arb(0))
    tau_j = (4 / sd_j - 1).sqrt()
    inv_t_I = t_div(D_I, t_mul(t2, t2))
    g = (
        inv_t_I[0] - 2 * tau_j.v,
        inv_t_I[1] - 2 * tau_j.d1,
        inv_t_I[2] - 2 * tau_j.d2,
        inv_t_I[3],
        inv_t_I[4],
    )
    return g, sA_j.v, t2[0], float(rho)


def certify_collision_2d_krawczyk(F_box, lecs, order, s_seed, m_seed, rs_init="1e-6", rm_init="1e-6"):
    """Certify collision double zero (s*, m_pi^coll) via 2D Krawczyk on (g, g_s) = (0, 0)."""
    s0 = s_seed.mid()
    m0 = m_seed.mid()
    # Polish seed via 2D Newton using exact derivatives (no FD!)
    for _ in range(10):
        g, _, _, _ = _inv_t2_II_jet2(s0, m0, F_box, lecs, order, gl=GL_48, n_arcs=48)
        F0, Fm = g[0], g[1]
        J00, J01, J10, J11 = g[1], g[3], g[2], g[4]
        det = J00 * J11 - J01 * J10
        if abs(det).contains(0):
            break
        ds = (J11 * F0 - J01 * Fm) / det
        dm = (-J10 * F0 + J00 * Fm) / det
        s0 = (s0 - ds).mid()
        m0 = (m0 - dm).mid()
        if max(abs(ds), abs(dm)) < arb("1e-50"):
            break

    rs = A(rs_init)
    rm = A(rm_init)
    Xs = arb(s0, rs)
    Xm = arb(m0, rm)
    g0, _, _, _ = _inv_t2_II_jet2(s0, m0, F_box, lecs, order, gl=GL_48, n_arcs=64)
    gX, sA_X, t2_X, rho = _inv_t2_II_jet2(Xs, Xm, F_box, lecs, order, gl=GL_48, n_arcs=64)

    # Preconditioner Y = mid(J_F(x0))^{-1}
    j00, j01, j10, j11 = g0[1].mid(), g0[3].mid(), g0[2].mid(), g0[4].mid()
    det0 = j00 * j11 - j01 * j10
    y00, y01, y10, y11 = j11 / det0, -j01 / det0, -j10 / det0, j00 / det0

    # Interval Jacobian J_F(X)
    J00, J01, J10, J11 = gX[1], gX[3], gX[2], gX[4]
    M00 = 1 - (y00 * J00 + y01 * J10)
    M01 = -(y00 * J01 + y01 * J11)
    M10 = -(y10 * J00 + y11 * J10)
    M11 = 1 - (y10 * J01 + y11 * J11)

    F0, F1 = g0[0], g0[1]
    Ks = s0 - (y00 * F0 + y01 * F1) + M00 * (Xs - s0) + M01 * (Xm - m0)
    Km = m0 - (y10 * F0 + y11 * F1) + M10 * (Xs - s0) + M11 * (Xm - m0)

    # Weighted l_infty contraction norm for Banach fixed-point uniqueness on convex box X
    c_row0 = float((abs(M00) + abs(M01) * (rm / rs)).upper())
    c_row1 = float((abs(M10) * (rs / rm) + abs(M11)).upper())
    contraction = max(c_row0, c_row1)
    contained = _is_strictly_inside(Ks, Xs) and _is_strictly_inside(Km, Xm)
    above_adler = bool(Xs.lower() > sA_X.upper())
    t2_nonzero = bool(not t2_X.contains(0) and Xs.lower() > 0.5 and Xs.upper() < 4.0)
    g_ss_nz = bool(not gX[2].contains(0))
    g_m_nz = bool(not gX[3].contains(0))
    fold_sign_ok = bool((gX[2] * gX[3]).upper() < 0.0)
    certified = bool(contained and contraction < 1.0 and above_adler and t2_nonzero and g_ss_nz and g_m_nz and fold_sign_ok)

    # Tighten enclosure K_tight inside uniqueness box X
    Ks_t, Km_t = Ks, Km
    if certified:
        for _ in range(3):
            rs2 = max(Ks_t.rad() * 2, arb("1e-56"))
            rm2 = max(Km_t.rad() * 2, arb("1e-56"))
            sm2, mm2 = Ks_t.mid(), Km_t.mid()
            Xs2, Xm2 = arb(sm2, rs2), arb(mm2, rm2)
            if not (Xs2.lower() >= Xs.lower() and Xs2.upper() <= Xs.upper()
                    and Xm2.lower() >= Xm.lower() and Xm2.upper() <= Xm.upper()):
                break
            g02, _, _, _ = _inv_t2_II_jet2(sm2, mm2, F_box, lecs, order, gl=GL_48, n_arcs=64)
            gX2, _, _, _ = _inv_t2_II_jet2(Xs2, Xm2, F_box, lecs, order, gl=GL_48, n_arcs=64)
            dj = g02[1].mid() * g02[4].mid() - g02[3].mid() * g02[2].mid()
            yy00, yy01 = g02[4].mid() / dj, -g02[3].mid() / dj
            yy10, yy11 = -g02[2].mid() / dj, g02[1].mid() / dj
            MM00 = 1 - (yy00 * gX2[1] + yy01 * gX2[2])
            MM01 = -(yy00 * gX2[3] + yy01 * gX2[4])
            MM10 = -(yy10 * gX2[1] + yy11 * gX2[2])
            MM11 = 1 - (yy10 * gX2[3] + yy11 * gX2[4])
            Ks2 = sm2 - (yy00 * g02[0] + yy01 * g02[1]) + MM00 * (Xs2 - sm2) + MM01 * (Xm2 - mm2)
            Km2 = mm2 - (yy10 * g02[0] + yy11 * g02[1]) + MM10 * (Xs2 - sm2) + MM11 * (Xm2 - mm2)
            c2 = max(
                float((abs(MM00) + abs(MM01) * (rm2 / rs2)).upper()),
                float((abs(MM10) * (rs2 / rm2) + abs(MM11)).upper()),
            )
            if _is_strictly_inside(Ks2, Xs2) and _is_strictly_inside(Km2, Xm2) and c2 < 1.0:
                Ks_t, Km_t = Ks2, Km2
                if Km2.rad() < arb("1e-48"):
                    break
            else:
                break

    return {
        "Ks": Ks_t,
        "Km": Km_t,
        "certified": certified,
        "uniqueness_box_rs_sd": float(rs),
        "uniqueness_box_rm_MeV": float(rm * 1000),
        "final_K_rad_sd": float(Ks_t.rad().upper()),
        "final_K_rad_MeV": float((Km_t.rad() * 1000).upper()),
        "weighted_contraction": contraction,
        "bernstein_rho": rho,
        "n_gl": 48,
        "double_zero_nondegenerate": bool(g_ss_nz and g_m_nz and fold_sign_ok),
        "g_ss_sign": 1 if gX[2].lower() > 0 else (-1 if gX[2].upper() < 0 else 0),
        "g_m_sign": 1 if gX[3].lower() > 0 else (-1 if gX[3].upper() < 0 else 0),
        "g_residual_at_K": float(abs(g0[0]).upper()),
        "gs_residual_at_K": float(abs(g0[1]).upper()),
    }


def _D_thr_exact_jet(mv_in, F_box, lecs, order, mu=MU_DEFAULT):
    """Exact D^I(s_d = 4; m_pi) with ZERO projection quadrature at s_d=4 (arb or Jet in m_pi)."""
    Fpi = fpi_from_F(F_box, mv_in, lecs, order=order, mu=mu)
    bc = bcegs_b_coeffs(mv_in, Fpi, lecs, mu=mu)
    t2, t4, t6 = bcegs_t_at_threshold(bc, order=order)
    pi = pi_arb()
    t2p = bc["x2"] / (16 * pi)
    t4_0, t4_p, t4_pp, t6_0, t6_p = _s2_coeffs_from_bc(bc, order, "00")
    s2 = arb("0.5")
    if order == 4:
        sA = s2 - t4_0 / t2p
    else:
        sA = s2 + (-t4_0 / t2p) + (t4_0 * t4_p / t2p - t6_0) / t2p
    As = _asub_from_terms(arb(4), s2, t2p, sA, t4_0, t4_p, t4_pp, t6_0, t6_p, order)
    D = (t2 - t4 + As) if order == 4 else (t2 - t4 + t4 * t4 / t2 - t6 + As)
    return D, _val(sA), _val(t2)


def certify_threshold_bind(F_box, lecs, order, lo_ivt, hi_ivt):
    """Certify exact s_d=4 threshold crossing m_pi^bind via safe IVT + 1D Krawczyk."""
    def D_real(mv):
        D, _, _ = _D_thr_exact_jet(mv, F_box, lecs, order)
        return D

    a, b, ok_ivt = safe_bisect(D_real, lo_ivt, hi_ivt, max_iter=50, tol="1e-16")
    assert ok_ivt, f"IVT bracket failed for threshold crossing: [{lo_ivt}, {hi_ivt}]"
    assert D_real(a) * D_real(b) < 0, "IVT bracket lost strict sign separation!"

    # Polish midpoint via exact 1D Newton
    m0 = ((a + b) / 2).mid()
    for _ in range(10):
        Dj, _, _ = _D_thr_exact_jet(Jet(m0, arb(1)), F_box, lecs, order)
        if abs(Dj.d1).contains(0):
            break
        dm = Dj.v / Dj.d1
        m0 = (m0 - dm).mid()
        if abs(dm) < arb("1e-52"):
            break

    # 1D Krawczyk uniqueness box (centered at m0, radius rm_init)
    rm = A("1e-6")
    Xm = arb(m0, rm)
    D0, _, _ = _D_thr_exact_jet(Jet(m0, arb(1)), F_box, lecs, order)
    DX, sA_X, t2_X = _D_thr_exact_jet(Jet(Xm, arb(1)), F_box, lecs, order)
    dm0 = D0.d1.mid()
    cb = 1 - DX.d1 / dm0
    contraction = float(abs(cb).upper())
    K = m0 - D0.v / dm0 + cb * (Xm - m0)
    contained = _is_strictly_inside(K, Xm)
    transversal = bool(not DX.d1.contains(0))
    above_sA = bool(sA_X.upper() < 4.0)
    t2_pos = bool(t2_X.lower() > 0.0)
    certified = bool(contained and contraction < 1.0 and transversal and above_sA and t2_pos)

    K_tight = K
    if certified:
        for _ in range(3):
            r2 = max(K_tight.rad() * 2, arb("1e-58"))
            mc = K_tight.mid()
            X2 = arb(mc, r2)
            if not (X2.lower() >= Xm.lower() and X2.upper() <= Xm.upper()):
                break
            D02, _, _ = _D_thr_exact_jet(Jet(mc, arb(1)), F_box, lecs, order)
            DX2, _, _ = _D_thr_exact_jet(Jet(X2, arb(1)), F_box, lecs, order)
            c2 = 1 - DX2.d1 / D02.d1.mid()
            K2 = mc - D02.v / D02.d1.mid() + c2 * (X2 - mc)
            if _is_strictly_inside(K2, X2) and float(abs(c2).upper()) < 1.0:
                K_tight = K2
                if K2.rad() < arb("1e-50"):
                    break
            else:
                break

    # Verify strict IVT existence of a Sheet-I bound-state pole below s_d = 4 at m_bind + 0.5 MeV
    md = K_tight.mid() + A("0.0005")
    amp_d = MiamAmp(md, F_box, lecs, order=order, ch="00", gl=GL_48)
    s_lo = max(amp_d.sA + arb("0.05"), arb("0.70"))
    d_at_4, _, _ = _D_thr_exact_jet(md, F_box, lecs, order)
    bs_br = find_real_roots(lambda xr: amp_d.denom_I(C(xr)).real, s_lo, arb("3.999999"), n_grid=28)
    bs_verified_above = bool(len(bs_br) > 0 and not d_at_4.contains(0))

    return {
        "Km": K_tight,
        "certified": certified,
        "ivt_bracket_MeV": interval_pair(arb((a + b) / 2, (b - a) / 2) * 1000),
        "uniqueness_box_rm_MeV": float(rm * 1000),
        "final_K_rad_MeV": float((K_tight.rad() * 1000).upper()),
        "contraction_factor": contraction,
        "transversal_dD_dm_nonzero": transversal,
        "sA_lt_4_and_t2_pos": bool(above_sA and t2_pos),
        "bound_state_verified_at_plus_0p5MeV": bs_verified_above,
        "D_I_exact_s4_residual": float(abs(D0.v).upper()),
    }


def verify_unitarity_and_benchmarks():
    """Verify GL convergence, exact s=4 limits, basis match, unitarity, BCEGS97 vs 2009.04479v2, PR10 Tables IV & V."""
    checks = {}
    results = {}

    lecs = LEC_SETS["PR10_FitA"]
    F = solve_chiral_F(lecs, order=6)
    mpi = A(MPI_PHYS)
    Fpi = fpi_from_F(F, mpi, lecs, order=6)
    bc = bcegs_b_coeffs(mpi, Fpi, lecs)
    sd_test = C(8, arb("1e-45"))

    # 1. GL 32 vs 48 convergence
    t2_32, t4_32, t6_32 = bcegs_partial_wave(sd_test, bc, order=6, ch="00", gl=GL_32)
    t2_48, t4_48, t6_48 = bcegs_partial_wave(sd_test, bc, order=6, ch="00", gl=GL_48)
    gl_err = max(abs(t4_48 - t4_32), abs(t6_48 - t6_32))
    checks["gl32_vs_gl48_lt_1e20"] = bool(gl_err < arb("1e-20"))
    results["gl32_vs_gl48_diff"] = float(gl_err.mid())

    # 2. Exact perturbative unitarity Im t_4 = sig t_2^2, Im t_6 = 2 sig t_2 Re t_4
    for ch in ("00", "11"):
        t2, t4, t6 = bcegs_partial_wave(sd_test, bc, order=6, ch=ch, gl=GL_48)
        sig = sig_uhp_dim(sd_test)
        err4 = abs(t4.imag - (sig * t2 * t2).real)
        err6 = abs(t6.imag - (2 * sig * t2 * t4.real).real)
        checks[f"unitarity_t4_{ch}_lt_1e30"] = bool(err4 < arb("1e-30"))
        checks[f"unitarity_t6_{ch}_lt_1e30"] = bool(err6 < arb("1e-30"))
        results[f"unitarity_{ch}"] = {"err4": float(err4.mid()), "err6": float(err6.mid())}

    # 3. Cross-check BCEGS97 Re t_4(s) (with l_4^r = L so F_pi = F + O(x^2)) vs 2009.04479v2 Supp. Mat.
    pi = pi_arb()
    L_val = (mpi**2 / A(MU_DEFAULT)**2).log() / (16 * pi**2)
    lc_Fbasis = dict(lecs, l4=L_val)
    bc_F = bcegs_b_coeffs(mpi, F, lc_Fbasis)
    _, t4_bc, _ = bcegs_partial_wave(sd_test, bc_F, order=4, ch="00", gl=GL_48)
    sd = A(8)
    sig_r = (1 - 4 / sd).sqrt()
    Lr = ((1 + sig_r) / (1 - sig_r)).log()
    lm = (mpi**2 / A(MU_DEFAULT)**2).log()
    l1, l2, l3 = A(lecs["l1"]), A(lecs["l2"]), A(lecs["l3"])
    F4 = F**4
    m2, m4, m6 = mpi**2, mpi**4, mpi**6
    sv = sd * m2
    s2v, s3v = sv**2, sv**3
    t4_2009_re = (
        (373 * m4 - 190 * m2 * sv + 51 * s2v - 5 * (31 * m4 - 32 * m2 * sv + 10 * s2v) * lm) / (9216 * pi**3 * F4)
        + (36 * m6 - 303 * m4 * sv + 260 * m2 * s2v - 50 * s3v) / (9216 * pi**3 * F4 * sv * sig_r) * Lr
        + m4 * (6 * sv - 25 * m2) / (1536 * pi**3 * F4 * (sv - 4 * m2)) * Lr**2
        + (44 * m4 - 40 * m2 * sv + 11 * s2v) / (48 * pi * F4) * l1
        + (28 * m4 - 20 * m2 * sv + 7 * s2v) / (48 * pi * F4) * l2
        + 5 * m4 / (16 * pi * F4) * l3
    )
    diff_t4_2009 = abs(t4_bc.real - t4_2009_re)
    checks["bcegs97_t4_00_matches_2009_04479_lt_1e30"] = bool(diff_t4_2009 < arb("1e-30"))
    results["diff_t4_bcegs97_vs_2009"] = float(diff_t4_2009.mid())

    # 4. Exact s_d = 4 closed-form loop limits verified at 140 dps from below and above threshold
    old_dps = ctx.dps
    ctx.dps = 140
    pi_hi = arb.pi()
    N_hi = 16 * pi_hi**2
    exact4 = (arb(2) / N_hi, -pi_hi**2 / N_hi**2, -arb(4) / N_hi**2, pi_hi**2 / (2 * N_hi**2), (pi_hi**2 - 24) / (36 * N_hi**2))
    eps_hi = arb("1e-38")
    def eval_loops_hi(wv):
        zv = 1 - 4 / wv
        if isinstance(wv, acb):
            sz = zv.sqrt()
            hv = ((sz - 1) / (sz + 1)).log() / (N_hi * sz)
        else:
            tau = (4 / wv - 1).sqrt()
            hv = 2 * (1 / tau).atan() / (N_hi * tau)
        Jb = zv * hv + 2 / N_hi
        k1 = zv * hv * hv
        k2 = zv * zv * hv * hv - 4 / N_hi**2
        k3 = (N_hi * zv / wv) * hv**3 + (pi_hi**2 / (N_hi * wv)) * hv - pi_hi**2 / (2 * N_hi**2)
        k4 = (k1 / 2 + k3 / 3 + Jb / N_hi + (pi_hi**2 - 6) * wv / (12 * N_hi**2)) / (wv - 4)
        return Jb, k1, k2, k3, k4
    below = eval_loops_hi(arb(4) - eps_hi)
    above = eval_loops_hi(acb(4, eps_hi))
    diff_below = max(float(abs(x - y).upper()) for x, y in zip(below, exact4))
    diff_above = max(float(abs(x - acb(y)).upper()) for x, y in zip(above, exact4))
    ctx.dps = old_dps
    checks["s4_exact_limit_below_and_above_lt_1e18"] = bool(max(diff_below, diff_above) < 1e-18)
    results["s4_exact_limit_diffs"] = {"eps": 1e-38, "diff_below": diff_below, "diff_above": diff_above}

    # 5. Verify universal s_2 = 0.5 basis matches direct GL_80 partial-wave projection
    t4_s2_b, _, _, t6_s2_b, _ = _s2_coeffs_from_bc(bc, 6, "00")
    _, t4_s2_d, t6_s2_d = bcegs_partial_wave(C("0.5"), bc, order=6, ch="00", gl=GL_80)
    diff_s2 = max(float(abs(t4_s2_b - t4_s2_d.real).upper()), float(abs(t6_s2_b - t6_s2_d.real).upper()))
    checks["s2_basis_matches_direct_pw_lt_1e50"] = bool(diff_s2 < 1e-50)
    results["s2_basis_diff_vs_direct"] = diff_s2

    # 6. PR10 Table IV (sigma) and Table V (rho) reproduction + Krawczyk certification for Fits A-D!
    pr10_tab4 = {"PR10_FitA": (453, -265), "PR10_FitB": (474, -248), "PR10_FitC": (466, -245), "PR10_FitD": (453, -271)}
    pr10_tab5 = {"PR10_FitA": (754, -74), "PR10_FitB": (772, -71), "PR10_FitC": (759, -72), "PR10_FitD": (763, -71)}
    pr10_repro = {}
    for name in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"):
        lc = LEC_SETS[name]
        Fv = solve_chiral_F(lc, order=6)
        amp_s = MiamAmp(mpi, Fv, lc, order=6, ch="00")
        amp_r = MiamAmp(mpi, Fv, lc, order=6, ch="11")
        gs = (C(pr10_tab4[name][0], -pr10_tab4[name][1]) / (mpi * 1000))**2
        gr = (C(pr10_tab5[name][0], -pr10_tab5[name][1]) / (mpi * 1000))**2
        sp_s = find_complex_root(amp_s, gs)
        sp_r = find_complex_root(amp_r, gr)
        cs = certify_complex_pole(amp_s, sp_s, sheet="II", box_rad="1e-6", n_gl=64)
        cr = certify_complex_pole(amp_r, sp_r, sheet="II", box_rad="1e-6", n_gl=64)
        assert cs["certified"] and cr["certified"], f"PR10 pole certification failed for {name}"
        pr10_repro[name] = {
            "F_chiral_MeV": float((Fv * 1000).mid()),
            "F_chiral_rad_MeV": float((Fv * 1000).rad().upper()),
            "sigma_sqrt_s_MeV": [cs["Re_MeV"], cs["Im_MeV"]],
            "sigma_krawczyk_certified": cs["certified"],
            "sigma_final_K_rad_MeV": cs["final_K_rad_MeV"],
            "sigma_PR10_tab4_MeV": list(pr10_tab4[name]),
            "sigma_g_GeV": float(amp_s.coupling_g_GeV(cs["K"], "II").mid()),
            "rho_sqrt_s_MeV": [cr["Re_MeV"], cr["Im_MeV"]],
            "rho_krawczyk_certified": cr["certified"],
            "rho_final_K_rad_MeV": cr["final_K_rad_MeV"],
            "rho_PR10_tab5_MeV": list(pr10_tab5[name]),
            "sA_over_mpi2": float(amp_s.sA.mid()),
        }
    results["pr10_reproduction"] = pr10_repro
    return checks, results


def trace_sigma_trajectory(name, lecs, order, m_max_MeV=420.0, step_MeV=20.0):
    """Trace f0(500) pole trajectory and rigorously certify m_pi^coll, m_pi^bind, and complex poles."""
    F = solve_chiral_F(lecs, order=order)
    m0 = A(MPI_PHYS)
    amp0 = MiamAmp(m0, F, lecs, order=order, ch="00")
    sp0 = find_complex_root(amp0, (C("0.453", "0.265") / m0)**2)
    assert sp0.imag > 0, f"{name}: physical pole missing: {sp0}"

    m_list = [139.57] + [float(m) for m in range(150, int(m_max_MeV) + 1, int(step_MeV))]
    last_sp = sp0
    traj_res, traj_vs, traj_bs = [], [], []
    m_prev_res = None
    m_first_vs = None

    for m_mev in m_list:
        mv = A(f"{m_mev:.6f}") / 1000
        amp = MiamAmp(mv, F, lecs, order=order, ch="00", gl=GL_32)
        if m_first_vs is None:
            sp = find_complex_root(amp, last_sp, tol="1e-26", max_iter=35)
            if sp.imag > arb("1e-5") and abs(amp.denom_II(sp)) < arb("1e-20"):
                rs = sp.sqrt().conjugate() * mv * 1000
                traj_res.append({
                    "mpi_MeV": m_mev,
                    "Re_MeV": float(rs.real.mid()),
                    "Im_MeV": float(rs.imag.mid()),
                    "g_GeV": float(amp.coupling_g_GeV(sp, "II").mid()),
                    "sA_over_mpi2": float(amp.sA.mid()),
                })
                last_sp = sp
                m_prev_res = m_mev
                continue
            m_first_vs = m_mev

        s_lo = max(amp.sA + arb("0.05"), arb("0.65"))
        s_hi = arb("3.99999")
        vs_roots = [r for r in find_real_roots(lambda xr: amp.denom_II(C(xr)).real, s_lo, s_hi, n_grid=28) if abs(r - arb("0.5")) > arb("0.02")]
        bs_roots = [r for r in find_real_roots(lambda xr: amp.denom_I(C(xr)).real, s_lo, s_hi, n_grid=28) if abs(r - arb("0.5")) > arb("0.02")]
        if vs_roots:
            vs_sorted = sorted(vs_roots, reverse=True)
            traj_vs.append({
                "mpi_MeV": m_mev,
                "E_vs_MeV": [float((r.sqrt() * mv * 1000).mid()) for r in vs_sorted],
                "g_vs_GeV": [float(amp.coupling_g_GeV(C(r), "II").mid()) for r in vs_sorted],
                "sA_over_mpi2": float(amp.sA.mid()),
            })
        if bs_roots:
            rb = max(bs_roots)
            eb = float((rb.sqrt() * mv * 1000).mid())
            a_mpi, r_mpi = amp.ere_params_est()
            gam_d = (1 - rb / 4).sqrt()
            x_ag = -float((a_mpi * gam_d).mid())
            Z_a = 2 * (1 - x_ag) / (2 - x_ag) if abs(2 - x_ag) > 1e-12 else float("nan")
            traj_bs.append({
                "mpi_MeV": m_mev,
                "E_bs_MeV": eb,
                "binding_MeV": 2 * m_mev - eb,
                "g_bs_GeV": float(amp.coupling_g_GeV(C(rb), "I").mid()),
                "a00_mpi_inv": float(a_mpi.mid()),
                "r00_mpi_inv_fd_est": float(r_mpi.mid()),
                "Z_from_a00_est": Z_a,
            })

    # --- 1. Rigorously certify collision double zero (s*, m_pi^coll) via 2D Krawczyk ---
    m_coll_info = None
    last_s_star = [None]

    def dII_at_min_seed(mv, use_hint=True):
        amp = MiamAmp(mv, F, lecs, order=order, ch="00", gl=GL_32)
        s_lo = max(amp.sA + arb("0.05"), arb("0.70"))
        s_hi = arb("3.999")
        h = arb("1e-8")
        def inv_t2_II(xr):
            t2v = eval_t2_dim(C(xr), amp.bc, "00").real
            return amp.denom_II(C(xr)).real / (t2v * t2v)
        def d1(xr):
            return (inv_t2_II(xr + h) - inv_t2_II(xr - h)) / (2 * h)
        if use_hint and last_s_star[0] is not None:
            sc = last_s_star[0]
            a = max(s_lo, sc - arb("0.30"))
            b = min(s_hi, sc + arb("0.30"))
            a2, b2, ok = safe_bisect(d1, a, b, max_iter=30, tol="1e-10")
            if ok:
                best = (a2 + b2) / 2
                last_s_star[0] = best
                return best, inv_t2_II(best), amp
        zrs = find_real_roots(d1, s_lo, s_hi, n_grid=20, skip_poles=False)
        if not zrs:
            return None, None, amp
        best = min(zrs, key=lambda r: float(abs(inv_t2_II(r)).mid()))
        last_s_star[0] = best
        return best, inv_t2_II(best), amp

    mc_lo_g = A(f"{m_prev_res:.6f}") / 1000 if m_prev_res else A("0.22")
    mc_hi_g = A(f"{m_first_vs:.6f}") / 1000 if m_first_vs else A("0.38")
    _, v_lo, _ = dII_at_min_seed(mc_lo_g, use_hint=False)
    _, v_hi, _ = dII_at_min_seed(mc_hi_g, use_hint=False)
    if v_lo is None or v_hi is None or (v_lo * v_hi >= 0):
        last_s_star[0] = None
        scan_c = [A("0.22") + A("0.16") * i / 16 for i in range(17)]
        prev_c = dII_at_min_seed(scan_c[0], use_hint=False)[1]
        for i in range(1, len(scan_c)):
            cur_c = dII_at_min_seed(scan_c[i], use_hint=True)[1]
            if prev_c is not None and cur_c is not None and prev_c * cur_c < 0:
                mc_lo_g, mc_hi_g, v_lo, v_hi = scan_c[i - 1], scan_c[i], prev_c, cur_c
                break
            prev_c = cur_c
    if v_lo is not None and v_hi is not None and (v_lo * v_hi < 0):
        lo, hi = mc_lo_g, mc_hi_g
        for _ in range(20):
            mid = (lo + hi) / 2
            _, vm, _ = dII_at_min_seed(mid, use_hint=True)
            if vm is None or vm.contains(0) or abs(hi - lo) < arb("1e-7"):
                break
            if v_lo * vm < 0:
                hi, v_hi = mid, vm
            else:
                lo, v_lo = mid, vm
        m_seed = (lo + hi) / 2
        s_seed, _, _ = dII_at_min_seed(m_seed, use_hint=False)
        assert s_seed is not None, f"{name}: collision seed s* missing"
        coll_cert = certify_collision_2d_krawczyk(F, lecs, order, s_seed, m_seed)
        assert coll_cert["certified"], f"{name}: 2D Krawczyk collision cert failed: {coll_cert}"
        Ks, Km = coll_cert["Ks"], coll_cert["Km"]
        E_coll = Ks.sqrt() * Km * 1000
        amp_c = MiamAmp(Km.mid(), F, lecs, order=order, ch="00", gl=GL_48)
        a_c, r_c = amp_c.ere_params_est()
        m_coll_info = {
            "mpi_coll_MeV": interval_pair(Km * 1000),
            "mpi_coll_mid_MeV": float((Km * 1000).mid()),
            "s_star_over_mpi2": interval_pair(Ks),
            "E_coll_MeV": float(E_coll.mid()),
            "E_coll_interval_MeV": interval_pair(E_coll),
            "E_coll_over_2mpi": float((Ks.sqrt() / 2).mid()),
            "krawczyk_2d_certified": coll_cert["certified"],
            "uniqueness_box_rs_sd": coll_cert["uniqueness_box_rs_sd"],
            "uniqueness_box_rm_MeV": coll_cert["uniqueness_box_rm_MeV"],
            "final_K_rad_sd": coll_cert["final_K_rad_sd"],
            "final_K_rad_MeV": coll_cert["final_K_rad_MeV"],
            "weighted_contraction": coll_cert["weighted_contraction"],
            "bernstein_rho": coll_cert["bernstein_rho"],
            "n_gl": coll_cert["n_gl"],
            "double_zero_nondegenerate": coll_cert["double_zero_nondegenerate"],
            "g_ss_sign": coll_cert["g_ss_sign"],
            "g_m_sign": coll_cert["g_m_sign"],
            "g_residual_at_K": coll_cert["g_residual_at_K"],
            "gs_residual_at_K": coll_cert["gs_residual_at_K"],
            "a00_at_coll_exact_s4": float(a_c.mid()),
            "r00_at_coll_fd_est": float(r_c.mid()),
            "ratio_a_over_minus2r_est": float((a_c / (-2 * r_c)).mid()),
        }

    # --- 2. Rigorously certify threshold crossing m_pi^bind at EXACT s_d = 4 ---
    m_bind_info = None
    scan_lo = 220.0
    scan_hi = 520.0 if order == 4 else 440.0
    grid = [A(f"{scan_lo + (scan_hi - scan_lo) * i / 30:.6f}") / 1000 for i in range(31)]
    gvals = [_D_thr_exact_jet(m, F, lecs, order)[0] for m in grid]
    for i in range(len(grid) - 1):
        if (not gvals[i].contains(0)) and (not gvals[i + 1].contains(0)) and (gvals[i] * gvals[i + 1] < 0):
            bind_cert = certify_threshold_bind(F, lecs, order, grid[i], grid[i + 1])
            assert bind_cert["certified"], f"{name}: threshold Krawczyk cert failed: {bind_cert}"
            Kb = bind_cert["Km"]
            amp_b = MiamAmp(Kb.mid(), F, lecs, order=order, ch="00", gl=GL_48)
            vanish = []
            for dm in (0.5, 1.0, 2.0, 5.0, 10.0):
                md = Kb.mid() + A(dm) / 1000
                amp_d = MiamAmp(md, F, lecs, order=order, ch="00", gl=GL_32)
                br = find_real_roots(lambda xr: amp_d.denom_I(C(xr)).real, max(amp_d.sA + arb("0.05"), arb("0.5")), arb("3.999999"), n_grid=28)
                if br:
                    rb = max(br)
                    gd = amp_d.coupling_g_GeV(C(rb), "I")
                    gam = md * (1 - rb / 4).sqrt()
                    ratio_w = (gd**2) / (128 * pi_arb() * md * gam)
                    vanish.append({
                        "dm_MeV": dm,
                        "binding_MeV": float(((2 - rb.sqrt()) * md * 1000).mid()),
                        "g_GeV": float(gd.mid()),
                        "g2_over_128pi_mpi_gam": float(ratio_w.mid()),
                    })
            m_bind_info = {
                "mpi_bind_MeV": interval_pair(Kb * 1000),
                "mpi_bind_mid_MeV": float((Kb * 1000).mid()),
                "threshold_eval": "EXACT_s_d=4_closed_form_zero_quadrature",
                "krawczyk_1d_certified": bind_cert["certified"],
                "ivt_bracket_MeV": bind_cert["ivt_bracket_MeV"],
                "uniqueness_box_rm_MeV": bind_cert["uniqueness_box_rm_MeV"],
                "final_K_rad_MeV": bind_cert["final_K_rad_MeV"],
                "contraction_factor": bind_cert["contraction_factor"],
                "transversal_dD_dm_nonzero": bind_cert["transversal_dD_dm_nonzero"],
                "sA_lt_4_and_t2_pos": bind_cert["sA_lt_4_and_t2_pos"],
                "bound_state_verified_at_plus_0p5MeV": bind_cert["bound_state_verified_at_plus_0p5MeV"],
                "D_I_at_thr_exact_residual": bind_cert["D_I_exact_s4_residual"],
                "sA_over_mpi2_at_bind": float(amp_b.sA.mid()),
                "coupling_vanishing_check": vanish,
            }
            break

    # Benchmark pion masses (physical + HadSpec 236, 239, 283, 330, 391 MeV)
    benchmarks = {}
    for bm in (139.57, 236.0, 239.0, 283.0, 330.0, 391.0):
        mv = A(f"{bm:.6f}") / 1000
        amp = MiamAmp(mv, F, lecs, order=order, ch="00", gl=GL_48)
        entry = {"mpi_MeV": bm, "sA_over_mpi2": float(amp.sA.mid()), "Fpi_MeV": float((amp.Fpi * 1000).mid())}
        s_lo = max(amp.sA + arb("0.05"), arb("0.65"))
        bs = [r for r in find_real_roots(lambda xr: amp.denom_I(C(xr)).real, s_lo, arb("3.99999"), n_grid=28) if abs(r - arb("0.5")) > arb("0.02")]
        vs = [r for r in find_real_roots(lambda xr: amp.denom_II(C(xr)).real, s_lo, arb("3.99999"), n_grid=28) if abs(r - arb("0.5")) > arb("0.02")]
        if bs:
            rb = max(bs)
            entry["nature"] = "bound_state"
            entry["E_bs_MeV"] = float((rb.sqrt() * mv * 1000).mid())
            entry["binding_MeV"] = float(((2 - rb.sqrt()) * mv * 1000).mid())
            entry["g_bs_GeV"] = float(amp.coupling_g_GeV(C(rb), "I").mid())
        if vs:
            vs_sorted = sorted(vs, reverse=True)
            entry["virtual_poles_MeV"] = [float((r.sqrt() * mv * 1000).mid()) for r in vs_sorted]
            entry["virtual_g_GeV"] = [float(amp.coupling_g_GeV(C(r), "II").mid()) for r in vs_sorted]
            if "nature" not in entry:
                entry["nature"] = "virtual_state"
        if "nature" not in entry:
            guess = (C("0.453", "0.265") / mv)**2
            if traj_res:
                best = min(traj_res, key=lambda r: abs(r["mpi_MeV"] - bm))
                guess = (C(f"{best['Re_MeV']/1000:.6f}", f"{-best['Im_MeV']/1000:.6f}") / mv)**2
            sp = find_complex_root(amp, guess)
            cert = certify_complex_pole(amp, sp, sheet="II", box_rad="1e-6", n_gl=64)
            entry["nature"] = "subthreshold_resonance" if cert["Re_MeV"] < 2 * bm else "resonance"
            entry["Re_MeV"] = cert["Re_MeV"]
            entry["Im_MeV"] = cert["Im_MeV"]
            entry["Re_interval_MeV"] = cert["Re_interval_MeV"]
            entry["Im_interval_MeV"] = cert["Im_interval_MeV"]
            entry["krawczyk_certified"] = cert["certified"]
            entry["uniqueness_box_rad_sd"] = cert["uniqueness_box_rad_sd"]
            entry["final_K_rad_sd"] = cert["final_K_rad_sd"]
            entry["final_K_rad_MeV"] = cert["final_K_rad_MeV"]
            entry["contraction_factor"] = cert["contraction_factor"]
            entry["bernstein_rho"] = cert["bernstein_rho"]
            entry["n_gl"] = cert["n_gl"]
            entry["quad_err_t4"] = cert["quad_err_t4"]
            entry["quad_err_dt4"] = cert["quad_err_dt4"]
            entry["quad_err_t6"] = cert["quad_err_t6"]
            entry["quad_err_dt6"] = cert["quad_err_dt6"]
            entry["g_GeV"] = float(amp.coupling_g_GeV(cert["K"], "II").mid())
        a_mpi, r_mpi = amp.ere_params_est()
        entry["a00_mpi_inv"] = float(a_mpi.mid())
        entry["r00_mpi_inv_fd_est"] = float(r_mpi.mid())
        benchmarks[f"{bm}"] = entry

    delta_vs = None
    delta_vs_interval = None
    if m_coll_info and m_bind_info:
        mc_lo, mc_hi = A(m_coll_info["mpi_coll_MeV"][0]), A(m_coll_info["mpi_coll_MeV"][1])
        mb_lo, mb_hi = A(m_bind_info["mpi_bind_MeV"][0]), A(m_bind_info["mpi_bind_MeV"][1])
        mc_box = arb((mc_lo + mc_hi) / 2, (mc_hi - mc_lo) / 2)
        mb_box = arb((mb_lo + mb_hi) / 2, (mb_hi - mb_lo) / 2)
        dv_box = mb_box - mc_box
        delta_vs = float(dv_box.mid())
        delta_vs_interval = interval_pair(dv_box)

    return {
        "name": name,
        "order": order,
        "source": lecs["source"],
        "F_chiral_MeV": float((F * 1000).mid()),
        "F_chiral_rad_MeV": float((F * 1000).rad().upper()),
        "m_pi_coll": m_coll_info,
        "m_pi_bind": m_bind_info,
        "Delta_m_pi_VS_MeV": delta_vs,
        "Delta_m_pi_VS_interval_MeV": delta_vs_interval,
        "benchmarks": benchmarks,
        "traj_res_sample": traj_res,
        "traj_vs_sample": traj_vs,
        "traj_bs_sample": traj_bs,
    }


def check_spurious_pole_miam_vs_iam():
    out = {}
    for name, order in [("HPR08_NLO", 4), ("PR10_FitA", 6)]:
        lc = LEC_SETS[name]
        F = solve_chiral_F(lc, order=order)
        mv = A("0.391")
        amp_iam = MiamAmp(mv, F, lc, order=order, ch="00", modified=False, gl=GL_32)
        amp_miam = MiamAmp(mv, F, lc, order=order, ch="00", modified=True, gl=GL_32)
        r_iam = [r for r in find_real_roots(lambda xr: amp_iam.denom_I(C(xr)).real, arb("0.1"), arb("0.9"), n_grid=32) if abs(r - arb("0.5")) > arb("0.02")]
        r_miam = [r for r in find_real_roots(lambda xr: amp_miam.denom_I(C(xr)).real, arb("0.1"), arb("0.9"), n_grid=32) if abs(r - arb("0.5")) > arb("0.02")]
        out[name] = {
            "mpi_MeV": 391.0,
            "s2_over_mpi2": 0.5,
            "plain_IAM_spurious_poles_s_over_mpi2": [float(r.mid()) for r in r_iam],
            "mIAM_spurious_poles_s_over_mpi2": [float(r.mid()) for r in r_miam],
            "mIAM_sA_over_mpi2": float(amp_miam.sA.mid()),
        }
    return out


def audit_pr10_fpi_erratum():
    out = {}
    for name in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"):
        lc = LEC_SETS[name]
        F_exact = solve_chiral_F(lc, order=6, erratum_2l2=False)
        F_err = solve_chiral_F(lc, order=6, erratum_2l2=True)
        shifts = {}
        for bm in (139.57, 239.0, 283.0, 330.0, 391.0):
            mv = A(f"{bm:.6f}") / 1000
            fp_ex = fpi_from_F(F_exact, mv, lc, order=6, erratum_2l2=False)
            fp_er = fpi_from_F(F_err, mv, lc, order=6, erratum_2l2=True)
            shifts[f"{bm}"] = {
                "Fpi_exact_MeV": float((fp_ex * 1000).mid()),
                "Fpi_2l2_err_MeV": float((fp_er * 1000).mid()),
                "diff_MeV": float(((fp_er - fp_ex) * 1000).mid()),
            }
        out[name] = {
            "F_chiral_exact_MeV": float((F_exact * 1000).mid()),
            "F_chiral_2l2_err_MeV": float((F_err * 1000).mid()),
            "F_diff_MeV": float(((F_err - F_exact) * 1000).mid()),
            "Fpi_by_mpi": shifts,
        }
    return out


def verify_extended_roy_391():
    mpi = A("0.391")
    sth = 4 * mpi**2
    s_sig = A("0.576")
    g2 = A("0.493")**2
    a00 = A("-3.78")
    a20 = A("-0.210")

    def k00(s):
        Ls = ((s + s_sig - sth) / s_sig).log()
        return (
            a00 + (s - sth) / (12 * mpi**2) * (2 * a00 - 5 * a20)
            + (g2 / 12) * (
                (16 * mpi**2 * (4 * s - s_sig) - 4 * (2 * s - s_sig) * (s + 2 * s_sig))
                / ((sth - s_sig) * s_sig * (s_sig - s))
                - 8 * Ls / (sth - s)
            )
        )

    s_LHC = sth - s_sig
    lhc_scan = []
    for eps_str in ("1e-1", "1e-2", "1e-3", "1e-6", "1e-12"):
        eps = A(eps_str)
        sv = s_LHC + eps
        kv = k00(sv)
        Sv = 1 - 2 * (sth / sv - 1).sqrt() * kv
        lhc_scan.append({
            "s_minus_sLHC": float(eps.mid()),
            "k00": float(kv.mid()),
            "S00_from_k00_only": float(Sv.mid()),
        })

    r_val = s_sig / sth
    def pv_int_coeffs(coeffs, r_v):
        tot = arb(0)
        log_r = (r_v / (1 - r_v)).log()
        for k, ck in enumerate(coeffs):
            term = (r_v**k) * log_r
            for j in range(k):
                term -= (r_v**(k - 1 - j)) / arb(j + 1)
            tot += A(ck) * term
        return tot

    def log_int_coeffs(coeffs, r_v):
        c = 1 - r_v
        t_lo, t_hi = -c, r_v
        tot = arb(0)
        for k, ck in enumerate(coeffs):
            val = arb(0)
            for j in range(k + 1):
                binom = arb(math.comb(k, j))
                jp1 = arb(j + 1)
                F_hi = (t_hi**(j + 1) / jp1) * ((abs(t_hi) / r_v).log() - 1 / jp1)
                F_lo = (t_lo**(j + 1) / jp1) * ((abs(t_lo) / r_v).log() - 1 / jp1)
                val += binom * (c**(k - j)) * (F_hi - F_lo)
            tot += A(ck) * val
        return tot

    def poly_mul(p, q):
        res = [arb(0)] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                res[i + j] += A(a) * A(b)
        return res

    def poly_int_coeffs(coeffs):
        return sum(A(ck) / arb(k + 1) for k, ck in enumerate(coeffs))

    p_xm1 = [arb(-1), arb(1)]
    p_R10 = [arb(-1), arb(3)]
    bnr_vals = {}
    bnr_vals["BNR1"] = float((3 * pv_int_coeffs(poly_mul(p_xm1, p_R10), r_val)
                              + 6 * log_int_coeffs(p_R10, r_val)).mid())

    def eval_bnr_2to5(R0_c, coeff_11, R1_c=None):
        part0 = 6 * pv_int_coeffs(poly_mul(p_xm1, R0_c), r_val) - 6 * log_int_coeffs(R0_c, r_val)
        if coeff_11 == 0:
            return float(part0.mid())
        part1_poly = -2 * poly_int_coeffs(poly_mul(p_xm1, R1_c))
        part1_log = log_int_coeffs(poly_mul([2 * r_val - 1, arb(1)], R1_c), r_val)
        return float((part0 + A(coeff_11) * A(2) * (part1_poly + part1_log)).mid())

    bnr_vals["BNR2"] = eval_bnr_2to5([1], 0)
    bnr_vals["BNR3"] = eval_bnr_2to5([-1, 3], -9, [1])
    bnr_vals["BNR4"] = eval_bnr_2to5([1, -8, 10], 6, [-1, 5])
    bnr_vals["BNR5"] = eval_bnr_2to5([-1, 15, -45, 35], -15, [1, -12, 21])

    return {
        "mpi_MeV": 391.0,
        "s_sigma_GeV2": 0.576,
        "s_LHC_GeV2": float(s_LHC.mid()),
        "lhc_limit_scan": lhc_scan,
        "note_on_2303_02596_footnote": "As s -> (4m_pi^2 - s_sig)^+, k_0^0(s) -> +infinity (NOT -infinity as printed in Sec. V.B footnote), so S_0^0(s) -> -infinity.",
        "bnr_5_moments_abs_residuals": {k: abs(v) for k, v in bnr_vals.items()},
        "bnr_all_lt_1e30": all(abs(v) < 1e-30 for v in bnr_vals.values()),
    }


def harmonic_measure_bounds():
    """Exact doubly-cut slit-plane harmonic-measure pointwise bounds with explicit cut budgets.

    Hypotheses (two-constants / Hadamard theorem on Omega = C \\ ((-inf, s_L] U [s_th, +inf))):
      - Error function f(s) is holomorphic and bounded on Omega (with sub-exponential growth
        at infinity and no essential singularities at branch points) and satisfies Schwarz
        reflection f(s*) = f(s)* (hence Im f = 0 on (s_L, s_th)).
      - Assumed cut error bounds (dimensionless, normalized to M_high = 1):
          * Data cut [s_th, s_h] (both edges):    |f(s)| <= eps_data = 0.01
          * High-energy cut [s_h, +inf):          |f(s)| <= M_high   = 1.0
          * LHC (-inf, s_L] (data-only case):     |f(s)| <= eps_lhc_data_only = 1.0 (= M_high)
          * LHC (-inf, s_L] (dispersive case):    |f(s)| <= eps_lhc_disp = 0.01 (sensitivity: 0.05, 0.10)
      - Interior Sheet-I poles: If Delta T(s) has a bound-state pole at s_B in (s_L, s_th)
        (cases hadspec_330_bs and hadspec_391_bs), Delta T is meromorphic, NOT holomorphic,
        on Omega. One must apply the bound to f(s) = B(s) * Delta T(s) using the Blaschke
        factor B(s) = (q(s) - q(s_B)) / (q(s) - conj(q(s_B))) (which has |B| = 1 on all cuts
        and |B| < 1 in H), or to a pole-subtracted regular error with updated cut bounds;
        recovering |Delta T(s_p)| divides by |B(s_p)|.
      - Scope limit: The improvement factor R(s_p) = (M_high / eps_lhc)^omega_lhc(s_p) is a
        POINTWISE upper-bound ratio for |f(s_p)| at fixed s_p. It does NOT directly bound
        pole-position shifts |delta s_p|: applying it to Sheet-II poles (zeros of S^I(s) at
        conj(s_p) in H) requires Rouche contour control and lower bounds on |S'(s_p)| (linear
        scaling) or |S''(s*)| near coalescence (square-root scaling |delta s_p| ~ sqrt(2*delta/|S''|),
        reducing a ratio R toward R^(1/2)).
    """
    pi = pi_arb()
    eps_data = A("0.01")
    eps_lhc = A("0.01")
    M_high = A("1.0")
    cases = [
        {"label": "phys_139.57", "mpi_MeV": 139.57, "sh_MeV": 990.0, "pole_Re": 449.0, "pole_Im": -274.0, "sL_MeV2": 0.0, "interior_sheetI_pole_MeV": None},
        {"label": "hadspec_239", "mpi_MeV": 239.0, "sh_MeV": 1340.0, "pole_Re": 543.0, "pole_Im": -250.0, "sL_MeV2": 0.0, "interior_sheetI_pole_MeV": None},
        {"label": "hadspec_283_virt", "mpi_MeV": 283.0, "sh_MeV": 1340.0, "pole_Re": 542.0, "pole_Im": -10.0, "sL_MeV2": 0.0, "interior_sheetI_pole_MeV": None},
        {"label": "hadspec_283_sub", "mpi_MeV": 283.0, "sh_MeV": 1340.0, "pole_Re": 500.0, "pole_Im": -120.0, "sL_MeV2": 0.0, "interior_sheetI_pole_MeV": None},
        {"label": "hadspec_330_bs", "mpi_MeV": 330.0, "sh_MeV": 1400.0, "pole_Re": 657.0, "pole_Im": -5.0, "sL_MeV2": 0.0, "interior_sheetI_pole_MeV": 657.0},
        {"label": "hadspec_391_bs", "mpi_MeV": 391.0, "sh_MeV": 1098.0, "pole_Re": 759.0, "pole_Im": -5.0, "sL_MeV2": 4 * 0.391**2 - 0.759**2, "interior_sheetI_pole_MeV": 759.0},
    ]
    rows = []
    for c in cases:
        mv = A(str(c["mpi_MeV"])) / 1000
        sth = 4 * mv**2
        sh = (A(str(c["sh_MeV"])) / 1000)**2
        sL = A(str(c["sL_MeV2"]))
        sp = (C(str(c["pole_Re"]), str(c["pole_Im"])) / 1000)**2
        if sp.imag < 0:
            sp = sp.conjugate()
        zeta = (sp - sL) / (sth - sp)
        q = acb(0, 1) * zeta.sqrt()
        qh = ((sh - sL) / (sh - sth)).sqrt()
        om_lhc_slit = ((q - 1) / (q + 1)).arg() / pi
        om_high_slit = (((q + 1) / (q + qh)).arg() + ((q - qh) / (q - 1)).arg()) / pi
        om_data_slit = 1 - om_lhc_slit - om_high_slit
        om_disp_slit = om_data_slit + om_lhc_slit
        assert 0 < om_data_slit < 1 and 0 < om_lhc_slit < 1 and 0 < om_high_slit < 1 and 0 < om_disp_slit < 1
        assert abs(om_data_slit + om_lhc_slit + om_high_slit - 1) < arb("1e-50")

        # Blaschke factor modulus if an interior Sheet-I bound-state pole s_B in (s_L, s_th) is present
        has_bs = c["interior_sheetI_pole_MeV"] is not None
        blaschke_mod = None
        if has_bs:
            sB = (A(str(c["interior_sheetI_pole_MeV"])) / 1000)**2
            assert sL < sB < sth
            qB = acb(0, ((sB - sL) / (sth - sB)).sqrt())
            B_val = (q - qB) / (q - qB.conjugate())
            blaschke_mod = float(abs(B_val).mid())
            assert 0.0 < blaschke_mod < 1.0

        # Naive UHP decomposition (without subthreshold Schwarz reflection on (s_L, s_th))
        om_data_uhp = ((sp - sh) / (sp - sth)).arg() / pi
        om_lhc_uhp = (sp - sL).arg() / pi
        om_gap_uhp = ((sp - sth).arg() - (sp - sL).arg()) / pi
        om_high_uhp = (pi - (sp - sh).arg()) / pi
        assert abs(om_data_uhp + om_lhc_uhp + om_gap_uhp + om_high_uhp - 1) < arb("1e-50")
        assert 0 < om_data_uhp < 1 and 0 < om_lhc_uhp < 1 and 0 < om_data_uhp + om_lhc_uhp < 1

        bd_data_only = (eps_data**om_data_slit) * (M_high**(om_lhc_slit + om_high_slit))
        bd_disp = (eps_data**om_data_slit) * (eps_lhc**om_lhc_slit) * (M_high**om_high_slit)
        ratio_1pct = bd_data_only / bd_disp
        sens = {
            "eps_lhc_0p01": float(ratio_1pct.mid()),
            "eps_lhc_0p05": float(((M_high / A("0.05"))**om_lhc_slit).mid()),
            "eps_lhc_0p10": float(((M_high / A("0.10"))**om_lhc_slit).mid()),
        }
        rows.append({
            "label": c["label"],
            "mpi_MeV": c["mpi_MeV"],
            "s_pole_GeV2": [float(sp.real.mid()), float(sp.imag.mid())],
            "omega_data_slit": float(om_data_slit.mid()),
            "omega_lhc_slit": float(om_lhc_slit.mid()),
            "omega_high_slit": float(om_high_slit.mid()),
            "omega_disp_slit": float(om_disp_slit.mid()),
            "interior_sheetI_pole_present": has_bs,
            "interior_sheetI_pole_MeV": c["interior_sheetI_pole_MeV"],
            "blaschke_modulus_at_sp": blaschke_mod,
            "err_bound_data_only_eps1pct": float(bd_data_only.mid()),
            "err_bound_dispersive_eps1pct": float(bd_disp.mid()),
            "pointwise_bound_ratio_eps1pct": float(ratio_1pct.mid()),
            "coalescence_sqrt_ratio_eps1pct": float(ratio_1pct.sqrt().mid()),
            "eps_lhc_sensitivity_ratio": sens,
            "omega_data_uhp": float(om_data_uhp.mid()),
            "omega_lhc_uhp": float(om_lhc_uhp.mid()),
            "omega_gap_uhp": float(om_gap_uhp.mid()),
            "omega_high_uhp": float(om_high_uhp.mid()),
        })
    return {
        "formula": "Two-constants Hadamard bound |f(s_p)| <= eps_data^omega_data * eps_lhc^omega_lhc * M_high^omega_high under q(s)=i*sqrt((s-sL)/(sth-s)) -> H; all omega in (0,1)",
        "cut_error_bounds": {
            "data_cut": "[s_th, s_h] (both edges)",
            "lhc_cut": "(-inf, s_L] (both edges)",
            "high_cut": "[s_h, +inf) (both edges)",
            "eps_data": 0.01,
            "eps_lhc_dispersive": 0.01,
            "eps_lhc_data_only": 1.0,
            "M_high": 1.0,
        },
        "statement_scope": (
            "Pointwise upper-bound ratios (M_high/eps_lhc)^omega_lhc for a bounded holomorphic error f(s) "
            "on Omega = C \\ ((-inf, s_L] U [s_th, +inf)) after factoring out any interior Sheet-I poles "
            "via Blaschke factors B(s) = (q(s)-q(s_B))/(q(s)-conj(q(s_B))). Does NOT directly bound "
            "pole-position shifts, especially near coalescence where zero shifts scale as O(delta^(1/2))."
        ),
        "rows": rows,
    }


def main():
    print("Running 65-digit Arb BCEGS97 Rev-1 rigorous certification...")
    checks, bench = verify_unitarity_and_benchmarks()
    print("  Unitarity/exact-limits/PR10 benchmarks:", checks)
    print("  PR10 repro:", json.dumps(bench["pr10_reproduction"], indent=2))

    trajectories = {}
    all_complex_certs = []
    all_coll_certs = []
    all_bind_certs = []
    for name in ("HPR08_NLO", "PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD", "CGL01_BE14_NNLO"):
        lc = LEC_SETS[name]
        m_max = 500.0 if lc["order"] == 4 else 420.0
        print(f"  Tracing & certifying {name} (order={lc['order']}, max={m_max} MeV)...")
        trajectories[name] = trace_sigma_trajectory(name, lc, lc["order"], m_max_MeV=m_max, step_MeV=20.0)
        t = trajectories[name]
        mc = t["m_pi_coll"]["mpi_coll_mid_MeV"] if t["m_pi_coll"] else None
        mb = t["m_pi_bind"]["mpi_bind_mid_MeV"] if t["m_pi_bind"] else None
        all_coll_certs.append(bool(t["m_pi_coll"] and t["m_pi_coll"]["krawczyk_2d_certified"]))
        all_bind_certs.append(bool(t["m_pi_bind"] and t["m_pi_bind"]["krawczyk_1d_certified"]))
        for b in t["benchmarks"].values():
            if "krawczyk_certified" in b:
                all_complex_certs.append(bool(b["krawczyk_certified"]))
        print(f"    -> F={t['F_chiral_MeV']:.3f} MeV, m_coll={mc} (rad={t['m_pi_coll']['final_K_rad_MeV']:.2e} MeV), "
              f"m_bind={mb} (rad={t['m_pi_bind']['final_K_rad_MeV']:.2e} MeV), Delta_VS={t['Delta_m_pi_VS_MeV']}")

    checks["all_23_complex_poles_krawczyk_certified"] = (len(all_complex_certs) == 23 and all(all_complex_certs))
    checks["all_6_collisions_2d_krawczyk_certified"] = (len(all_coll_certs) == 6 and all(all_coll_certs))
    checks["all_6_bindings_exact_s4_krawczyk_certified"] = (len(all_bind_certs) == 6 and all(all_bind_certs))

    spurious = check_spurious_pole_miam_vs_iam()
    fpi_erratum = audit_pr10_fpi_erratum()
    roy391 = verify_extended_roy_391()
    checks["roy391_bnr_all_5_lt_1e30"] = roy391["bnr_all_lt_1e30"]
    hm = harmonic_measure_bounds()

    pr10_mc = [trajectories[n]["m_pi_coll"]["mpi_coll_mid_MeV"] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD")]
    pr10_mb = [trajectories[n]["m_pi_bind"]["mpi_bind_mid_MeV"] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD")]
    pr10_dv = [trajectories[n]["Delta_m_pi_VS_MeV"] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD")]
    pr10_mc_lo = min(trajectories[n]["m_pi_coll"]["mpi_coll_MeV"][0] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))
    pr10_mc_hi = max(trajectories[n]["m_pi_coll"]["mpi_coll_MeV"][1] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))
    pr10_mb_lo = min(trajectories[n]["m_pi_bind"]["mpi_bind_MeV"][0] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))
    pr10_mb_hi = max(trajectories[n]["m_pi_bind"]["mpi_bind_MeV"][1] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))
    pr10_dv_lo = min(trajectories[n]["Delta_m_pi_VS_interval_MeV"][0] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))
    pr10_dv_hi = max(trajectories[n]["Delta_m_pi_VS_interval_MeV"][1] for n in ("PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD"))

    all_passed = all(checks.values())
    out = {
        "precision_dps": DPS,
        "amplitude_basis": (
            "BCEGS97 (hep-ph/9707291 Eqs. (4.14)-(4.15), App. D) exact Jbar, K_1..K_4 partial-wave projection "
            "via interval-Newton certified Gauss-Legendre (GL_64 for complex poles & s_2=0.5 basis, GL_48 for "
            "collision 2D Krawczyk & unitarity checks) with exact forward-mode Jet AD derivatives and rigorous "
            "Bernstein-ellipse quadrature error bounds; exact closed-form s_d=4 limit for threshold crossing."
        ),
        "checks": checks,
        "all_checks_passed": all_passed,
        "unitarity_and_pr10_repro": bench,
        "trajectories": trajectories,
        "pr10_2loop_envelope_MeV": {
            "note": "Envelope over fixed central LEC values of PR10 Fits A-D (model-conditional, not non-perturbative QCD error bars).",
            "m_pi_coll_range": [min(pr10_mc), max(pr10_mc)],
            "m_pi_coll_certified_outer": [pr10_mc_lo, pr10_mc_hi],
            "m_pi_bind_range": [min(pr10_mb), max(pr10_mb)],
            "m_pi_bind_certified_outer": [pr10_mb_lo, pr10_mb_hi],
            "Delta_m_pi_VS_range": [min(pr10_dv), max(pr10_dv)],
            "Delta_m_pi_VS_certified_outer": [pr10_dv_lo, pr10_dv_hi],
        },
        "spurious_pole_check": spurious,
        "pr10_fpi_erratum_shift": fpi_erratum,
        "extended_roy_391_check": roy391,
        "harmonic_measure_bounds": hm,
        "published_reference_comparison": {
            "phys_139.57_MeV": {
                "Pelaez_2016_1510.00653_conservative": "449(+22/-16) - i 275(+-12) MeV",
                "PRRE_2025_2512.09033_FDR_CN_GFII": "449(+7/-9) - i 274(+-7) MeV",
                "PRRE_2025_2512.09033_FDR_CN_GFbar": "451(+14/-11) - i 269(+12/-23) MeV",
                "PRRE_2025_2512.09033_GKPY_GFbar": "451(+20/-18) - i 277(+13/-18) MeV",
            },
            "hadspec_236_239_MeV": {
                "Briceno_2016_1607.05900_236MeV_Kmat": "broad resonance, ~(487..809) - i(136..304) MeV (spread)",
                "Cao_2023_2303.02596_236MeV_Roy": "543 - i 250 MeV, |g|=624 MeV",
                "Rodas_2024_2304.03762_239MeV_Roy": "dispersively tightened resonance (Fig. 8a, 10)",
            },
            "hadspec_283_MeV": {
                "Rodas_2023_2303.10701_Kmat": "virtual bound state OR subthreshold resonance (ambiguous)",
                "Rodas_2024_2304.03762_Roy": "virtual state ~(522..562) MeV or noisy subthreshold resonance (Fig. 9a, 10)",
            },
            "hadspec_330_MeV": {
                "Rodas_2023_2303.10701_Kmat": "shallow bound state, binding ~3 MeV, Z=0.07(4)",
            },
            "hadspec_391_MeV": {
                "Briceno_2016_1607.05900_Kmat": "bound state 758(4) MeV",
                "Briceno_2018_1708.06667_coupled": "bound state 745(5) MeV",
                "Cao_2023_2303.02596_extRoy": "bound state 759(+7/-16) MeV, |g|=493(+27/-46) MeV, subthreshold pole (269(+40/-25)-i211(+26/-23)) MeV",
            },
            "Rupp_2024_2401.08379_RSE_model": "m_coll = 261.57 MeV, m_bind = 292.35 MeV, E_bs(391) = 710.3 MeV (752 MeV with subthreshold suppression)",
            "Pelaez_Rios_2010_1010.6008": "NLO m_coll ~300-330 MeV, m_bind ~460 MeV; NNLO m_coll ~280-310 MeV, m_bind ~290-350 MeV",
        },
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "arb_trajectory.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"ARB_TRAJECTORY_DONE all_checks_passed={all_passed} passed={sum(checks.values())}/{len(checks)}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
