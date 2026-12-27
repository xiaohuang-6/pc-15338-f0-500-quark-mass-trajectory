# PC-015338: Light-quark-mass trajectory of the $f_0(500)$ pole

**Claim scope:** `partial result` (the full non-perturbative QCD determination of the exact $m_\pi^*$ transition masses and the $m_\pi \approx 283\text{ MeV}$ nature of the $f_0(500)/\sigma$ pole remains open).

## 1. Problem statement and scope

In zero-temperature, isospin-symmetric QCD with degenerate $u,d$ quark mass parameterized by $m_\pi$ (all heavier quark masses fixed), the $f_0(500)/\sigma$ meson appears as a broad resonance pole in $I=0, J=0$ $\pi\pi$ scattering on the second Riemann sheet (Sheet II). This work establishes four certified, reproducible components:

1. **Exact symbolic ChPT / mIAM / extended-Roy / ERE / conformal-map theorems** (`src/sympy_pipi_theorems.py`, **65/65** calculated checks, zero hardcoded booleans, strictly separated from 8 `manual_reading_only` literature notes).
2. **Globally analytic 65-digit `python-flint` Arb pole trajectories** (`src/arb_sigma_trajectory.py`) using the exact Bijnens-Colangelo-Ecker-Gasser-Sainio (BCEGS97, `hep-ph/9707291`, Eqs. (4.14)–(4.15) and App. D) two-loop $\pi\pi$ amplitude projected via 48-point Gauss-Legendre quadrature (32-point for coarse scanning, cross-checked to `7.90e-50`), cross-checked independently against a zero-warning ISO C++17 `long double` binary (`src/pipi_sigma_crosscheck.cpp`, `MAX_DIFF_MEV = 3.062e-09` across all 6 LEC sets).
3. **Exact doubly-cut slit-plane harmonic-measure continuation bounds** quantifying how dispersive knowledge of the left-hand cut (LHC) tightens analytic-continuation error bounds relative to data-only continuations, and why the subthreshold gap $(s_L, s_{\rm th})$ dominates naive non-dispersive continuations.
4. **Published-literature errata audit** (including algebraic proofs of the `arXiv:2303.02596v3` Eq. (3) $k_1^1(s)$ typo, the `arXiv:1010.6008v1` Eq. (7) $F_\pi/F_0$ typo, the `arXiv:2009.04479v2` Supp. Mat. $r_F^r$ factor-$(16\pi^2)^2$ convention clash, and the `arXiv:2303.02596v3` Sec. V.B footnote sign flip) plus a **clearly segregated** forensic audit of a prior synthetic dimensionless two-channel K-matrix toy script (`src/audit_prior_hpc.py`, excluded from direct QCD physics claims).

## 2. Theorem 1: SU(2) ChPT, RG invariance, mIAM, and exact analytic continuation

Using standard normalization $t_J^I(s) = \frac{1}{64\pi}\int_{-1}^{1} dz\, P_J(z)\, T^I(s, t(z), u(z))$ with identical-pion factor $1/2$ and phase space $\sigma(s) = \sqrt{1 - 4m_\pi^2/s}$ (`arXiv:1010.6008v1` Eqs. (1)–(2)), `src/sympy_pipi_theorems.py` proves symbolically:

- **One-loop RG invariance & Gasser-Leutwyler projection:** $\mu\,dl_i^r/d\mu = -\gamma_i/(16\pi^2)$ with $\gamma_{1,2,3,4} = (1/3, 2/3, -1/2, 2)$ yields $\frac{d}{d\ln\mu^2} \operatorname{Re} t_4^{IJ}(s) = 0$ identically for $(I,J) \in \{(0,0), (2,0), (1,1)\}$, and exact partial-wave projection of the Gasser-Leutwyler (1984) one-loop $s$-channel $\bar J(s)$ cut and counterterms reproduces $\operatorname{Im} t_4^{IJ} = \sigma (t_2^{IJ})^2$ and all $l_{1,2,3}^r$ terms of `arXiv:2009.04479v2` Supp. Mat. identically.
- **Two-loop perturbative unitarity & why naive $L \to L - i\pi$ fails on $\operatorname{Re} t_6$:** Direct partial-wave projection of the BCEGS97 `Eqs. (4.14)–(4.15)` $s$-channel $\bar J(s)$ terms reproduces $\operatorname{Im} t_6^{00} = 2\sigma t_2^{00} \operatorname{Re} t_4^{00}$ identically for all $l_1^r, l_2^r, l_3^r$ (`bcegs97_l1 = bcegs97_l2 = bcegs97_l3 = 0`). Conversely, naively substituting $L(s) \to L(s) - i\pi$ into the explicit real-part expression $\operatorname{Re} t_6^{00}(s)$ of `arXiv:2009.04479v2` Supp. Mat. matches only the $\ln(m_\pi^2/\mu^2)$ piece (`naive_2009_lm_s_cut = 0`) and leaves nonzero $t,u$-channel residues — specifically $5 m_\pi^6 / (128 \pi^2 F^6 \sigma)$ in $l_3^r$, plus rational residues in $l_1^r$ and $l_2^r$ — because $t,u$-channel $L(s)$ and $L(s)^2$ terms carry no $i\pi$ on $s > 4m_\pi^2$. Therefore all numerical analytic continuations in this repo evaluate BCEGS97's globally holomorphic loop basis $\bar J, K_1, K_2, K_3, K_4$ on $\mathbb{C} \setminus [4m_\pi^2, \infty)$.
- **One-loop and two-loop mIAM:** Matches chiral perturbation theory through $O(p^4)$ (`arXiv:0801.2871v2` Eq. (5), `arXiv:1010.6008v1` Eq. (4)) and $O(p^6)$ (`arXiv:1010.6008v1` Eq. (6)), cancels the $1/(s-s_2)$ pole in the denominator, turns the double zero of plain IAM at $s_2$ into a simple Adler zero at $s_A$, satisfies exact elastic unitarity $\operatorname{Im}(1/t^{\rm mIAM}) = -\sigma(s)$, and eliminates the spurious subthreshold poles of plain IAM at $m_\pi = 391\text{ MeV}$ (`plain_IAM` has spurious poles at $s/m_\pi^2 = 0.7778$ for `HPR08_NLO` and at $0.5969, 0.8558$ for `PR10_FitA`; after excluding the canceled double zero of $D(s)$ at $s_2 = 0.5\,m_\pi^2$, `mIAM` has zero spurious poles).
- **Numerical Arb verification of BCEGS97 projection at $s = 8 m_\pi^2 + i 0^+$ (`PR10_FitA`):**
  - 32-pt vs 48-pt Gauss-Legendre difference: `7.90e-50`
  - $\operatorname{Re} t_4^{00}$ (BCEGS97 with $l_4^r = L$ so $F_\pi = F + O(x^2)$) vs `arXiv:2009.04479v2` Supp. Mat.: `3.58e-47`
  - Perturbative unitarity errors: $(0,0)$ $|\delta\operatorname{Im} t_4| = 1.24\times 10^{-47}$, $|\delta\operatorname{Im} t_6| = 1.75\times 10^{-47}$; $(1,1)$ $|\delta\operatorname{Im} t_4| = 3.34\times 10^{-48}$, $|\delta\operatorname{Im} t_6| = 1.67\times 10^{-48}$.

## 3. Certified $f_0(500)$ trajectories and physical benchmarks

All trajectories fix the chiral-limit decay constant $F$ solved from $F_\pi(m_\pi^{\rm phys})$ via NNLO ChPT (NLO for `HPR08_NLO`), with $\mu = 0.770\text{ GeV}$ and $m_\pi^{\rm phys} = 139.57\text{ MeV}$ ($F_\pi^{\rm phys} = 92.4\text{ MeV}$ for `HPR08`/`PR10` and $92.07\text{ MeV}$ for `CGL01_BE14_NNLO`). To locate the real-axis virtual-state collision $m_\pi^{\rm coll}$ without contamination from the canceled double zero of $D^{\rm II}(s)$ at $s_2 = 0.5\,m_\pi^2$ (where $D^{\rm II}(s_2) = D^{\rm II}{}'(s_2) = 0$), both Arb and C++17 solve $\operatorname{Re}[1/t^{\rm II}(s^*)] = \operatorname{Re}[D^{\rm II}(s^*)]/t_2(s^*)^2 = 0$ together with $\frac{d}{ds}\operatorname{Re}[1/t^{\rm II}(s^*)] = 0$ on $s \ge \max(s_A + 0.05, 0.70)\,m_\pi^2$.

### 3.1 Physical-point reproduction vs `arXiv:1010.6008v1` Tables IV & V

| LEC set | $F$ (MeV) | $\sqrt{s_\sigma}$ Arb (MeV) | PR10 Table IV | $|g_\sigma|$ (GeV) | $\sqrt{s_\rho}$ Arb (MeV) | PR10 Table V |
|---|---|---|---|---|---|---|
| `PR10_FitA` | 86.079 | $453.14 - i\,264.84$ | $453 - i\,265$ | 3.399 | $753.67 - i\,73.85$ | $754 - i\,74$ |
| `PR10_FitB` | 86.418 | $473.57 - i\,248.17$ | $474 - i\,248$ | 3.536 | $771.77 - i\,71.35$ | $772 - i\,71$ |
| `PR10_FitC` | 86.785 | $465.86 - i\,245.07$ | $466 - i\,245$ | 3.344 | $758.92 - i\,72.50$ | $759 - i\,72$ |
| `PR10_FitD` | 86.182 | $455.20 - i\,270.66$ | $453 - i\,271$ | 3.513 | $758.62 - i\,68.66$ | $763 - i\,71$ |

Fits A–C reproduce both Tables IV and V to $\le 0.4\text{ MeV}$; Fit D shifts by $+2.2 + i\,0.3\text{ MeV}$ on $\sigma$ and $-4.4 + i\,2.3\text{ MeV}$ on $\rho$ (likely Table III LEC rounding in `arXiv:1010.6008v1`). For comparison, dispersive physical poles are $449^{+22}_{-16} - i(275\pm 12)\text{ MeV}$ (`arXiv:1510.00653v2`), `FDR_{C_N}` GFII $449^{+7}_{-9} - i(274\pm 7)\text{ MeV}$, `FDR_{C_N}` $\overline{\rm GF}$ $451^{+14}_{-11} - i(269^{+12}_{-23})\text{ MeV}$, and GKPY $\overline{\rm GF}$ $451^{+20}_{-18} - i(277^{+13}_{-18})\text{ MeV}$ (`arXiv:2512.09033v2` Table `tab:f0500`).

### 3.2 Certified collision mass $m_\pi^{\rm coll}$, threshold crossing $m_\pi^{\rm bind}$, and virtual window $\Delta m_\pi^{\rm VS}$

| LEC set | Order | $m_\pi^{\rm coll}$ (MeV) | $E_{\rm coll}$ (MeV) | $a_0^0 / (-2 r_0^0)$ at $m_\pi^{\rm coll}$ | $m_\pi^{\rm bind}$ (MeV) | $\Delta m_\pi^{\rm VS}$ (MeV) | Max Arb vs C++17 diff (MeV) |
|---|---|---|---|---|---|---|---|
| `HPR08_NLO` | $O(p^4)$ | $327.7657$ | $566.21$ | $1.6163$ | $459.9448$ | $132.179$ | $3.03\times 10^{-9}$ |
| `PR10_FitA` | $O(p^6)$ | $293.2460$ | $541.77$ | $1.1533$ | $317.4855$ | $24.240$ | $3.06\times 10^{-9}$ |
| `PR10_FitB` | $O(p^6)$ | $277.4537$ | $526.35$ | $1.0777$ | $291.4662$ | $14.012$ | $2.68\times 10^{-9}$ |
| `PR10_FitC` | $O(p^6)$ | $283.7006$ | $544.18$ | $1.0767$ | $296.1167$ | $12.416$ | $2.90\times 10^{-9}$ |
| `PR10_FitD` | $O(p^6)$ | $309.3249$ | $558.47$ | $1.2230$ | $346.0729$ | $36.748$ | $2.96\times 10^{-9}$ |
| `CGL01_BE14_NNLO` | $O(p^6)$ | $322.4890$ | $547.50$ | $1.9148$ | $429.1321$ | $106.643$ | $3.56\times 10^{-10}$ |

Across the four lattice-constrained two-loop fits (`PR10_FitA`–`FitD`), the certified envelope is:
- $m_\pi^{\rm coll} \in [277.45,\; 309.32]\text{ MeV}$ (compare `arXiv:1010.6008v1` text `280–310 MeV`; NLO `HPR08_NLO` gives $327.77\text{ MeV}$ vs `~330 MeV` in `arXiv:0801.2871v2` and `300–330 MeV` in `arXiv:1010.6008v1`),
- $m_\pi^{\rm bind} \in [291.47,\; 346.07]\text{ MeV}$ (all four inside `arXiv:1010.6008v1`'s `290–350 MeV`; NLO `HPR08_NLO` gives $459.94\text{ MeV}$ vs `~460 MeV` in `arXiv:1010.6008v1`),
- **Virtual-state interval collapse:** going from NLO (`132.18 MeV`) to lattice-constrained NNLO (`12.42–36.75 MeV`) compresses $\Delta m_\pi^{\rm VS}$ by a factor of **$3.6\times$–$10.6\times$** (whereas the unconstrained `CGL01_BE14_NNLO` set retains a wide `106.64 MeV` window, demonstrating the leverage of lattice $M_\rho, a_0^2, f_\pi$ constraints).

### 3.3 Comparison with HadSpec lattice QCD benchmarks

- **$m_\pi = 236 / 239\text{ MeV}$:** All 6 sets remain Sheet-II resonances (`PR10_FitA`–`FitD`: $\operatorname{Re}\sqrt{s_\sigma} \in [510.1, 523.0]\text{ MeV}$, $-\operatorname{Im}\sqrt{s_\sigma} \in [100.5, 172.2]\text{ MeV}$), consistent with HadSpec (`arXiv:1607.05900` at $236\text{ MeV}$) and Roy analyses (`543 - i\,250\text{ MeV}` in `arXiv:2303.02596v3`, tightened resonance in `arXiv:2304.03762v3`).
- **$m_\pi = 283\text{ MeV}$:** Straddles the collision mass — `PR10_FitB` is already a virtual-state pair ($E = [561.9, 493.2]\text{ MeV}$), `PR10_FitC` sits $0.70\text{ MeV}$ below collision ($543.86 - i\,10.60\text{ MeV}$, with $|g_\sigma| = 5.598\text{ GeV}$ exhibiting the Theorem 3 $|m_\pi - m_\pi^{\rm coll}|^{-1/4}$ coupling blow-up), and `FitA`/`FitD` are subthreshold resonances ($536.55 - i\,56.34$ and $540.72 - i\,99.31\text{ MeV}$). This directly explains the virtual-state vs subthreshold-resonance ambiguity reported in `arXiv:2303.10701v2` and `arXiv:2304.03762v3`.
- **$m_\pi = 330\text{ MeV}$:** `PR10_FitA` yields a shallow bound state at $E_{\rm bs} = 657.31\text{ MeV}$ ($B = 2.69\text{ MeV}$, matching `arXiv:2303.10701v2`'s $\sim 3\text{ MeV}$ shallow binding), `FitB`/`FitC` are bound ($B = 27.4, 22.5\text{ MeV}$), and `FitD` is still a virtual pair ($E = [655.9, 489.2]\text{ MeV}$).
- **$m_\pi = 391\text{ MeV}$:** `PR10_FitA`–`FitD` are all bound states ($E_{\rm bs} \in [672.4, 764.2]\text{ MeV}$; `FitD` $764.21\text{ MeV}$ vs HadSpec $758(4)\text{ MeV}$ [`arXiv:1607.05900`], coupled $745(5)\text{ MeV}$ [`arXiv:1708.06667`], extended Roy $759^{+7}_{-16}\text{ MeV}$ [`arXiv:2303.02596v3`]) and each carries a companion real Sheet-II virtual pole (`VS-I`: $375.5\text{–}483.1\text{ MeV}$, consistent with `arXiv:2202.03124`).
- **Rupp (`arXiv:2401.08379`) comparison:** The RSE model reports $m_\pi^{\rm coll} = 261.57\text{ MeV}$, $m_\pi^{\rm bind} = 292.35\text{ MeV}$ ($\Delta m_\pi^{\rm VS} = 30.78\text{ MeV}$), and $E_{\rm bs}(391) = 710.3\text{ MeV}$ ($752\text{ MeV}$ with subthreshold suppression), matching our NNLO virtual-window width ($12.4\text{–}36.7\text{ MeV}$) while lying $\sim 16\text{ MeV}$ lower in $m_\pi^{\rm coll}$.
- **Krawczyk certification:** All **23/23** complex resonance and subthreshold-resonance poles across the 6 LEC sets and benchmark pion masses (`139.57, 236, 239, 283 MeV`) pass outward-rounded Krawczyk interval-enclosure certification (`box_rad = 1e-10`) in `data/arb_trajectory.json`.

Note: `PR10_FitA`–`FitD` exhibit $a_0^0 / (-2 r_0^0) \in [1.077, 1.223]$ at $m_\pi^{\rm coll}$ (close to the exact zero-range ERE prediction $1.000$ because $\Delta m_\pi^{\rm VS}$ is narrow), whereas `HPR08_NLO` ($1.616$) and `CGL01_BE14_NNLO` ($1.915$) depart further from the pure ERE relation due to the Adler zero and higher-order left-hand-cut curvature.

## 4. Theorem 2: Extended Roy equations, 5-moment BNR cancellation, and Olsson sum rule

- **Crossing matrices:** $C_{st}^2 = C_{su}^2 = I_3$.
- **Exact projection of the bound-state $\sigma$ pole (`arXiv:2303.02596v3` Eqs. (1)–(3)):** Subtracting the two threshold-fixed Roy terms reproduces $k_0^0(s)$ and $k_0^2(s)$ with exact residual `0`, and confirms threshold limits $(a_0^0, 0, a_0^2)$ (after fixing the $k_1^1$ typo below).
- **Exact 5-moment BNR cancellation theorem:** Symmetrizing the five Balachandran-Nuyts-Roskies densities over all 6 permutations of $(x, y, w)$ on the Mandelstam triangle $x + y + w = 1$ (using $P_1(z) = (y - w)/(x - 1)$) proves all five moments cancel **identically and pointwise for every $r = s_\sigma/(4m_\pi^2) \in (0, 1)$** (`BNR1`–`BNR5` = `0, 0, 0, 0, 0` in SymPy). At the `arXiv:2303.02596v3` $m_\pi = 391\text{ MeV}$ central solution ($s_\sigma = 0.576\text{ GeV}^2$), closed-form 65-digit Arb yields residuals between `1.90e-65` (`BNR2`) and `1.79e-63` (`BNR5`), and independent 48-point Gauss-Legendre C++17 yields `1.73e-18` (`BNR2`) to `7.96e-06` (`BNR5`).
- **Threshold-limit and Olsson normalization (`arXiv:2304.03762v3`):** Verifies `tau_roy` threshold limits, $T^{I_t=1}(4m_\pi^2, 0) = \frac{32\pi}{6}(2a_0^0 - 5a_0^2)m_\pi$, and $\psi$ prefactor $3 m_\pi / (4\pi^2) = 6 m_\pi / (8\pi^2)$.
- **$IJ = 20$ virtual-state theorem (`arXiv:2303.02596v3` App. A):** Since $S_0^2(s) = 1 - 2\sqrt{4m_\pi^2/s - 1}\,t_0^2(s)$ and LO ChPT gives $t_0^2(0) = m_\pi^2/(16\pi F^2) > 0$, $S_0^2(0^+) = -\infty$ while $S_0^2(4m_\pi^2{}^-) = +1$, forcing a virtual pole in $(0, 4m_\pi^2)$ by IVT.

## 5. Theorem 3: Effective-range bifurcation and Weinberg compositeness

For $1/a + r k^2 / 2 - i k = 0$ ($r < 0$):
- Collision occurs at $a = -2r$, $k_{\rm coll} = i/r$ (Sheet II).
- Implicit differentiation gives $\frac{dk_R}{da} = \frac{1}{a^2(rk_R - i)}$ and $\frac{dk_R}{dr} = -\frac{k_R^2}{2(rk_R - i)}$, matching `arXiv:2303.10701v2` and proving divergence at $k_{\rm coll}$.
- Coupling residue scales as $|g| \sim |m_\pi - m_\pi^{\rm coll}|^{-1/4}$ near collision and vanishes as $g^2 = 64\pi\sqrt{4m_\pi^2 - 4\gamma^2}\,\gamma / (1 - r\gamma) = (1 - Z)\cdot 128\pi m_\pi\gamma + O(\gamma^2)$ at threshold crossing. Across all 6 LEC sets at $\Delta m_\pi = 0.5\text{ MeV}$ above $m_\pi^{\rm bind}$, Arb confirms $g^2/(128\pi m_\pi\gamma) \in [0.9829, 1.0000]$ (approaching `1.0` monotonically as $\Delta m_\pi \to 0^+$).
- Substituting Weinberg's $a = -\frac{2(1-Z)}{(2-Z)\gamma}$, $r = -\frac{Z}{(1-Z)\gamma}$ satisfies the ERE pole equation and yields $1/(1 - r\gamma) = 1 - Z$ identically.

## 6. Theorem 4: Exact doubly-cut slit-plane harmonic-measure bounds

Let $\Omega = \mathbb{C} \setminus ((-\infty, s_L] \cup [s_{\rm th}, \infty))$ be the physical sheet with subthreshold Schwarz reflection $\operatorname{Im} T = 0$ on $(s_L, s_{\rm th})$. The map
$$q(s) = i\sqrt{\frac{s - s_L}{s_{\rm th} - s}}$$
maps $\Omega$ biholomorphically onto the upper half-plane $\mathbb{H}$, sending the LHC $(-\infty, s_L]$ to $[-1, 1]$, the high-energy cut $[s_h, \infty)$ to $[-q_h, -1] \cup [1, q_h]$ with $q_h = \sqrt{(s_h - s_L)/(s_h - s_{\rm th})}$, and the elastic data segment $[s_{\rm th}, s_h]$ to $(-\infty, -q_h] \cup [q_h, \infty)$. The exact harmonic measures satisfy $\omega_{\rm data}^{\rm slit} + \omega_{\rm LHC}^{\rm slit} + \omega_{\rm high}^{\rm slit} = 1$ with each $\omega \in (0, 1)$, and the Hadamard three-lines bound gives $|f(s_p)| \le \varepsilon^\omega M^{1-\omega}$ (evaluated at $\varepsilon = 0.01, M = 1$):

| Case | $\omega_{\rm data}^{\rm slit}$ | $\omega_{\rm LHC}^{\rm slit}$ | $\omega_{\rm high}^{\rm slit}$ | $\omega_{\rm disp}^{\rm slit}$ | Reduction ($\varepsilon=0.01$) | Naive UHP $\omega_{\rm gap}$ |
|---|---|---|---|---|---|---|
| `phys_139.57` ($s_h^{1/2}=990$) | 0.5175 | 0.3923 | 0.0903 | 0.9097 | $6.09\times$ | 0.0891 |
| `hadspec_239` ($1340$) | 0.5640 | 0.3774 | 0.0585 | 0.9415 | $5.69\times$ | 0.2208 |
| `hadspec_283_sub` ($1340$) | 0.5811 | 0.3805 | 0.0385 | 0.9615 | $5.77\times$ | 0.5458 |
| `hadspec_283_virt` ($1340$) | 0.7917 | 0.1898 | 0.0184 | 0.9816 | $2.40\times$ | 0.8655 |
| `hadspec_330_bs` ($1400$) | 0.9165 | 0.0736 | 0.0099 | 0.9901 | $1.40\times$ | 0.6684 |
| `hadspec_391_bs` ($1098$, $s_L=4m_\pi^2-s_\sigma$) | 0.7790 | 0.1605 | 0.0605 | 0.9395 | $2.09\times$ | 0.9284 |

(Values rounded from `data/arb_trajectory.json`; `hadspec_239` independently matched by C++17 to $<10^{-10}$. These bounds govern Sheet I / conjugate-pole continuation error; continuation across the elastic cut onto Sheet II inherits the additional amplification of $1/S(s)$ zeros.)

## 7. Primary-source errata and typos identified

### 7.1 Verified by exact symbolic / numerical calculation (`checked_by_calculation`)

1. **`arXiv:2303.02596v3` (*PRD* 108, 034009 (2023)) Eq. (3), $k_1^1(s)$:** Prints `12 s^2` in the numerator of the rational term instead of `12 s_\sigma^2`. Exact partial-wave projection yields the difference $\frac{4 g_{\sigma\pi\pi}^2(s^2 - s_\sigma^2)}{3 s_\sigma(s - 4m_\pi^2)(4m_\pi^2 - s_\sigma)}$ (SymPy exact), causing the printed expression to diverge as $+\infty$ as $s \to 4m_\pi^2{}^+$ and contradicting the paper's statement $\lim_{s\to 4m_\pi^2} k_1^1(s) = 0$. Replacing `12 s^2` by `12 s_\sigma^2` gives exact zero residual and exact threshold limit `0`. (Likely a LaTeX typo dropping the subscript `_\sigma`, rather than in the authors' numerical solver.)
2. **`arXiv:2303.02596v3` Sec. V.B footnote (after Eq. (15)):** States $\lim_{s \to 4m_\pi^2 - s_\sigma + 0^+} k_0^0(s) \to -\infty$. Because $k_0^0$ contains $-\frac{2 g_{\sigma\pi\pi}^2}{3(4m_\pi^2 - s)} L_\sigma$ with coefficient $-\frac{2 g^2}{3 s_\sigma} < 0$ and $L_\sigma \to -\infty$, the actual limit is $k_0^0(s) \to +\infty$ (confirmed numerically: `1.848 -> 1.926 -> 2.509 -> 4.444 -> 8.331` as $s - s_L$ shrinks from $10^{-1}$ to $10^{-12}\text{ GeV}^2$), giving $S_0^0(s) \to -\infty$ (`-5.93 -> -66.09`).
3. **`arXiv:1010.6008v1` (*PRD* 82, 114002 (2010)) Eq. (7), $f_\pi / f_0$:** Prints $L(7 l_1^r + 2 l_2^r - l_4^r + \frac{29}{12N})$ instead of $4 l_2^r$ (confirmed against Bijnens 2007 `hep-ph/0604043` Eq. (`FpiF`) and `arXiv:2009.04479v2` Supp. Mat. Eq. (`eq:pion_decay_constant_chpt`)). On `PR10_FitA`–`FitD`, this erroneous coefficient shifts $F$ by $-0.026$ to $-0.047\text{ MeV}$ and shifts $F_\pi(391\text{ MeV})$ by $+0.57$ to $+1.04\text{ MeV}$.
4. **`arXiv:2009.04479v2` Supp. Mat. $r_F^r$ normalization clash:** In $F_6$ (Eq. (`eq:pion_decay_constant_chpt`)), $r_F^r$ carries a factor $(16\pi^2)^2$ so $F_\pi/F = 1 + \dots + (m_\pi^4/F^4) r_F^r$ (matching Bijnens 2007 and `Table II` $r_F^r \times 10^3 = 2.7(1.2)(0)$). Substituting into $t_2^{00} = (2s - m_\pi^2)/(32\pi F_\pi^2)$ yields $r_a^{00} \supset +r_F^r/16$ and $r_b^{00} \supset -r_F^r/8$, whereas `Eq. (two-loop)` prints $+r_F^r/(4096\pi^4)$ and $-r_F^r/(2048\pi^4)$, smaller by exactly $N^2 = (16\pi^2)^2 \approx 24{,}674$.
5. **`arXiv:0801.2871v2` (*PRL* 100, 152001 (2008)) Eq. (1):** Prints $\sigma(s) = p/(2\sqrt{s})$, which is $1/4$ of the standard $2p/\sqrt{s}$ required for $\operatorname{Im} t = \sigma |t|^2$ with $t_2^{00} = (2s - m_\pi^2)/(32\pi F^2)$.

### 7.2 Documented by direct reading only (`manual_reading_only`)

Recorded separately in `data/sympy_theorems.json["manual_reading_only"]`: `arXiv:2303.02596v3` Sec. IV.A ($\delta_1^1(s_\rho)=\pi$ for $\pi/2$) and Eq. (10) ($\sigma_K(s_\pi)$ for $\sigma_K(4m_\pi^2)$); `arXiv:1010.6008v1` Sec. I.A ($-\operatorname{Im} t_4/t_2$ missing square), Table IV (`|g_\sigma| (MeV)` header for GeV entries), and Sec. IV (`"virtual state"` for `"bound state"` at $300\text{–}350\text{ MeV}$); `arXiv:2505.24674v2` Sec. 3 (attributes $m_\pi = 239\text{ MeV}$ to `arXiv:1607.05900`, which used $236\text{ MeV}$); and `arXiv:1510.00653v2` vs `arXiv:2512.09033v2` Table `tab:f0500` physical-pole updates.

## 8. Segregated forensic audit of prior synthetic toy script

An earlier exploratory HPC run (48,000 parameter rows across 4 JSON shards, 184,242 roots) solved a synthetic dimensionless two-channel K-matrix toy model containing **no QCD input or pion-mass calibration**. It is **strictly excluded** from all direct QCD physics claims above. For completeness, `src/audit_prior_hpc.py` (`data/prior_audit_summary.json`) records six defects in that toy script: (1) principal `sqrt(z)` branch cut flips $\operatorname{Im} k$ for $\operatorname{Im} z < 0$, inverting sheet labels on **96,929 / 184,242** roots (`52.6%`); (2) cleared determinant $(m-z)\det(I - iKP)$ retains canceled spurious poles (`det = 0.0`, `S_11 - 1 = 0.0` counterexample); (3) `conversion = inel/512` averages over closed $z < d$ grid points, diluting mean $|S_{12}|^2$ by up to `2.7826x`; (4) unitarity check omits elastic $|S_{11}|^2 - 1$ for $z < d$, $|S_{12}|^2 + |S_{22}|^2 - 1$, and reciprocity; (5) `source_sums` omit step size $dz = 2.5/512$ (`204.8x` inflation); (6) fixed $h=10^{-6}$, box $|z|<4$, and $10^{-5}$ dedup leave **14,339** rows missing one or more of the 4 sheet labels.

## 9. Verification and limitations

- **Replay:** `bash verify.sh` enforces `python3 -O` refusal (`if not __debug__`), `PYC_COUNT=0`, `FORBIDDEN_THIRD_PARTY_FILES=0`, SHA-256 verification of all 17 tracked files + `trace/manifest.json`, live SymPy replay (`65/65`), live ISO C++17 `-Werror` rebuild and Arb cross-check (`MAX_DIFF_MEV < 1e-4`), live Arb BNR (`< 1e-30`) & slit-plane harmonic-measure replay, `22/22` real tamper rejections, `LEAK_HITS=0`, and balanced Markdown math delimiters.
- **Limitations:** ChPT/mIAM trajectories omit explicit $K\bar K$ and $\eta\eta$ coupled channels (relevant above $m_\pi \sim 350\text{–}400\text{ MeV}$), omit electromagnetic and $m_d - m_u$ isospin breaking, and depend on LEC inputs (`PR10` Fits A–D predate newer $N_f=2+1$ lattice $\pi\pi$ scattering ensembles). No non-perturbative bound fixes the exact physical QCD values of $m_\pi^{\rm coll}$ or $m_\pi^{\rm bind}$ model-independently; hence this submission is strictly a `partial result`.
