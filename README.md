# PC-015338: Light-quark-mass trajectory of the $f_0(500)$ pole

Verified **partial result** for Physics Commons problem **PC-015338** (`PC-15338`, `high_energy` / `qcd-and-hadrons`, `has_checker: false`).

## Summary of verified results

- **Exact SymPy Theorems 1–4 (`src/sympy_pipi_theorems.py`):** **65/65** calculated checks pass (`data/sympy_theorems.json`), with 8 literature notes segregated under `manual_reading_only`. Zero hardcoded verification booleans.
- **65-digit `python-flint` Arb trajectories (`src/arb_sigma_trajectory.py`, 12/12 checks):** Uses the globally analytic BCEGS97 (`hep-ph/9707291` Eqs. (4.14)–(4.15), App. D) two-loop $\pi\pi$ amplitude with interval-Newton certified Gauss-Legendre nodes/weights (`GL_80` universal $s_2=0.5$ basis, `GL_64` complex poles, `GL_48` collisions & unitarity; `GL32` vs `GL48` diff `2.37e-65`), exact forward-mode `Jet` AD derivatives (zero finite-difference truncation error), and rigorous Bernstein-ellipse quadrature error bounds ($\le 5.39\times 10^{-53}$ across all 23 complex poles).
  - Reproduces `arXiv:1010.6008v1` Tables IV & V Fits A–C to $\le 0.4\text{ MeV}$ (Fit D shifts $+2.2 + i\,0.3\text{ MeV}$ on $\sigma$, $-4.4 + i\,2.3\text{ MeV}$ on $\rho$). All 23/23 complex $f_0(500)$ poles (`final_K_rad_MeV` $\le 8.95\times 10^{-51}\text{ MeV}$), all 4 `PR10` $\sigma$ poles, and all 4 `PR10` $\rho$ poles pass Krawczyk + Banach contraction certification.
  - Certified model-conditional lattice-constrained NNLO envelope (`PR10_FitA`–`FitD` central LECs): $m_\pi^{\rm coll} \in [277.45, 309.32]\text{ MeV}$ (6/6 2D Krawczyk certified, radius $\le 1.02\times 10^{-34}\text{ MeV}$), $m_\pi^{\rm bind} \in [291.47, 346.07]\text{ MeV}$ (6/6 exact closed-form $s_d = 4$, safe non-collapsing IVT + 1D Krawczyk, radius $\le 1.86\times 10^{-48}\text{ MeV}$), virtual-state window $\Delta m_\pi^{\rm VS} \in [12.42, 36.75]\text{ MeV}$ ($3.60\times\text{–}10.65\times$ compression relative to NLO `HPR08_NLO`: $327.77 / 459.94 / 132.18\text{ MeV}$).
  - Independent zero-warning ISO C++17 (`long double`) cross-check (`src/pipi_sigma_crosscheck.cpp`) agrees across all 6 LEC sets with `MAX_DIFF_MEV = 2.966e-09` MeV.
- **Extended Roy equations at $m_\pi = 391\text{ MeV}$ (`arXiv:2303.02596v3`):** Exact Mandelstam-triangle $S_3$ proof shows all 5 BNR moments vanish identically for every $r = s_\sigma / (4m_\pi^2) \in (0, 1)$; Arb residuals $\le 1.79\times 10^{-63}$, C++17 GL48 residuals $\le 7.96\times 10^{-6}$.
- **Doubly-cut slit-plane harmonic-measure pointwise bounds:** Biholomorphic map $q(s) = i\sqrt{(s - s_L)/(s_{\rm th} - s)} \to \mathbb{H}$ proves all $\omega \in (0, 1)$ with $\omega_{\rm data}^{\rm slit} + \omega_{\rm LHC}^{\rm slit} + \omega_{\rm high}^{\rm slit} = 1$. With explicit cut error budgets $\varepsilon_{\rm data} = 0.01$ on $[s_{\rm th}, s_h]$, $M_{\rm high} = 1.0$ on $[s_h, \infty)$, and $\varepsilon_{\rm LHC} = 0.01$ vs $1.0$ on $(-\infty, s_L]$, pointwise upper-bound ratios for bounded holomorphic errors (after Blaschke removal of interior Sheet-I bound-state poles for `330_bs` and `391_bs`) lie in $1.40\times\text{–}6.09\times$ (do not directly bound pole-position shifts; near coalescence $R \to R^{1/2}$).
- **Published-literature errata verified by calculation:** `arXiv:2303.02596v3` Eq. (3) $k_1^1(s)$ (`12 s^2` for `12 s_\sigma^2`) and Sec. V.B footnote sign flip ($k_0^0 \to +\infty$); `arXiv:1010.6008v1` Eq. (7) $f_\pi/f_0$ (`2 l_2^r` for `4 l_2^r`); `arXiv:2009.04479v2` Supp. Mat. $r_F^r$ factor-$(16\pi^2)^2$ mismatch; `arXiv:0801.2871v2` Eq. (1) $\sigma(s) = p/(2\sqrt{s})$ convention mismatch.
- **Segregated prior toy-script audit (`src/audit_prior_hpc.py`):** 6 defects documented across 48,000 rows (`96,929/184,242` sheet inversions from principal `sqrt(z)` branch cut); excluded from direct QCD physics claims.

## Reproducibility

```bash
bash verify.sh
```

Dependencies: Python 3.13 (`sympy`, `python-flint`), `g++` (ISO C++17). All checks pass deterministically with `PYTHONDONTWRITEBYTECODE=1`, `PYTHONHASHSEED=0`, single-threaded BLAS, and `python3 -O` refused. See `proof.md` for full derivations and tables, `log.md` for the verification and audit changelog, `check_output.txt` for the verbatim replay output, and `trace/events.jsonl` for the redacted `pc-trace/1` session record.

## Repository layout

- `proof.md` — full mathematical derivations, tables, errata, and limitations
- `log.md` — chronological audit, bug-fix, and verification log
- `verify.sh` — end-to-end deterministic verification and tamper-rejection harness
- `src/sympy_pipi_theorems.py` — exact SymPy Theorems 1–4
- `src/arb_sigma_trajectory.py` — 65-digit Arb BCEGS97 trajectories, BNR, and slit-plane harmonic measures
- `src/pipi_sigma_crosscheck.cpp` — standalone zero-dependency ISO C++17 cross-check
- `src/audit_prior_hpc.py` — forensic audit of prior synthetic two-channel K-matrix toy run (requires `PC15338_PRIOR_DIR` env var)
- `src/tamper_tests.py` — 27 real physics/math + manifest/trace + Rev-1 certification tamper rejections
- `src/build_manifest.py` — deterministic `pc-manifest/1` SHA-256 generator
- `data/*.json` — verified JSON outputs and `data/manifest.json`
- `trace/` — redacted `pc-trace/1` log and `trace/manifest.json`
- `check_output.txt` — verbatim output from `bash verify.sh`

## License

Code is licensed under **Apache-2.0**; text and data are licensed under **CC BY 4.0**. See `LICENSE`. Zero third-party PDFs, `.tex` sources, tarballs, or checking programs are redistributed.
