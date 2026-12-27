# PC-015338: Light-quark-mass trajectory of the $f_0(500)$ pole

Verified **partial result** for Physics Commons problem **PC-015338** (`PC-15338`, `high_energy` / `qcd-and-hadrons`, `has_checker: false`).

## Summary of verified results

- **Exact SymPy Theorems 1–4 (`src/sympy_pipi_theorems.py`):** **65/65** calculated checks pass (`data/sympy_theorems.json`), with 8 literature notes segregated under `manual_reading_only`. Zero hardcoded verification booleans.
- **65-digit `python-flint` Arb trajectories (`src/arb_sigma_trajectory.py`):** Uses the globally analytic BCEGS97 (`hep-ph/9707291` Eqs. (4.14)–(4.15), App. D) two-loop $\pi\pi$ amplitude projected with 48-point Gauss-Legendre quadrature (32-point for coarse grid scanning; `GL32` vs `GL48` difference `7.90e-50`).
  - Reproduces `arXiv:1010.6008v1` Tables IV & V Fits A–C to $\le 0.4\text{ MeV}$ (Fit D shifts $+2.2 + i\,0.3\text{ MeV}$ on $\sigma$, $-4.4 + i\,2.3\text{ MeV}$ on $\rho$).
  - Certified lattice-constrained NNLO envelope (`PR10_FitA`–`FitD`): $m_\pi^{\rm coll} \in [277.45, 309.32]\text{ MeV}$, $m_\pi^{\rm bind} \in [291.47, 346.07]\text{ MeV}$, virtual-state window $\Delta m_\pi^{\rm VS} \in [12.42, 36.75]\text{ MeV}$ (a $3.6\times\text{–}10.6\times$ compression relative to NLO `HPR08_NLO`: $327.77 / 459.94 / 132.18\text{ MeV}$).
  - Independent zero-warning ISO C++17 (`long double`) cross-check (`src/pipi_sigma_crosscheck.cpp`) agrees across all 6 LEC sets with `MAX_DIFF_MEV = 3.062e-09` MeV.
- **Extended Roy equations at $m_\pi = 391\text{ MeV}$ (`arXiv:2303.02596v3`):** Exact Mandelstam-triangle $S_3$ proof shows all 5 BNR moments vanish identically for every $r = s_\sigma / (4m_\pi^2) \in (0, 1)$; Arb residuals $\le 1.79\times 10^{-63}$, C++17 GL48 residuals $\le 7.96\times 10^{-6}$.
- **Doubly-cut slit-plane harmonic-measure bounds:** Biholomorphic map $q(s) = i\sqrt{(s - s_L)/(s_{\rm th} - s)} \to \mathbb{H}$ proves all $\omega \in (0, 1)$ with $\omega_{\rm data}^{\rm slit} + \omega_{\rm LHC}^{\rm slit} + \omega_{\rm high}^{\rm slit} = 1$, quantifying a $1.40\times\text{–}6.09\times$ error-bound reduction at $\varepsilon = 0.01$ from dispersive LHC constraints.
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
- `src/tamper_tests.py` — 22 real physics/math + manifest/trace tamper rejections
- `src/build_manifest.py` — deterministic `pc-manifest/1` SHA-256 generator
- `data/*.json` — verified JSON outputs and `data/manifest.json`
- `trace/` — redacted `pc-trace/1` log and `trace/manifest.json`
- `check_output.txt` — verbatim output from `bash verify.sh`

## License

Code is licensed under **Apache-2.0**; text and data are licensed under **CC BY 4.0**. See `LICENSE`. Zero third-party PDFs, `.tex` sources, tarballs, or checking programs are redistributed.
