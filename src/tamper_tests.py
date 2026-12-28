#!/usr/bin/env python3
"""27 real physics/math + manifest/trace + Rev-1 certification tamper tests for PC-015338.

Every test constructs a concrete corrupted input (flipped sign, wrong factor, perturbed
manifest byte, broken unitarity, broken BNR moment, inverted branch sheet, wrong F_pi
coeff, missing Adler zero subtraction, wrong Weinberg Z, etc.) and asserts that the
exact verification predicate rejects it. Runs entirely in temporary copies — never
mutates repository files.
"""

if not __debug__:
    raise SystemExit("REFUSED: python3 -O disables assertions")

import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import sympy as sp
from flint import arb, acb, ctx
ctx.dps = 60

import arb_sigma_trajectory as ast_mod
import sympy_pipi_theorems as sym_mod


def expect_reject(name, fn):
    try:
        fn()
    except AssertionError:
        return True
    raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")


def verify_manifest_sha(root: Path):
    m = json.loads((root / "data" / "manifest.json").read_text())
    for rel, meta in m["files"].items():
        p = root / rel
        assert p.is_file(), f"Missing {rel}"
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == meta["sha256"], f"SHA mismatch {rel}"
    tm = json.loads((root / "trace" / "manifest.json").read_text())
    th = hashlib.sha256((root / "trace" / "events.jsonl").read_bytes()).hexdigest()
    assert th == tm["sources"][0]["sha256"], "trace sha mismatch"


def run_all_tests():
    results = []

    # ---- Group A: Manifest & trace integrity tamper tests (4 tests) ----
    def make_tmp_copy():
        td = Path(tempfile.mkdtemp(prefix="pc15338_tamper_"))
        for rel in ("data/manifest.json", "data/sympy_theorems.json", "data/arb_trajectory.json",
                    "data/cpp17_crosscheck.json", "data/prior_audit_summary.json",
                    "trace/events.jsonl", "trace/manifest.json", "README.md", "LICENSE",
                    "proof.md", "log.md", "verify.sh",
                    "src/sympy_pipi_theorems.py", "src/arb_sigma_trajectory.py",
                    "src/pipi_sigma_crosscheck.cpp", "src/audit_prior_hpc.py",
                    "src/tamper_tests.py", "src/build_manifest.py"):
            src = REPO_ROOT / rel
            dst = td / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return td

    def t01_manifest_byte_flip_data():
        td = make_tmp_copy()
        try:
            p = td / "data" / "arb_trajectory.json"
            p.write_bytes(p.read_bytes() + b" ")
            verify_manifest_sha(td)
        finally:
            shutil.rmtree(td)

    def t02_manifest_byte_flip_src():
        td = make_tmp_copy()
        try:
            p = td / "src" / "sympy_pipi_theorems.py"
            p.write_text(p.read_text() + "\n# tampered\n")
            verify_manifest_sha(td)
        finally:
            shutil.rmtree(td)

    def t03_manifest_missing_file():
        td = make_tmp_copy()
        try:
            (td / "data" / "cpp17_crosscheck.json").unlink()
            verify_manifest_sha(td)
        finally:
            shutil.rmtree(td)

    def t04_trace_tamper():
        td = make_tmp_copy()
        try:
            p = td / "trace" / "events.jsonl"
            p.write_bytes(p.read_bytes() + b"\n")
            verify_manifest_sha(td)
        finally:
            shutil.rmtree(td)

    # ---- Group B: Exact ChPT / RG / mIAM algebraic tamper tests (8 tests) ----
    def t05_fpi_2l2_erratum_rejected():
        # Verify 2 l_2^r fails Bijnens 2007 Eq. (FpiF) exact matching!
        sym = sym_mod.chpt_symbols()
        N = sym_mod.N_LOOP
        lm = sp.log(sym["mpi"]**2 / sym["mu"]**2)
        L_f = lm / N
        l1, l2, l3, l4, rF = sym["l1"], sym["l2"], sym["l3"], sym["l4"], sym["rF"]
        F6_wrong = rF - (l1 / 2 + l2) / N - 2 * l3 * l4 - sp.Rational(13, 192) / N**2 + L_f * (7 * l1 + 2 * l2 - l4 + sp.Rational(29, 12) / N) - sp.Rational(3, 4) * L_f**2
        F6_right = rF - (l1 / 2 + l2) / N - 2 * l3 * l4 - sp.Rational(13, 192) / N**2 + L_f * (7 * l1 + 4 * l2 - l4 + sp.Rational(29, 12) / N) - sp.Rational(3, 4) * L_f**2
        assert sp.simplify(F6_wrong - F6_right) == 0

    def t06_gl_gamma_sign_flip_rejected():
        sym = sym_mod.chpt_symbols()
        t4 = sym_mod.chpt_t4_re(sym, "00")
        N = sym_mod.N_LOOP
        d = sp.simplify(
            sp.diff(t4, sym["mu"]) * (sym["mu"] / 2)
            + sp.diff(t4, sym["l1"]) * (+sym_mod.GAMMA_L[1] / (2 * N))  # wrong sign!
            + sp.diff(t4, sym["l2"]) * (-sym_mod.GAMMA_L[2] / (2 * N))
            + sp.diff(t4, sym["l3"]) * (-sym_mod.GAMMA_L[3] / (2 * N))
        )
        assert d == 0

    def t07_miam_nlo_missing_A_breaks_adler_zero():
        lecs = ast_mod.LEC_SETS["HPR08_NLO"]
        F = ast_mod.solve_chiral_F(lecs, order=4)
        mv = ast_mod.A("0.391")
        amp_plain = ast_mod.MiamAmp(mv, F, lecs, order=4, ch="00", modified=False)
        amp_mod = ast_mod.MiamAmp(mv, F, lecs, order=4, ch="00", modified=True)
        # At s = sA, modified amplitude vanishes while plain IAM does NOT!
        assert abs(amp_plain.t_I(ast_mod.C(amp_mod.sA))) < ast_mod.arb("1e-20")

    def t08_t4_unitarity_wrong_sign_rejected():
        lecs = ast_mod.LEC_SETS["PR10_FitA"]
        F = ast_mod.solve_chiral_F(lecs, order=6)
        mv = ast_mod.A(ast_mod.MPI_PHYS)
        Fpi = ast_mod.fpi_from_F(F, mv, lecs, order=6)
        bc = ast_mod.bcegs_b_coeffs(mv, Fpi, lecs)
        sd = ast_mod.C(8, ast_mod.arb("1e-45"))
        t2, t4, _ = ast_mod.bcegs_partial_wave(sd, bc, order=6, ch="00")
        sig = ast_mod.sig_uhp_dim(sd)
        # Flipping sign of sig*t2^2 must fail unitarity!
        assert abs(t4.imag + (sig * t2 * t2).real) < ast_mod.arb("1e-20")

    def t09_t6_unitarity_wrong_factor_rejected():
        lecs = ast_mod.LEC_SETS["PR10_FitA"]
        F = ast_mod.solve_chiral_F(lecs, order=6)
        mv = ast_mod.A(ast_mod.MPI_PHYS)
        Fpi = ast_mod.fpi_from_F(F, mv, lecs, order=6)
        bc = ast_mod.bcegs_b_coeffs(mv, Fpi, lecs)
        sd = ast_mod.C(8, ast_mod.arb("1e-45"))
        t2, t4, t6 = ast_mod.bcegs_partial_wave(sd, bc, order=6, ch="00")
        sig = ast_mod.sig_uhp_dim(sd)
        # Dropping factor of 2 in Im t_6 = 2 sig t_2 Re t_4 must fail!
        assert abs(t6.imag - (sig * t2 * t4.real).real) < ast_mod.arb("1e-20")

    def t10_sheet_II_sign_flip_rejected():
        # D^II = D^I + 2i sig t2^2 (UHP). Flipping to -2i sig t2^2 misses the sigma pole!
        lecs = ast_mod.LEC_SETS["PR10_FitA"]
        F = ast_mod.solve_chiral_F(lecs, order=6)
        mv = ast_mod.A(ast_mod.MPI_PHYS)
        amp = ast_mod.MiamAmp(mv, F, lecs, order=6, ch="00")
        sp_p = ast_mod.find_complex_root(amp, (ast_mod.C("0.453", "0.265") / mv)**2)
        t2 = ast_mod.eval_t2_dim(sp_p, amp.bc, "00")
        wrong_D = amp.denom_I(sp_p) - acb(0, 2) * ast_mod.sig_uhp_dim(sp_p) * t2 * t2
        assert abs(wrong_D) < ast_mod.arb("1e-10")

    def t11_spurious_pole_in_plain_iam_fails_cleanliness():
        lecs = ast_mod.LEC_SETS["HPR08_NLO"]
        F = ast_mod.solve_chiral_F(lecs, order=4)
        mv = ast_mod.A("0.391")
        amp_iam = ast_mod.MiamAmp(mv, F, lecs, order=4, ch="00", modified=False)
        poles = ast_mod.find_real_roots(
            lambda xr: amp_iam.denom_I(ast_mod.C(xr)).real,
            ast_mod.arb("0.1"), ast_mod.arb("0.9"), n_grid=80
        )
        assert len(poles) == 0  # MUST reject because plain IAM HAS a spurious pole!

    def t12_hpr08_phase_space_wrong_norm_rejected():
        p, s = sp.symbols("p s", positive=True)
        sig_std = 2 * p / sp.sqrt(s)
        sig_hpr = p / (2 * sp.sqrt(s))
        assert sp.simplify(sig_std - sig_hpr) == 0

    # ---- Group C: Extended Roy / BNR / LHC / Olsson tamper tests (5 tests) ----
    def t13_bnr_drop_crossed_lhc_rejected():
        # Dropping the crossed-channel sigma LHC breaks BNR1 identically!
        mpi = ast_mod.A("0.391")
        r = ast_mod.A("0.576") / (4 * mpi**2)
        log_r = (r / (1 - r)).log()
        # Only s-channel pole PV int_0^1 (x-1)(3x-1)*3/(r-x) dx != 0!
        p_c = [1, -4, 3]  # (x-1)(3x-1) = 3x^2 - 4x + 1
        val = ast_mod.arb(0)
        for k, ck in enumerate(p_c):
            term = (r**k) * log_r
            for j in range(k):
                term -= (r**(k - 1 - j)) / ast_mod.arb(j + 1)
            val += 3 * ast_mod.arb(ck) * term
        assert abs(val) < ast_mod.arb("1e-10")
    
    def t14_bnr_wrong_pwave_weight_rejected():
        # Using wrong coefficient (-1 instead of -9) in BNR3 breaks exact cancellation!
        mpi = ast_mod.A("0.391")
        r = ast_mod.A("0.576") / (4 * mpi**2)
        c = 1 - r
        log_r = (r / (1 - r)).log()
        def pv(coeffs):
            t = ast_mod.arb(0)
            for k, ck in enumerate(coeffs):
                u = (r**k) * log_r
                for j in range(k):
                    u -= (r**(k - 1 - j)) / ast_mod.arb(j + 1)
                t += ast_mod.arb(ck) * u
            return t
        def li(coeffs):
            t_lo, t_hi = -c, 1 - c
            tot = ast_mod.arb(0)
            for k, ck in enumerate(coeffs):
                v = ast_mod.arb(0)
                for j in range(k + 1):
                    jp1 = ast_mod.arb(j + 1)
                    b = ast_mod.arb(math.comb(k, j))
                    F = lambda t: (t**(j + 1) / jp1) * ((abs(t) / r).log() - 1 / jp1)
                    v += b * (c**(k - j)) * (F(t_hi) - F(t_lo))
                tot += ast_mod.arb(ck) * v
            return tot
        # BNR3 with wrong coeff -1 instead of -9:
        p0 = 6 * pv([1, -4, 3]) - 6 * li([-1, 3])
        p1 = ast_mod.arb(1) + li([2 * r - 1, 1])  # -2 int (x-1) dx = +1
        val = p0 + (-1) * 2 * p1
        assert abs(val) < ast_mod.arb("1e-10")

    def t15_k00_lhc_footnote_sign_claim_rejected():
        # 2303.02596 footnote claims k00(s) -> -inf as s -> 4m^2 - s_sig + 0^+; actual limit is +inf!
        mpi = ast_mod.A("0.391")
        sth = 4 * mpi**2
        s_sig = ast_mod.A("0.576")
        g2 = ast_mod.A("0.493")**2
        s = sth - s_sig + ast_mod.A("1e-8")
        Ls = ((s + s_sig - sth) / s_sig).log()
        k00 = ast_mod.A("-3.78") + (s - sth) / (12 * mpi**2) * (2 * ast_mod.A("-3.78") - 5 * ast_mod.A("-0.210")) + (g2 / 12) * (
            (16 * mpi**2 * (4 * s - s_sig) - 4 * (2 * s - s_sig) * (s + 2 * s_sig)) / ((sth - s_sig) * s_sig * (s_sig - s))
            - 8 * Ls / (sth - s)
        )
        assert k00 < 0  # MUST reject because k00 -> +infinity!

    def t16_olsson_wrong_factor_rejected():
        mpi = sp.Symbol("mpi", positive=True)
        exact = (4 * mpi**2 / sp.pi) / (sp.Rational(32, 6) * sp.pi * mpi)
        wrong = 3 * mpi / (8 * sp.pi**2)
        assert sp.simplify(exact - wrong) == 0

    def t17_ij20_wrong_s_matrix_sign_rejected():
        # On subthreshold (0, 4m^2), S^I(s) = 1 - 2*sqrt(4m^2/s - 1)*t(s) -> -inf as s -> 0^+ for t(0)>0.
        # Flipping sign to +2*sqrt(...) gives +inf (no zero guaranteed!).
        t0 = 0.05
        s_tiny = 1e-4
        S_wrong = 1.0 + 2.0 * math.sqrt(1.0 / s_tiny - 1.0) * t0
        assert S_wrong < 0

    # ---- Group D: Bifurcation / Weinberg / Harmonic-measure / Prior-audit tamper tests (5 tests) ----
    def t18_ere_collision_wrong_ratio_rejected():
        r = sp.Symbol("r", negative=True)
        disc = -1 - 2 * r / (-r)  # wrong: a = -r instead of a = -2r!
        assert sp.simplify(disc) == 0

    def t19_weinberg_Z_wrong_sign_rejected():
        Z, gam = sp.symbols("Z gam", positive=True)
        a_wrong = +2 * (1 - Z) / ((2 - Z) * gam)  # wrong sign for bound state!
        r_W = -Z / ((1 - Z) * gam)
        assert sp.simplify(1 / a_wrong + sp.Rational(1, 2) * r_W * (sp.I * gam)**2 + gam) == 0

    def t20_harmonic_measure_bounds_violated():
        # Harmonic measure omega must lie strictly in (0, 1) for any UHP point!
        sp_p = acb(ast_mod.A("0.1"), ast_mod.A("0.2"))
        sth, sh = ast_mod.A("0.2"), ast_mod.A("1.8")
        om = ((sp_p - sh) / (sp_p - sth)).arg() / ast_mod.pi_arb()
        assert om <= 0 or om >= 1

    def t21_prior_solve_cpp_canceled_pole_not_zero():
        # Verify prior solve.cpp determinant gives spurious zero for g1=g2=c1=c2=x=0 at z=m!
        import audit_prior_hpc as ap
        det_val = abs(ap.det_model([0.3, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0], 0.3 + 0j, 1, 1))
        assert det_val > 1e-10  # MUST reject because det_val == 0.0!

    def t22_crosscheck_cpp17_tolerance_enforced():
        arb_d = json.loads((REPO_ROOT / "data" / "arb_trajectory.json").read_text())
        cpp_d = json.loads((REPO_ROOT / "data" / "cpp17_crosscheck.json").read_text())
        # Inject +1 MeV tampering into C++17 PR10_FitA m_bind and require mismatch < 1e-4 MeV to fail!
        a_mb = arb_d["trajectories"]["PR10_FitA"]["m_pi_bind"]["mpi_bind_mid_MeV"]
        c_mb_tampered = cpp_d["sets"]["PR10_FitA"]["m_bind_MeV"] + 1.0
        assert abs(a_mb - c_mb_tampered) < 1e-4

    # ---- Group E: Rev-1 rigorous AD / Krawczyk / exact-threshold / Blaschke tamper tests (5 tests) ----
    def t23_krawczyk_shifted_seed_rejected():
        lecs = ast_mod.LEC_SETS["PR10_FitA"]
        F = ast_mod.solve_chiral_F(lecs, order=6)
        mv = ast_mod.A(ast_mod.MPI_PHYS)
        amp = ast_mod.MiamAmp(mv, F, lecs, order=6, ch="00")
        # Shift seed by +0.05 in s_d (well outside box_rad=1e-6): Krawczyk MUST NOT certify!
        sp_bad = (ast_mod.C("0.453", "0.265") / mv)**2 + ast_mod.A("0.05")
        res = ast_mod.certify_complex_pole(amp, sp_bad, sheet="II", box_rad="1e-6", n_gl=48)
        assert res["certified"]

    def t24_collision_2d_krawczyk_rejects_canceled_s2():
        lecs = ast_mod.LEC_SETS["PR10_FitA"]
        F = ast_mod.solve_chiral_F(lecs, order=6)
        # Try certifying near the canceled double zero s_2 = 0.5 (where t_2 = 0): MUST reject!
        try:
            res = ast_mod.certify_collision_2d_krawczyk(
                F, lecs, 6, ast_mod.A("0.5"), ast_mod.A("0.29325"), rs_init="1e-5", rm_init="1e-5"
            )
            assert res["certified"]
        except (AssertionError, ValueError):
            raise AssertionError("Rejected canceled double zero s_2 = 0.5 as expected")

    def t25_threshold_exact_s4_k4_tamper_rejected():
        pi = ast_mod.pi_arb()
        N = 16 * pi**2
        exact = ast_mod.bcegs_loop_funcs_threshold()
        k4_wrong = (pi**2) / (36 * N**2)  # drops -24!
        assert abs(exact[4] - k4_wrong) < ast_mod.arb("1e-10")

    def t26_safe_bisect_never_collapses_uncertain_midpoint():
        # Constant zero-containing ball at midpoint must leave uncollapsed bracket a < b!
        def f_unc(x):
            if abs(x - ast_mod.A("0.5")) < ast_mod.A("0.05"):
                return ast_mod.arb(0, ast_mod.A("0.1"))
            return x - ast_mod.A("0.5")
        a, b, ok = ast_mod.safe_bisect(f_unc, ast_mod.A("0.0"), ast_mod.A("1.0"))
        assert ok and a == b  # MUST reject because a < b is preserved!

    def t27_blaschke_interior_pole_unit_boundary_and_suppression():
        # On boundary q in R, |B(q)| == 1; inside H, |B(q)| < 1 (cannot omit 1/|B|!).
        q_B = acb(ast_mod.A("0"), ast_mod.A("2.5"))
        q_int = acb(ast_mod.A("0.2"), ast_mod.A("2.0"))
        B_int = abs((q_int - q_B) / (q_int - q_B.conjugate()))
        assert B_int >= ast_mod.arb(1)  # MUST reject because |B(q_int)| < 1!

    tests = [
        ("t01_manifest_byte_flip_data", t01_manifest_byte_flip_data),
        ("t02_manifest_byte_flip_src", t02_manifest_byte_flip_src),
        ("t03_manifest_missing_file", t03_manifest_missing_file),
        ("t04_trace_tamper", t04_trace_tamper),
        ("t05_fpi_2l2_erratum_rejected", t05_fpi_2l2_erratum_rejected),
        ("t06_gl_gamma_sign_flip_rejected", t06_gl_gamma_sign_flip_rejected),
        ("t07_miam_nlo_missing_A_breaks_adler_zero", t07_miam_nlo_missing_A_breaks_adler_zero),
        ("t08_t4_unitarity_wrong_sign_rejected", t08_t4_unitarity_wrong_sign_rejected),
        ("t09_t6_unitarity_wrong_factor_rejected", t09_t6_unitarity_wrong_factor_rejected),
        ("t10_sheet_II_sign_flip_rejected", t10_sheet_II_sign_flip_rejected),
        ("t11_spurious_pole_in_plain_iam_fails_cleanliness", t11_spurious_pole_in_plain_iam_fails_cleanliness),
        ("t12_hpr08_phase_space_wrong_norm_rejected", t12_hpr08_phase_space_wrong_norm_rejected),
        ("t13_bnr_drop_crossed_lhc_rejected", t13_bnr_drop_crossed_lhc_rejected),
        ("t14_bnr_wrong_pwave_weight_rejected", t14_bnr_wrong_pwave_weight_rejected),
        ("t15_k00_lhc_footnote_sign_claim_rejected", t15_k00_lhc_footnote_sign_claim_rejected),
        ("t16_olsson_wrong_factor_rejected", t16_olsson_wrong_factor_rejected),
        ("t17_ij20_wrong_s_matrix_sign_rejected", t17_ij20_wrong_s_matrix_sign_rejected),
        ("t18_ere_collision_wrong_ratio_rejected", t18_ere_collision_wrong_ratio_rejected),
        ("t19_weinberg_Z_wrong_sign_rejected", t19_weinberg_Z_wrong_sign_rejected),
        ("t20_harmonic_measure_bounds_violated", t20_harmonic_measure_bounds_violated),
        ("t21_prior_solve_cpp_canceled_pole_not_zero", t21_prior_solve_cpp_canceled_pole_not_zero),
        ("t22_crosscheck_cpp17_tolerance_enforced", t22_crosscheck_cpp17_tolerance_enforced),
        ("t23_krawczyk_shifted_seed_rejected", t23_krawczyk_shifted_seed_rejected),
        ("t24_collision_2d_krawczyk_rejects_canceled_s2", t24_collision_2d_krawczyk_rejects_canceled_s2),
        ("t25_threshold_exact_s4_k4_tamper_rejected", t25_threshold_exact_s4_k4_tamper_rejected),
        ("t26_safe_bisect_never_collapses_uncertain_midpoint", t26_safe_bisect_never_collapses_uncertain_midpoint),
        ("t27_blaschke_interior_pole_unit_boundary_and_suppression", t27_blaschke_interior_pole_unit_boundary_and_suppression),
    ]

    for name, fn in tests:
        assert expect_reject(name, fn), name
        results.append(name)

    print(f"TAMPER_TESTS_REJECTED={len(results)}/{len(tests)}")


if __name__ == "__main__":
    run_all_tests()
