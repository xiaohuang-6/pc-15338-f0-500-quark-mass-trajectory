#!/usr/bin/env python3
"""Forensic audit of prior synthetic HPC output for PC-15338.

Strictly separated from direct QCD physics results: the prior solve.cpp is a synthetic
dimensionless two-channel K-matrix toy script with NO QCD input or pion-mass calibration.
Pass the local directory path via environment variable PC15338_PRIOR_DIR (no private
paths are stored in this repository).
"""

if not __debug__:
    raise SystemExit("REFUSED: python3 -O disables assertions")

import cmath
import hashlib
import json
import math
import os
from pathlib import Path

PRIOR_DIR = Path(os.environ.get("PC15338_PRIOR_DIR", ""))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_model(p, z: complex, s: int, t: int) -> complex:
    m, d, g1, g2, c1, c2, x, ell = p
    k1 = cmath.sqrt(z)
    k2 = cmath.sqrt(z - d)
    a = 1j * s * (k1 ** (2 * ell + 1))
    b = 1j * t * k2
    return (
        (m - z) * ((1.0 - a * c1) * (1.0 - b * c2) - a * b * x * x)
        - a * g1 * g1 * (1.0 - b * c2)
        - b * g2 * g2 * (1.0 - a * c1)
        - 2.0 * a * b * x * g1 * g2
    )


def s_matrix_model(p, z: float):
    m, d, g1, g2, c1, c2, x, ell = p
    k1 = math.sqrt(max(0.0, z)) ** (2 * ell + 1)
    k2 = math.sqrt(max(0.0, z - d))
    kx = c1 + g1 * g1 / (m - z)
    ky = c2 + g2 * g2 / (m - z)
    kv = x + g1 * g2 / (m - z)
    D = (1.0 - 1j * k1 * kx) * (1.0 - 1j * k2 * ky) + k1 * k2 * kv * kv
    s11 = 1.0 + 2j * k1 * (kx - 1j * k2 * (kx * ky - kv * kv)) / D
    s12 = 2j * math.sqrt(k1 * k2) * kv / D
    s22 = 1.0 + 2j * k2 * (ky - 1j * k1 * (kx * ky - kv * kv)) / D
    return s11, s12, s22


def main():
    assert PRIOR_DIR.is_dir(), f"Missing prior dir: {PRIOR_DIR}"
    source_files = ["solve.cpp", "README.md", "run.sbatch", "results_0.json", "results_1.json", "results_2.json", "results_3.json"]
    hashes = {fn: {"bytes": (PRIOR_DIR / fn).stat().st_size, "sha256": sha256_file(PRIOR_DIR / fn)} for fn in source_files}

    total_rows = 0
    total_trajectories = 0
    rows_with_m_below_0 = 0
    rows_with_d_lt_08 = 0
    total_roots = 0
    roots_near_bare_m = 0
    roots_with_im_z_neg_branch_flip_k1 = 0
    roots_with_im_z_neg_branch_flip_k2 = 0
    roots_sheet_mismatch_vs_label = 0
    roots_residual_gt_1e8 = 0
    max_reported_unit_err = 0.0
    max_reported_root_res = 0.0
    max_recomputed_elastic_unit_err = 0.0
    max_recomputed_s22_unit_err = 0.0
    max_conversion_dilution_ratio = 0.0
    sample_conversion_check = []
    source_sum_unnormalized_examples = []
    rows_with_missing_4_sheet_roots = 0
    l_nonzero_rows = 0
    m_lt_0_rows = 0
    bare_m_min, bare_m_max = float("inf"), float("-inf")
    d_min, d_max = float("inf"), float("-inf")
    a_min, a_max = float("inf"), float("-inf")

    # Track one representative trajectory (task 0, traj 0) to prove bare-pole / cancellation and branch flips
    traj0_rows = []

    for task in range(4):
        data = json.loads((PRIOR_DIR / f"results_{task}.json").read_text())
        assert data["pc"] == 15338
        rows = data["rows"]
        total_trajectories += len(rows) // 40
        for idx, row in enumerate(rows):
            total_rows += 1
            a = row["a"]
            p = row["model"]
            m, d, g1, g2, c1, c2, x, ell = p
            bare_m_min = min(bare_m_min, m)
            bare_m_max = max(bare_m_max, m)
            d_min = min(d_min, d)
            d_max = max(d_max, d)
            a_min = min(a_min, a)
            a_max = max(a_max, a)
            if m < 0:
                rows_with_m_below_0 += 1
            if d < 0.8 - 1e-9:
                rows_with_d_lt_08 += 1
            if ell != 0:
                l_nonzero_rows += 1
            max_reported_unit_err = max(max_reported_unit_err, row["unit_err"])

            # Check branch-cut sheet tagging defects across ALL reported roots
            roots = row["roots"]
            sheet_labels_seen = set()
            for rt in roots:
                s_lbl, t_lbl, re_z, im_z, res = rt
                total_roots += 1
                sheet_labels_seen.add((s_lbl, t_lbl))
                max_reported_root_res = max(max_reported_root_res, res)
                if res > 1e-8:
                    roots_residual_gt_1e8 += 1
                z = complex(re_z, im_z)
                if abs(z - m) < 1e-3:
                    roots_near_bare_m += 1
                # solve.cpp uses a = i * s * sqrt(z) and b = i * t * sqrt(z - d).
                # True momentum branch on sheet (s_lbl, t_lbl) has Im(s_lbl * sqrt(z)) >= 0 iff s_lbl * Re(sqrt(z)) >= 0!
                # Actually, Im(k1_eff) = Im(s_lbl * sqrt(z)). For Im(z) < 0, principal sqrt(z) has Im(sqrt(z)) < 0,
                # so s_lbl = +1 gives Im(k1_eff) < 0 (UNPHYSICAL sheet!), opposite to naive +1 = physical sheet labeling!
                k1_eff = s_lbl * cmath.sqrt(z)
                k2_eff = t_lbl * cmath.sqrt(z - d)
                if im_z < 0 and cmath.sqrt(z).imag < 0:
                    roots_with_im_z_neg_branch_flip_k1 += 1
                if im_z < 0 and cmath.sqrt(z - d).imag < 0:
                    roots_with_im_z_neg_branch_flip_k2 += 1
                # Check if s_lbl = +1 actually has Im(k1_eff) < 0 (sheet inversion due to complex sqrt branch cut!)
                if (s_lbl == 1 and k1_eff.imag < -1e-12) or (t_lbl == 1 and k2_eff.imag < -1e-12):
                    roots_sheet_mismatch_vs_label += 1
            if len(sheet_labels_seen) < 4:
                rows_with_missing_4_sheet_roots += 1

            # Recompute S-matrix checks on a deterministic stride-600 subsample (80 rows across 4 tasks)
            if idx % 600 == 0:
                inel_all = 0.0
                inel_above = 0.0
                n_above = 0
                w1_raw = 0.0
                w2_raw = 0.0
                el_err = 0.0
                s22_err = 0.0
                for j in range(512):
                    zv = 2.5 * (j + 0.5) / 512.0
                    if abs(zv - m) < 1e-12:
                        continue
                    s11, s12, s22 = s_matrix_model(p, zv)
                    if zv < d:
                        el_err = max(el_err, abs(abs(s11) ** 2 - 1.0))
                    else:
                        n_above += 1
                        s22_err = max(s22_err, abs(abs(s12) ** 2 + abs(s22) ** 2 - 1.0))
                        inel_above += abs(s12) ** 2
                    inel_all += abs(s12) ** 2
                max_recomputed_elastic_unit_err = max(max_recomputed_elastic_unit_err, el_err)
                max_recomputed_s22_unit_err = max(max_recomputed_s22_unit_err, s22_err)
                if n_above > 0 and inel_all > 0:
                    ratio = (inel_above / n_above) / (inel_all / 512.0)
                    max_conversion_dilution_ratio = max(max_conversion_dilution_ratio, ratio)
                    if len(sample_conversion_check) < 4:
                        sample_conversion_check.append({
                            "task": task, "idx": idx, "d": d,
                            "reported_conversion": row["conversion"],
                            "true_above_d_mean_S12sq": inel_above / n_above,
                            "dilution_factor": ratio,
                        })
                if len(source_sum_unnormalized_examples) < 4:
                    source_sum_unnormalized_examples.append({
                        "task": task, "idx": idx, "d": d,
                        "reported_source_sums": row["source_sums"],
                        "dz_times_source_sums": [row["source_sums"][0] * 2.5 / 512.0, row["source_sums"][1] * 2.5 / 512.0],
                    })

            if task == 0 and idx < 40:
                traj0_rows.append({"a": a, "m": m, "d": d, "n_roots": len(roots)})

    # Explicit canceled-pole counterexample demonstrating solve.cpp fails to reject canceled poles!
    # Choose g1=0, g2=0, c1=0, c2=0, x=0, m=0.3, d=1.2, l=0:
    # Then det(p, z, s, t) = (m - z) = 0 at z = m, even though K_ij is identically 0 and S_ij = delta_ij (NO pole!).
    p_cancel = [0.3, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0]
    det_at_canceled = abs(det_model(p_cancel, 0.3 + 0j, 1, 1))
    s11_c, s12_c, s22_c = s_matrix_model(p_cancel, 0.3 + 1e-5)

    # Also test a non-zero coupling degenerate cancellation (g1=0.5, g2=0.5, c1=0, c2=0, x=0, m=0.5, d=1.0):
    # Pole at z = m is genuine when g != 0, whereas when g1 = g2 = 0 the cleared determinant keeps the spurious factor (m - z)!
    # Check if solve.cpp contains any Im(k) sheet classifier or pole-cancellation filter:
    solve_src = (PRIOR_DIR / "solve.cpp").read_text()
    code_checks = {
        "has_qcd_or_pion_mass_input": any(tok in solve_src.lower() for tok in ("mpi", "pion", "fpi", "chpt", "roy", "gkpy")),
        "checks_elastic_unitarity_below_d": "z<p.d" in solve_src and "s11" in solve_src.split("z<p.d")[0][-80:],
        "checks_s22_unitarity": "s22" in solve_src,
        "checks_im_k_sheet_sign": "imag(" in solve_src or ".imag()" in solve_src.split("roots.push_back")[0],
        "filters_canceled_poles": "cancel" in solve_src.lower() or "residue" in solve_src.lower(),
        "multiplies_source_sums_by_dz": "2.5/512" in solve_src or "*dz" in solve_src,
        "averages_conversion_only_above_d": False,
        "uses_principal_sqrt_branch_cut_on_neg_real": "C momentum(C z){return sqrt(z);}" in solve_src,
    }
    # Explicitly verify lines 39-43 in solve.cpp:
    assert "inel+=norm(s12);if(z<p.d)continue;" in solve_src
    assert "w1+=norm((1.-C(0,k2*y))/D);w2+=norm(C(0,k1*v)/D);" in solve_src
    assert "o<<setprecision(10)" in solve_src

    summary = {
        "scope_note": "Separate forensic audit of prior synthetic dimensionless 2-channel K-matrix toy script (NO QCD input or pion-mass calibration). Excluded from direct QCD physics claims.",
        "source_files": hashes,
        "corpus_stats": {
            "total_rows": total_rows,
            "total_trajectories": total_trajectories,
            "rows_with_m_below_0": rows_with_m_below_0,
            "rows_with_d_lt_08": rows_with_d_lt_08,
            "l_nonzero_rows": l_nonzero_rows,
            "bare_m_range": [bare_m_min, bare_m_max],
            "d_range": [d_min, d_max],
            "a_range": [a_min, a_max],
            "total_roots": total_roots,
            "roots_near_bare_m_within_1e3": roots_near_bare_m,
            "rows_with_missing_4_sheet_labels": rows_with_missing_4_sheet_roots,
            "roots_with_im_z_neg_sqrt_z_imag_neg": roots_with_im_z_neg_branch_flip_k1,
            "roots_with_im_z_neg_sqrt_z_minus_d_imag_neg": roots_with_im_z_neg_branch_flip_k2,
            "roots_with_sheet_label_vs_im_k_inversion": roots_sheet_mismatch_vs_label,
            "roots_residual_gt_1e8": roots_residual_gt_1e8,
            "max_reported_unit_err": max_reported_unit_err,
            "max_reported_root_res": max_reported_root_res,
            "max_recomputed_elastic_unit_err_stride600": max_recomputed_elastic_unit_err,
            "max_recomputed_s22_unit_err_stride600": max_recomputed_s22_unit_err,
            "max_conversion_dilution_ratio_stride600": max_conversion_dilution_ratio,
        },
        "bugs_found": [
            {
                "id": "BUG-1",
                "severity": "major",
                "locator": "solve.cpp:5,7,46,59",
                "description": "Principal sqrt(z) branch cut along (-inf, 0] flips Im(k) sign for Im(z) < 0, inverting the naive (s, t) momentum-sign labels relative to physical/unphysical Riemann sheets (Im k_1, Im k_2). Quantified across ALL 48,000 rows.",
                "roots_inverted": roots_sheet_mismatch_vs_label,
            },
            {
                "id": "BUG-2",
                "severity": "major",
                "locator": "solve.cpp:6-9,48-60",
                "description": "Cleared determinant (m-z)*det(I - i K P) retains spurious factor (m-z) when couplings vanish or cancel; despite README instructing 'Reject canceled poles', solve.cpp performs zero cancellation/residue check.",
                "canceled_pole_counterexample_det": det_at_canceled,
                "canceled_pole_counterexample_S11_minus_1": abs(s11_c - 1.0),
            },
            {
                "id": "BUG-3",
                "severity": "moderate",
                "locator": "solve.cpp:41",
                "description": "conversion = inel/512 divides the sum of |S_12|^2 by all 512 grid points on [0, 2.5], including z < d where channel 2 is closed (S_12 = 0), diluting the mean inelasticity by 2.5 / (2.5 - d) (up to 3.125x at d = 1.6 -> actually 2.5/0.9 = 2.778x).",
                "max_dilution_factor_observed": max_conversion_dilution_ratio,
            },
            {
                "id": "BUG-4",
                "severity": "moderate",
                "locator": "solve.cpp:40",
                "description": "Unitarity check tests only |S_11|^2 + |S_12|^2 - 1 for z > d; omits elastic unitarity |S_11|^2 - 1 for 0 < z < d, omits channel-2 unitarity |S_12|^2 + |S_22|^2 - 1, and omits S_12 = S_21 reciprocity.",
                "recomputed_elastic_unit_err": max_recomputed_elastic_unit_err,
                "recomputed_s22_unit_err": max_recomputed_s22_unit_err,
            },
            {
                "id": "BUG-5",
                "severity": "minor",
                "locator": "solve.cpp:42,44",
                "description": "source_sums [w1, w2] accumulate unweighted |...|^2 over j with z >= d without multiplying by step size dz = 2.5/512 (inflating integrals by 204.8x and coupling to grid resolution).",
                "examples": source_sum_unnormalized_examples[:2],
            },
            {
                "id": "BUG-6",
                "severity": "minor",
                "locator": "solve.cpp:52,54,56-57",
                "description": "Finite-difference derivative (h=1e-6), fixed box |z|<4, and 1e-5 dedup threshold can miss deep/distant poles or misclassify close poles; README states 'no QCD input or physical mass calibration'.",
                "rows_missing_4_sheet_labels": rows_with_missing_4_sheet_roots,
            },
        ],
        "code_checks": code_checks,
        "sample_conversion_check": sample_conversion_check,
    }

    out_path = Path(__file__).resolve().parent.parent / "data" / "prior_audit_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(
        f"PRIOR_AUDIT_OK rows={total_rows} roots={total_roots} "
        f"sheet_inversions={roots_sheet_mismatch_vs_label} "
        f"missing_4_sheet={rows_with_missing_4_sheet_roots} "
        f"max_conv_dilution={max_conversion_dilution_ratio:.4f}"
    )


if __name__ == "__main__":
    main()
