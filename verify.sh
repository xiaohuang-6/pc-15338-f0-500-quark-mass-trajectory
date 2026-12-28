#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python (which silently strips assert checks!)
if [ -n "${PYTHONOPTIMIZE:-}" ] && [ "${PYTHONOPTIMIZE}" != "0" ]; then
  echo "REFUSED: PYTHONOPTIMIZE must be unset or 0 (assertions required)" >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

echo "=== PC-015338 Certified Verification Replay ==="

# 0. Verify python3 -O refusal inside verification guard (if not __debug__, NEVER assert!)
if python3 -O -B -c 'if not __debug__: raise SystemExit("REFUSED: python3 -O disables assertions")' 2>/dev/null; then
  echo "ERROR: python3 -O was not refused!" >&2
  exit 1
fi
echo "PY_O_REFUSED=True"

# 1. Verify required files and zero .pyc / forbidden caches / third-party PDFs or tarballs
for req in README.md LICENSE proof.md log.md verify.sh \
           src/sympy_pipi_theorems.py src/arb_sigma_trajectory.py \
           src/pipi_sigma_crosscheck.cpp src/audit_prior_hpc.py \
           src/tamper_tests.py src/build_manifest.py \
           data/sympy_theorems.json data/arb_trajectory.json \
           data/cpp17_crosscheck.json data/prior_audit_summary.json \
           data/manifest.json trace/events.jsonl trace/manifest.json; do
  test -f "$req" || { echo "MISSING: $req"; exit 1; }
done

PYC_COUNT=$(find . -name '*.pyc' -o -name '__pycache__' | wc -l | tr -d ' ')
echo "PYC_COUNT=$PYC_COUNT"
test "$PYC_COUNT" -eq 0

FORBIDDEN_COUNT=$(find . -type f \( -name '*.pdf' -o -name '*.tar.gz' -o -name '*.tgz' -o -name '*.tex' \) | wc -l | tr -d ' ')
echo "FORBIDDEN_THIRD_PARTY_FILES=$FORBIDDEN_COUNT"
test "$FORBIDDEN_COUNT" -eq 0

# 2. Verify SHA-256 manifest + trace manifest integrity
python3 -B - <<'PY'
if not __debug__: raise SystemExit("REFUSED: python3 -O disables assertions")
import hashlib, json
from pathlib import Path

root = Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text())
checked = 0
for rel, meta in sorted(manifest["files"].items()):
    p = root / rel
    assert p.is_file(), f"Missing manifest file: {rel}"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert h == meta["sha256"], f"SHA256 mismatch on {rel}: {h} != {meta['sha256']}"
    checked += 1
tm = json.loads((root / "trace" / "manifest.json").read_text())
th = hashlib.sha256((root / "trace" / "events.jsonl").read_bytes()).hexdigest()
assert th == tm["sources"][0]["sha256"], f"trace/manifest.json sha256 mismatch: {th}"
print(f"MANIFEST_OK={checked}/{len(manifest['files'])}")
PY

# 3. Replay exact SymPy Theorems 1-4 (live recomputation, compare against stored JSON!)
python3 -B - <<'PY'
if not __debug__: raise SystemExit("REFUSED: python3 -O disables assertions")
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
import sympy_pipi_theorems as mod

t1 = mod.theorem1_chpt_and_miam()
t2 = mod.theorem2_extended_roy_and_bnr()
t3 = mod.theorem3_bifurcation_and_weinberg()
t4 = mod.theorem4_harmonic_measure_info()
stored = json.loads(Path("data/sympy_theorems.json").read_text())
live = {}
for lbl, m in [("T1", t1), ("T2", t2), ("T3", t3), ("T4", t4)]:
    for k, v in m["checks"].items():
        live[f"{lbl}_{k}"] = bool(v)
assert live == stored["checked_by_calculation"], "SymPy checks drifted vs stored JSON!"
assert all(live.values()), f"Failed SymPy checks: {[k for k, v in live.items() if not v]}"
print(f"SYMPY_REPLAY_OK={sum(live.values())}/{len(live)}")
PY

# 4. Replay key 65-digit Arb certifications & cross-check against ISO C++17 binary (compiled in tmpdir!)
TMPDIR_BIN="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BIN"' EXIT
g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror -o "$TMPDIR_BIN/pipi_sigma_crosscheck" src/pipi_sigma_crosscheck.cpp -lm
echo "CPP17_WERROR_BUILD_OK=True"
"$TMPDIR_BIN/pipi_sigma_crosscheck" "$TMPDIR_BIN/cpp17_out.json" > /dev/null

python3 -B - "$TMPDIR_BIN/cpp17_out.json" <<'PY'
if not __debug__: raise SystemExit("REFUSED: python3 -O disables assertions")
import json, sys
from pathlib import Path
sys.path.insert(0, "src")
import arb_sigma_trajectory as ast_mod

cpp_live = json.loads(Path(sys.argv[1]).read_text())
cpp_stored = json.loads(Path("data/cpp17_crosscheck.json").read_text())
arb_stored = json.loads(Path("data/arb_trajectory.json").read_text())

# Live C++17 vs stored C++17
assert cpp_live == cpp_stored, "Live C++17 output differs from stored data/cpp17_crosscheck.json!"

# Cross-check Arb vs C++17 across ALL 6 LEC sets (physical sigma pole, m_coll, m_bind, F_chiral)
max_diff_MeV = 0.0
for name in ("HPR08_NLO", "PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD", "CGL01_BE14_NNLO"):
    a_t = arb_stored["trajectories"][name]
    c_t = cpp_live["sets"][name]
    max_diff_MeV = max(max_diff_MeV, abs(a_t["F_chiral_MeV"] - c_t["F_chiral_MeV"]))
    a_bm = a_t["benchmarks"]["139.57"]
    max_diff_MeV = max(max_diff_MeV, abs(a_bm["Re_MeV"] - c_t["sigma_Re_MeV"]))
    max_diff_MeV = max(max_diff_MeV, abs(a_bm["Im_MeV"] - c_t["sigma_Im_MeV"]))
    if a_t["m_pi_coll"] and c_t["m_coll_MeV"] > 0:
        max_diff_MeV = max(max_diff_MeV, abs(a_t["m_pi_coll"]["mpi_coll_mid_MeV"] - c_t["m_coll_MeV"]))
    if a_t["m_pi_bind"] and c_t["m_bind_MeV"] > 0:
        max_diff_MeV = max(max_diff_MeV, abs(a_t["m_pi_bind"]["mpi_bind_mid_MeV"] - c_t["m_bind_MeV"]))
assert max_diff_MeV < 1e-4, f"Arb vs C++17 diff too large: {max_diff_MeV} MeV"

# Live Arb replay of extended-Roy 391 MeV BNR cancellations & LHC sign check
roy_live = ast_mod.verify_extended_roy_391()
assert roy_live["bnr_all_lt_1e30"], f"BNR failed: {roy_live['bnr_5_moments_abs_residuals']}"
assert roy_live["lhc_limit_scan"][-1]["k00"] > 8.0, "Expected logarithmic k00 -> +inf at LHC!"
assert roy_live["lhc_limit_scan"][-1]["S00_from_k00_only"] < -60.0, "Expected S00 -> -inf at LHC!"
ks = [row["k00"] for row in roy_live["lhc_limit_scan"]]
assert all(ks[i] < ks[i + 1] for i in range(len(ks) - 1)), f"k00 not strictly growing near LHC: {ks}"

# Live Arb replay of harmonic-measure bounds (exact doubly-cut slit-plane map!)
hm_live = ast_mod.harmonic_measure_bounds()
for r1, r2 in zip(hm_live["rows"], arb_stored["harmonic_measure_bounds"]["rows"]):
    assert 0.0 < r1["omega_data_slit"] < 1.0 and 0.0 < r1["omega_disp_slit"] < 1.0
    assert abs(r1["omega_data_slit"] + r1["omega_lhc_slit"] + r1["omega_high_slit"] - 1.0) < 1e-12
    assert abs(r1["omega_data_slit"] - r2["omega_data_slit"]) < 1e-12
    assert abs(r1["omega_disp_slit"] - r2["omega_disp_slit"]) < 1e-12
assert abs(hm_live["rows"][1]["omega_data_slit"] - cpp_live["hm_239"]["omega_data_slit"]) < 1e-10
assert abs(hm_live["rows"][1]["omega_disp_slit"] - cpp_live["hm_239"]["omega_disp_slit"]) < 1e-10

# Verify all stored Arb checks passed (incl. Rev-1 rigorous AD/Bernstein/2D-Krawczyk/exact-s=4 certs)
assert arb_stored["all_checks_passed"], f"Stored Arb checks failed: {arb_stored['checks']}"
assert arb_stored["checks"]["s4_exact_limit_below_and_above_lt_1e18"]
assert arb_stored["checks"]["s2_basis_matches_direct_pw_lt_1e50"]
n_pole_cert = 0
n_coll_cert = 0
n_bind_cert = 0
for name in ("HPR08_NLO", "PR10_FitA", "PR10_FitB", "PR10_FitC", "PR10_FitD", "CGL01_BE14_NNLO"):
    t = arb_stored["trajectories"][name]
    mc = t["m_pi_coll"]
    assert mc["krawczyk_2d_certified"] and mc["weighted_contraction"] < 1.0
    assert mc["double_zero_nondegenerate"] and mc["g_ss_sign"] * mc["g_m_sign"] == -1
    assert mc["final_K_rad_sd"] < mc["uniqueness_box_rs_sd"]
    n_coll_cert += 1
    mb = t["m_pi_bind"]
    assert mb["krawczyk_1d_certified"] and mb["contraction_factor"] < 1.0
    assert mb["transversal_dD_dm_nonzero"] and mb["sA_lt_4_and_t2_pos"] and mb["bound_state_verified_at_plus_0p5MeV"]
    assert mb["final_K_rad_MeV"] < mb["uniqueness_box_rm_MeV"]
    n_bind_cert += 1
    for b in t["benchmarks"].values():
        if "krawczyk_certified" in b:
            assert b["krawczyk_certified"] and b["contraction_factor"] < 1.0
            assert b["final_K_rad_sd"] < b["uniqueness_box_rad_sd"]
            n_pole_cert += 1
assert n_pole_cert == 23 and n_coll_cert == 6 and n_bind_cert == 6

# Verify harmonic-measure metadata & Blaschke accounting for interior Sheet-I poles
hm_meta = arb_stored["harmonic_measure_bounds"]
assert "cut_error_bounds" in hm_meta and "statement_scope" in hm_meta
bs_flags = {r["label"]: r["interior_sheetI_pole_present"] for r in hm_meta["rows"]}
assert bs_flags["hadspec_330_bs"] and bs_flags["hadspec_391_bs"]
assert not bs_flags["phys_139.57"] and not bs_flags["hadspec_239"]
for r in hm_meta["rows"]:
    if r["interior_sheetI_pole_present"]:
        assert 0.0 < r["blaschke_modulus_at_sp"] < 1.0

# C++17 48-pt GL near the integrable log cusp at c = 1 - r = 0.058 achieves ~8e-6 (Arb closed-form achieves < 2e-63!)
assert max(cpp_live["bnr_391_abs"].values()) < 1e-5
print(f"ARB_CPP17_CROSSCHECK_OK sets=6 max_diff_MeV={max_diff_MeV:.3e} bnr_cpp17_max={max(cpp_live['bnr_391_abs'].values()):.3e} bnr_arb_lt_1e30=True poles_cert={n_pole_cert}/23 coll_cert={n_coll_cert}/6 bind_cert={n_bind_cert}/6")
PY

# 5. Tamper tests (27/27 real math/physics + manifest/trace + Rev-1 cert rejections)
python3 -B src/tamper_tests.py

# 6. Privacy / leak scan + Markdown math-delimiter balance check
python3 -B - <<'PY'
if not __debug__: raise SystemExit("REFUSED: python3 -O disables assertions")
import re
from pathlib import Path

leak_patterns = [
    r"/pscratch/sd/x/xhuang6",
    r"/global/homes/x/xhuang6",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"\bAIza[0-9A-Za-z_-]{20,}",
    r"\bglpat-[A-Za-z0-9_-]{20,}",
    r"\bsk-[A-Za-z0-9]{20,}",
    r"m5446",
    r"\blogin0[0-9]\b",
    r"\bnid[0-9]{6}\b",
    r"xhuang6@",
    r"@duke\.edu",
]
rx = re.compile("|".join(leak_patterns))
hits = 0
for p in sorted(Path(".").rglob("*")):
    if not p.is_file() or ".git" in p.parts:
        continue
    if p.suffix in (".py", ".cpp", ".md", ".sh", ".json", ".jsonl", ".txt", "") or p.name in ("LICENSE", "README.md"):
        txt = p.read_text(errors="ignore")
        for m in rx.finditer(txt):
            # Ignore own regex definition inside verify.sh
            if p.name == "verify.sh":
                continue
            print(f"LEAK_HIT {p}: {m.group(0)[:24]}")
            hits += 1
print(f"LEAK_HITS={hits}")
assert hits == 0, f"Found {hits} leak hits!"

# Check balanced $$ and top-level $ outside fenced code blocks in all .md files
for md in sorted(Path(".").glob("*.md")):
    txt = md.read_text()
    # Strip fenced code blocks and inline backtick code spans
    txt = re.sub(r"```.*?```", "", txt, flags=re.S)
    txt = re.sub(r"`[^`\n]*`", "", txt)
    dd_count = txt.count("$$")
    assert dd_count % 2 == 0, f"Unbalanced $$ in {md}: {dd_count}"
    txt_no_dd = txt.replace("$$", "")
    d_count = len(re.findall(r"(?<!\\)\$", txt_no_dd))
    assert d_count % 2 == 0, f"Unbalanced $ in {md}: {d_count}"
print("MARKDOWN_MATH_BALANCED=True")
PY

PYC_COUNT_AFTER=$(find . -name '*.pyc' -o -name '__pycache__' | wc -l | tr -d ' ')
echo "PYC_COUNT_AFTER=$PYC_COUNT_AFTER"
test "$PYC_COUNT_AFTER" -eq 0

echo "ALL_CHECKS_PASSED"
