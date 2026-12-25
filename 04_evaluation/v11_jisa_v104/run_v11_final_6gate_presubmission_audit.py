"""
V11-Final-Gate (v1.0.4-jisa): Independent Zero-Bias Pre-Submission Forensic Verifier
for Journal of Information Security and Applications (JISA).
"""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
LOGS = PAPER / "raw_logs"
PKG = ROOT / "FINAL_SEND_TO_JISA_V104"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cp95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def audit_gate1_metrics_and_identities(ssot: dict) -> dict:
    checks = []

    ho = ssot["held_out_9920_non_regression"]
    assert ho["tp"] + ho["fp"] + ho["fn"] + ho["tn"] == 9920 == ho["n"]
    f1_ho = (2.0 * ho["tp"]) / (2.0 * ho["tp"] + ho["fp"] + ho["fn"])
    rec_ho = ho["tp"] / (ho["tp"] + ho["fn"]) * 100.0
    fpr_ho = ho["fp"] / (ho["fp"] + ho["tn"]) * 100.0
    assert abs(f1_ho - ho["f1"]) < 1e-5
    assert abs(rec_ho - ho["recall_pct"]) < 1e-3
    assert abs(fpr_ho - ho["fpr_pct"]) < 1e-3
    checks.append("HeldOut_9920_Exact_Confusion_And_F1_OK")

    sec73 = ssot["section_7_3_c4_confirmation_and_ablation"]
    for name, d in sec73["confirm_1600_detectors"].items():
        assert d["tp"] + d["fn"] == 400, f"{name} TP+FN != 400"
        assert d["fp"] + d["tn"] == 1200, f"{name} FP+TN != 1200"
        f1_calc = round((2.0 * d["tp"]) / (2.0 * d["tp"] + d["fp"] + d["fn"]), 4)
        rec_calc = round(d["tp"] / 400.0 * 100.0, 2)
        fpr_calc = round(d["fp"] / 1200.0 * 100.0, 2)
        assert abs(f1_calc - d["f1"]) <= 1e-4, f"{name} F1 mismatch: {f1_calc} vs {d['f1']}"
        assert rec_calc == d["recall_pct"], f"{name} Recall mismatch"
        assert fpr_calc == d["fpr_pct"], f"{name} FPR mismatch"
        if "by_family" in d:
            sum_n = sum(v["n"] for v in d["by_family"].values())
            sum_fn = sum(v["fn"] for v in d["by_family"].values())
            assert sum_n == 400 and sum_fn == d["fn"], f"{name} per-family sum mismatch"
    checks.append("Confirm_1600_All_Detectors_And_8Family_Sums_OK")

    lofo = sec73["exact_c4_388_8family_and_lofo"]["by_family"]
    assert sum(v["n_family"] for v in lofo.values()) == 400
    assert sum(v["c4_tp"] for v in lofo.values()) == 388
    for fk, fv in lofo.items():
        rem_n = 400 - fv["n_family"]
        rem_tp = 388 - fv["c4_tp"]
        assert rem_n == fv["jackknife_7fam_n"]
        assert round(rem_tp / rem_n * 100.0, 2) == fv["jackknife_7fam_c4_recall_pct"]
        assert fv["c4_cp95_ci"] == cp95(fv["c4_tp"], fv["n_family"])
    checks.append("C4_8Fold_LOFO_Jackknife_Identities_OK")

    pj = ssot["sqljson_5class_security_availability_pareto"]
    for split_key, n_half in [("confirm_460_pareto", 230), ("fresh_confirm_300_pareto", 150)]:
        modes = pj[split_key]["modes"]
        for mk, mv in modes.items():
            assert mv["tp_blocked"] + mv["fn_bypasses"] == n_half
            assert mv["fp_benign"] + mv["tn_benign"] == n_half
            assert round(mv["fn_bypasses"] / n_half * 100.0, 2) == mv["executable_asr_pct"]
            assert round(mv["fp_benign"] / n_half * 100.0, 2) == mv["benign_fpr_pct"]
            assert round(mv["tn_benign"] / n_half * 100.0, 2) == mv["availability_pct"]
            assert round(mv["benign_fpr_pct"] + mv["availability_pct"], 2) == 100.0
            assert mv["asr_cp95_ci"] == cp95(mv["fn_bypasses"], n_half)
            assert mv["fpr_cp95_ci"] == cp95(mv["fp_benign"], n_half)
            assert sum(dv["n_ben"] for dv in mv["by_dialect"].values()) == n_half
            assert sum(dv["fp"] for dv in mv["by_dialect"].values()) == mv["fp_benign"]
            assert sum(pv["n_ben"] for pv in mv["by_predicate_class"].values()) == n_half
            assert sum(pv["fp"] for pv in mv["by_predicate_class"].values()) == mv["fp_benign"]
    checks.append("SQLJSON_Confirm460_And_Fresh300_Pareto_Identities_OK")

    return {"passed_checks": checks, "count": len(checks)}


def audit_gate2_formula_and_lexer_edge_cases() -> dict:
    spec_t2 = importlib.util.spec_from_file_location(
        "v11_t2c", str(ROOT / "04_evaluation" / "v11_jisa_v104" / "run_v11_t2c_exact_reconciled_c4_ablation.py")
    )
    mod_t2 = importlib.util.module_from_spec(spec_t2)
    spec_t2.loader.exec_module(mod_t2)

    spec_t3 = importlib.util.spec_from_file_location(
        "v11_t3", str(ROOT / "04_evaluation" / "v11_jisa_v104" / "run_v11_t3_sqljson_fpr_reduction_pareto.py")
    )
    mod_t3 = importlib.util.module_from_spec(spec_t3)
    spec_t3.loader.exec_module(mod_t3)

    edge_tests = []

    z_res = mod_t2.full_cluster_and_iid_paired_test(
        np.ones(20, dtype=int), np.ones(20, dtype=int), [f"c_{i//5}" for i in range(20)], n_boot=500
    )
    assert z_res["deff"] == 1.0 and z_res["n_eff"] == 20.0 and z_res["unadjusted_iid_mcnemar_exact_p"] == 1.0
    edge_tests.append("Edge1_ZeroVariance_Identical_Predictions_DEFF1_OK")

    ya_neg = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=int)
    yb_neg = np.zeros(8, dtype=int)
    n_res = mod_t2.full_cluster_and_iid_paired_test(ya_neg, yb_neg, ["A", "A", "B", "B", "C", "C", "D", "D"], n_boot=500)
    assert n_res["raw_icc"] < 0.0 and n_res["icc_truncated_nonneg"] == 0.0 and n_res["deff"] == 1.0
    edge_tests.append("Edge2_NegativeRawICC_Truncated_No_Artificial_Neff_Inflation_OK")

    ya_p = np.array([1]*2 + [0]*10 + [1]*28, dtype=int)
    yb_p = np.zeros(40, dtype=int)
    cl_p = ["G1"]*2 + ["G2"]*10 + ["G3"]*28
    p_res = mod_t2.full_cluster_and_iid_paired_test(ya_p, yb_p, cl_p, n_boot=500)
    expected_m_star = (2**2 + 10**2 + 28**2) / 40.0
    assert abs(p_res["raw_icc"] - 1.0) < 1e-4
    assert abs(p_res["m_star_size_weighted"] - expected_m_star) < 1e-2
    assert abs(p_res["deff"] - expected_m_star) < 1e-2
    edge_tests.append("Edge3_UnequalCluster_PerfectICC1_Matches_Analytical_m_star_OK")

    assert mod_t2.clopper_pearson_95(0, 230)[0] == 0.0
    assert mod_t2.clopper_pearson_95(230, 230)[1] == 100.0
    edge_tests.append("Edge4_ClopperPearson_k0_and_kn_Boundaries_No_NaN_OK")

    q_pg_hash = "SELECT id FROM accounts WHERE (settings #>> '{tags,0}') = 'etl' AND sentinel = 1"
    st_hash = mod_t3.analyze_top_level_where_structure(q_pg_hash)
    assert st_hash["has_where"] and not st_hash["has_d0_or"]

    q_dq_trap = "SELECT id FROM accounts WHERE note = $tag$ x ' OR 1=1 UNION SELECT $tag$ AND sentinel = 1"
    st_dq = mod_t3.analyze_top_level_where_structure(q_dq_trap)
    assert st_dq["has_where"] and (not st_dq["has_d0_or"]) and (not st_dq["has_d0_union_or_semi"])

    q_real_or = "SELECT id FROM accounts WHERE sentinel = 1 AND settings @> '{\"a\":\"b\"}'::jsonb OR settings @> '{}'::jsonb"
    st_or = mod_t3.analyze_top_level_where_structure(q_real_or)
    assert st_or["has_d0_or"] and st_or["precedence_widening_and_before_or"]
    edge_tests.append("Edge5_SQLLexer_PG_HashArrow_DollarQuote_And_PrecedenceWidening_OK")

    return {"passed_edge_tests": edge_tests, "count": len(edge_tests)}


def expand_tex_tree(tex_p: Path, base_dir: Path) -> str:
    raw = tex_p.read_text(encoding="utf-8", errors="replace")
    out = []
    for ln in raw.splitlines():
        clean = ln.split("%")[0]
        m_v5 = re.search(r"\\InputVFiveTable\{([^}]+)\}", clean)
        m_in = re.findall(r"\\input\{([^}]+)\}", clean)
        if m_v5:
            fn = m_v5.group(1) if m_v5.group(1).endswith(".tex") else m_v5.group(1) + ".tex"
            cp = PAPER / "tables_latex_v5" / fn
            if cp.is_file():
                out.append(cp.read_text(encoding="utf-8", errors="replace"))
        elif m_in:
            loaded = False
            for cand_rel in m_in:
                fn = cand_rel if cand_rel.endswith(".tex") else cand_rel + ".tex"
                for b in (base_dir, PAPER, ROOT):
                    cp = (b / fn).resolve()
                    if cp.is_file() and "glyphtounicode" not in cp.name:
                        out.append(cp.read_text(encoding="utf-8", errors="replace"))
                        loaded = True
                        break
                if loaded:
                    break
            if not loaded:
                out.append(clean)
        else:
            out.append(clean)
    return "\n".join(out)


def audit_gate3_and_4_figures_tables_and_sync() -> dict:
    main_full = expand_tex_tree(MANU / "main.tex", MANU)
    supp_full = expand_tex_tree(MANU / "supplementary.tex", MANU)

    def verify_figs(expanded_tex: str) -> list[str]:
        raw_imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", expanded_tex)
        raw_imgs += re.findall(r"\{([A-Za-z0-9_./-]+?\.(?:pdf|png|jpg))\}", expanded_tex)
        verified = set()
        missing = []
        for im in sorted(set(raw_imgs)):
            if "#" in im:
                continue
            bn = Path(im).name
            found_p = None
            for cand_d in (MANU, PAPER, PAPER / "figures", PAPER / "figures_v8", PAPER / "figures_pdf_v5", ROOT):
                for cp in (cand_d / im, cand_d / bn):
                    if cp.is_file() and cp.stat().st_size > 512:
                        found_p = cp
                        break
                if found_p:
                    break
            if found_p:
                verified.add(bn)
            else:
                missing.append(im)
        assert not missing, f"Missing figure assets: {missing}"
        return sorted(verified)

    main_figs = verify_figs(main_full)
    supp_figs = verify_figs(supp_full)

    main_labels = set(re.findall(r"\\label\{([^}]+)\}", main_full))
    main_refs = set(re.findall(r"\\ref\{([^}]+)\}", main_full))
    supp_labels = set(re.findall(r"\\label\{([^}]+)\}", supp_full))
    supp_refs = set(re.findall(r"\\ref\{([^}]+)\}", supp_full))

    undef_main = sorted(main_refs - main_labels)
    undef_supp = sorted(supp_refs - supp_labels)
    assert not undef_main, f"Main unresolved \\ref: {undef_main}"
    assert not undef_supp, f"Supp unresolved \\ref: {undef_supp}"

    assert "v1.0.2-jisa" not in main_full and "v1.0.3-jisa" not in main_full
    assert "v1.0.2-jisa" not in supp_full and "v1.0.3-jisa" not in supp_full
    assert "v1.0.4-jisa" in main_full and "v1.0.4-jisa" in supp_full
    assert "all $23$ main tables, $9$ supplementary tables, $13$ main figures, and $5$ supplementary figures" in main_full

    return {
        "main_verified_figure_files_count": len(main_figs),
        "supp_verified_figure_files_count": len(supp_figs),
        "main_labels_count": len(main_labels),
        "supp_labels_count": len(supp_labels),
        "unresolved_refs_main": len(undef_main),
        "unresolved_refs_supp": len(undef_supp),
        "split_brain_version_mismatches": 0,
    }


def audit_gate5_and_6_deliverables_and_git_hygiene() -> dict:
    req_pkg_files = [
        "main.pdf",
        "supplementary.pdf",
        "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
        "ARTIFACT_SHA256_LEDGER.json",
    ]
    pkg_manifest = {}
    for fn in req_pkg_files:
        fp = PKG / fn
        assert fp.is_file() and fp.stat().st_size > 1024, f"Missing deliverable in FINAL_SEND_TO_JISA_V104: {fn}"
        pkg_manifest[fn] = {
            "size_kb": round(fp.stat().st_size / 1024.0, 2),
            "sha256": sha256_file(fp),
        }

    for zn in ("Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip", "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip"):
        with zipfile.ZipFile(PKG / zn, "r") as zf:
            assert zf.testzip() is None
            names = set(zf.namelist())
            assert "main.tex" in names and "v11_v104_ssot_macros.tex" in names

    rv = subprocess.run(
        [sys.executable, "-W", "error", str(ROOT / "verify_jisa_artifacts_sha256.py")],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert rv.returncode == 0, f"Verifier failed: {rv.stdout}\n{rv.stderr}"
    ver_json = json.loads(rv.stdout)

    large_files_gt95mb = []
    for fp in ROOT.rglob("*"):
        if ".git" in fp.parts:
            continue
        if fp.is_file() and fp.stat().st_size > 95 * 1024 * 1024:
            large_files_gt95mb.append({
                "rel_path": fp.relative_to(ROOT).as_posix(),
                "size_mb": round(fp.stat().st_size / (1024.0 * 1024.0), 2),
            })

    return {
        "final_package_dir": "FINAL_SEND_TO_JISA_V104",
        "deliverables": pkg_manifest,
        "official_verifier": ver_json,
        "large_files_gt95mb_for_gitignore_awareness": large_files_gt95mb,
    }


def main() -> None:
    ssot = json.loads((LOGS / "v11_master_ssot_v104.json").read_text(encoding="utf-8"))
    g1 = audit_gate1_metrics_and_identities(ssot)
    g2 = audit_gate2_formula_and_lexer_edge_cases()
    g34 = audit_gate3_and_4_figures_tables_and_sync()
    g56 = audit_gate5_and_6_deliverables_and_git_hygiene()

    summary = {
        "status": "FINAL_PRE_SUBMISSION_ZERO_BIAS_GATE_ALL_6_GATES_PASSED",
        "release_version": "v1.0.4-jisa",
        "gate1_confusion_and_metric_identities": g1,
        "gate2_statistical_and_lexer_edge_cases": g2,
        "gate3_4_figures_tables_and_zero_splitbrain": g34,
        "gate5_6_package_verifier_and_git_hygiene": g56,
    }
    out_p = LOGS / "v11_v104_final_6gate_presubmission_certificate.json"
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
