r"""
Phase B.1 (Schema-Verified, Zero-Docker Exact Statistical & Line Audit)
1. Loads Locked CASCADE-SQL-Lite and CASCADE-SQL-Semantic-256M natively via ONNX Runtime.
2. Extracts pure regex definitions and `_pred_param_with_engine` from `s45` AST (zero Docker, zero dataset overwrites).
3. Executes real inference across all 1,000 rows of `author_independent_benign_1000.csv` and all 600 rows of `author_stress_pg17_benign_600.csv`, dynamically resolving exact JSON schema keys in `v8_step4_5_blind_multiapp_sqlmap_and_shadow.json` and asserting 100% count parity.
4. Computes exact Paired McNemar tests, two-sided Fisher's Exact tests, exact algebraic McNemar overlap bounds, and Holm-Bonferroni adjusted p-values.
5. Dumps exact target blocks of `manuscript_jisa_full/main.tex`, `supplementary.tex`, and `metrics_jisa_ssot_macros.tex` for Phase B.2 surgical patching.
"""
import ast
import csv
import hashlib
import importlib.util
import json
import sys
import textwrap
from pathlib import Path
import numpy as np
from scipy.stats import binomtest, fisher_exact

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
EVAL_V7 = ROOT / "04_evaluation" / "v7_jisa_overhaul"
RAW = ROOT / "05_results_and_paper" / "raw_logs"
MANU = ROOT / "05_results_and_paper" / "manuscript_jisa_full"

for p_add in (str(ROOT), str(EVAL_V7), str(ROOT / "03_deployment_waf")):
    if p_add not in sys.path:
        sys.path.insert(0, p_add)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank_idx, (k, pv) in enumerate(items):
        corr = min(1.0, pv * (m - rank_idx))
        running_max = max(running_max, corr)
        adj[k] = running_max
    return adj


def paired_mcnemar_errors(err_a: np.ndarray, err_b: np.ndarray) -> dict:
    b = int(np.sum((err_a == 0) & (err_b == 1)))  # A correct, B wrong
    c = int(np.sum((err_a == 1) & (err_b == 0)))  # A wrong, B correct
    both_ok = int(np.sum((err_a == 0) & (err_b == 0)))
    both_err = int(np.sum((err_a == 1) & (err_b == 1)))
    pv = float(binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
    return {
        "n": int(len(err_a)),
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "both_correct": both_ok,
        "both_wrong": both_err,
        "p_exact_two_sided": pv,
    }


def exact_mcnemar_bounds_from_marginals(n_total: int, err_count_a: int, err_count_b: int) -> dict:
    m_min = max(0, err_count_a + err_count_b - n_total)
    m_max = min(err_count_a, err_count_b)
    pvals = []
    for m in range(m_min, m_max + 1):
        b = err_count_b - m
        c = err_count_a - m
        pv = float(binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue) if (b + c) > 0 else 1.0
        pvals.append(pv)
    _, p_fisher = fisher_exact([[err_count_a, n_total - err_count_a], [err_count_b, n_total - err_count_b]], alternative="two-sided")
    return {
        "n": n_total,
        "err_a": err_count_a,
        "err_b": err_count_b,
        "overlap_range": [m_min, m_max],
        "is_point_exact": (m_min == m_max),
        "p_mcnemar_min": min(pvals),
        "p_mcnemar_max_upper_bound": max(pvals),
        "p_fisher_exact_two_sided": float(p_fisher),
    }


def resolve_key(keys, *token_groups) -> str:
    keys_list = list(keys)
    for grp in token_groups:
        for k in keys_list:
            kl = k.lower()
            if all(t.lower() in kl for t in grp):
                return k
    raise KeyError(f"Could not match {token_groups} among keys: {keys_list}")


def extract_detector_counts(d_entry: dict) -> dict:
    """Resolves exact integer FP (out of 1000 & 600) and TP (out of 300) from a detector dict regardless of exact key naming."""
    mk_ext_fpr = resolve_key(d_entry.keys(), ("ext", "fpr"), ("indep", "fpr"), ("1000", "fpr"))
    mk_str_fpr = resolve_key(d_entry.keys(), ("stress", "fpr"), ("pg17", "fpr"), ("600", "fpr"))
    fp_ext = int(round(float(d_entry[mk_ext_fpr]) * 10.0))
    fp_str = int(round(float(d_entry[mk_str_fpr]) * 6.0))

    # Resolve combined 300 recall / TP
    tp_300 = None
    for cand in d_entry.keys():
        cl = cand.lower()
        if "recall" in cl and any(x in cl for x in ("300", "comb", "all", "total", "overall")):
            tp_300 = int(round(float(d_entry[cand]) * 3.0))
            break
    if tp_300 is None:
        mk_sql = resolve_key(d_entry.keys(), ("sqlmap", "recall"), ("260", "recall"))
        mk_crs = resolve_key(d_entry.keys(), ("crs", "recall"), ("942", "recall"), ("40", "recall"))
        tp_300 = int(round(float(d_entry[mk_sql]) * 2.60)) + int(round(float(d_entry[mk_crs]) * 0.40))

    return {
        "fp_ext_1000": fp_ext,
        "fp_stress_600": fp_str,
        "tp_attacks_300": tp_300,
        "fn_attacks_300": 300 - tp_300,
        "resolved_keys": {"ext_fpr": mk_ext_fpr, "stress_fpr": mk_str_fpr},
    }


def main() -> None:
    s45_json = json.loads((RAW / "v8_step4_5_blind_multiapp_sqlmap_and_shadow.json").read_text(encoding="utf-8"))
    dets = s45_json["comprehensive_blind_benchmark"]["detectors"]
    sample_det_keys = list(next(iter(dets.values())).keys())
    print(f"[SCHEMA] Detector names: {list(dets.keys())}", flush=True)
    print(f"[SCHEMA] Sub-metric keys: {sample_det_keys}", flush=True)

    k_lite = resolve_key(dets.keys(), ("locked", "lite"), ("cascade", "lite"))
    k_lsem = resolve_key(dets.keys(), ("locked", "distil"), ("stage1", "distil"))
    k_bsem = resolve_key(dets.keys(), ("semantic", "broad"), ("semantic", "256m"), ("semantic",))
    k_crs1 = resolve_key(dets.keys(), ("crs", "pl1"))
    k_crs2 = resolve_key(dets.keys(), ("crs", "pl2"))
    k_lib = resolve_key(dets.keys(), ("libinj",))
    k_solo = resolve_key(dets.keys(), ("standalone", "distil"), ("solo", "distil"), ("always", "distil"))

    counts = {name: extract_detector_counts(dets[name]) for name in (k_lite, k_lsem, k_bsem, k_crs1, k_crs2, k_lib, k_solo)}

    # Run real ONNX inference on External-1000 & Stress-600
    s45_path = EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py"
    s45_src = s45_path.read_text(encoding="utf-8")
    s45_lines = s45_src.splitlines()
    tree = ast.parse(s45_src, filename=str(s45_path))

    spec = importlib.util.spec_from_file_location("v8_s45_pure", str(s45_path))
    s45_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s45_mod)

    main_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    eval_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "evaluate_comprehensive_blind_benchmark")

    ns = dict(vars(s45_mod))
    for stmt in main_fn.body:
        chunk = textwrap.dedent("\n".join(s45_lines[stmt.lineno - 1 : stmt.end_lineno]))
        if "build_author_independent_external_benign_1000" in chunk or "[Step 4.2]" in chunk:
            break
        exec(chunk, ns)

    eng_lite = ns["eng_lite"]
    eng_sem = ns["eng_sem"]

    forbidden_tokens = ("collect_live_pg17", "docker", "subprocess", "_tmp_v8_", "read_text", "write_text", "open(", "preds[")
    found_pred_fn = False
    for stmt in eval_fn.body:
        if isinstance(stmt, (ast.Assign, ast.FunctionDef)):
            chunk = textwrap.dedent("\n".join(s45_lines[stmt.lineno - 1 : stmt.end_lineno]))
            if any(tok in chunk for tok in forbidden_tokens):
                continue
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "_pred_param_with_engine":
                exec(chunk, ns)
                found_pred_fn = True
                break
            if "re.compile" in chunk or "_rx" in chunk or "_re" in chunk or "CUE" in chunk:
                exec(chunk, ns)

    assert found_pred_fn, "Failed to extract _pred_param_with_engine"
    pred_fn = ns["_pred_param_with_engine"]

    ext_csv = ROOT / "01_datasets" / "blind_v8_public_release" / "author_independent_benign_1000.csv"
    stress_csv = ROOT / "01_datasets" / "blind_v8_public_release" / "author_stress_pg17_benign_600.csv"

    with ext_csv.open("r", encoding="utf-8") as f:
        ext_vals = [r["value"] for r in csv.DictReader(f)]
    with stress_csv.open("r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
        s_col = next((c for c in ("value", "raw_parameter_value", "param_value") if c in s_rows[0]), list(s_rows[0].keys())[-1])
        stress_vals = [r[s_col] for r in s_rows]

    ext_lite = np.array([int(pred_fn(v, eng_lite, broadened_cue=False)) for v in ext_vals], dtype=int)
    ext_lsem = np.array([int(pred_fn(v, eng_sem, broadened_cue=False)) for v in ext_vals], dtype=int)
    ext_bsem = np.array([int(pred_fn(v, eng_sem, broadened_cue=True)) for v in ext_vals], dtype=int)

    str_lite = np.array([int(pred_fn(v, eng_lite, broadened_cue=False)) for v in stress_vals], dtype=int)
    str_bsem = np.array([int(pred_fn(v, eng_sem, broadened_cue=True)) for v in stress_vals], dtype=int)

    # Strict parity assertions against logged counts
    assert int(np.sum(ext_lite)) == counts[k_lite]["fp_ext_1000"], f"Lite ext mismatch: {np.sum(ext_lite)} vs {counts[k_lite]['fp_ext_1000']}"
    assert int(np.sum(ext_lsem)) == counts[k_lsem]["fp_ext_1000"], f"Lsem ext mismatch: {np.sum(ext_lsem)} vs {counts[k_lsem]['fp_ext_1000']}"
    assert int(np.sum(ext_bsem)) == counts[k_bsem]["fp_ext_1000"], f"Bsem ext mismatch: {np.sum(ext_bsem)} vs {counts[k_bsem]['fp_ext_1000']}"
    assert int(np.sum(str_lite)) == counts[k_lite]["fp_stress_600"], f"Lite stress mismatch: {np.sum(str_lite)} vs {counts[k_lite]['fp_stress_600']}"
    assert int(np.sum(str_bsem)) == counts[k_bsem]["fp_stress_600"], f"Bsem stress mismatch: {np.sum(str_bsem)} vs {counts[k_bsem]['fp_stress_600']}"

    tests = {
        "Ext1000_Lite_vs_CRSPL1_ExactMcNemar": exact_mcnemar_bounds_from_marginals(1000, counts[k_lite]["fp_ext_1000"], counts[k_crs1]["fp_ext_1000"]),
        "Ext1000_Lite_vs_CRSPL2_ExactMcNemar": exact_mcnemar_bounds_from_marginals(1000, counts[k_lite]["fp_ext_1000"], counts[k_crs2]["fp_ext_1000"]),
        "Ext1000_Lite_vs_libinjection_ExactMcNemar": exact_mcnemar_bounds_from_marginals(1000, counts[k_lite]["fp_ext_1000"], counts[k_lib]["fp_ext_1000"]),
        "Ext1000_Lite_vs_Semantic_PairedMcNemar": paired_mcnemar_errors(ext_lite, ext_bsem),
        "Ext1000_Semantic_vs_CRSPL1": exact_mcnemar_bounds_from_marginals(1000, counts[k_bsem]["fp_ext_1000"], counts[k_crs1]["fp_ext_1000"]),
        "Ext1000_Semantic_vs_libinjection": exact_mcnemar_bounds_from_marginals(1000, counts[k_bsem]["fp_ext_1000"], counts[k_lib]["fp_ext_1000"]),
        "Stress600_Semantic_vs_StandaloneDistilBERT_ExactMcNemar": exact_mcnemar_bounds_from_marginals(600, counts[k_bsem]["fp_stress_600"], counts[k_solo]["fp_stress_600"]),
        "Stress600_Semantic_vs_CRSPL1_ExactMcNemar": exact_mcnemar_bounds_from_marginals(600, counts[k_bsem]["fp_stress_600"], counts[k_crs1]["fp_stress_600"]),
        "Stress600_Semantic_vs_libinjection_ExactMcNemar": exact_mcnemar_bounds_from_marginals(600, counts[k_bsem]["fp_stress_600"], counts[k_lib]["fp_stress_600"]),
        "Attacks300_Semantic_vs_Lite_Recall": exact_mcnemar_bounds_from_marginals(300, counts[k_bsem]["fn_attacks_300"], counts[k_lite]["fn_attacks_300"]),
        "Attacks300_Semantic_vs_libinjection_Recall": exact_mcnemar_bounds_from_marginals(300, counts[k_bsem]["fn_attacks_300"], counts[k_lib]["fn_attacks_300"]),
    }

    raw_p_for_holm = {
        "Ext1000_Lite_vs_CRSPL1_McNemar": tests["Ext1000_Lite_vs_CRSPL1_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Lite_vs_libinj_McNemar": tests["Ext1000_Lite_vs_libinjection_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Sem_vs_CRSPL1_Fisher": tests["Ext1000_Semantic_vs_CRSPL1"]["p_fisher_exact_two_sided"],
        "Ext1000_Sem_vs_CRSPL1_McNemarUB": tests["Ext1000_Semantic_vs_CRSPL1"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Sem_vs_libinj_Fisher": tests["Ext1000_Semantic_vs_libinjection"]["p_fisher_exact_two_sided"],
        "Ext1000_Sem_vs_libinj_McNemarUB": tests["Ext1000_Semantic_vs_libinjection"]["p_mcnemar_max_upper_bound"],
        "Stress600_Sem_vs_DistilSolo_McNemar": tests["Stress600_Semantic_vs_StandaloneDistilBERT_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Stress600_Sem_vs_CRSPL1_McNemar": tests["Stress600_Semantic_vs_CRSPL1_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Attacks300_Sem_vs_Lite_Fisher": tests["Attacks300_Semantic_vs_Lite_Recall"]["p_fisher_exact_two_sided"],
        "Attacks300_Sem_vs_libinj_Fisher": tests["Attacks300_Semantic_vs_libinjection_Recall"]["p_fisher_exact_two_sided"],
    }
    holm_p = holm_bonferroni(raw_p_for_holm)

    main_lines = (MANU / "main.tex").read_text(encoding="utf-8").splitlines()
    supp_lines = (MANU / "supplementary.tex").read_text(encoding="utf-8").splitlines()
    v8_macros_txt = (MANU / "metrics_jisa_ssot_macros.tex").read_text(encoding="utf-8")

    lim_idx = next((i for i, ln in enumerate(main_lines) if "\\section{Limitations}" in ln), max(0, len(main_lines) - 60))

    report = {
        "status": "PHASE_B1_EXACT_STATISTICAL_TESTS_VERIFIED",
        "on_disk_csv_sha256_preserved": {
            "author_independent_benign_1000_csv": sha256_file(ext_csv),
            "author_stress_pg17_benign_600_csv": sha256_file(stress_csv),
        },
        "verified_detector_counts": counts,
        "exact_tests": tests,
        "holm_bonferroni_adjusted_pvalues": holm_p,
        "v8_macros_full_dump": v8_macros_txt,
        "target_lines_dump": {
            "main_abstract_L56_L64": [f"L{i+1}: {main_lines[i]}" for i in range(55, min(64, len(main_lines)))],
            "main_L238_L243": [f"L{i+1}: {main_lines[i]}" for i in range(237, min(243, len(main_lines)))],
            "main_limitations_to_end": [f"L{i+1}: {main_lines[i]}" for i in range(lim_idx, len(main_lines))],
            "supp_L85_to_end": [f"L{i+1}: {supp_lines[i]}" for i in range(84, len(supp_lines))],
        },
    }
    out_p = RAW / "v8_blind_exact_statistical_tests.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    report["saved_log_sha256"] = sha256_file(out_p)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()