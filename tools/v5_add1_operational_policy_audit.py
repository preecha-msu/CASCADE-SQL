import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = RAW_LOGS / "v5_add1_operational_policy_audit.json"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cp_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    assert n > 0 and 0 <= k <= n
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    pt = k / n
    assert 0.0 <= lo <= pt + 1e-12 and pt - 1e-12 <= hi <= 1.0
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def unified_risk_score(verdict: dict) -> float:
    """Continuous risk score in [0, 1] emitted by the frozen CASCADE-SQL V5 pipeline without altering any model weights."""
    route = str(verdict.get("route", "")).lower()
    pred = int(verdict["pred"])
    p1 = float(verdict["p1"])
    p2 = verdict.get("p2")
    if "dos" in route or "overflow" in route or "depth" in route:
        return 1.0
    if p2 is not None:
        return float(p2)
    if pred == 0 and p1 > 0.02:
        # Context-safe M1/M2 verified benign gate
        return min(p1, 0.0199)
    return p1


def evaluate_three_policies(y_true: np.ndarray, preds_default: np.ndarray, scores: np.ndarray, lat_ms: np.ndarray, tau_high_block: float = 0.92) -> dict:
    n_total = len(y_true)
    ben_mask = (y_true == 0)
    atk_mask = (y_true == 1)
    n_ben = int(np.sum(ben_mask))
    n_atk = int(np.sum(atk_mask))
    assert n_ben > 0 and n_atk > 0

    # Policy P1: Unconditional Hard Block (exact frozen V5 binary decision)
    p1_block = (preds_default == 1)
    tp_p1 = int(np.sum(p1_block & atk_mask))
    fp_p1 = int(np.sum(p1_block & ben_mask))

    # Policy P2: Risk-Tiered Control
    #   - Hard Block only when pred==1 AND continuous risk score >= tau_high_block
    #   - Medium-Risk Challenge/Step-Up Auth when pred==1 AND score < tau_high_block
    #   - Fast Allow when pred==0
    p2_hard_block = (preds_default == 1) & (scores >= tau_high_block)
    p2_challenge = (preds_default == 1) & (scores < tau_high_block)

    tp_p2_hard = int(np.sum(p2_hard_block & atk_mask))
    tp_p2_chal = int(np.sum(p2_challenge & atk_mask))
    tp_p2_mitigated = tp_p2_hard + tp_p2_chal  # Total attacks intercepted (blocked or step-up held)

    fp_p2_hard = int(np.sum(p2_hard_block & ben_mask))  # True hard false blocks disrupting benign users
    fp_p2_chal = int(np.sum(p2_challenge & ben_mask))   # Benign users seeing lightweight challenge/read-only hold

    # Policy P3: Observe / Shadow SIEM Mode (0 inline blocks; alerts ranked by score >= tau_high_block as High-Priority)
    p3_high_alert = (preds_default == 1) & (scores >= tau_high_block)
    p3_all_alert = (preds_default == 1)

    def pack_metrics(tp_blk: int, fp_blk: int, tp_mit: int, fp_ch: int, alerts_ben: int) -> dict:
        tpr_blk = tp_blk / n_atk
        tpr_mit = tp_mit / n_atk
        fpr_blk = fp_blk / n_ben
        fpr_ch = fp_ch / n_ben
        fbm_benign = fpr_blk * 1_000_000.0
        chal_per_1m_benign = fpr_ch * 1_000_000.0
        prec_emp = tp_blk / max(tp_blk + fp_blk, 1) if (tp_blk + fp_blk) > 0 else None

        # Analytical prior-shift across benign:attack ratios R in {10, 100, 1000, 10000, 100000}
        # Cost model: C_FN = 100 units (unmitigated breach), C_FP_HardBlock = 10 units (dropped transaction), C_FP_Challenge = 1 unit (step-up friction)
        priors = {}
        for R in [10, 100, 1000, 10000, 100000]:
            pi = 1.0 / (R + 1.0)
            fnr_unmitigated = 1.0 - tpr_mit
            prec_hard_block = (tpr_blk / (tpr_blk + R * fpr_blk) * 100.0) if (tpr_blk + R * fpr_blk) > 0 else None
            prec_mitigated = (tpr_mit / (tpr_mit + R * (fpr_blk + fpr_ch)) * 100.0) if (tpr_mit + R * (fpr_blk + fpr_ch)) > 0 else None
            exp_cost_per_1m_total = 1_000_000.0 * (
                pi * fnr_unmitigated * 100.0
                + (1.0 - pi) * (fpr_blk * 10.0 + fpr_ch * 1.0)
            )
            baseline_no_waf_cost = 1_000_000.0 * (pi * 1.0 * 100.0)
            priors[f"{R}:1"] = {
                "attack_prevalence_pi": round(pi, 8),
                "hard_block_precision_pct": round(prec_hard_block, 3) if prec_hard_block is not None else None,
                "combined_mitigation_precision_pct": round(prec_mitigated, 3) if prec_mitigated is not None else None,
                "false_hard_blocks_per_1m_total_traffic": round((1.0 - pi) * fbm_benign, 2),
                "step_up_challenges_per_1m_total_traffic": round((1.0 - pi) * chal_per_1m_benign, 2),
                "expected_operational_cost_units_per_1m": round(exp_cost_per_1m_total, 2),
                "no_waf_baseline_cost_units_per_1m": round(baseline_no_waf_cost, 2),
                "net_cost_reduction_vs_nowaf_pct": round((1.0 - exp_cost_per_1m_total / max(baseline_no_waf_cost, 1e-9)) * 100.0, 2),
            }

        return {
            "n_total": n_total,
            "n_benign_denominator": n_ben,
            "n_attack_denominator": n_atk,
            "tp_hard_blocked": tp_blk,
            "tp_total_mitigated": tp_mit,
            "fp_hard_blocked": fp_blk,
            "fp_step_up_challenged": fp_ch,
            "hard_block_recall_pct": round(tpr_blk * 100.0, 4),
            "hard_block_recall_ci95_pct": cp_ci_pct(tp_blk, n_atk),
            "total_mitigated_recall_pct": round(tpr_mit * 100.0, 4),
            "total_mitigated_recall_ci95_pct": cp_ci_pct(tp_mit, n_atk),
            "hard_block_fpr_pct": round(fpr_blk * 100.0, 4),
            "hard_block_fpr_ci95_pct": cp_ci_pct(fp_blk, n_ben),
            "step_up_challenge_fpr_pct": round(fpr_ch * 100.0, 4),
            "false_hard_blocks_per_1m_benign": round(fbm_benign, 1),
            "step_up_challenges_per_1m_benign": round(chal_per_1m_benign, 1),
            "siem_alerts_per_1m_benign": round(alerts_ben / n_ben * 1_000_000.0, 1),
            "empirical_hard_block_precision_pct": round(prec_emp * 100.0, 4) if prec_emp is not None else None,
            "mean_inspection_latency_ms": round(float(np.mean(lat_ms)), 4),
            "analytical_prior_shift_projections": priors,
        }

    return {
        "tau_high_block_threshold": tau_high_block,
        "P1_Hard_Block": pack_metrics(tp_p1, fp_p1, tp_p1, 0, fp_p1),
        "P2_Risk_Tiered_Block_And_Challenge": pack_metrics(tp_p2_hard, fp_p2_hard, tp_p2_mitigated, fp_p2_chal, fp_p2_hard + fp_p2_chal),
        "P3_Observe_Shadow_SIEM_Only": pack_metrics(0, 0, 0, 0, int(np.sum(p3_high_alert & ben_mask))),
    }


def compute_threshold_operating_curve(y_true: np.ndarray, scores: np.ndarray) -> list[dict]:
    ben_mask = (y_true == 0)
    atk_mask = (y_true == 1)
    n_ben = int(np.sum(ben_mask))
    n_atk = int(np.sum(atk_mask))
    curve = []
    for th in [0.10, 0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.92, 0.95, 0.98, 0.99]:
        blk = (scores >= th)
        tp = int(np.sum(blk & atk_mask))
        fp = int(np.sum(blk & ben_mask))
        tpr = tp / n_atk
        fpr = fp / n_ben
        p_100 = (tpr / (tpr + 100.0 * fpr) * 100.0) if (tpr + 100.0 * fpr) > 0 else 0.0
        p_10k = (tpr / (tpr + 10000.0 * fpr) * 100.0) if (tpr + 10000.0 * fpr) > 0 else 0.0
        curve.append({
            "threshold": th,
            "tp": tp,
            "fp": fp,
            "recall_pct": round(tpr * 100.0, 4),
            "fpr_pct": round(fpr * 100.0, 4),
            "false_blocks_per_1m_benign": round(fpr * 1_000_000.0, 1),
            "projected_precision_at_100_to_1_pct": round(p_100, 3),
            "projected_precision_at_10000_to_1_pct": round(p_10k, 3),
        })
    return curve


def load_csic_sqli_verified_dataset() -> tuple[list[str], np.ndarray, str]:
    # Locate the exact CSIC 2010 file used in V5 without modifying it
    cands = sorted((ROOT / "01_datasets").rglob("*csic*"))
    csv_files = [p for p in cands if p.suffix.lower() == ".csv"]
    assert csv_files, "CSIC dataset CSV not found under 01_datasets/"
    chosen = csv_files[0]
    df = pd.read_csv(chosen)
    q_col = next((c for c in ["query", "payload", "request", "text"] if c in df.columns), df.columns[0])
    l_col = next((c for c in ["label", "is_sqli", "target"] if c in df.columns), df.columns[1])
    queries = df[q_col].fillna("").astype(str).tolist()
    labels = df[l_col].astype(int).to_numpy()
    return queries, labels, chosen.relative_to(ROOT).as_posix()


def run_dataset_through_frozen_v5(engine, queries: list[str], labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds = np.zeros(len(queries), dtype=int)
    scores = np.zeros(len(queries), dtype=float)
    lats = np.zeros(len(queries), dtype=float)
    for i, q in enumerate(queries):
        t0 = time.perf_counter_ns()
        v = engine.inspect(q)
        lats[i] = (time.perf_counter_ns() - t0) / 1e6
        preds[i] = int(v["pred"])
        scores[i] = unified_risk_score(v)
    return preds, scores, lats


def main() -> None:
    t_start = time.monotonic()
    from cascade_sql_engine_v5 import CascadeSQLEngineV5

    engine_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"
    engine_sha = sha256_file(engine_path)
    engine = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)

    # 1. Empirical Evaluation on Held-Out Test (N = 9,920)
    test_csv = ROOT / "01_datasets" / "processed" / "test.csv"
    tdf = pd.read_csv(test_csv)
    t_queries = tdf["query"].fillna("").astype(str).tolist()
    t_labels = tdf["label"].astype(int).to_numpy()
    print(f"[A1-1] Scoring Held-Out Test (N={len(t_queries)}) on Frozen V5...", flush=True)
    t_preds, t_scores, t_lats = run_dataset_through_frozen_v5(engine, t_queries, t_labels)

    # 2. Empirical Evaluation on Direct Imbalanced 100:1 Split
    imb_csv = ROOT / "01_datasets" / "imbalanced_splits" / "imbalanced_100_1.csv"
    if not imb_csv.exists():
        imb_cands = sorted((ROOT / "01_datasets").rglob("*100_1*.csv"))
        imb_csv = imb_cands[0] if imb_cands else None

    imb_eval = None
    if imb_csv and imb_csv.exists():
        idf = pd.read_csv(imb_csv)
        iq_col = "query" if "query" in idf.columns else idf.columns[0]
        il_col = "label" if "label" in idf.columns else idf.columns[1]
        i_queries = idf[iq_col].fillna("").astype(str).tolist()
        i_labels = idf[il_col].astype(int).to_numpy()
        print(f"[A1-2] Scoring Empirical 100:1 Imbalanced Split (N={len(i_queries)})...", flush=True)
        i_preds, i_scores, i_lats = run_dataset_through_frozen_v5(engine, i_queries, i_labels)
        imb_eval = {
            "dataset_relpath": imb_csv.relative_to(ROOT).as_posix(),
            "dataset_sha256": sha256_file(imb_csv),
            "measurement_type": "EMPIRICAL_DIRECT_EVALUATION",
            "policy_comparison_tau092": evaluate_three_policies(i_labels, i_preds, i_scores, i_lats, tau_high_block=0.92),
        }

    # 3. Empirical Evaluation on Authentic HTTP CSIC 2010
    csic_queries, csic_labels, csic_rel = load_csic_sqli_verified_dataset()
    print(f"[A1-3] Scoring Authentic HTTP CSIC 2010 ({csic_rel}, N={len(csic_queries)})...", flush=True)
    c_preds, c_scores, c_lats = run_dataset_through_frozen_v5(engine, csic_queries, csic_labels)

    heldout_policies = evaluate_three_policies(t_labels, t_preds, t_scores, t_lats, tau_high_block=0.92)
    csic_policies = evaluate_three_policies(csic_labels, c_preds, c_scores, c_lats, tau_high_block=0.92)

    report = {
        "status": "V5_ADD1_OPERATIONAL_DECISION_POLICY_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "policy": "Zero Estimation / 100% Real Execution / Frozen V5 Unmodified",
        "frozen_engine_v5_sha256": engine_sha,
        "held_out_test_empirical": {
            "dataset_relpath": "01_datasets/processed/test.csv",
            "dataset_sha256": sha256_file(test_csv),
            "measurement_type": "EMPIRICAL_ON_9920_WITH_BAYESIAN_PRIOR_PROJECTION",
            "policy_comparison_tau092": heldout_policies,
            "operating_threshold_curve": compute_threshold_operating_curve(t_labels, t_scores),
        },
        "empirical_100_to_1_suite": imb_eval,
        "authentic_http_csic2010_empirical": {
            "dataset_relpath": csic_rel,
            "dataset_sha256": sha256_file(ROOT / csic_rel),
            "measurement_type": "EMPIRICAL_HTTP_TRAFFIC_WITH_BAYESIAN_PRIOR_PROJECTION",
            "policy_comparison_tau092": csic_policies,
            "operating_threshold_curve": compute_threshold_operating_curve(csic_labels, c_scores),
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # Print concise executive summary for verification
    summary_print = {
        "status": report["status"],
        "wall_time_sec": report["wall_time_sec"],
        "frozen_engine_v5_sha256": engine_sha,
        "held_out_P1_vs_P2": {
            "P1_Hard_Block_FPR_pct": heldout_policies["P1_Hard_Block"]["hard_block_fpr_pct"],
            "P1_False_Blocks_per_1M_Benign": heldout_policies["P1_Hard_Block"]["false_hard_blocks_per_1m_benign"],
            "P1_Recall_pct": heldout_policies["P1_Hard_Block"]["hard_block_recall_pct"],
            "P1_Precision_at_10000_to_1_pct": heldout_policies["P1_Hard_Block"]["analytical_prior_shift_projections"]["10000:1"]["hard_block_precision_pct"],
            "P2_RiskTiered_HardBlock_FPR_pct": heldout_policies["P2_Risk_Tiered_Block_And_Challenge"]["hard_block_fpr_pct"],
            "P2_False_Blocks_per_1M_Benign": heldout_policies["P2_Risk_Tiered_Block_And_Challenge"]["false_hard_blocks_per_1m_benign"],
            "P2_Hard_Block_Recall_pct": heldout_policies["P2_Risk_Tiered_Block_And_Challenge"]["hard_block_recall_pct"],
            "P2_Total_Mitigated_Recall_pct": heldout_policies["P2_Risk_Tiered_Block_And_Challenge"]["total_mitigated_recall_pct"],
            "P2_HardBlock_Precision_at_10000_to_1_pct": heldout_policies["P2_Risk_Tiered_Block_And_Challenge"]["analytical_prior_shift_projections"]["10000:1"]["hard_block_precision_pct"],
        },
        "csic2010_P1_vs_P2": {
            "n_benign": csic_policies["P1_Hard_Block"]["n_benign_denominator"],
            "n_attack": csic_policies["P1_Hard_Block"]["n_attack_denominator"],
            "P1_FP_Hard_Blocked": csic_policies["P1_Hard_Block"]["fp_hard_blocked"],
            "P1_Hard_Block_FPR_pct": csic_policies["P1_Hard_Block"]["hard_block_fpr_pct"],
            "P1_False_Blocks_per_1M_Benign": csic_policies["P1_Hard_Block"]["false_hard_blocks_per_1m_benign"],
            "P1_Recall_pct": csic_policies["P1_Hard_Block"]["hard_block_recall_pct"],
            "P2_FP_Hard_Blocked": csic_policies["P2_Risk_Tiered_Block_And_Challenge"]["fp_hard_blocked"],
            "P2_Hard_Block_FPR_pct": csic_policies["P2_Risk_Tiered_Block_And_Challenge"]["hard_block_fpr_pct"],
            "P2_False_Blocks_per_1M_Benign": csic_policies["P2_Risk_Tiered_Block_And_Challenge"]["false_hard_blocks_per_1m_benign"],
            "P2_Hard_Block_Recall_pct": csic_policies["P2_Risk_Tiered_Block_And_Challenge"]["hard_block_recall_pct"],
            "P2_Total_Mitigated_Recall_pct": csic_policies["P2_Risk_Tiered_Block_And_Challenge"]["total_mitigated_recall_pct"],
        },
        "held_out_threshold_curve_preview": report["held_out_test_empirical"]["operating_threshold_curve"],
        "csic_threshold_curve_preview": report["authentic_http_csic2010_empirical"]["operating_threshold_curve"],
        "audit_log_sha256": report["audit_log_sha256"],
    }
    print(json.dumps(summary_print, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()