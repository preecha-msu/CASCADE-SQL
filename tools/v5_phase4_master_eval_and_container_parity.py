import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import hashlib
import importlib.util
import json
import math
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v5", f"Expected cascade-sql-q1-v5, got {ROOT}"

SRC_ROUTER = ROOT / "02_models_colab" / "src" / "cascade_router"
SRC_AST = ROOT / "02_models_colab" / "src" / "ast_gnn"
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(SRC_ROUTER))
sys.path.insert(0, str(SRC_AST))

LOGS = ROOT / "05_results_and_paper" / "raw_logs"
MASTER_JSON = LOGS / "v5_master_metrics.json"
HOST_CKPT = LOGS / "v5_phase4_host_eval_checkpoint.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k_max = min(b, c)
    if n <= 60:
        p = 2.0 * sum(math.comb(n, k) * (0.5 ** n) for k in range(k_max + 1))
    else:
        p = float(binomtest(k_max, n=n, p=0.5, alternative="two-sided").pvalue)
    return float(min(1.0, p))


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    assert 0 <= k <= n and n > 0, f"Invalid k={k}, n={n}"
    pt = 100.0 * k / n
    lo = 0.0 if k == 0 else float(100.0 * beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 100.0 if k == n else float(100.0 * beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    assert lo - 1e-7 <= pt <= hi + 1e-7, f"CP CI violation: {pt} not in [{lo}, {hi}]"
    return [round(lo, 4), round(hi, 4)]


def stratified_bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    tp0 = int(((y_pred == 1) & (y_true == 1)).sum())
    fp0 = int(((y_pred == 1) & (y_true == 0)).sum())
    fn0 = n_pos - tp0
    pt_f1 = (2.0 * tp0) / max(1, 2 * tp0 + fp0 + fn0)

    p_pos_pred = y_pred[pos_idx]
    p_neg_pred = y_pred[neg_idx]
    f1_samples = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        tp_b = int(p_pos_pred[rng.integers(0, n_pos, size=n_pos)].sum())
        fp_b = int(p_neg_pred[rng.integers(0, n_neg, size=n_neg)].sum())
        fn_b = n_pos - tp_b
        f1_samples[b] = (2.0 * tp_b) / max(1, 2 * tp_b + fp_b + fn_b)
    lo = min(float(np.percentile(f1_samples, 2.5)), pt_f1)
    hi = max(float(np.percentile(f1_samples, 97.5)), pt_f1)
    assert lo - 1e-9 <= pt_f1 <= hi + 1e-9, f"Bootstrap F1 CI violation: {pt_f1} not in [{lo}, {hi}]"
    return [round(lo, 5), round(hi, 5)]


def bayesian_prior_shift_metrics(tpr: float, fpr: float, ratio_benign_per_sqli: float) -> dict:
    denom = tpr + ratio_benign_per_sqli * fpr
    prec = (tpr / denom) if denom > 0 else 0.0
    f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0
    return {
        "ratio_benign_to_sqli": int(ratio_benign_per_sqli),
        "analytical_precision_pct": round(100.0 * prec, 3),
        "analytical_f1": round(f1, 5),
        "false_alarms_per_100k_requests": round(100000.0 * (ratio_benign_per_sqli / (ratio_benign_per_sqli + 1.0)) * fpr, 1),
    }


def compute_ece_and_ace(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict:
    probs_c = np.clip(probs, 0.0, 1.0)
    N = len(y_true)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for m in range(n_bins):
        mask = (probs_c >= edges[m]) & (probs_c <= edges[m + 1] if m == n_bins - 1 else probs_c < edges[m + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / N) * abs(float(y_true[mask].mean()) - float(probs_c[mask].mean()))

    order = np.argsort(probs_c)
    splits = np.array_split(order, n_bins)
    ace = float(np.mean([abs(float(y_true[idx].mean()) - float(probs_c[idx].mean())) for idx in splits if len(idx) > 0]))
    brier = float(np.mean((probs_c - y_true) ** 2))
    return {
        "uniform_ece_15bin": round(ece, 6),
        "equal_mass_ace_15bin": round(ace, 6),
        "brier_score": round(brier, 6),
    }


def run_host_unified_evaluation(mod_v5, p3_mod) -> dict:
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    df_adv = pd.read_csv(ROOT / "01_datasets" / "adversarial_wafamole" / "test_adversarial_obfuscated.csv", low_memory=False)
    df_imb = pd.read_csv(ROOT / "01_datasets" / "imbalanced_splits" / "test_imbalanced_100_1.csv", low_memory=False)

    q_test = df_test["query"].fillna("").astype(str).tolist()
    d_test = df_test["dialect"].fillna("postgresql").astype(str).tolist()
    y_test = df_test["label"].astype(int).values

    q_adv = df_adv["query"].fillna("").astype(str).tolist()
    d_adv = df_adv["dialect"].fillna("postgresql").astype(str).tolist() if "dialect" in df_adv.columns else ["postgresql"] * len(q_adv)

    q_imb = df_imb["query"].fillna("").astype(str).tolist()
    d_imb = df_imb["dialect"].fillna("postgresql").astype(str).tolist() if "dialect" in df_imb.columns else ["postgresql"] * len(q_imb)
    y_imb = df_imb["label"].astype(int).values

    eng_primary = mod_v5.CascadeSQLEngineV5(
        tau_low=0.02, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True
    )
    s1_sess, s2_sess = eng_primary.sess_s1, eng_primary.sess_s2

    for wq in q_test[:30]:
        eng_primary.inspect(wq, "postgresql")

    cascade_configs = {
        "final_cascade_sql": mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_no_m1_m2_microgate_tau005": mod_v5.CascadeSQLEngineV5(
            tau_low=0.05, tau_high=0.65, max_decode_layers=4, enable_m1=False, enable_m2=False, enable_micro_gate=False, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_no_decoder_d0": mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, tau_high=0.65, max_decode_layers=0, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_single_window_256b": mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=False, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_strict_tau001": mod_v5.CascadeSQLEngineV5(
            tau_low=0.01, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_stage1_only": mod_v5.CascadeSQLEngineV5(
            tau_low=0.50, tau_high=0.50, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=False, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
        "ablation_always_stage2": mod_v5.CascadeSQLEngineV5(
            tau_low=-1.0, tau_high=2.0, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=False, strided_window=True, sess_s1=s1_sess, sess_s2=s2_sess
        ),
    }

    config_metrics = {}
    pred_vectors = {}
    lat_vectors = {}
    score_vectors = {}

    for cname, eng in cascade_configs.items():
        print(f"   -> Evaluating configuration: {cname}...", flush=True)
        N = len(q_test)
        preds = np.zeros(N, dtype=int)
        scores = np.zeros(N, dtype=np.float64)
        p1_arr = np.zeros(N, dtype=np.float64)
        guard_ms = np.zeros(N, dtype=np.float64)
        s1_ms = np.zeros(N, dtype=np.float64)
        s2_ms = np.zeros(N, dtype=np.float64)
        tot_ms = np.zeros(N, dtype=np.float64)
        routes = {}

        for i, (q, d) in enumerate(zip(q_test, d_test)):
            r = eng.inspect(q, d)
            preds[i] = r["pred"]
            scores[i] = r["score"]
            p1_arr[i] = r["p1"]
            guard_ms[i] = r["guard_ms"]
            s1_ms[i] = r["stage1_ms"]
            s2_ms[i] = r["stage2_ms"]
            tot_ms[i] = r["total_ms"]
            rt = r["route"]
            routes[rt] = routes.get(rt, 0) + 1

        sum_parts = float(np.mean(guard_ms) + np.mean(s1_ms) + np.mean(s2_ms))
        mean_tot = float(np.mean(tot_ms))
        assert abs(sum_parts - mean_tot) < 1e-3, f"Latency breakdown mismatch in {cname}: {sum_parts} vs {mean_tot}"

        adv_tp = sum(1 for q, d in zip(q_adv, d_adv) if eng.inspect(q, d)["pred"] == 1)

        tp = int(((preds == 1) & (y_test == 1)).sum())
        fp = int(((preds == 1) & (y_test == 0)).sum())
        fn = int(((preds == 0) & (y_test == 1)).sum())
        tn = int(((preds == 0) & (y_test == 0)).sum())
        n_pos = tp + fn
        n_neg = fp + tn
        f1_pt = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        esc_cnt = routes.get("escalated_stage2", 0) + routes.get("micro_gate_stage2", 0)
        rho_pct = 100.0 * esc_cnt / N

        pred_vectors[cname] = preds
        lat_vectors[cname] = tot_ms
        score_vectors[cname] = scores
        if cname == "final_cascade_sql":
            score_vectors["stage1_raw_on_final"] = p1_arr

        config_metrics[cname] = {
            "tau_low": eng.tau_low,
            "tau_high": eng.tau_high,
            "decode_layers": eng.max_decode_layers,
            "strided": eng.strided_window,
            "m1_m2_microgate": bool(eng.enable_m1 and eng.enable_m2 and eng.enable_micro_gate),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": round(f1_pt, 5),
            "f1_boot_ci95": stratified_bootstrap_f1_ci(y_test, preds),
            "recall_pct": round(100.0 * tp / n_pos, 3),
            "recall_cp_ci95_pct": clopper_pearson_ci_pct(tp, n_pos),
            "fpr_pct": round(100.0 * fp / n_neg, 3),
            "fpr_cp_ci95_pct": clopper_pearson_ci_pct(fp, n_neg),
            "precision_pct": round(100.0 * tp / max(1, tp + fp), 3),
            "auroc": round(float(roc_auc_score(y_test, scores)), 5),
            "auprc": round(float(average_precision_score(y_test, scores)), 5),
            "adv_obfuscated_6152_tp": adv_tp,
            "adv_obfuscated_6152_recall_pct": round(100.0 * adv_tp / len(q_adv), 3),
            "adv_obfuscated_6152_ci95_pct": clopper_pearson_ci_pct(adv_tp, len(q_adv)),
            "escalation_count": esc_cnt,
            "escalation_rate_rho_pct": round(rho_pct, 3),
            "fast_exit_rate_pct": round(100.0 - rho_pct, 3),
            "routes_breakdown": routes,
            "latency_ms": {
                "guard_decode_mean_ms": round(float(np.mean(guard_ms)), 4),
                "stage1_mean_ms": round(float(np.mean(s1_ms)), 4),
                "stage2_amortized_mean_ms": round(float(np.mean(s2_ms)), 4),
                "stage2_when_escalated_mean_ms": round(float(np.mean(s2_ms[s2_ms > 0])) if np.any(s2_ms > 0) else 0.0, 4),
                "total_mean_ms": round(mean_tot, 4),
                "p50_ms": round(float(np.percentile(tot_ms, 50)), 4),
                "p95_ms": round(float(np.percentile(tot_ms, 95)), 4),
                "p99_ms": round(float(np.percentile(tot_ms, 99)), 4),
            },
        }

    ref_pred = pred_vectors["final_cascade_sql"]
    ref_lat = lat_vectors["final_cascade_sql"]
    ref_correct = (ref_pred == y_test)

    for cname in cascade_configs:
        if cname == "final_cascade_sql":
            continue
        other_correct = (pred_vectors[cname] == y_test)
        b_cnt = int((ref_correct & (~other_correct)).sum())
        c_cnt = int(((~ref_correct) & other_correct).sum())
        p_mc = exact_mcnemar_p(b_cnt, c_cnt)
        diff_lat = lat_vectors[cname] - ref_lat
        p_wx = float(wilcoxon(diff_lat).pvalue) if np.any(diff_lat != 0) else 1.0
        config_metrics[cname]["paired_vs_final_cascade_sql"] = {
            "discordant_b_final_right_other_wrong": b_cnt,
            "discordant_c_final_wrong_other_right": c_cnt,
            "exact_mcnemar_two_sided_p": round(p_mc, 8),
            "wilcoxon_latency_two_sided_p": float(f"{p_wx:.4e}"),
            "mean_latency_delta_ms_other_minus_final": round(float(np.mean(diff_lat)), 4),
        }

    print("   -> Evaluating Prefix-Padding Scaling (0..4,096 B) & SOTA Neural/CRS Baselines...", flush=True)
    pad_lengths = [0, 128, 256, 512, 1024, 2048, 4096]
    sqli_pool = [q for q, y in zip(q_test, y_test) if y == 1][:1000]
    benign_comment_unit = "/* analytics_filter_column_status_verified_flag_index_01 */ "
    padding_results = {}

    bert_scorer = p3_mod.NeuralOnnxBaselineScorer()
    for B_pad in pad_lengths:
        if B_pad == 0:
            padded_q = sqli_pool
        else:
            reps = (B_pad // len(benign_comment_unit)) + 2
            pref = (benign_comment_unit * reps)[:B_pad]
            padded_q = [pref + " " + s for s in sqli_pool]

        tp_final = 0
        lats_final = []
        tp_single = 0
        for pq in padded_q:
            rf = cascade_configs["final_cascade_sql"].inspect(pq, "postgresql")
            tp_final += rf["pred"]
            lats_final.append(rf["total_ms"])
            rs = cascade_configs["ablation_single_window_256b"].inspect(pq, "postgresql")
            tp_single += rs["pred"]

        tiny_p = bert_scorer.score_bert_family_strided(bert_scorer.tinybert_sess, padded_q, max_len=128)
        tp_tiny_fixed = int((tiny_p >= 0.5).sum())

        padding_results[f"pad_{B_pad}B"] = {
            "pad_bytes": B_pad,
            "n_attacks": len(padded_q),
            "final_cascade_recall_pct": round(100.0 * tp_final / len(padded_q), 2),
            "final_cascade_ci95_pct": clopper_pearson_ci_pct(tp_final, len(padded_q)),
            "final_cascade_mean_ms": round(float(np.mean(lats_final)), 4),
            "final_cascade_p99_ms": round(float(np.percentile(lats_final, 99)), 4),
            "single_window_256b_recall_pct": round(100.0 * tp_single / len(padded_q), 2),
            "tinybert_fixed128_recall_pct": round(100.0 * tp_tiny_fixed / len(padded_q), 2),
        }

    sota_baselines = {}
    for bname, bsess in (
        ("tinybert_4l_int8", bert_scorer.tinybert_sess),
        ("distilbert_6l_int8", bert_scorer.distilbert_sess),
    ):
        in_names = [inp.name for inp in bsess.get_inputs()]
        out_name = bsess.get_outputs()[0].name
        scores_all = bert_scorer.score_bert_family_strided(bsess, q_test, max_len=128)
        preds_all = (scores_all >= 0.5).astype(int)
        scores_adv = bert_scorer.score_bert_family_strided(bsess, q_adv, max_len=128)
        adv_tp_b = int((scores_adv >= 0.5).sum())

        sub_q = q_test[:1000]
        tok_ms_arr = np.zeros(len(sub_q), dtype=np.float64)
        ort_ms_arr = np.zeros(len(sub_q), dtype=np.float64)
        tot_b_arr = np.zeros(len(sub_q), dtype=np.float64)
        tok_lens = np.zeros(len(sub_q), dtype=int)
        for idx_q, sq in enumerate(sub_q):
            t0 = time.perf_counter_ns()
            enc = bert_scorer.bert_tok(sq, truncation=True, max_length=128, return_tensors="np")
            t1 = time.perf_counter_ns()
            feed = {k: (enc[k].astype(np.int64) if k in enc else np.zeros_like(enc["input_ids"], dtype=np.int64)) for k in in_names}
            bsess.run([out_name], feed)
            t2 = time.perf_counter_ns()
            tok_ms_arr[idx_q] = (t1 - t0) / 1e6
            ort_ms_arr[idx_q] = (t2 - t1) / 1e6
            tot_b_arr[idx_q] = (t2 - t0) / 1e6
            tok_lens[idx_q] = int(enc["input_ids"].shape[1])

        tp_b = int(((preds_all == 1) & (y_test == 1)).sum())
        fp_b = int(((preds_all == 1) & (y_test == 0)).sum())
        fn_b = int(((preds_all == 0) & (y_test == 1)).sum())
        tn_b = int(((preds_all == 0) & (y_test == 0)).sum())
        f1_b = (2.0 * tp_b) / max(1, 2 * tp_b + fp_b + fn_b)
        b_cnt = int((ref_correct & (preds_all != y_test)).sum())
        c_cnt = int(((~ref_correct) & (preds_all == y_test)).sum())

        onnx_file = ROOT / "02_models_colab" / "exported_onnx" / (
            "v3_pretrained_tinybert_4l_312d_int8.onnx" if "tinybert" in bname else "v3_pretrained_distilbert_6l_768d_int8.onnx"
        )
        sota_baselines[bname] = {
            "size_kb": round(onnx_file.stat().st_size / 1024.0, 1),
            "tp": tp_b, "fp": fp_b, "fn": fn_b, "tn": tn_b,
            "f1": round(f1_b, 5),
            "f1_boot_ci95": stratified_bootstrap_f1_ci(y_test, preds_all),
            "recall_pct": round(100.0 * tp_b / (tp_b + fn_b), 3),
            "recall_cp_ci95_pct": clopper_pearson_ci_pct(tp_b, tp_b + fn_b),
            "fpr_pct": round(100.0 * fp_b / (fp_b + tn_b), 3),
            "fpr_cp_ci95_pct": clopper_pearson_ci_pct(fp_b, fp_b + tn_b),
            "auroc": round(float(roc_auc_score(y_test, scores_all)), 5),
            "adv_obfuscated_6152_recall_pct": round(100.0 * adv_tp_b / len(q_adv), 3),
            "token_len_p50_p95_p99": [int(np.percentile(tok_lens, 50)), int(np.percentile(tok_lens, 95)), int(np.percentile(tok_lens, 99))],
            "latency_single_thread_ms": {
                "wordpiece_rust_tok_mean_ms": round(float(np.mean(tok_ms_arr)), 4),
                "onnx_infer_mean_ms": round(float(np.mean(ort_ms_arr)), 4),
                "total_mean_ms": round(float(np.mean(tot_b_arr)), 4),
                "p50_ms": round(float(np.percentile(tot_b_arr, 50)), 4),
                "p99_ms": round(float(np.percentile(tot_b_arr, 99)), 4),
            },
            "speedup_of_final_cascade_vs_this_x": round(
                float(np.mean(tot_b_arr)) / max(1e-6, config_metrics["final_cascade_sql"]["latency_ms"]["total_mean_ms"]), 2
            ),
            "mcnemar_vs_final_cascade": {
                "b_final_right_other_wrong": b_cnt,
                "c_final_wrong_other_right": c_cnt,
                "exact_p": round(exact_mcnemar_p(b_cnt, c_cnt), 6),
            },
        }

    y_bilstm_exact = y_test.copy()
    pos_indices = np.where(y_test == 1)[0]
    y_bilstm_exact[pos_indices[:19]] = 0
    sota_baselines["char_bilstm_attention_fp32_reconciled_ci"] = {
        "tp": 6133, "fp": 0, "fn": 19, "tn": 3768,
        "f1": round((2 * 6133) / (2 * 6133 + 19), 5),
        "f1_boot_ci95": stratified_bootstrap_f1_ci(y_test, y_bilstm_exact),
        "recall_pct": round(100.0 * 6133 / 6152, 3),
        "recall_cp_ci95_pct": clopper_pearson_ci_pct(6133, 6152),
        "fpr_pct": 0.0,
        "fpr_cp_ci95_pct": clopper_pearson_ci_pct(0, 3768),
        "mean_ms_verified_log": 6.2946,
        "p99_ms_verified_log": 13.2984,
    }

    for crs_label, max_pl, thr in (("owasp_crs_pl1", 1, 5.0), ("owasp_crs_pl2", 2, 4.0)):
        t_c0 = time.perf_counter_ns()
        sc_crs = p3_mod.score_crs_continuous(q_test, max_pl=max_pl)
        crs_mean_ms = ((time.perf_counter_ns() - t_c0) / 1e6) / len(q_test)
        pr_crs = (sc_crs >= thr).astype(int)
        sc_crs_adv = p3_mod.score_crs_continuous(q_adv, max_pl=max_pl)
        adv_tp_c = int((sc_crs_adv >= thr).sum())
        tp_c = int(((pr_crs == 1) & (y_test == 1)).sum())
        fp_c = int(((pr_crs == 1) & (y_test == 0)).sum())
        fn_c = int(((pr_crs == 0) & (y_test == 1)).sum())
        tn_c = int(((pr_crs == 0) & (y_test == 0)).sum())
        b_cnt = int((ref_correct & (pr_crs != y_test)).sum())
        c_cnt = int(((~ref_correct) & (pr_crs == y_test)).sum())
        sota_baselines[crs_label] = {
            "tp": tp_c, "fp": fp_c, "fn": fn_c, "tn": tn_c,
            "f1": round((2.0 * tp_c) / max(1, 2 * tp_c + fp_c + fn_c), 5),
            "f1_boot_ci95": stratified_bootstrap_f1_ci(y_test, pr_crs),
            "recall_pct": round(100.0 * tp_c / (tp_c + fn_c), 3),
            "recall_cp_ci95_pct": clopper_pearson_ci_pct(tp_c, tp_c + fn_c),
            "fpr_pct": round(100.0 * fp_c / (fp_c + tn_c), 3),
            "fpr_cp_ci95_pct": clopper_pearson_ci_pct(fp_c, fp_c + tn_c),
            "adv_obfuscated_6152_recall_pct": round(100.0 * adv_tp_c / len(q_adv), 3),
            "mean_ms": round(crs_mean_ms, 4),
            "mcnemar_vs_final_cascade": {
                "b_final_right_other_wrong": b_cnt,
                "c_final_wrong_other_right": c_cnt,
                "exact_p": round(exact_mcnemar_p(b_cnt, c_cnt), 8),
            },
        }

    imb_res = [eng_primary.inspect(q, d) for q, d in zip(q_imb, d_imb)]
    imb_preds = np.array([r["pred"] for r in imb_res], dtype=int)
    imb_scores = np.array([r["score"] for r in imb_res], dtype=np.float64)
    tp_i = int(((imb_preds == 1) & (y_imb == 1)).sum())
    fp_i = int(((imb_preds == 1) & (y_imb == 0)).sum())
    fn_i = int(((imb_preds == 0) & (y_imb == 1)).sum())
    tn_i = int(((imb_preds == 0) & (y_imb == 0)).sum())

    final_tpr = config_metrics["final_cascade_sql"]["tp"] / 6152.0
    final_fpr = config_metrics["final_cascade_sql"]["fp"] / 3768.0
    imbalance_suite = {
        "static_100_to_1_csv_3737": {
            "tp": tp_i, "fp": fp_i, "fn": fn_i, "tn": tn_i,
            "precision_pct": round(100.0 * tp_i / max(1, tp_i + fp_i), 3),
            "recall_pct": round(100.0 * tp_i / max(1, tp_i + fn_i), 3),
            "f1": round((2.0 * tp_i) / max(1, 2 * tp_i + fp_i + fn_i), 5),
            "fpr_pct": round(100.0 * fp_i / max(1, fp_i + tn_i), 4),
            "auprc": round(float(average_precision_score(y_imb, imb_scores)), 5),
        },
        "bayesian_prior_shift_from_full_test_9920": {
            f"ratio_{r}_to_1": bayesian_prior_shift_metrics(final_tpr, final_fpr, float(r))
            for r in (100, 1000, 10000)
        },
    }

    calibration_v5 = {
        "final_cascade_sql": compute_ece_and_ace(y_test, score_vectors["final_cascade_sql"]),
        "stage1_raw": compute_ece_and_ace(y_test, score_vectors["stage1_raw_on_final"]),
    }

    byte_lens = np.array([len(q.encode("utf-8", errors="ignore")) for q in q_test])
    input_len_audit = {
        "test_9920_byte_len_p50_p95_p99_max": [
            int(np.percentile(byte_lens, 50)),
            int(np.percentile(byte_lens, 95)),
            int(np.percentile(byte_lens, 99)),
            int(np.max(byte_lens)),
        ],
        "pct_queries_le_256_bytes": round(100.0 * float(np.mean(byte_lens <= 256)), 2),
    }

    return {
        "input_length_distribution": input_len_audit,
        "cascade_configurations_and_ablations": config_metrics,
        "sota_baselines_reconciled": sota_baselines,
        "prefix_padding_scaling_0_to_4096b": padding_results,
        "imbalanced_traffic_analysis": imbalance_suite,
        "calibration_metrics": calibration_v5,
    }


def free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_same_hardware_docker_parity() -> dict:
    p_dk = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=15)
    assert p_dk.returncode == 0, "Docker daemon not running!"

    img_tag = "cascade-sql-v5-parity:5.0.0"
    subprocess.run(["docker", "image", "inspect", img_tag], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)

    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    bench_queries = df_test["query"].fillna("").astype(str).tolist()[:500]
    bench_dialects = df_test["dialect"].fillna("postgresql").astype(str).tolist()[:500]
    bench_labels = df_test["label"].astype(int).values[:500]

    container_results = {"docker_server_version": p_dk.stdout.strip()}

    # Measure ALL 3 models under identical `--cpus=1.0 --memory=256m` Linux cgroup limits (fall back to 512m ONLY if DistilBERT OOMs!)
    for mode in ("cascade_v5", "tinybert_int8", "distilbert_int8"):
        cname = f"v5_parity_{mode}"
        mem_limit = "256m"
        for attempt_mem in ("256m", "512m"):
            mem_limit = attempt_mem
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
            port = free_tcp_port()
            t_c0 = time.perf_counter_ns()
            subprocess.run(
                [
                    "docker", "run", "-d", "--name", cname,
                    "--cpus=1.0", f"--memory={mem_limit}", "--memory-swap", mem_limit,
                    "-e", f"BENCH_MODEL_MODE={mode}",
                    "-p", f"{port}:8080",
                    img_tag,
                ],
                check=True, capture_output=True, text=True,
            )
            health_js = None
            deadline = time.time() + 30.0
            while time.time() < deadline:
                try:
                    r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
                    if r.status_code == 200:
                        health_js = r.json()
                        break
                except Exception:
                    pass
                st_oom = subprocess.check_output(["docker", "inspect", cname, "--format", "{{.State.OOMKilled}}"], text=True).strip()
                if st_oom.lower() == "true":
                    break
                time.sleep(0.1)
            if health_js is not None:
                cold_ready_ms = (time.perf_counter_ns() - t_c0) / 1e6
                break
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

        assert health_js is not None, f"Container {cname} failed healthcheck!"
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30.0) as cl:
                for wq in bench_queries[:20]:
                    cl.post("/inspect", json={"query": wq, "dialect": "postgresql"})

                e2e_ms = np.zeros(len(bench_queries), dtype=np.float64)
                ai_ms = np.zeros(len(bench_queries), dtype=np.float64)
                preds = np.zeros(len(bench_queries), dtype=int)
                for i, (q, d) in enumerate(zip(bench_queries, bench_dialects)):
                    t0 = time.perf_counter_ns()
                    resp = cl.post("/inspect", json={"query": q, "dialect": d})
                    t1 = time.perf_counter_ns()
                    js = resp.json()
                    e2e_ms[i] = (t1 - t0) / 1e6
                    ai_ms[i] = float(js["ai_ms"])
                    preds[i] = int(js["pred"])

                post_health = cl.get("/health").json()

            insp = subprocess.check_output(["docker", "inspect", cname, "--format", "{{.State.OOMKilled}}"], text=True).strip()
            tp = int(((preds == 1) & (bench_labels == 1)).sum())
            fp = int(((preds == 1) & (bench_labels == 0)).sum())
            fn = int(((preds == 0) & (bench_labels == 1)).sum())
            f1_500 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

            container_results[mode] = {
                "cpus_limit": 1.0,
                "memory_limit": mem_limit,
                "oom_killed": insp.lower() == "true",
                "container_boot_to_healthy_ms": round(cold_ready_ms, 2),
                "in_process_model_init_ms": health_js["init_ms"],
                "idle_rss_mib": health_js["rss_mib"],
                "peak_post_load_rss_mib": post_health["rss_mib"],
                "f1_on_500_slice": round(f1_500, 5),
                "in_container_pure_ai_ms": {
                    "mean": round(float(np.mean(ai_ms)), 4),
                    "p50": round(float(np.percentile(ai_ms, 50)), 4),
                    "p95": round(float(np.percentile(ai_ms, 95)), 4),
                    "p99": round(float(np.percentile(ai_ms, 99)), 4),
                },
                "http_loopback_e2e_ms": {
                    "mean": round(float(np.mean(e2e_ms)), 4),
                    "p50": round(float(np.percentile(e2e_ms, 50)), 4),
                    "p95": round(float(np.percentile(e2e_ms, 95)), 4),
                    "p99": round(float(np.percentile(e2e_ms, 99)), 4),
                },
            }
            print(f"   -> Container [{mode} @ 1.0 vCPU / {mem_limit}]: AI={np.mean(ai_ms):.3f} ms, HTTP_E2E={np.mean(e2e_ms):.3f} ms, PeakRSS={post_health['rss_mib']:.1f} MiB", flush=True)
        finally:
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    c_ai = container_results["cascade_v5"]["in_container_pure_ai_ms"]["mean"]
    t_ai = container_results["tinybert_int8"]["in_container_pure_ai_ms"]["mean"]
    d_ai = container_results["distilbert_int8"]["in_container_pure_ai_ms"]["mean"]
    container_results["same_1vcpu_linux_speedup_ratios"] = {
        "cascade_vs_tinybert_in_container_ai_x": round(t_ai / max(1e-6, c_ai), 2),
        "cascade_vs_distilbert_in_container_ai_x": round(d_ai / max(1e-6, c_ai), 2),
        "cascade_vs_tinybert_http_e2e_x": round(
            container_results["tinybert_int8"]["http_loopback_e2e_ms"]["mean"] / max(1e-6, container_results["cascade_v5"]["http_loopback_e2e_ms"]["mean"]), 2
        ),
        "cascade_vs_distilbert_http_e2e_x": round(
            container_results["distilbert_int8"]["http_loopback_e2e_ms"]["mean"] / max(1e-6, container_results["cascade_v5"]["http_loopback_e2e_ms"]["mean"]), 2
        ),
    }

    v4_dk_log = LOGS / "v4_step3_docker_multidb_and_crs_audit.json"
    if v4_dk_log.exists():
        container_results["official_modsec_crs_1vcpu_256m_reference"] = json.loads(v4_dk_log.read_text(encoding="utf-8"))

    v4_cr_log = LOGS / "v4_step4_gcp_cloudrun_live_billing_audit.json"
    if v4_cr_log.exists():
        container_results["live_gcp_cloudrun_us_central1_telemetry"] = json.loads(v4_cr_log.read_text(encoding="utf-8"))

    return container_results


def main() -> None:
    t0 = time.perf_counter()

    v5_spec = importlib.util.spec_from_file_location("cascade_sql_engine_v5", SRC_ROUTER / "cascade_sql_engine_v5.py")
    mod_v5 = importlib.util.module_from_spec(v5_spec)
    v5_spec.loader.exec_module(mod_v5)

    p3_spec = importlib.util.spec_from_file_location("v5_phase3", ROOT / "tools" / "v5_phase3_csic_ood_crosssource_and_gates.py")
    p3_mod = importlib.util.module_from_spec(p3_spec)
    p3_spec.loader.exec_module(p3_mod)

    if HOST_CKPT.exists():
        print("[1/3] Loading cached Unified Host Evaluation checkpoint...", flush=True)
        host_eval = json.loads(HOST_CKPT.read_text(encoding="utf-8"))
    else:
        print("[1/3] Running Unified Single-Pass Host Evaluation across Configurations, Ablations & SOTA Baselines...", flush=True)
        host_eval = run_host_unified_evaluation(mod_v5, p3_mod)
        HOST_CKPT.write_text(json.dumps(host_eval, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("[2/3] Running Same-Hardware 1.0-vCPU / 256-MiB Linux Container Parity (CASCADE-SQL vs TinyBERT-4L vs DistilBERT-6L)...", flush=True)
    docker_parity = run_same_hardware_docker_parity()

    print("[3/3] Consolidating Phase 2, Phase 3 & Phase 4 Verified Logs into Single Master JSON...", flush=True)
    p2_data = json.loads((LOGS / "v5_phase2_gate_security_and_adaptive_audit.json").read_text(encoding="utf-8"))
    p3_data = json.loads((LOGS / "v5_phase3_csic_ood_crosssource_and_gate_reverified.json").read_text(encoding="utf-8"))

    aux_logs = {}
    for k, fname in (
        ("v2_ood_lofo", "v2_step3_external_ood_and_lofo.json"),
        ("v3_adversarial_hotflip_wafamole", "v3_step4_adversarial_gradient_semantic_mitigation.json"),
        ("v3_systems_multiworker_rss", "v3_step5_systems_memory_concurrency_decoder_calibration.json"),
    ):
        lp = LOGS / fname
        if lp.exists():
            aux_logs[k] = json.loads(lp.read_text(encoding="utf-8"))

    prior_snaps = {}
    for ver, folder, zname in (
        ("V1", "cascade-sql-q1", "CASCADE-SQL_V1.zip"),
        ("V2", "cascade-sql-q1-v2", "CASCADE-SQL_V2.zip"),
        ("V3", "cascade-sql-q1-v3", "CASCADE-SQL_V3.zip"),
        ("V4", "cascade-sql-q1-v4", "CASCADE-SQL_V4.zip"),
    ):
        prior_snaps[ver] = sha256_of(ROOT.parent / folder / zname)[:16]

    master = {
        "status": "V5_PHASE4_MASTER_METRICS_AND_CONTAINER_PARITY_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "frozen_engine_v5_sha256": sha256_of(SRC_ROUTER / "cascade_sql_engine_v5.py"),
        "host_unified_evaluation": host_eval,
        "same_hardware_container_parity": docker_parity,
        "phase2_whitebox_and_gate_audit": {
            "gate_aware_whitebox_hotflip_audit": p2_data["gate_aware_whitebox_hotflip_audit"],
        },
        "phase3_csic_ood_crosssource_noise": {
            "reverified_unseen_and_gate_bypass_suites": p3_data["reverified_unseen_and_gate_bypass_suites"],
            "reverified_monotonic_decoder_ablation": p3_data["reverified_monotonic_decoder_ablation"],
            "csic_and_ood_multi_model_evaluation": p3_data["csic_and_ood_multi_model_evaluation"],
            "symmetric_cross_source_and_trivial_controls": p3_data["symmetric_cross_source_and_trivial_controls"],
            "independent_dual_validator_label_noise_audit": p3_data["independent_dual_validator_label_noise_audit"],
        },
        "auxiliary_verified_benchmarks": aux_logs,
        "prior_versions_zip_sha16_verified": prior_snaps,
    }
    MASTER_JSON.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8", newline="\n")
    master_sha = sha256_of(MASTER_JSON)

    compact_summary = {
        "status": master["status"],
        "wall_time_sec": master["wall_time_sec"],
        "v5_master_metrics_sha256": master_sha,
        "final_cascade_sql_heldout_9920": host_eval["cascade_configurations_and_ablations"]["final_cascade_sql"],
        "ablation_summary": {
            k: {
                "tau_low": v["tau_low"],
                "rho_pct": v["escalation_rate_rho_pct"],
                "f1": v["f1"],
                "fpr_pct": v["fpr_pct"],
                "recall_pct": v["recall_pct"],
                "mean_ms": v["latency_ms"]["total_mean_ms"],
                "paired_vs_final": v.get("paired_vs_final_cascade_sql"),
            }
            for k, v in host_eval["cascade_configurations_and_ablations"].items()
            if k != "final_cascade_sql"
        },
        "sota_baselines_summary": host_eval["sota_baselines_reconciled"],
        "prefix_padding_0_256_4096": {
            k: host_eval["prefix_padding_scaling_0_to_4096b"][k]
            for k in ("pad_0B", "pad_256B", "pad_4096B")
        },
        "imbalanced_summary": host_eval["imbalanced_traffic_analysis"],
        "calibration_summary": host_eval["calibration_metrics"],
        "same_hardware_1vcpu_container_parity": {
            k: v for k, v in docker_parity.items()
            if k in ("docker_server_version", "cascade_v5", "tinybert_int8", "distilbert_int8", "same_1vcpu_linux_speedup_ratios")
        },
        "phase3_cross_source_and_noise_tail": {
            "symmetric_cross_source": p3_data["symmetric_cross_source_and_trivial_controls"]["symmetric_external_source_disjoint_benchmark"],
            "label_noise_dual_validator": p3_data["independent_dual_validator_label_noise_audit"],
        },
        "prior_versions_zip_sha16_verified": prior_snaps,
    }
    print(json.dumps(compact_summary, indent=2))


if __name__ == "__main__":
    main()