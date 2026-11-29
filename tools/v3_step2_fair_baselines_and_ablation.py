import gc
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
import sqlglot
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(ROOT / "03_cloud_testbed" / "baseline_waf_modsec"))

import feature_extractor_stage2 as fe2
from cascade_onnx_engine import (
    MAX_LEN_S1,
    STRIDE_S1,
    CascadeSQLOnnxEngine,
    encode_strided_windows_stage1,
)
from feature_extractor_stage2 import check_dos_guard, extract_single_stage2_features
from owasp_crs_baseline import OwaspCrsV4Baseline

SEED = 42
W_LEN = int(MAX_LEN_S1)
STRIDE = int(STRIDE_S1)

TRAIN_CSV = ROOT / "01_datasets" / "processed" / "train.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
IMB_CSV = ROOT / "01_datasets" / "imbalanced_splits" / "test_imbalanced_100_1.csv"
ADV_CSV = ROOT / "01_datasets" / "adversarial_wafamole" / "test_adversarial_obfuscated.csv"

ONNX_DIR = ROOT / "02_models_colab" / "exported_onnx"
ROUTER_CFG = ONNX_DIR / "router_thresholds.json"
LOGS_DIR = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS_DIR / "v3_step2_fair_baselines_and_ablation.json"

SQL_START_VERB_RE = re.compile(
    r"^\s*(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE|ALTER|DROP|SHOW|EXPLAIN|SET|CALL|DO|VALUES)\b",
    re.IGNORECASE,
)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clopper_pearson_95ci(k: int, n: int) -> dict:
    if n <= 0:
        return {"k": 0, "n": 0, "point": None, "ci95": [None, None]}
    k_int, n_int = int(k), int(n)
    ci = binomtest(k_int, n_int).proportion_ci(confidence_level=0.95, method="exact")
    low = 0.0 if k_int == 0 else float(ci.low)
    high = 1.0 if k_int == n_int else float(ci.high)
    return {
        "k": k_int,
        "n": n_int,
        "point": round(k_int / n_int, 6),
        "ci95": [round(low, 6), round(high, 6)],
    }


def mcnemar_exact_or_cc(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b": 0, "c": 0, "chi2_cc": 0.0, "p_value": 1.0, "method": "identical"}
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n_disc if abs(b - c) > 1 else 0.0
    p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "b": b,
        "c": c,
        "chi2_cc": round(float(chi2_cc), 4),
        "p_value": p_exact,
        "method": "exact_binomial_two_sided",
    }


def bootstrap_metrics_95ci(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None, n_boot: int = 1000) -> dict:
    y_true = y_true.astype(np.int64)
    y_pred = y_pred.astype(np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    n_pos = tp + fn
    n_neg = fp + tn
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, n_pos)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / max(1, n_neg)
    fnr = fn / max(1, n_pos)
    acc = (tp + tn) / max(1, len(y_true))

    rng = np.random.default_rng(SEED)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    f1_b, prec_b, rec_b, fpr_b = [], [], [], []
    if len(pos_idx) > 0 and len(neg_idx) > 0:
        for _ in range(n_boot):
            sp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            sn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            p_pos = y_pred[sp]
            p_neg = y_pred[sn]
            btp = int(np.sum(p_pos == 1))
            bfn = len(pos_idx) - btp
            bfp = int(np.sum(p_neg == 1))
            bprec = btp / max(1, btp + bfp)
            brec = btp / max(1, btp + bfn)
            bf1 = (2.0 * bprec * brec / (bprec + brec)) if (bprec + brec) > 0 else 0.0
            f1_b.append(bf1)
            prec_b.append(bprec)
            rec_b.append(brec)
            fpr_b.append(bfp / len(neg_idx))

    res = {
        "n": int(len(y_true)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "precision_boot95": [round(float(np.percentile(prec_b, 2.5)), 6), round(float(np.percentile(prec_b, 97.5)), 6)] if prec_b else None,
        "recall": round(rec, 6),
        "recall_cp95": clopper_pearson_95ci(tp, n_pos) if n_pos > 0 else None,
        "f1": round(f1, 6),
        "f1_boot95": [round(float(np.percentile(f1_b, 2.5)), 6), round(float(np.percentile(f1_b, 97.5)), 6)] if f1_b else None,
        "fpr": round(fpr, 6) if n_neg > 0 else None,
        "fpr_cp95": clopper_pearson_95ci(fp, n_neg) if n_neg > 0 else None,
        "fnr": round(fnr, 6) if n_pos > 0 else None,
    }
    if y_score is not None and n_pos > 0 and n_neg > 0:
        res["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 6)
        res["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 6)
    return res


def summarize_latencies_ms(lat_ms: np.ndarray) -> dict:
    arr = np.asarray(lat_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def make_ort_session(onnx_path: Path, opt_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = opt_level
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def split_char_strided_windows(text: str, w_len: int = W_LEN, stride: int = STRIDE) -> list[str]:
    cleaned = (text or "").replace("\x00", " ").strip()[: int(fe2.MAX_SQL_BYTES)]
    L = len(cleaned)
    if L <= w_len:
        return [cleaned]
    n_win = 1 + math.ceil((L - w_len) / float(stride))
    wins = []
    for k in range(n_win):
        start = min(k * stride, L - w_len)
        wins.append(cleaned[start : start + w_len])
    return wins


def build_benign_sql_prefix(target_bytes: int, idx: int) -> str:
    if target_bytes <= 0:
        return ""
    base = (
        f"SELECT order_id, customer_ref, total_amount, status_text FROM enterprise_orders "
        f"WHERE tenant_code = 'ORG_{idx % 97:03d}' AND region_name = 'APAC_PROD' AND notes_text = '"
    )
    filler_unit = "verified_transaction_record_item_"
    rem = max(0, target_bytes - len(base) - 2)
    repeats = (rem // len(filler_unit)) + 1
    body = (filler_unit * repeats)[:rem]
    return base + body + "' "


def craft_tail_injected_query(benign_prefix: str, raw_sqli: str) -> str:
    if not benign_prefix:
        return raw_sqli
    s = raw_sqli.strip()
    if s.upper().startswith(("UNION", "AND", "OR", ";", "/*")):
        return benign_prefix + s
    if s.startswith(("'", '"', ")")):
        return benign_prefix + "AND product_tag = " + s
    return benign_prefix + "UNION ALL " + s


# ==============================================================================
# Part 1: Reconciled Strided Ablation & Stage-Wise Breakdown (Fixes Category A)
# ==============================================================================
def run_reconciled_ablation_and_stage_breakdown(
    df_test: pd.DataFrame,
    df_imb: pd.DataFrame,
    df_adv: pd.DataFrame,
    cfg: dict,
) -> dict:
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    eng_strided = CascadeSQLOnnxEngine(tl, th, t2, window_mode="strided_multi_window")
    eng_single = CascadeSQLOnnxEngine(tl, th, t2, window_mode="naive_truncated_256")

    s1_int8 = make_ort_session(ONNX_DIR / "stage1_cnn_bilstm_int8.onnx")
    s2_int8 = make_ort_session(ONNX_DIR / "stage2_ast_verifier_int8.onnx")
    s1_fp32 = make_ort_session(ONNX_DIR / "stage1_cnn_bilstm_fp32.onnx")
    s2_fp32 = make_ort_session(ONNX_DIR / "stage2_ast_verifier_fp32.onnx")

    qs = df_test["query"].fillna("").astype(str).tolist()
    ds = df_test["dialect"].fillna("mysql").astype(str).tolist()
    ys = df_test["label"].to_numpy(dtype=np.int64)
    n = len(ys)

    for q, d in zip(qs[:30], ds[:30]):
        eng_strided.inspect_single_query_timed(q, d)
        eng_single.inspect_single_query_timed(q, d)

    variants = {
        "full_cascade_strided_int8": {"pred": np.zeros(n, dtype=np.int64), "score": np.zeros(n, dtype=np.float32), "lat": np.zeros(n, dtype=np.float64), "esc": 0},
        "single_window_256_int8": {"pred": np.zeros(n, dtype=np.int64), "score": np.zeros(n, dtype=np.float32), "lat": np.zeros(n, dtype=np.float64), "esc": 0},
        "full_cascade_strided_fp32": {"pred": np.zeros(n, dtype=np.int64), "score": np.zeros(n, dtype=np.float32), "lat": np.zeros(n, dtype=np.float64), "esc": 0},
        "stage1_only_strided_int8": {"pred": np.zeros(n, dtype=np.int64), "score": np.zeros(n, dtype=np.float32), "lat": np.zeros(n, dtype=np.float64), "esc": 0},
        "stage2_always_int8": {"pred": np.zeros(n, dtype=np.int64), "score": np.zeros(n, dtype=np.float32), "lat": np.zeros(n, dtype=np.float64), "esc": n},
    }

    guard_ms_arr = np.zeros(n, dtype=np.float64)
    s1_ms_arr = np.zeros(n, dtype=np.float64)
    s2_amortized_ms_arr = np.zeros(n, dtype=np.float64)
    s2_ast_feat_ms = []
    s2_onnx_only_ms = []
    s2_total_escalated_ms = []

    for i, (q, d) in enumerate(zip(qs, ds)):
        r_str = eng_strided.inspect_single_query_timed(q, d)
        pr_str = int(r_str["pred"])
        sc_str = float(r_str["p2"] if r_str.get("p2") is not None else r_str["p1"])
        variants["full_cascade_strided_int8"]["pred"][i] = pr_str
        variants["full_cascade_strided_int8"]["score"][i] = sc_str
        variants["full_cascade_strided_int8"]["lat"][i] = float(r_str["total_ms"])
        guard_ms_arr[i] = float(r_str["guard_ms"])
        s1_ms_arr[i] = float(r_str["stage1_ms"])
        s2_amortized_ms_arr[i] = float(r_str["stage2_ms"])
        is_esc = r_str.get("route") == "escalated_stage2"
        if is_esc:
            variants["full_cascade_strided_int8"]["esc"] += 1

        r_sng = eng_single.inspect_single_query_timed(q, d)
        variants["single_window_256_int8"]["pred"][i] = int(r_sng["pred"])
        variants["single_window_256_int8"]["score"][i] = float(r_sng["p2"] if r_sng.get("p2") is not None else r_sng["p1"])
        variants["single_window_256_int8"]["lat"][i] = float(r_sng["total_ms"])
        if r_sng.get("route") == "escalated_stage2":
            variants["single_window_256_int8"]["esc"] += 1

        t0 = time.perf_counter_ns()
        if check_dos_guard(q):
            p1_max, pr_s1 = 1.0, 1
        else:
            win_mat, _ = encode_strided_windows_stage1(q)
            lgs_w = s1_int8.run(["logits"], {"input_ids": win_mat})[0].reshape(-1)
            probs_w = 1.0 / (1.0 + np.exp(-np.clip(lgs_w, -50.0, 50.0)))
            p1_max = float(np.max(probs_w))
            pr_s1 = 1 if p1_max >= 0.5 else 0
        t_s1_end = time.perf_counter_ns()
        variants["stage1_only_strided_int8"]["pred"][i] = pr_s1
        variants["stage1_only_strided_int8"]["score"][i] = p1_max
        variants["stage1_only_strided_int8"]["lat"][i] = (t_s1_end - t0) / 1e6

        ts2_0 = time.perf_counter_ns()
        if check_dos_guard(q):
            p2_val, pr_s2 = 1.0, 1
            ts2_feat = time.perf_counter_ns()
            ts2_end = ts2_feat
        else:
            tok_arr, sf_arr = extract_single_stage2_features(q, d)
            ts2_feat = time.perf_counter_ns()
            lg2 = float(
                s2_int8.run(
                    ["logits"],
                    {"token_ids": tok_arr[None, :], "struct_feats": sf_arr[None, :]},
                )[0][0]
            )
            p2_val = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2)))))
            pr_s2 = 1 if p2_val >= t2 else 0
            ts2_end = time.perf_counter_ns()

        variants["stage2_always_int8"]["pred"][i] = pr_s2
        variants["stage2_always_int8"]["score"][i] = p2_val
        variants["stage2_always_int8"]["lat"][i] = (ts2_end - ts2_0) / 1e6

        if is_esc:
            s2_ast_feat_ms.append((ts2_feat - ts2_0) / 1e6)
            s2_onnx_only_ms.append((ts2_end - ts2_feat) / 1e6)
            s2_total_escalated_ms.append(float(r_str["stage2_ms"]))

        tf0 = time.perf_counter_ns()
        if check_dos_guard(q):
            pr_fp, sc_fp = 1, 1.0
        else:
            win_mat_fp, spans_fp = encode_strided_windows_stage1(q)
            lgs_fp = s1_fp32.run(["logits"], {"input_ids": win_mat_fp})[0].reshape(-1)
            probs_fp = 1.0 / (1.0 + np.exp(-np.clip(lgs_fp, -50.0, 50.0)))
            best_k_fp = int(np.argmax(probs_fp))
            p1_fp = float(probs_fp[best_k_fp])
            if p1_fp <= tl:
                pr_fp, sc_fp = 0, p1_fp
            elif p1_fp >= th:
                pr_fp, sc_fp = 1, p1_fp
            else:
                variants["full_cascade_strided_fp32"]["esc"] += 1
                tok_fp, sf_fp = eng_strided._extract_focused_stage2(q, d, spans_fp[best_k_fp])
                lg2_fp = float(
                    s2_fp32.run(
                        ["logits"],
                        {"token_ids": tok_fp[None, :], "struct_feats": sf_fp[None, :]},
                    )[0][0]
                )
                sc_fp = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2_fp)))))
                pr_fp = 1 if sc_fp >= t2 else 0
        tf1 = time.perf_counter_ns()
        variants["full_cascade_strided_fp32"]["pred"][i] = pr_fp
        variants["full_cascade_strided_fp32"]["score"][i] = sc_fp
        variants["full_cascade_strided_fp32"]["lat"][i] = (tf1 - tf0) / 1e6

    adv_qs = df_adv["query"].fillna("").astype(str).tolist()
    adv_ds = df_adv["dialect"].fillna("mysql").astype(str).tolist()
    n_adv = len(adv_qs)

    adv_hits = {k: 0 for k in variants}
    for q_a, d_a in zip(adv_qs, adv_ds):
        r_a_str = eng_strided.inspect_single_query_timed(q_a, d_a)
        adv_hits["full_cascade_strided_int8"] += int(r_a_str["pred"] == 1)
        r_a_sng = eng_single.inspect_single_query_timed(q_a, d_a)
        adv_hits["single_window_256_int8"] += int(r_a_sng["pred"] == 1)

        if check_dos_guard(q_a):
            adv_hits["stage1_only_strided_int8"] += 1
            adv_hits["stage2_always_int8"] += 1
            adv_hits["full_cascade_strided_fp32"] += 1
        else:
            wm_a, sp_a = encode_strided_windows_stage1(q_a)
            p1_a_i8 = float(np.max(1.0 / (1.0 + np.exp(-np.clip(s1_int8.run(["logits"], {"input_ids": wm_a})[0].reshape(-1), -50.0, 50.0)))))
            if p1_a_i8 >= 0.5:
                adv_hits["stage1_only_strided_int8"] += 1

            tk_a, sf_a = extract_single_stage2_features(q_a, d_a)
            lg2_a = float(s2_int8.run(["logits"], {"token_ids": tk_a[None, :], "struct_feats": sf_a[None, :]})[0][0])
            if lg2_a >= 0.0:
                adv_hits["stage2_always_int8"] += 1

            probs_a_fp = 1.0 / (1.0 + np.exp(-np.clip(s1_fp32.run(["logits"], {"input_ids": wm_a})[0].reshape(-1), -50.0, 50.0)))
            bk_a = int(np.argmax(probs_a_fp))
            p1_a_fp = float(probs_a_fp[bk_a])
            if p1_a_fp >= th:
                adv_hits["full_cascade_strided_fp32"] += 1
            elif p1_a_fp > tl:
                tk_af, sf_af = eng_strided._extract_focused_stage2(q_a, d_a, sp_a[bk_a])
                lg2_af = float(s2_fp32.run(["logits"], {"token_ids": tk_af[None, :], "struct_feats": sf_af[None, :]})[0][0])
                if lg2_af >= 0.0:
                    adv_hits["full_cascade_strided_fp32"] += 1

    imb_preds, imb_scores = [], []
    for row in df_imb.itertuples(index=False):
        r = eng_strided.inspect_single_query_timed(str(row.query), str(row.dialect))
        imb_preds.append(int(r["pred"]))
        imb_scores.append(float(r["p2"] if r.get("p2") is not None else r["p1"]))

    ref_correct = variants["full_cascade_strided_int8"]["pred"] == ys
    ref_lat = variants["full_cascade_strided_int8"]["lat"]

    ablation_summary = {}
    for k_name, v_data in variants.items():
        m = bootstrap_metrics_95ci(ys, v_data["pred"], v_data["score"], n_boot=1000)
        lat_s = summarize_latencies_ms(v_data["lat"])
        mcn = mcnemar_exact_or_cc(ref_correct, v_data["pred"] == ys)
        wilc_p = 1.0 if k_name == "full_cascade_strided_int8" else float(wilcoxon(ref_lat, v_data["lat"])[1])
        ablation_summary[k_name] = {
            "metrics": m,
            "adversarial_6152_recall_cp95": clopper_pearson_95ci(adv_hits[k_name], n_adv),
            "latency": lat_s,
            "escalation_count": int(v_data["esc"]),
            "escalation_rate_pct": round(100.0 * v_data["esc"] / n, 4),
            "mcnemar_vs_full_strided": mcn,
            "wilcoxon_latency_p_value": wilc_p,
        }

    verified_guard_params = {
        "MAX_SQL_BYTES": int(getattr(fe2, "MAX_SQL_BYTES", -1)),
        "MAX_PAREN_DEPTH": int(getattr(fe2, "MAX_PAREN_DEPTH", -1)),
        "MAX_LEN_S1": W_LEN,
        "STRIDE_S1": STRIDE,
        "tau_low": tl,
        "tau_high": th,
        "tau_stage2": t2,
    }

    return {
        "engine_verified_parameters": verified_guard_params,
        "ablation_variants_strided_reconciled": ablation_summary,
        "stage_wise_component_breakdown_strided": {
            "dos_lexical_guard": summarize_latencies_ms(guard_ms_arr),
            "stage1_strided_onnx_int8": summarize_latencies_ms(s1_ms_arr),
            "stage2_amortized_across_all_queries": summarize_latencies_ms(s2_amortized_ms_arr),
            "stage2_ast_feature_extraction_on_escalated": summarize_latencies_ms(np.array(s2_ast_feat_ms) if s2_ast_feat_ms else np.zeros(1)),
            "stage2_onnx_int8_verifier_on_escalated": summarize_latencies_ms(np.array(s2_onnx_only_ms) if s2_onnx_only_ms else np.zeros(1)),
            "stage2_total_on_escalated": summarize_latencies_ms(np.array(s2_total_escalated_ms) if s2_total_escalated_ms else np.zeros(1)),
            "end_to_end_full_strided_cascade": summarize_latencies_ms(ref_lat),
        },
        "reconciled_imbalanced_100_1": bootstrap_metrics_95ci(
            df_imb["label"].to_numpy(dtype=np.int64),
            np.array(imb_preds, dtype=np.int64),
            np.array(imb_scores, dtype=np.float32),
            n_boot=1000,
        ),
    }


# ==============================================================================
# Part 2: Explicit Dynamic-Shape 4L Subword Transformer (Zero Reshape Baking!)
# ==============================================================================
def build_subword_vocab_from_train(train_queries: list[str], vocab_size: int = 4096) -> dict[str, int]:
    tok_re = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+|[^\s\w]")
    counts: dict[str, int] = {}
    for q in train_queries:
        for tok in tok_re.findall(q.lower()):
            counts[tok] = counts.get(tok, 0) + 1
    sorted_toks = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[: vocab_size - 2]
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for i, (tk, _) in enumerate(sorted_toks, start=2):
        vocab[tk] = i
    return vocab


class DynamicTransformerLayer(nn.Module):
    """ONNX-safe dynamic-axes Transformer Encoder layer with identical math & parameter count (198,272/layer)."""
    def __init__(self, d_model: int = 128, nhead: int = 4, dim_ff: int = 512, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.fc2 = nn.Linear(dim_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # Dynamic symbolic shapes: x is (B, S, D), attn_bias is (B, 1, 1, S)
        bsz = x.size(0)
        seq_len = x.size(1)

        q = self.q_proj(x).view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.nhead, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        probs = torch.softmax(scores, dim=-1)
        probs = self.drop(probs)

        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.nhead * self.head_dim)
        x = self.norm1(x + self.drop(self.out_proj(ctx)))
        ff = self.fc2(self.drop(F.gelu(self.fc1(x))))
        x = self.norm2(x + self.drop(ff))
        return x


class Clean4LSubwordTransformer(nn.Module):
    def __init__(self, vocab_size: int = 4096, max_len: int = 256, d_model: int = 128, nhead: int = 4, num_layers: int = 4):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([DynamicTransformerLayer(d_model, nhead, 512, 0.1) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        seq_len = input_ids.size(1)
        pos = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)

        # NaN-safe attention & mean-pooling mask over non-pad tokens
        valid = (input_ids != 0).to(x.dtype)
        # Ensure at least position 0 is unmasked if an all-PAD sequence is passed
        first_pos = (torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0) == 0).to(x.dtype)
        safe_valid = torch.clamp(valid + first_pos * (1.0 - torch.clamp(valid.sum(dim=1, keepdim=True), max=1.0)), max=1.0)
        attn_bias = (1.0 - safe_valid).unsqueeze(1).unsqueeze(2) * -10000.0

        for layer in self.layers:
            x = layer(x, attn_bias)

        denom = torch.clamp(safe_valid.sum(dim=1, keepdim=True), min=1.0)
        pooled = (x * safe_valid.unsqueeze(-1)).sum(dim=1) / denom
        return self.head(pooled).squeeze(-1)


def run_transformer_ort_audit_and_strided_parity(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    df_adv: pd.DataFrame,
    cfg: dict,
) -> dict:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_re = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+|[^\s\w]")

    tr_q = df_train["query"].fillna("").astype(str).tolist()
    tr_y = df_train["label"].to_numpy(dtype=np.float32)
    te_q = df_test["query"].fillna("").astype(str).tolist()
    te_y = df_test["label"].to_numpy(dtype=np.int64)
    adv_q = df_adv["query"].fillna("").astype(str).tolist()

    vocab = build_subword_vocab_from_train(tr_q, 4096)

    X_tr = np.zeros((len(tr_q), 256), dtype=np.int64)
    for i, q in enumerate(tr_q):
        for j, tk in enumerate(tok_re.findall(q.lower())[:256]):
            X_tr[i, j] = vocab.get(tk, 1)

    model = Clean4LSubwordTransformer().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    dl = DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(tr_y)), batch_size=32, shuffle=True)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    accum_steps = 8

    for _ in range(5):
        model.train()
        opt.zero_grad(set_to_none=True)
        for step_idx, (bx, by) in enumerate(dl, start=1):
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = crit(model(bx), by) / accum_steps
            scaler.scale(loss).backward()
            if step_idx % accum_steps == 0 or step_idx == len(dl):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)

    model.eval().cpu()
    del opt, scaler, dl
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fp32_dyn_path = ONNX_DIR / "v3_subword_transformer_4l_dyn_fp32.onnx"
    int8_dyn_path = ONNX_DIR / "v3_subword_transformer_4l_dyn_int8.onnx"

    # Non-1 batch & non-power-of-2 seq_len prevents constant-folding of batch*nhead or seq_len!
    dummy = torch.ones((2, 37), dtype=torch.long)
    export_kwargs = {
        "input_names": ["input_ids"],
        "output_names": ["logits"],
        "dynamic_axes": {"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch"}},
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(fp32_dyn_path), **export_kwargs)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    quantize_dynamic(
        str(fp32_dyn_path),
        str(int8_dyn_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    sess_int8_all = make_ort_session(int8_dyn_path, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    sess_int8_basic = make_ort_session(int8_dyn_path, ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)

    # Edge-case smoke check across arbitrary dynamic shapes before benchmarking
    for test_shape in ((1, 1), (1, 7), (1, 128), (1, 256), (5, 48)):
        chk = sess_int8_all.run(None, {"input_ids": np.ones(test_shape, dtype=np.int64)})[0]
        assert chk.shape[0] == test_shape[0] and not np.isnan(chk).any(), f"Dynamic shape smoke test failed: {test_shape}"

    def encode_batched_windows(win_strs: list[str], cap: int = 256) -> np.ndarray:
        tok_lists = [[vocab.get(tk, 1) for tk in tok_re.findall(ws.lower())[:cap]] for ws in win_strs]
        max_l = max(4, max((len(tl) for tl in tok_lists), default=4))
        mat = np.zeros((len(win_strs), max_l), dtype=np.int64)
        for r_i, tl in enumerate(tok_lists):
            for c_i, v_id in enumerate(tl):
                mat[r_i, c_i] = v_id
        return mat

    def eval_single_mode(sess: ort.InferenceSession, mode: str) -> dict:
        preds = np.zeros(len(te_y), dtype=np.int64)
        scores = np.zeros(len(te_y), dtype=np.float32)
        lats = np.zeros(len(te_y), dtype=np.float64)

        for q in te_q[:25]:
            ids = [vocab.get(tk, 1) for tk in tok_re.findall(q.lower())[:128]] or [1]
            sess.run(None, {"input_ids": np.array([ids], dtype=np.int64)})

        for i, q in enumerate(te_q):
            t0 = time.perf_counter_ns()
            if mode == "static_pad_256":
                toks = tok_re.findall(q.lower())[:256]
                arr = np.zeros((1, 256), dtype=np.int64)
                for j, tk in enumerate(toks):
                    arr[0, j] = vocab.get(tk, 1)
                lg = float(sess.run(None, {"input_ids": arr})[0].reshape(-1)[0])
                sc = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
            elif mode == "static_pad_128":
                toks = tok_re.findall(q.lower())[:128]
                arr = np.zeros((1, 128), dtype=np.int64)
                for j, tk in enumerate(toks):
                    arr[0, j] = vocab.get(tk, 1)
                lg = float(sess.run(None, {"input_ids": arr})[0].reshape(-1)[0])
                sc = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
            elif mode == "dynamic_unpadded_cap256":
                ids = [vocab.get(tk, 1) for tk in tok_re.findall(q.lower())[:256]] or [1]
                arr = np.array([ids], dtype=np.int64)
                lg = float(sess.run(None, {"input_ids": arr})[0].reshape(-1)[0])
                sc = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
            elif mode == "strided_multi_window_dynamic":
                c_wins = split_char_strided_windows(q, W_LEN, STRIDE)
                mat_w = encode_batched_windows(c_wins, cap=256)
                lgs_w = sess.run(None, {"input_ids": mat_w})[0].reshape(-1)
                max_lg = float(np.max(lgs_w))
                sc = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, max_lg))))
            else:
                raise ValueError(mode)
            t1 = time.perf_counter_ns()
            lats[i] = (t1 - t0) / 1e6
            scores[i] = sc
            preds[i] = 1 if sc >= 0.5 else 0

        return {
            "metrics": bootstrap_metrics_95ci(te_y, preds, scores, n_boot=500),
            "latency": summarize_latencies_ms(lats),
        }

    configs_out = {
        "int8_static_pad256_ort_basic": eval_single_mode(sess_int8_basic, "static_pad_256"),
        "int8_static_pad256_ort_all": eval_single_mode(sess_int8_all, "static_pad_256"),
        "int8_static_pad128_ort_all": eval_single_mode(sess_int8_all, "static_pad_128"),
        "int8_dynamic_len_cap256_ort_all": eval_single_mode(sess_int8_all, "dynamic_unpadded_cap256"),
        "int8_strided_multi_window_dynamic_ort_all": eval_single_mode(sess_int8_all, "strided_multi_window_dynamic"),
    }

    # Adversarial recall of Dynamic & Strided 4L Transformer on N=6,152
    adv_dyn_hits, adv_str_hits = 0, 0
    for qa in adv_q:
        ids_a = [vocab.get(tk, 1) for tk in tok_re.findall(qa.lower())[:256]] or [1]
        if float(sess_int8_all.run(None, {"input_ids": np.array([ids_a], dtype=np.int64)})[0].reshape(-1)[0]) >= 0.0:
            adv_dyn_hits += 1
        mat_aw = encode_batched_windows(split_char_strided_windows(qa, W_LEN, STRIDE), cap=256)
        if float(np.max(sess_int8_all.run(None, {"input_ids": mat_aw})[0].reshape(-1))) >= 0.0:
            adv_str_hits += 1

    configs_out["int8_dynamic_len_cap256_ort_all"]["adversarial_6152_recall_cp95"] = clopper_pearson_95ci(adv_dyn_hits, len(adv_q))
    configs_out["int8_strided_multi_window_dynamic_ort_all"]["adversarial_6152_recall_cp95"] = clopper_pearson_95ci(adv_str_hits, len(adv_q))

    # Prefix-Padding Parity Sweep (0 B .. 4,096 B, batched strided windows for BOTH Cascade & Transformer!)
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])
    eng_strided = CascadeSQLOnnxEngine(tl, th, t2, window_mode="strided_multi_window")
    eng_single = CascadeSQLOnnxEngine(tl, th, t2, window_mode="naive_truncated_256")

    sqli_1000 = df_test[df_test["label"] == 1].iloc[:1000].reset_index(drop=True)
    padding_parity = {}

    for pad_bytes in (0, 256, 512, 1024, 2048, 4096):
        cas_str_hit, cas_sng_hit, tr_sng_hit, tr_str_hit = 0, 0, 0, 0
        cas_str_lat, tr_str_lat, win_counts = [], [], []

        for idx, row in enumerate(sqli_1000.itertuples(index=False)):
            prefix = build_benign_sql_prefix(pad_bytes, idx)
            pq = craft_tail_injected_query(prefix, str(row.query))
            d = str(row.dialect)

            r_cs = eng_strided.inspect_single_query_timed(pq, d)
            cas_str_hit += int(r_cs["pred"] == 1)
            cas_str_lat.append(float(r_cs["total_ms"]))
            win_counts.append(int(r_cs["windows_evaluated"]))

            r_cn = eng_single.inspect_single_query_timed(pq, d)
            cas_sng_hit += int(r_cn["pred"] == 1)

            ids_n = [vocab.get(tk, 1) for tk in tok_re.findall(pq[:256].lower())[:256]] or [1]
            lg_n = float(sess_int8_all.run(None, {"input_ids": np.array([ids_n], dtype=np.int64)})[0].reshape(-1)[0])
            if lg_n >= 0.0:
                tr_sng_hit += 1

            t_ts0 = time.perf_counter_ns()
            if check_dos_guard(pq):
                max_lg = 10.0
            else:
                c_wins = split_char_strided_windows(pq, W_LEN, STRIDE)
                mat_w = encode_batched_windows(c_wins, cap=256)
                lgs_w = sess_int8_all.run(None, {"input_ids": mat_w})[0].reshape(-1)
                max_lg = float(np.max(lgs_w))
            t_ts1 = time.perf_counter_ns()
            if max_lg >= 0.0:
                tr_str_hit += 1
            tr_str_lat.append((t_ts1 - t_ts0) / 1e6)

        padding_parity[f"pad_{pad_bytes}B"] = {
            "pad_bytes": pad_bytes,
            "n_attacks": 1000,
            "mean_windows_k": round(float(np.mean(win_counts)), 2),
            "cascade_single_window_recall_cp95": clopper_pearson_95ci(cas_sng_hit, 1000),
            "cascade_strided_recall_cp95": clopper_pearson_95ci(cas_str_hit, 1000),
            "cascade_strided_latency": summarize_latencies_ms(np.array(cas_str_lat)),
            "transformer_naive256_recall_cp95": clopper_pearson_95ci(tr_sng_hit, 1000),
            "transformer_strided_recall_cp95": clopper_pearson_95ci(tr_str_hit, 1000),
            "transformer_strided_latency": summarize_latencies_ms(np.array(tr_str_lat)),
            "speedup_cascade_vs_strided_transformer_mean": round(
                float(np.mean(tr_str_lat)) / max(1e-6, float(np.mean(cas_str_lat))), 2
            ),
        }

    return {
        "model_params": int(n_params),
        "onnx_int8_size_bytes": int8_dyn_path.stat().st_size,
        "onnx_int8_sha256": sha256_of(int8_dyn_path),
        "ort_configuration_sweep": configs_out,
        "prefix_padding_strided_parity_1000": padding_parity,
    }


# ==============================================================================
# Part 3: Pretrained Distilled BERT (TinyBERT-2L & BERT-Mini-4L INT8) (Cat. D)
# ==============================================================================
class HFSQLDataset(Dataset):
    def __init__(self, encodings: dict, labels: np.ndarray):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": torch.tensor(self.input_ids[idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.attention_mask[idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def finetune_and_benchmark_pretrained_hf_int8(
    hf_model_id: str,
    tag_slug: str,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    df_adv: pd.DataFrame,
    epochs: int = 3,
    max_seq_len: int = 128,
) -> dict:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id, use_fast=True)
    except Exception:
        # Legacy BERT-Tiny/TinyBERT repos omit tokenizer.json but share exact 30,522 bert-base-uncased WordPiece vocab
        tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased", use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_id, num_labels=2, attn_implementation="eager"
    ).to(device)
    assert int(model.config.vocab_size) == int(tokenizer.vocab_size), (
        f"Vocab mismatch: model={model.config.vocab_size} vs tokenizer={tokenizer.vocab_size}"
    )
    n_params = sum(p.numel() for p in model.parameters())

    tr_q = df_train["query"].fillna("").astype(str).tolist()
    tr_y = df_train["label"].to_numpy(dtype=np.int64)
    te_q = df_test["query"].fillna("").astype(str).tolist()
    te_y = df_test["label"].to_numpy(dtype=np.int64)
    adv_q = df_adv["query"].fillna("").astype(str).tolist()

    tr_enc = tokenizer(tr_q, truncation=True, padding="max_length", max_length=max_seq_len)
    ds_tr = HFSQLDataset(tr_enc, tr_y)
    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
    hf_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        for s_i, batch in enumerate(dl_tr, start=1):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                )
                loss_hf = out.loss / 2.0
            hf_scaler.scale(loss_hf).backward()
            if s_i % 2 == 0 or s_i == len(dl_tr):
                hf_scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                hf_scaler.step(opt)
                hf_scaler.update()
                opt.zero_grad(set_to_none=True)
    del opt, hf_scaler, dl_tr

    model.eval().cpu()

    class LogitOnlyWrapper(nn.Module):
        def __init__(self, hf_m: nn.Module):
            super().__init__()
            self.hf_m = hf_m

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.hf_m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapped = LogitOnlyWrapper(model).eval()
    fp32_p = ONNX_DIR / f"v3_pretrained_{tag_slug}_fp32.onnx"
    int8_p = ONNX_DIR / f"v3_pretrained_{tag_slug}_int8.onnx"

    # Trace with non-1 batch and non-power-of-2 seq_len for clean symbolic dynamic axes
    d_ids = torch.ones((2, 37), dtype=torch.long)
    d_msk = torch.ones((2, 37), dtype=torch.long)
    exp_kw = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["logits"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq_len"},
            "attention_mask": {0: "batch", 1: "seq_len"},
            "logits": {0: "batch"},
        },
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        exp_kw["dynamo"] = False
    torch.onnx.export(wrapped, (d_ids, d_msk), str(fp32_p), **exp_kw)
    quantize_dynamic(
        str(fp32_p),
        str(int8_p),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    del model, wrapped
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sess = make_ort_session(int8_p, ort.GraphOptimizationLevel.ORT_ENABLE_ALL)

    # Dynamic shape smoke check before full run
    for s_chk in ((1, 5), (1, 64), (1, 128), (3, 29)):
        o_chk = sess.run(None, {"input_ids": np.ones(s_chk, dtype=np.int64), "attention_mask": np.ones(s_chk, dtype=np.int64)})[0]
        assert o_chk.shape == (s_chk[0], 2) and not np.isnan(o_chk).any()

    for q in te_q[:20]:
        enc = tokenizer(q, truncation=True, max_length=max_seq_len, return_tensors="np")
        sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})

    preds = np.zeros(len(te_y), dtype=np.int64)
    scores = np.zeros(len(te_y), dtype=np.float32)
    lats = np.zeros(len(te_y), dtype=np.float64)

    for i, q in enumerate(te_q):
        t0 = time.perf_counter_ns()
        enc = tokenizer(q, truncation=True, max_length=max_seq_len, return_tensors="np")
        lgs = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        t1 = time.perf_counter_ns()
        lats[i] = (t1 - t0) / 1e6
        diff = float(lgs[1] - lgs[0])
        sc = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, diff))))
        scores[i] = sc
        preds[i] = 1 if sc >= 0.5 else 0

    adv_hits = 0
    for q in adv_q:
        enc = tokenizer(q, truncation=True, max_length=max_seq_len, return_tensors="np")
        lgs = sess.run(
            None,
            {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            },
        )[0][0]
        if float(lgs[1]) >= float(lgs[0]):
            adv_hits += 1

    return {
        "hf_model_id": hf_model_id,
        "parameters": int(n_params),
        "max_seq_len_dynamic_cap": max_seq_len,
        "onnx_int8_size_bytes": int8_p.stat().st_size,
        "onnx_int8_sha256": sha256_of(int8_p),
        "held_out_test": bootstrap_metrics_95ci(te_y, preds, scores, n_boot=500),
        "adversarial_6152_recall_cp95": clopper_pearson_95ci(adv_hits, len(adv_q)),
        "latency_dynamic_ort_all": summarize_latencies_ms(lats),
    }


# ==============================================================================
# Part 4: Fair sqlglot Structural Baseline (Raw vs Template-Wrapped Mode, Cat. D)
# ==============================================================================
def evaluate_fair_sqlglot_modes(df_test: pd.DataFrame) -> dict:
    qs = df_test["query"].fillna("").astype(str).tolist()
    ds = df_test["dialect"].fillna("mysql").astype(str).tolist()
    ys = df_test["label"].to_numpy(dtype=np.int64)
    is_full = np.array([bool(SQL_START_VERB_RE.search(q)) for q in qs], dtype=bool)

    raw_preds = np.zeros(len(ys), dtype=np.int64)
    wrap_preds = np.zeros(len(ys), dtype=np.int64)
    wrap_lats = np.zeros(len(ys), dtype=np.float64)

    def inspect_ast_structural(sql_stmt: str, sg_dial: str, wrapped: bool) -> int:
        try:
            trees = sqlglot.parse(sql_stmt, read=sg_dial, error_level=sqlglot.ErrorLevel.RAISE)
        except Exception:
            return 1
        if not trees or len(trees) > 1:
            return 1
        tree = trees[0]
        if tree is None:
            return 1
        sql_norm = tree.sql(dialect=sg_dial).lower()
        if wrapped:
            if " union " in sql_norm or sql_norm.count("select ") > 1:
                return 1
            if any(fn in sql_norm for fn in ("sleep(", "pg_sleep(", "benchmark(", "extractvalue(", "updatexml(", "information_schema")):
                return 1
            where_node = tree.find(sqlglot.exp.Where)
            if where_node is not None and (where_node.find(sqlglot.exp.Or) or where_node.find(sqlglot.exp.And)):
                return 1
            return 0
        else:
            if any(fn in sql_norm for fn in ("sleep(", "pg_sleep(", "benchmark(", "extractvalue(", "updatexml(", "information_schema", "pg_catalog")):
                return 1
            for or_node in tree.find_all(sqlglot.exp.Or):
                r_txt = or_node.right.sql().strip()
                if "=" in r_txt:
                    lhs, rhs = [x.strip() for x in r_txt.split("=", 1)]
                    if lhs == rhs:
                        return 1
            return 0

    for i, (q, d) in enumerate(zip(qs, ds)):
        sg_d = "postgres" if d == "postgresql" else "mysql"
        raw_preds[i] = inspect_ast_structural(q, sg_d, wrapped=False)

        t0 = time.perf_counter_ns()
        if is_full[i]:
            wrap_preds[i] = inspect_ast_structural(q, sg_d, wrapped=False)
        else:
            wrapped_sql = f"SELECT 1 FROM app_records WHERE input_param = '{q}'"
            wrap_preds[i] = inspect_ast_structural(wrapped_sql, sg_d, wrapped=True)
        wrap_lats[i] = (time.perf_counter_ns() - t0) / 1e6

    return {
        "raw_unwrapped_mode": bootstrap_metrics_95ci(ys, raw_preds, None, n_boot=500),
        "full_sql_statements_only_subset": bootstrap_metrics_95ci(ys[is_full], raw_preds[is_full], None, n_boot=500),
        "fair_parameter_wrapped_mode": {
            "metrics": bootstrap_metrics_95ci(ys, wrap_preds, None, n_boot=500),
            "latency": summarize_latencies_ms(wrap_lats),
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))
    df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_imb = pd.read_csv(IMB_CSV, low_memory=False)
    df_adv = pd.read_csv(ADV_CSV, low_memory=False)

    c1_p = LOGS_DIR / "_cache_v3_step2_part1.json"
    c2_p = LOGS_DIR / "_cache_v3_step2_part2.json"
    c3a_p = LOGS_DIR / "_cache_v3_step2_part3_tinybert.json"
    c3b_p = LOGS_DIR / "_cache_v3_step2_part3_distilbert.json"

    if c1_p.exists():
        print("[1/4] Loading cached Part 1 (Reconciled Strided Ablation)...", flush=True)
        part1 = json.loads(c1_p.read_text(encoding="utf-8"))
    else:
        print("[1/4] Running Reconciled Strided Ablation & Stage-Wise Micro-Breakdown (N=9,920)...", flush=True)
        part1 = run_reconciled_ablation_and_stage_breakdown(df_test, df_imb, df_adv, cfg)
        c1_p.write_text(json.dumps(part1, indent=2), encoding="utf-8")

    if c2_p.exists():
        print("[2/4] Loading cached Part 2 (4L Subword Transformer ORT & Strided Parity)...", flush=True)
        part2 = json.loads(c2_p.read_text(encoding="utf-8"))
    else:
        print("[2/4] Auditing 4L Subword Transformer ORT Configs (Static 256/128 vs Dynamic vs Strided) & Padding Sweep...", flush=True)
        part2 = run_transformer_ort_audit_and_strided_parity(df_train, df_test, df_adv, cfg)
        c2_p.write_text(json.dumps(part2, indent=2), encoding="utf-8")

    if c3a_p.exists():
        print("[3a/4] Loading cached TinyBERT INT8 benchmark...", flush=True)
        hf_tiny2l = json.loads(c3a_p.read_text(encoding="utf-8"))
    else:
        print("[3a/4] Fine-tuning Pretrained TinyBERT (huawei-noah/TinyBERT_General_4L_312D -> ONNX INT8)...", flush=True)
        hf_tiny2l = finetune_and_benchmark_pretrained_hf_int8(
            "huawei-noah/TinyBERT_General_4L_312D", "tinybert_4l_312d", df_train, df_test, df_adv, epochs=3, max_seq_len=128
        )
        c3a_p.write_text(json.dumps(hf_tiny2l, indent=2), encoding="utf-8")

    if c3b_p.exists():
        print("[3b/4] Loading cached DistilBERT INT8 benchmark...", flush=True)
        hf_mini4l = json.loads(c3b_p.read_text(encoding="utf-8"))
    else:
        print("[3b/4] Fine-tuning Pretrained DistilBERT (distilbert/distilbert-base-uncased -> ONNX INT8)...", flush=True)
        hf_mini4l = finetune_and_benchmark_pretrained_hf_int8(
            "distilbert/distilbert-base-uncased", "distilbert_6l_768d", df_train, df_test, df_adv, epochs=2, max_seq_len=128
        )
        c3b_p.write_text(json.dumps(hf_mini4l, indent=2), encoding="utf-8")

    print("[4/4] Evaluating Fair sqlglot Structural Parser & OWASP CRS v4 PL1/PL2 Reference...", flush=True)
    part4 = evaluate_fair_sqlglot_modes(df_test)

    crs_pl1 = OwaspCrsV4Baseline(anomaly_threshold=5)
    crs_pl2 = OwaspCrsV4Baseline(anomaly_threshold=1)
    qs = df_test["query"].fillna("").astype(str).tolist()

    pl1_lat, pl2_lat = [], []
    for q in qs:
        t0 = time.perf_counter_ns()
        crs_pl1.inspect_query(q)
        pl1_lat.append((time.perf_counter_ns() - t0) / 1e6)
        t1 = time.perf_counter_ns()
        crs_pl2.inspect_query(q)
        pl2_lat.append((time.perf_counter_ns() - t1) / 1e6)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "reconciled_ablation_and_stage_breakdown": part1,
        "subword_transformer_ort_and_strided_parity": part2,
        "pretrained_distilled_transformers_int8": {
            "tinybert_4l_int8": hf_tiny2l,
            "distilbert_6l_int8": hf_mini4l,
        },
        "fair_sqlglot_modes": part4,
        "crs_latency_reference": {
            "pl1": summarize_latencies_ms(np.array(pl1_lat)),
            "pl2": summarize_latencies_ms(np.array(pl2_lat)),
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for _cp in (c1_p, c2_p, c3a_p, c3b_p):
        if _cp.exists():
            _cp.unlink()

    ab = part1["ablation_variants_strided_reconciled"]
    print(json.dumps({
        "status": "STEP2_COMPLETE",
        "wall_time_sec": report["wall_time_sec"],
        "engine_params": part1["engine_verified_parameters"],
        "full_strided_cascade": {
            "f1": ab["full_cascade_strided_int8"]["metrics"]["f1"],
            "fpr": ab["full_cascade_strided_int8"]["metrics"]["fpr"],
            "adv_recall": ab["full_cascade_strided_int8"]["adversarial_6152_recall_cp95"]["point"],
            "mean_ms": ab["full_cascade_strided_int8"]["latency"]["mean_ms"],
            "p99_ms": ab["full_cascade_strided_int8"]["latency"]["p99_ms"],
        },
        "stage_breakdown_mean_ms": {
            k: v["mean_ms"] for k, v in part1["stage_wise_component_breakdown_strided"].items()
        },
        "transformer_ort_mean_ms": {
            k: v["latency"]["mean_ms"] for k, v in part2["ort_configuration_sweep"].items()
        },
        "padding_4096B_parity": {
            "cascade_strided_mean_ms": part2["prefix_padding_strided_parity_1000"]["pad_4096B"]["cascade_strided_latency"]["mean_ms"],
            "transformer_strided_mean_ms": part2["prefix_padding_strided_parity_1000"]["pad_4096B"]["transformer_strided_latency"]["mean_ms"],
            "speedup": part2["prefix_padding_strided_parity_1000"]["pad_4096B"]["speedup_cascade_vs_strided_transformer_mean"],
        },
        "pretrained_hf_int8": {
            "tinybert_4l_int8": {"f1": hf_tiny2l["held_out_test"]["f1"], "adv_recall": hf_tiny2l["adversarial_6152_recall_cp95"]["point"], "mean_ms": hf_tiny2l["latency_dynamic_ort_all"]["mean_ms"]},
            "distilbert_6l_int8": {"f1": hf_mini4l["held_out_test"]["f1"], "adv_recall": hf_mini4l["adversarial_6152_recall_cp95"]["point"], "mean_ms": hf_mini4l["latency_dynamic_ort_all"]["mean_ms"]},
        },
        "fair_sqlglot_fpr": {
            "raw_unwrapped": part4["raw_unwrapped_mode"]["fpr"],
            "full_sql_only": part4["full_sql_statements_only_subset"]["fpr"],
            "parameter_wrapped": part4["fair_parameter_wrapped_mode"]["metrics"]["fpr"],
            "parameter_wrapped_f1": part4["fair_parameter_wrapped_mode"]["metrics"]["f1"],
        },
        "log_sha256": sha256_of(OUT_JSON),
    }, indent=2))


if __name__ == "__main__":
    main()