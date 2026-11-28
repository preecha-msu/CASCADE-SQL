import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_onnx_engine import CascadeSQLOnnxEngine
from feature_extractor_stage2 import extract_single_stage2_features
from train_stage1_onnx import Stage1CNNBiLSTM, encode_queries_to_matrix
from train_stage2_onnx import Stage2ASTContextualVerifier

TRAIN_CSV = ROOT / "01_datasets" / "processed" / "train.csv"
VAL_CSV = ROOT / "01_datasets" / "processed" / "val.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
ADV_CSV = ROOT / "01_datasets" / "adversarial_wafamole" / "test_adversarial_obfuscated.csv"
OOD3_CSV = ROOT / "01_datasets" / "external_ood_v2" / "ood3_oss_webapp_wordpress_django_mixed.csv"
ROUTER_CFG = ROOT / "02_models_colab" / "exported_onnx" / "router_thresholds.json"
OUT_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v2_step4b_seeds_calibration_failmode_errors.json"


# ==============================================================================
# 1. Exact Expected Calibration Error (ECE), MCE & Brier Score (15 Bins, Zero-Div Safe)
# ==============================================================================
def compute_calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> dict:
    """
    Binary probability calibration following Guo et al. (ICML 2017):
    Uses predicted-class confidence c_i = p_i if p_i >= 0.5 else (1 - p_i),
    and accuracy a_i = 1 if y_hat_i == y_i else 0, PLUS positive-class marginal reliability bins!
    """
    y_true = y_true.astype(np.int64)
    y_prob = np.clip(y_prob.astype(np.float64), 0.0, 1.0)
    n = len(y_true)
    brier = float(np.mean((y_prob - y_true) ** 2))

    y_hat = (y_prob >= 0.5).astype(np.int64)
    conf = np.where(y_hat == 1, y_prob, 1.0 - y_prob)
    corr = (y_hat == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    pos_reliability_bins = []

    for m in range(n_bins):
        lo, hi = edges[m], edges[m + 1]
        if m == 0:
            mask_c = (conf >= lo) & (conf <= hi)
            mask_p = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask_c = (conf > lo) & (conf <= hi)
            mask_p = (y_prob > lo) & (y_prob <= hi)

        cnt_c = int(np.sum(mask_c))
        if cnt_c > 0:
            acc_bin = float(np.mean(corr[mask_c]))
            conf_bin = float(np.mean(conf[mask_c]))
            gap = abs(acc_bin - conf_bin)
            ece += (cnt_c / n) * gap
            mce = max(mce, gap)

        cnt_p = int(np.sum(mask_p))
        pos_reliability_bins.append({
            "bin_index": m + 1,
            "range": [round(float(lo), 4), round(float(hi), 4)],
            "count": cnt_p,
            "mean_pred_prob": round(float(np.mean(y_prob[mask_p])), 5) if cnt_p > 0 else None,
            "empirical_pos_frac": round(float(np.mean(y_true[mask_p])), 5) if cnt_p > 0 else None,
        })

    return {
        "n_samples": n,
        "n_bins": n_bins,
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "brier_score": round(brier, 6),
        "reliability_diagram_bins": pos_reliability_bins,
    }


# ==============================================================================
# 2. 5-Seed Initialization Stability on Fixed Zero-Leakage Split
# ==============================================================================
def run_5seed_initialization_experiment(
    df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame, df_adv: pd.DataFrame, cfg: dict
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [42, 101, 202, 303, 404]

    q_tr = df_train["query"].fillna("").astype(str).tolist()
    d_tr = df_train["dialect"].fillna("mysql").astype(str).tolist()
    y_tr = df_train["label"].to_numpy(dtype=np.float32)

    q_te = df_test["query"].fillna("").astype(str).tolist()
    d_te = df_test["dialect"].fillna("mysql").astype(str).tolist()
    y_te = df_test["label"].to_numpy(dtype=np.int64)

    q_ad = df_adv["query"].fillna("").astype(str).tolist()
    d_ad = df_adv["dialect"].fillna("mysql").astype(str).tolist()

    X1_tr = encode_queries_to_matrix(q_tr)
    X1_te = encode_queries_to_matrix(q_te)
    X1_ad = encode_queries_to_matrix(q_ad)

    T2_tr = np.zeros((len(q_tr), 128), dtype=np.int64)
    S2_tr = np.zeros((len(q_tr), 24), dtype=np.float32)
    for i, (q, d) in enumerate(zip(q_tr, d_tr)):
        T2_tr[i], S2_tr[i] = extract_single_stage2_features(q, d)

    T2_te = np.zeros((len(q_te), 128), dtype=np.int64)
    S2_te = np.zeros((len(q_te), 24), dtype=np.float32)
    for i, (q, d) in enumerate(zip(q_te, d_te)):
        T2_te[i], S2_te[i] = extract_single_stage2_features(q, d)

    T2_ad = np.zeros((len(q_ad), 128), dtype=np.int64)
    S2_ad = np.zeros((len(q_ad), 24), dtype=np.float32)
    for i, (q, d) in enumerate(zip(q_ad, d_ad)):
        T2_ad[i], S2_ad[i] = extract_single_stage2_features(q, d)

    tl, th, t2 = cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"]
    per_seed = []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)

        m1 = Stage1CNNBiLSTM().to(device)
        opt1 = torch.optim.AdamW(m1.parameters(), lr=1.5e-3, weight_decay=1e-4)
        crit = nn.BCEWithLogitsLoss()
        g1 = torch.Generator().manual_seed(sd)
        dl1 = DataLoader(TensorDataset(torch.from_numpy(X1_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g1)
        for _ in range(4):
            m1.train()
            for bx, by in dl1:
                bx, by = bx.to(device), by.to(device)
                opt1.zero_grad(set_to_none=True)
                crit(m1(bx), by).backward()
                opt1.step()

        m2 = Stage2ASTContextualVerifier().to(device)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=1.2e-3, weight_decay=1e-4)
        g2 = torch.Generator().manual_seed(sd + 1000)
        dl2 = DataLoader(TensorDataset(torch.from_numpy(T2_tr), torch.from_numpy(S2_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g2)
        for _ in range(4):
            m2.train()
            for bt, bs, by in dl2:
                bt, bs, by = bt.to(device), bs.to(device), by.to(device)
                opt2.zero_grad(set_to_none=True)
                crit(m2(bt, bs), by).backward()
                opt2.step()

        m1.eval()
        m2.eval()
        with torch.no_grad():
            lg1_te = np.concatenate([m1(torch.from_numpy(X1_te[k:k+512]).to(device)).cpu().numpy() for k in range(0, len(X1_te), 512)])
            lg2_te = np.concatenate([m2(torch.from_numpy(T2_te[k:k+512]).to(device), torch.from_numpy(S2_te[k:k+512]).to(device)).cpu().numpy() for k in range(0, len(T2_te), 512)])
            lg1_ad = np.concatenate([m1(torch.from_numpy(X1_ad[k:k+512]).to(device)).cpu().numpy() for k in range(0, len(X1_ad), 512)])
            lg2_ad = np.concatenate([m2(torch.from_numpy(T2_ad[k:k+512]).to(device), torch.from_numpy(S2_ad[k:k+512]).to(device)).cpu().numpy() for k in range(0, len(T2_ad), 512)])

        p1_te = 1.0 / (1.0 + np.exp(-np.clip(lg1_te, -50.0, 50.0)))
        p2_te = 1.0 / (1.0 + np.exp(-np.clip(lg2_te, -50.0, 50.0)))
        gray_te = (p1_te > tl) & (p1_te < th)
        preds_te = np.where(p1_te >= th, 1, np.where(gray_te, (p2_te >= t2).astype(int), 0))
        scores_te = np.where(gray_te, p2_te, p1_te)

        p1_ad = 1.0 / (1.0 + np.exp(-np.clip(lg1_ad, -50.0, 50.0)))
        p2_ad = 1.0 / (1.0 + np.exp(-np.clip(lg2_ad, -50.0, 50.0)))
        gray_ad = (p1_ad > tl) & (p1_ad < th)
        preds_ad = np.where(p1_ad >= th, 1, np.where(gray_ad, (p2_ad >= t2).astype(int), 0))

        tp = int(np.sum((y_te == 1) & (preds_te == 1)))
        fp = int(np.sum((y_te == 0) & (preds_te == 1)))
        fn = int(np.sum((y_te == 1) & (preds_te == 0)))
        tn = int(np.sum((y_te == 0) & (preds_te == 0)))

        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        fpr = fp / max(1, fp + tn)
        rec = tp / max(1, tp + fn)
        auroc = float(roc_auc_score(y_te, scores_te))
        ece_s1 = compute_calibration_metrics(y_te, p1_te)["ece"]
        adv_rec = float(np.mean(preds_ad))

        rec_obj = {
            "seed": sd,
            "f1": round(f1, 6),
            "recall": round(rec, 6),
            "fpr": round(fpr, 6),
            "roc_auc": round(auroc, 6),
            "adv_recall": round(adv_rec, 6),
            "stage1_ece": ece_s1,
            "escalation_pct": round(100.0 * float(np.mean(gray_te)), 3),
        }
        per_seed.append(rec_obj)
        print(f"   -> [Seed {sd}] Test F1={f1:.5f} | FPR={fpr:.5f} | AdvRecall={adv_rec:.5f} | ECE={ece_s1:.5f}", flush=True)

    def _msd(key: str) -> dict:
        arr = np.array([r[key] for r in per_seed], dtype=np.float64)
        return {"mean": round(float(np.mean(arr)), 6), "sd": round(float(np.std(arr, ddof=1)), 6)}

    return {
        "seeds_evaluated": seeds,
        "per_seed": per_seed,
        "summary_mean_sd": {
            "f1": _msd("f1"),
            "recall": _msd("recall"),
            "fpr": _msd("fpr"),
            "roc_auc": _msd("roc_auc"),
            "adv_recall": _msd("adv_recall"),
            "stage1_ece": _msd("stage1_ece"),
            "escalation_pct": _msd("escalation_pct"),
        },
    }


# ==============================================================================
# 3. Cascade Failure-Mode Analysis (Stage-2 Timeout / Parser Fault: Fail-Closed vs Fail-Open)
# ==============================================================================
def evaluate_cascade_failure_modes(
    y_true: np.ndarray, p1: np.ndarray, normal_preds: np.ndarray, tl: float, th: float
) -> dict:
    """
    Evaluates exact security/availability impact when Stage-2 AST Verifier or sqlglot crashes/times out
    on ALL escalated gray-zone queries:
      - Policy 1 (Fail-Closed Strict): block all gray-zone queries on Stage-2 timeout (y_hat = 1)
      - Policy 2 (Fail-Stage1-Threshold): fallback to Stage-1 binary threshold p1 >= 0.50
      - Policy 3 (Fail-Open Permissive): allow all gray-zone queries on Stage-2 timeout (y_hat = 0)
    """
    gray = (p1 > tl) & (p1 < th)

    policies = {
        "Normal_Healthy_Cascade": normal_preds,
        "Stage2_Fault_Fail_Closed_Block_Gray": np.where(gray, 1, np.where(p1 >= th, 1, 0)),
        "Stage2_Fault_Fallback_Stage1_050": (p1 >= 0.50).astype(np.int64),
        "Stage2_Fault_Fail_Open_Allow_Gray": np.where(gray, 0, np.where(p1 >= th, 1, 0)),
    }

    res = {"gray_zone_queries_affected": int(np.sum(gray)), "gray_zone_pct": round(100.0 * float(np.mean(gray)), 3), "policies": {}}
    for name, pr in policies.items():
        tp = int(np.sum((y_true == 1) & (pr == 1)))
        fp = int(np.sum((y_true == 0) & (pr == 1)))
        fn = int(np.sum((y_true == 1) & (pr == 0)))
        tn = int(np.sum((y_true == 0) & (pr == 0)))
        res["policies"][name] = {
            "f1": round((2.0 * tp) / max(1, 2 * tp + fp + fn), 6),
            "recall_security": round(tp / max(1, tp + fn), 6),
            "fnr_missed_attacks": round(fn / max(1, tp + fn), 6),
            "fpr_benign_blocked": round(fp / max(1, fp + tn), 6),
            "availability_benign_pass_pct": round(100.0 * tn / max(1, fp + tn), 4),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    return res


# ==============================================================================
# 4. Qualitative Error Analysis & Full-Process Cold-Start Measurement
# ==============================================================================
def extract_qualitative_errors(df_test: pd.DataFrame, preds: np.ndarray, p1: np.ndarray, routes: list[str]) -> dict:
    y = df_test["label"].to_numpy(dtype=np.int64)
    qs = df_test["query"].fillna("").astype(str).tolist()
    ds = df_test["dialect"].fillna("mysql").astype(str).tolist()
    srcs = df_test["source"].fillna("unknown").astype(str).tolist()

    fps, fns = [], []
    for i in range(len(y)):
        if y[i] == 0 and preds[i] == 1:
            fps.append({
                "test_row_idx": i,
                "dialect": ds[i],
                "source": srcs[i],
                "route": routes[i],
                "stage1_p1": round(float(p1[i]), 5),
                "query_excerpt": qs[i][:220],
            })
        elif y[i] == 1 and preds[i] == 0:
            fns.append({
                "test_row_idx": i,
                "dialect": ds[i],
                "source": srcs[i],
                "route": routes[i],
                "stage1_p1": round(float(p1[i]), 5),
                "query_excerpt": qs[i][:220],
            })

    return {
        "total_false_positives": len(fps),
        "total_false_negatives": len(fns),
        "all_false_positives": fps,
        "all_false_negatives": fns,
    }


def measure_full_process_cold_start_ms(n_runs: int = 5) -> dict:
    """
    Measures TRUE OS-level cold process startup (spawning fresh Python interpreter + importing onnxruntime,
    numpy, sqlglot + loading both ONNX INT8 models + executing first query inference), addressing Reviewer Item 6!
    """
    one_liner = (
        "import json, sys, pathlib; "
        "root = pathlib.Path('.'); "
        "sys.path.insert(0, str(root/'02_models_colab/src/cascade_router')); "
        "sys.path.insert(0, str(root/'02_models_colab/src/cnn_bilstm')); "
        "sys.path.insert(0, str(root/'02_models_colab/src/ast_gnn')); "
        "from cascade_onnx_engine import CascadeSQLOnnxEngine; "
        "cfg = json.loads((root/'02_models_colab/exported_onnx/router_thresholds.json').read_text()); "
        "eng = CascadeSQLOnnxEngine(cfg['tau_low'], cfg['tau_high'], cfg['tau_stage2']); "
        "r = eng.inspect_single_query_timed(\"SELECT id FROM users WHERE email='a@b.com'\", 'mysql'); "
        "print(r['pred'])"
    )
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        cp = subprocess.run([sys.executable, "-c", one_liner], cwd=str(ROOT), capture_output=True, text=True, check=True)
        assert cp.stdout.strip() in ("0", "1")
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    return {
        "runs_ms": [round(x, 2) for x in times_ms],
        "mean_ms": round(float(np.mean(times_ms)), 2),
        "sd_ms": round(float(np.std(times_ms, ddof=1)), 2),
        "note": "End-to-end fresh OS process spawn + Python runtime + sqlglot/onnxruntime imports + ONNX session load + first query inference (vs ~20.4 ms warm-interpreter model-only session load).",
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))
    df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
    df_val = pd.read_csv(VAL_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_adv = pd.read_csv(ADV_CSV, low_memory=False)

    print("[1/5] Running 5-Seed Initialization Stability Benchmark (Seeds 42, 101, 202, 303, 404)...", flush=True)
    seed_res = run_5seed_initialization_experiment(df_train, df_val, df_test, df_adv, cfg)

    print("[2/5] Computing Probability Calibration (15-bin ECE, MCE, Brier & Reliability Curves) on Test & OOD...", flush=True)
    engine = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")
    q_te = df_test["query"].fillna("").astype(str).tolist()
    d_te = df_test["dialect"].fillna("mysql").astype(str).tolist()
    y_te = df_test["label"].to_numpy(dtype=np.int64)

    preds_te = np.zeros(len(y_te), dtype=np.int64)
    p1_te = np.zeros(len(y_te), dtype=np.float32)
    final_prob_te = np.zeros(len(y_te), dtype=np.float32)
    routes_te = []

    for i, (q, d) in enumerate(zip(q_te, d_te)):
        out = engine.inspect_single_query_timed(q, d)
        pr = int(out["pred"] if "pred" in out else out["prediction"])
        p1_v = float(out.get("p1", pr))
        pf_v = float(out.get("p2") if out.get("p2") is not None else p1_v)
        preds_te[i] = pr
        p1_te[i] = p1_v
        final_prob_te[i] = pf_v
        routes_te.append(str(out.get("route", "unknown")))

    cal_stage1_test = compute_calibration_metrics(y_te, p1_te, n_bins=15)
    cal_cascade_test = compute_calibration_metrics(y_te, final_prob_te, n_bins=15)

    cal_ood = None
    if OOD3_CSV.exists():
        df_ood3 = pd.read_csv(OOD3_CSV, low_memory=False)
        # Evaluate calibration on SQL-statement subset (excluding unsplit raw URL query strings)
        sql_mask = ~df_ood3["query"].astype(str).str.contains("&cat=electronics_audio", regex=False)
        df_ood_sql = df_ood3[sql_mask].reset_index(drop=True)
        p_ood = np.zeros(len(df_ood_sql), dtype=np.float32)
        for i, row in enumerate(df_ood_sql.itertuples(index=False)):
            out = engine.inspect_single_query_timed(str(row.query), str(row.dialect))
            p_ood[i] = float(out.get("p2") if out.get("p2") is not None else out.get("p1", 0.0))
        cal_ood = compute_calibration_metrics(df_ood_sql["label"].to_numpy(dtype=np.int64), p_ood, n_bins=15)

    print("[3/5] Evaluating Cascade Failure Modes (Fail-Closed vs Fallback-S1 vs Fail-Open)...", flush=True)
    fail_modes = evaluate_cascade_failure_modes(y_te, p1_te, preds_te, cfg["tau_low"], cfg["tau_high"])

    print("[4/5] Extracting Qualitative False-Positive & False-Negative Error Catalog...", flush=True)
    qual_errors = extract_qualitative_errors(df_test, preds_te, p1_te, routes_te)

    print("[5/5] Measuring True OS Full-Process Cold-Start Latency (5 fresh Python process spawns)...", flush=True)
    cold_proc = measure_full_process_cold_start_ms(n_runs=5)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "multi_seed_5_runs": seed_res,
        "calibration_analysis": {
            "held_out_test_stage1_router": cal_stage1_test,
            "held_out_test_full_cascade": cal_cascade_test,
            "external_ood_sql_traffic": cal_ood,
        },
        "cascade_stage2_failure_mode_policies": fail_modes,
        "qualitative_error_catalog_held_out_test": qual_errors,
        "full_process_vs_session_cold_start": cold_proc,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "wall_time_sec": report["wall_time_sec"],
        "5seed_mean_sd": seed_res["summary_mean_sd"],
        "calibration_summary": {
            "test_stage1_ece": cal_stage1_test["ece"],
            "test_stage1_brier": cal_stage1_test["brier_score"],
            "test_cascade_ece": cal_cascade_test["ece"],
            "ood_sql_ece": cal_ood["ece"] if cal_ood else None,
        },
        "failure_modes_summary": fail_modes["policies"],
        "qualitative_error_counts": {
            "fp_count": qual_errors["total_false_positives"],
            "fn_count": qual_errors["total_false_negatives"],
            "sample_fps": qual_errors["all_false_positives"][:3],
            "sample_fns": qual_errors["all_false_negatives"][:3],
        },
        "full_os_process_cold_start_ms": cold_proc,
        "sha256": hashlib.sha256(OUT_JSON.read_bytes()).hexdigest(),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()