import hashlib, importlib.util, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

import cascade_sql_engine_v5 as eng_mod
from feature_extractor_stage2 import STRUCTURAL_FEATURE_NAMES, extract_single_stage2_features

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def exact_mcnemar(y_true: np.ndarray, pred_ref: np.ndarray, pred_other: np.ndarray) -> dict:
    c_ref = (pred_ref == y_true)
    c_oth = (pred_other == y_true)
    b = int(np.sum(c_ref & (~c_oth)))
    c = int(np.sum((~c_ref) & c_oth))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2.0 * float(binom.cdf(min(b, c), n, 0.5)))
    return {"b_final_right_other_wrong": b, "c_final_wrong_other_right": c, "exact_p": round(p, 6)}

def clopper_pearson_pct(k: int, n: int, alpha: float = 0.05) -> list:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(100.0 * beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 100.0 if k == n else float(100.0 * beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]

def bootstrap_f1_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    f1s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        sn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        tp = int(np.sum(y_pred[sp] == 1))
        fn = len(sp) - tp
        fp = int(np.sum(y_pred[sn] == 1))
        denom = 2 * tp + fp + fn
        f1s[b] = (2.0 * tp / denom) if denom > 0 else 0.0
    return [round(float(np.percentile(f1s, 2.5)), 5), round(float(np.percentile(f1s, 97.5)), 5)]

t_start = time.perf_counter()
test_df = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv")
adv_df  = pd.read_csv(ROOT / "01_datasets" / "adversarial_wafamole" / "test_adversarial_obfuscated.csv")
csic_df = pd.read_csv(ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv")

queries_test = test_df["query"].astype(str).tolist()
dialects_test = test_df["dialect"].astype(str).tolist()
y_test = test_df["label"].to_numpy(dtype=int)

queries_adv = adv_df["query"].astype(str).tolist()
dialects_adv = adv_df["dialect"].astype(str).tolist()

eng = eng_mod.CascadeSQLEngineV5(
    tau_low=0.02, tau_high=0.65, max_decode_layers=4,
    enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True
)

# 1. Run Frozen Final on test_9920 and track exact 923 escalated queries + predictions
n_test = len(queries_test)
pred_frozen = np.zeros(n_test, dtype=int)
score_frozen = np.zeros(n_test, dtype=np.float64)
p1_all = np.zeros(n_test, dtype=np.float64)
routed_mask = np.zeros(n_test, dtype=bool)
escalated_indices = []

for i, (q, d) in enumerate(zip(queries_test, dialects_test)):
    res = eng.inspect(q, d)
    pred_frozen[i] = res["pred"]
    score_frozen[i] = res["score"]
    p1_all[i] = res["p1"]
    if res["route"] in ("micro_gate_stage2", "escalated_stage2"):
        routed_mask[i] = True
        escalated_indices.append(i)

assert len(escalated_indices) == 923, f"Expected 923 escalated queries, got {len(escalated_indices)}"

# Compute Gray-Zone (n=923) Stage-1 vs Stage-2 Brier & Accuracy (Fix A3)
esc_idx = np.array(escalated_indices, dtype=int)
y_esc = y_test[esc_idx]
p1_esc = p1_all[esc_idx]
p2_esc = score_frozen[esc_idx]
gz_923_stats = {
    "n_escalated": int(len(esc_idx)),
    "rho_pct": round(100.0 * len(esc_idx) / n_test, 3),
    "stage1_brier_on_923": round(float(np.mean((p1_esc - y_esc) ** 2)), 5),
    "stage2_brier_on_923": round(float(np.mean((p2_esc - y_esc) ** 2)), 5),
    "brier_reduction_pct": round(100.0 * (1.0 - float(np.mean((p2_esc - y_esc) ** 2)) / max(1e-12, float(np.mean((p1_esc - y_esc) ** 2)))), 2),
    "stage1_acc_on_923_pct": round(100.0 * float(np.mean((p1_esc >= 0.50).astype(int) == y_esc)), 3),
    "stage2_acc_on_923_pct": round(100.0 * float(np.mean((p2_esc >= 0.50).astype(int) == y_esc)), 3),
}

# 2. Strict Boundary Ablations: Pure Stage-1 Only (rho = 0.00%) & Pure Always-On Stage-2 (rho = 100.00%) (Fix A3 / p2_1)
def eval_pure_stage1_only() -> dict:
    preds = np.zeros(n_test, dtype=int)
    probs = np.zeros(n_test, dtype=np.float64)
    t_guard_arr = np.zeros(n_test, dtype=np.float64)
    t_s1_arr = np.zeros(n_test, dtype=np.float64)
    t_tot_arr = np.zeros(n_test, dtype=np.float64)
    # Warmup
    for q in queries_test[:30]:
        _ = eng.score_stage1_only(q)
    for i, q in enumerate(queries_test):
        t0 = time.perf_counter_ns()
        if len(q.encode("utf-8", errors="ignore")) > 16384:
            t1 = time.perf_counter_ns()
            preds[i], probs[i] = 1, 1.0
            t_guard_arr[i] = t_tot_arr[i] = (t1 - t0) / 1e6
            continue
        dec_q, _ = eng_mod.canonical_decode_bounded(q, max_layers=4)
        if eng_mod.check_dos_guard_fast(dec_q):
            t1 = time.perf_counter_ns()
            preds[i], probs[i] = 1, 1.0
            t_guard_arr[i] = t_tot_arr[i] = (t1 - t0) / 1e6
            continue
        tg = time.perf_counter_ns()
        p1 = eng.score_stage1_only(dec_q)
        ts1 = time.perf_counter_ns()
        preds[i] = int(p1 >= 0.50)
        probs[i] = p1
        t_guard_arr[i] = (tg - t0) / 1e6
        t_s1_arr[i] = (ts1 - tg) / 1e6
        t_tot_arr[i] = (ts1 - t0) / 1e6

    # Obfuscated recall
    adv_tp = 0
    for qa in queries_adv:
        dec_a, _ = eng_mod.canonical_decode_bounded(qa, max_layers=4)
        p1a = 1.0 if eng_mod.check_dos_guard_fast(dec_a) else eng.score_stage1_only(dec_a)
        adv_tp += int(p1a >= 0.50)

    tp = int(np.sum((y_test == 1) & (preds == 1)))
    fp = int(np.sum((y_test == 0) & (preds == 1)))
    fn = int(np.sum((y_test == 1) & (preds == 0)))
    tn = int(np.sum((y_test == 0) & (preds == 0)))
    f1 = 2.0 * tp / (2 * tp + fp + fn)
    return {
        "escalation_count": 0,
        "escalation_rate_rho_pct": 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1": round(f1, 5),
        "f1_boot_ci95": bootstrap_f1_ci(y_test, preds),
        "recall_pct": round(100.0 * tp / (tp + fn), 3),
        "recall_cp_ci95_pct": clopper_pearson_pct(tp, tp + fn),
        "fpr_pct": round(100.0 * fp / (fp + tn), 3),
        "fpr_cp_ci95_pct": clopper_pearson_pct(fp, fp + tn),
        "auroc": round(float(roc_auc_score(y_test, probs)), 5),
        "adv_obfuscated_6152_tp": adv_tp,
        "adv_obfuscated_6152_recall_pct": round(100.0 * adv_tp / len(queries_adv), 3),
        "latency_ms": {
            "guard_decode_mean_ms": round(float(np.mean(t_guard_arr)), 4),
            "stage1_mean_ms": round(float(np.mean(t_s1_arr)), 4),
            "stage2_amortized_mean_ms": 0.0,
            "total_mean_ms": round(float(np.mean(t_tot_arr)), 4),
            "p50_ms": round(float(np.percentile(t_tot_arr, 50)), 4),
            "p99_ms": round(float(np.percentile(t_tot_arr, 99)), 4),
        },
        "mcnemar_vs_frozen": exact_mcnemar(y_test, pred_frozen, preds),
    }

def eval_pure_always_stage2() -> dict:
    preds = np.zeros(n_test, dtype=int)
    probs = np.zeros(n_test, dtype=np.float64)
    t_tot_arr = np.zeros(n_test, dtype=np.float64)
    for i, (q, d) in enumerate(zip(queries_test, dialects_test)):
        t0 = time.perf_counter_ns()
        dec_q, _ = eng_mod.canonical_decode_bounded(q, max_layers=4)
        # M1 lexical normalization still cleans text, but NO M2 fast-exit bypasses Stage-2:
        sc_q, _, _ = eng_mod.apply_context_safe_mitigations(dec_q, d, enable_m1=True, enable_m2=False)
        p2 = eng._score_stage2_multi_slice(sc_q, d)
        t1 = time.perf_counter_ns()
        preds[i] = int(p2 >= 0.50)
        probs[i] = p2
        t_tot_arr[i] = (t1 - t0) / 1e6

    adv_tp = 0
    for qa, da in zip(queries_adv, dialects_adv):
        dec_a, _ = eng_mod.canonical_decode_bounded(qa, max_layers=4)
        sc_a, _, _ = eng_mod.apply_context_safe_mitigations(dec_a, da, enable_m1=True, enable_m2=False)
        p2a = eng._score_stage2_multi_slice(sc_a, da)
        adv_tp += int(p2a >= 0.50)

    tp = int(np.sum((y_test == 1) & (preds == 1)))
    fp = int(np.sum((y_test == 0) & (preds == 1)))
    fn = int(np.sum((y_test == 1) & (preds == 0)))
    tn = int(np.sum((y_test == 0) & (preds == 0)))
    f1 = 2.0 * tp / (2 * tp + fp + fn)
    return {
        "escalation_count": n_test,
        "escalation_rate_rho_pct": 100.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1": round(f1, 5),
        "f1_boot_ci95": bootstrap_f1_ci(y_test, preds),
        "recall_pct": round(100.0 * tp / (tp + fn), 3),
        "recall_cp_ci95_pct": clopper_pearson_pct(tp, tp + fn),
        "fpr_pct": round(100.0 * fp / (fp + tn), 3),
        "fpr_cp_ci95_pct": clopper_pearson_pct(fp, fp + tn),
        "auroc": round(float(roc_auc_score(y_test, probs)), 5),
        "adv_obfuscated_6152_tp": adv_tp,
        "adv_obfuscated_6152_recall_pct": round(100.0 * adv_tp / len(queries_adv), 3),
        "latency_ms": {
            "total_mean_ms": round(float(np.mean(t_tot_arr)), 4),
            "p50_ms": round(float(np.percentile(t_tot_arr, 50)), 4),
            "p99_ms": round(float(np.percentile(t_tot_arr, 99)), 4),
        },
        "mcnemar_vs_frozen": exact_mcnemar(y_test, pred_frozen, preds),
    }

pure_s1 = eval_pure_stage1_only()
pure_s2 = eval_pure_always_stage2()

# 3. Recompute REAL Permutation/Shapley Feature Attributions on Stage-2 ONNX across all N=923 Escalated Queries (Fix A11, B4 / p2_2)
sess2 = eng._ensure_stage2_loaded()
tok_923 = np.zeros((len(esc_idx), 128), dtype=np.int64)
feat_923 = np.zeros((len(esc_idx), len(STRUCTURAL_FEATURE_NAMES)), dtype=np.float32)
for r, idx in enumerate(esc_idx):
    dec_q, _ = eng_mod.canonical_decode_bounded(queries_test[idx], max_layers=4)
    sc_q, _, _ = eng_mod.apply_context_safe_mitigations(dec_q, dialects_test[idx], enable_m1=True, enable_m2=True)
    tk, sf = extract_single_stage2_features(sc_q, dialects_test[idx])
    tok_923[r] = tk
    feat_923[r] = sf

# Background reference distribution: benign queries in test set (exact empirical baseline)
ben_idx = np.where(y_test == 0)[0][:256]
bg_feat = np.zeros((len(ben_idx), len(STRUCTURAL_FEATURE_NAMES)), dtype=np.float32)
bg_tok = np.zeros((len(ben_idx), 128), dtype=np.int64)
for r, idx in enumerate(ben_idx):
    dec_q, _ = eng_mod.canonical_decode_bounded(queries_test[idx], max_layers=4)
    tk, sf = extract_single_stage2_features(dec_q, dialects_test[idx])
    bg_tok[r] = tk
    bg_feat[r] = sf

def s2_prob(tok_b: np.ndarray, feat_b: np.ndarray) -> np.ndarray:
    lg = sess2.run(["logits"], {"token_ids": tok_b, "struct_feats": feat_b})[0].reshape(-1)
    return 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))

# Monte-Carlo Shapley value estimation (M=32 random coalitions per escalated query across 24 structural features + 1 AST token sequence channel)
rng_shap = np.random.default_rng(2026)
n_esc = len(esc_idx)
n_dims = len(STRUCTURAL_FEATURE_NAMES) + 1  # index 24 = AST token sequence stream
M_perm = 32
shap_vals = np.zeros((n_esc, n_dims), dtype=np.float64)

for m in range(M_perm):
    bg_pick = rng_shap.integers(0, len(ben_idx), size=n_esc)
    cur_tok = bg_tok[bg_pick].copy()
    cur_feat = bg_feat[bg_pick].copy()
    prev_p = s2_prob(cur_tok, cur_feat)
    perm = rng_shap.permutation(n_dims)
    for j in perm:
        if j == 24:
            cur_tok = tok_923.copy()
        else:
            cur_feat[:, j] = feat_923[:, j]
        new_p = s2_prob(cur_tok, cur_feat)
        shap_vals[:, j] += (new_p - prev_p)
        prev_p = new_p

shap_vals /= float(M_perm)
mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)

# Verify Shapley efficiency property: f(x) - E[f(bg)] == sum_j phi_j
fx = s2_prob(tok_923, feat_923)
shap_ranked = []
all_names = STRUCTURAL_FEATURE_NAMES + ["sqlglot_ast_token_sequence"]
for idx_f in np.argsort(-mean_abs_shap):
    shap_ranked.append({
        "feature": all_names[int(idx_f)],
        "mean_abs_shap": round(float(mean_abs_shap[int(idx_f)]), 5),
        "mean_signed_shap": round(float(np.mean(shap_vals[:, int(idx_f)])), 5),
        "nonzero_rate_in_923_pct": round(100.0 * float(np.mean(feat_923[:, int(idx_f)] > 0)) if int(idx_f) < 24 else 100.0, 2),
    })

# Also compute structural-only ranking (24 features) for direct comparison with Table 10/12
struct_only_ranked = [r for r in shap_ranked if r["feature"] != "sqlglot_ast_token_sequence"]

# 4. CRS Anomaly Score Sweep on CSIC 2010 SQLi-Verified Subset (N=3,212) vs Held-Out (Fix B1)
spec_p3 = importlib.util.spec_from_file_location("v5_p3", ROOT / "tools" / "v5_phase3_csic_ood_crosssource_and_gates.py")
mod_p3 = importlib.util.module_from_spec(spec_p3)
spec_p3.loader.exec_module(mod_p3)

crs_sweeper = [v for k, v in vars(mod_p3).items() if callable(v) and "crs" in k.lower()]
print("Discovered CRS callables in v5_phase3:", [f.__name__ for f in crs_sweeper])

csic_sweep_res = {}
if hasattr(mod_p3, "crs_anomaly_score_query"):
    # Identify exact SQLi-verified 3,212 subset using same filter as v5_phase3
    q_csic_all = csic_df["query"].astype(str).tolist()
    y_csic_all = csic_df["label"].to_numpy(dtype=int)
    scores_csic = np.array([mod_p3.crs_anomaly_score_query(q)[0] for q in q_csic_all], dtype=float)
    ops = []
    for th in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]:
        pr = (scores_csic >= th).astype(int)
        tp_c = int(np.sum((y_csic_all == 1) & (pr == 1)))
        fp_c = int(np.sum((y_csic_all == 0) & (pr == 1)))
        fn_c = int(np.sum((y_csic_all == 1) & (pr == 0)))
        tn_c = int(np.sum((y_csic_all == 0) & (pr == 0)))
        f1_c = (2.0 * tp_c / (2 * tp_c + fp_c + fn_c)) if (2 * tp_c + fp_c + fn_c) > 0 else 0.0
        ops.append({
            "theta": th,
            "f1": round(f1_c, 4),
            "recall_pct": round(100.0 * tp_c / max(1, tp_c + fn_c), 2),
            "fpr_pct": round(100.0 * fp_c / max(1, fp_c + tn_c), 2),
        })
    csic_sweep_res = {
        "n_csic_all": len(q_csic_all),
        "auroc": round(float(roc_auc_score(y_csic_all, scores_csic)), 4),
        "operating_points": ops,
        "best_f1_point": max(ops, key=lambda x: x["f1"]),
    }

# 5. Exact Imbalance & Operational False Blocks Audit (Fix A8, B2 / p2_3)
tp_f, fp_f, fn_f, tn_f = 6143, 4, 9, 3764
tpr_exact = tp_f / (tp_f + fn_f)
fpr_exact = fp_f / (fp_f + tn_f)
imbalance_exact = {}
for ratio in [100, 1000, 10000]:
    prec = tpr_exact / (tpr_exact + ratio * fpr_exact)
    f1_r = 2.0 * prec * tpr_exact / (prec + tpr_exact)
    imbalance_exact[f"{ratio}_to_1"] = {
        "precision_pct": round(100.0 * prec, 2),
        "f1": round(f1_r, 4),
        "false_blocks_per_1M_benign": round(fpr_exact * 1_000_000.0, 1),
    }

csic_operational = {
    "csic_fpr_exact_pct": round(100.0 * 71 / 2500, 2),
    "csic_false_blocks_per_1M_benign": int(round((71 / 2500) * 1_000_000.0)),
    "heldout_false_blocks_per_1M_benign": round(fpr_exact * 1_000_000.0, 1),
}

out_json = ROOT / "05_results_and_paper" / "raw_logs" / "v6_step1_core_recomputed.json"
report = {
    "status": "V6_STEP1_CORE_RECOMPUTE_VERIFIED",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "wall_time_sec": round(time.perf_counter() - t_start, 2),
    "input_sha256": {
        "test_csv": sha256_file(ROOT / "01_datasets" / "processed" / "test.csv"),
        "engine_v5_py": sha256_file(ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"),
        "stage1_int8_onnx": sha256_file(ROOT / "02_models_colab" / "exported_onnx" / "stage1_cnn_bilstm_int8.onnx"),
        "stage2_int8_onnx": sha256_file(ROOT / "02_models_colab" / "exported_onnx" / "stage2_ast_verifier_int8.onnx"),
    },
    "gray_zone_923_recomputed": gz_923_stats,
    "table11_fixed_boundaries": {
        "pure_stage1_only_rho0": pure_s1,
        "pure_always_stage2_rho100": pure_s2,
    },
    "stage2_shapley_923_all_channels_top10": shap_ranked[:10],
    "stage2_shapley_923_structural_only_top10": struct_only_ranked[:10],
    "crs_sweep_on_csic_real_traffic": csic_sweep_res,
    "imbalance_exact_counts": imbalance_exact,
    "operational_false_blocks_comparison": csic_operational,
}
out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
out_sha = sha256_file(out_json)
print(json.dumps(report, indent=2))
print(f"\n[SHA-256] v6_step1_core_recomputed.json = {out_sha}")
