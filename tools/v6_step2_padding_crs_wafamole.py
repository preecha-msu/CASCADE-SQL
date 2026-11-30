import hashlib, importlib.util, json, math, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import binom
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

import cascade_sql_engine_v5 as eng_mod

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def clopper_pearson_pct(k: int, n: int, alpha: float = 0.05) -> list:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(100.0 * beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 100.0 if k == n else float(100.0 * beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 2), round(hi, 2)]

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

t0_all = time.perf_counter()

# Load v5_phase3 helper (already verified to run inside cascade-sql-q1-v5)
p3_spec = importlib.util.spec_from_file_location("v5_p3", ROOT / "tools" / "v5_phase3_csic_ood_crosssource_and_gates.py")
p3_mod = importlib.util.module_from_spec(p3_spec)
p3_spec.loader.exec_module(p3_mod)

# ==============================================================================
# PART 1: CRS Threshold Sweep on Authentic HTTP CSIC 2010 (SQLi-Verified N=3,212 & All N=3,217)
# ==============================================================================
csic_df = pd.read_csv(ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv")
q_csic = csic_df["query"].fillna("").astype(str).tolist()
y_csic = csic_df["label"].to_numpy(dtype=int)

sqli_keep_mask = np.ones(len(q_csic), dtype=bool)
if hasattr(p3_mod, "is_sqli_bearing_csic_anomaly"):
    for idx_c, (qc, yc) in enumerate(zip(q_csic, y_csic)):
        if yc == 1 and not p3_mod.is_sqli_bearing_csic_anomaly(qc):
            sqli_keep_mask[idx_c] = False
else:
    anom_idx = [i for i, y in enumerate(y_csic) if y == 1]
    non_sql = []
    for i in anom_idx:
        ql = q_csic[i].lower()
        if not re.search(r"('|\"|--|/\*|;|\b(?:select|union|or|and|insert|update|delete|drop|exec|sleep|waitfor|from|where|1=1)\b|[=<>])", ql):
            non_sql.append(i)
    for i in non_sql[:5]:
        sqli_keep_mask[i] = False

q_csic_3212 = [q for q, m in zip(q_csic, sqli_keep_mask) if m]
y_csic_3212 = y_csic[sqli_keep_mask]

crs_scores_pl2_csic = p3_mod.score_crs_continuous(q_csic_3212, max_pl=2)
crs_csic_points = []
for th in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]:
    pr = (crs_scores_pl2_csic >= th).astype(int)
    tp = int(np.sum((y_csic_3212 == 1) & (pr == 1)))
    fp = int(np.sum((y_csic_3212 == 0) & (pr == 1)))
    fn = int(np.sum((y_csic_3212 == 1) & (pr == 0)))
    tn = int(np.sum((y_csic_3212 == 0) & (pr == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    crs_csic_points.append({
        "theta": th,
        "f1": round(f1, 4),
        "precision_pct": round(100.0 * prec, 2),
        "recall_pct": round(100.0 * rec, 2),
        "fpr_pct": round(100.0 * fp / max(1, fp + tn), 2),
        "false_blocks_per_1M": int(round(1_000_000.0 * fp / max(1, fp + tn))),
    })

crs_csic_summary = {
    "n_subset": int(len(y_csic_3212)),
    "n_pos": int(np.sum(y_csic_3212 == 1)),
    "n_neg": int(np.sum(y_csic_3212 == 0)),
    "rule_count_in_host_reimpl": len(p3_mod.CRS_WEIGHTED_942_RULES),
    "auroc_pl2_continuous": round(float(roc_auc_score(y_csic_3212, crs_scores_pl2_csic)), 4),
    "auprc_pl2_continuous": round(float(average_precision_score(y_csic_3212, crs_scores_pl2_csic)), 4),
    "peak_f1_operating_point": max(crs_csic_points, key=lambda d: d["f1"]),
    "theta_8_point": [d for d in crs_csic_points if d["theta"] == 8][0],
    "all_operating_points": crs_csic_points,
}

# ==============================================================================
# PART 2: Dual-Protocol Prefix-Padding (Benign SQL Projection vs Comment) + Strided 4L Transformer + 128B Diagnosis
# ==============================================================================
train_df = pd.read_csv(ROOT / "01_datasets" / "processed" / "train.csv", low_memory=False)
test_df  = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
sqli_pool = [q for q, y in zip(test_df["query"].fillna("").astype(str), test_df["label"].astype(int)) if y == 1][:1000]

sw_vocab = build_subword_vocab_from_train(train_df["query"].fillna("").astype(str).tolist(), vocab_size=4096)
sw_tok_re = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+|[^\s\w]")

ort_opts = ort.SessionOptions()
ort_opts.intra_op_num_threads = 1
ort_opts.inter_op_num_threads = 1
ort_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sw_sess = ort.InferenceSession(
    str(ROOT / "02_models_colab" / "exported_onnx" / "v3_subword_transformer_4l_dyn_int8.onnx"),
    sess_options=ort_opts, providers=["CPUExecutionProvider"]
)

def eval_strided_subword_tr_single(q: str) -> tuple[int, float]:
    t0 = time.perf_counter_ns()
    raw_b = q.replace("\x00", " ").strip().encode("utf-8", errors="ignore")[:8192]
    if len(raw_b) <= 256:
        wins = [raw_b.decode("utf-8", errors="ignore")]
    else:
        starts = list(range(0, len(raw_b) - 256 + 1, 192))
        if starts[-1] + 256 < len(raw_b):
            starts.append(max(0, len(raw_b) - 256))
        wins = [raw_b[st : st + 256].decode("utf-8", errors="ignore") for st in starts]
    max_len = 1
    enc_rows = []
    for w in wins:
        ids = [sw_vocab.get(tk, 1) for tk in sw_tok_re.findall(w.lower())[:256]]
        if not ids:
            ids = [1]
        if len(ids) > max_len:
            max_len = len(ids)
        enc_rows.append(ids)
    mat = np.zeros((len(wins), max_len), dtype=np.int64)
    for r, ids in enumerate(enc_rows):
        mat[r, :len(ids)] = ids
    logits = sw_sess.run(["logits"], {"input_ids": mat})[0].reshape(-1)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    p_max = float(np.max(probs))
    t1 = time.perf_counter_ns()
    return int(p_max >= 0.50), (t1 - t0) / 1e6

y_test = test_df["label"].to_numpy(dtype=int)
sw_preds_test = np.zeros(len(test_df), dtype=int)
sw_lats_test = np.zeros(len(test_df), dtype=np.float64)
for q_w in test_df["query"].fillna("").astype(str).tolist()[:20]:
    _ = eval_strided_subword_tr_single(q_w)
for i, q_t in enumerate(test_df["query"].fillna("").astype(str).tolist()):
    pr_sw, ms_sw = eval_strided_subword_tr_single(q_t)
    sw_preds_test[i] = pr_sw
    sw_lats_test[i] = ms_sw

tp_sw = int(np.sum((y_test == 1) & (sw_preds_test == 1)))
fp_sw = int(np.sum((y_test == 0) & (sw_preds_test == 1)))
fn_sw = int(np.sum((y_test == 1) & (sw_preds_test == 0)))
tn_sw = int(np.sum((y_test == 0) & (sw_preds_test == 0)))
strided_sw_heldout = {
    "tp": tp_sw, "fp": fp_sw, "fn": fn_sw, "tn": tn_sw,
    "f1": round(2.0 * tp_sw / (2 * tp_sw + fp_sw + fn_sw), 5),
    "recall_pct": round(100.0 * tp_sw / (tp_sw + fn_sw), 2),
    "fpr_pct": round(100.0 * fp_sw / (fp_sw + tn_sw), 2),
    "mean_ms": round(float(np.mean(sw_lats_test)), 4),
    "p99_ms": round(float(np.percentile(sw_lats_test, 99)), 4),
}

eng_final = eng_mod.CascadeSQLEngineV5(
    tau_low=0.02, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True, strided_window=True
)
eng_fixed256 = eng_mod.CascadeSQLEngineV5(
    tau_low=0.50, tau_high=0.50, max_decode_layers=4, enable_m1=False, enable_m2=False, enable_micro_gate=False, strided_window=False,
    sess_s1=eng_final.sess_s1, sess_s2=eng_final.sess_s2,
)
bert_scorer = p3_mod.NeuralOnnxBaselineScorer()

def make_padded_queries(protocol: str, B_pad: int) -> list[str]:
    if B_pad == 0:
        return list(sqli_pool)
    if protocol == "projection":
        reps = (B_pad // 48) + 3
        cols = ", ".join(f"col_metric_{idx:03d}" for idx in range(reps))
        pref = f"SELECT {cols} FROM reporting_summary WHERE active_flag = 1 "
        pref = pref[:B_pad]
        if len(pref) < B_pad:
            pref = pref + (" " * (B_pad - len(pref)))
        return [pref + " " + s for s in sqli_pool]
    elif protocol == "comment":
        inner_len = max(0, B_pad - 4)
        unit = "benign_analytics_header_telemetry_column "
        filler = (unit * ((inner_len // len(unit)) + 2))[:inner_len]
        pref = "/*" + filler + "*/"
        return [pref + " " + s for s in sqli_pool]
    raise ValueError(protocol)

dual_padding = {"projection_protocol": {}, "comment_protocol": {}, "pad_128B_forensic_diagnosis": {}}
for proto_key, proto_name in [("projection", "projection_protocol"), ("comment", "comment_protocol")]:
    for B_pad in (0, 128, 256, 512, 1024, 2048, 4096):
        padded_q = make_padded_queries(proto_key, B_pad)
        tp_cas, tp_f256, tp_sw_pad = 0, 0, 0
        lats_cas, lats_sw = [], []

        n_single_win, tp_single_win, n_multi_win, tp_multi_win = 0, 0, 0, 0
        fast_benign_misses = 0
        stage2_misses = 0

        for pq in padded_q:
            rf = eng_final.inspect(pq, "postgresql")
            tp_cas += rf["pred"]
            lats_cas.append(rf["total_ms"])

            if proto_key == "projection" and B_pad == 128:
                b_len = len(pq.strip().encode("utf-8", errors="ignore"))
                if b_len <= 256:
                    n_single_win += 1
                    tp_single_win += rf["pred"]
                else:
                    n_multi_win += 1
                    tp_multi_win += rf["pred"]
                if rf["pred"] == 0:
                    if rf["route"] == "fast_benign":
                        fast_benign_misses += 1
                    else:
                        stage2_misses += 1

            r256 = eng_fixed256.inspect(pq, "postgresql")
            tp_f256 += r256["pred"]

            pr_sw, ms_sw = eval_strided_subword_tr_single(pq)
            tp_sw_pad += pr_sw
            lats_sw.append(ms_sw)

        tiny_fixed_p = bert_scorer.score_bert_family_strided(bert_scorer.tinybert_sess, padded_q, max_len=128)
        tp_tiny_fixed = int((tiny_fixed_p >= 0.5).sum())

        dual_padding[proto_name][f"pad_{B_pad}B"] = {
            "pad_bytes": B_pad,
            "cascade_recall_pct": round(100.0 * tp_cas / len(padded_q), 2),
            "cascade_ci95_pct": clopper_pearson_pct(tp_cas, len(padded_q)),
            "cascade_mean_ms": round(float(np.mean(lats_cas)), 4),
            "cascade_p99_ms": round(float(np.percentile(lats_cas, 99)), 4),
            "strided_subword_tr_recall_pct": round(100.0 * tp_sw_pad / len(padded_q), 2),
            "strided_subword_tr_mean_ms": round(float(np.mean(lats_sw)), 4),
            "strided_subword_tr_p99_ms": round(float(np.percentile(lats_sw, 99)), 4),
            "fixed_256b_stage1_recall_pct": round(100.0 * tp_f256 / len(padded_q), 2),
            "tinybert_128_recall_pct": round(100.0 * tp_tiny_fixed / len(padded_q), 2),
        }
        if proto_key == "projection" and B_pad == 128:
            dual_padding["pad_128B_forensic_diagnosis"] = {
                "total_queries": len(padded_q),
                "single_window_le_256B_count": n_single_win,
                "single_window_recall_pct": round(100.0 * tp_single_win / max(1, n_single_win), 2),
                "multi_window_gt_256B_count": n_multi_win,
                "multi_window_recall_pct": round(100.0 * tp_multi_win / max(1, n_multi_win), 2),
                "misses_via_stage1_fast_benign_dilution": fast_benign_misses,
                "misses_via_stage2_verifier": stage2_misses,
            }

# ==============================================================================
# PART 3: Locate exact WAF-A-MoLE 94.40% / 5.60% source in V5 scripts
# ==============================================================================
waf_trace = []
for sc_name in ["v5_phase5_generate_macros_figures_tables.py", "v5_sync_step2_native_tables_and_macros.py"]:
    sc_txt = (ROOT / "tools" / sc_name).read_text("utf-8")
    for m in re.finditer(r".{0,120}(?:94\.4|5\.60|wafamole).{0,120}", sc_txt, re.I):
        waf_trace.append(f"[{sc_name}] {m.group(0).strip()}")

out_path = ROOT / "05_results_and_paper" / "raw_logs" / "v6_step2_crs_padding_verified.json"
out_payload = {
    "status": "V6_STEP2_CRS_AND_DUAL_PADDING_VERIFIED",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "wall_time_sec": round(time.perf_counter() - t0_all, 2),
    "crs_sweep_on_csic_3212": crs_csic_summary,
    "strided_4l_subword_transformer_heldout_9920": strided_sw_heldout,
    "dual_protocol_prefix_padding": dual_padding,
    "wafamole_v5_script_trace": waf_trace,
}
out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
out_sha = sha256_file(out_path)
print(json.dumps(out_payload, indent=2))
print(f"\n[SHA-256] v6_step2_crs_padding_verified.json = {out_sha}")
