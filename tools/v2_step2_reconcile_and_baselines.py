import hashlib
import html
import inspect
import json
import math
import re
import sys
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import sqlglot
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from scipy.stats import binomtest, chi2
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_onnx_engine import CascadeSQLOnnxEngine

VAL_CSV = ROOT / "01_datasets" / "processed" / "val.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
ADV_CSV = ROOT / "01_datasets" / "adversarial_wafamole" / "test_adversarial_obfuscated.csv"
ONNX_DIR = ROOT / "02_models_colab" / "exported_onnx"
ROUTER_CFG = ONNX_DIR / "router_thresholds.json"
OUT_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v2_step2_reconciled_baselines_ci.json"


def clopper_pearson_95ci(k: int, n: int, alpha: float = 0.05) -> dict:
    if n <= 0:
        return {"point": float("nan"), "two_sided_95": [float("nan"), float("nan")], "one_sided_95_upper": float("nan")}
    res = binomtest(int(k), int(n))
    ci2 = res.proportion_ci(confidence_level=1.0 - alpha, method="exact")
    if k == 0:
        one_sided_up = 1.0 - (alpha ** (1.0 / n))
    elif k >= n:
        one_sided_up = 1.0
    else:
        ci1 = res.proportion_ci(confidence_level=1.0 - 2.0 * alpha, method="exact")
        one_sided_up = float(ci1.high)
    return {
        "k": int(k),
        "n": int(n),
        "point": round(k / n, 6),
        "two_sided_95": [round(float(ci2.low), 6), round(float(ci2.high), 6)],
        "one_sided_95_upper": round(float(one_sided_up), 6),
    }


def mcnemar_full_pair(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    b = int(np.sum(corr_a & (~corr_b)))
    c = int(np.sum((~corr_a) & corr_b))
    n_disc = b + c
    if n_disc == 0:
        return {"b_a_right_b_wrong": 0, "c_a_wrong_b_right": 0, "discordant_total": 0, "chi2_cc": 0.0, "p_chi2_cc": 1.0, "p_exact_binom": 1.0, "recommended_p": 1.0}
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / float(n_disc)
    p_cc = float(chi2.sf(chi2_cc, df=1))
    p_exact = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
    return {
        "b_a_right_b_wrong": b,
        "c_a_wrong_b_right": c,
        "discordant_total": n_disc,
        "chi2_cc": round(chi2_cc, 4),
        "p_chi2_cc": p_cc,
        "p_exact_binom": p_exact,
        "recommended_p": p_exact if n_disc < 25 else p_cc,
    }


def bootstrap_metrics_95ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    f1s, recs, fprs = [], [], []

    for _ in range(n_boot):
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
            s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
            idx = np.concatenate([s_pos, s_neg])
        else:
            idx = rng.choice(len(y_true), size=len(y_true), replace=True)

        yt, yp = y_true[idx], y_pred[idx]
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))

        if len(pos_idx) > 0:
            rec = tp / max(1, tp + fn)
            prec = tp / max(1, tp + fp)
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            recs.append(rec)
            f1s.append(f1)
        if len(neg_idx) > 0:
            fprs.append(fp / max(1, fp + tn))

    out = {}
    if f1s:
        out["f1_95ci"] = [round(float(np.percentile(f1s, 2.5)), 5), round(float(np.percentile(f1s, 97.5)), 5)]
        out["recall_95ci"] = [round(float(np.percentile(recs, 2.5)), 5), round(float(np.percentile(recs, 97.5)), 5)]
    if fprs:
        out["fpr_95ci"] = [round(float(np.percentile(fprs, 2.5)), 6), round(float(np.percentile(fprs, 97.5)), 6)]
    return out


def bootstrap_mean_latency_95ci(lat_ms: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(lat_ms)
    means = np.empty(n_boot, dtype=np.float64)
    p99s = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        samp = lat_ms[rng.integers(0, n, size=n)]
        means[b] = np.mean(samp)
        p99s[b] = np.percentile(samp, 99)
    return {
        "mean_ms": round(float(np.mean(lat_ms)), 4),
        "mean_95ci_ms": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 4),
        "p99_95ci_ms": [round(float(np.percentile(p99s, 2.5)), 4), round(float(np.percentile(p99s, 97.5)), 4)],
    }


def compute_full_eval_block(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    n_pos = tp + fn
    n_neg = fp + tn

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, n_pos) if n_pos > 0 else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (n_pos > 0 and (prec + rec) > 0) else float("nan")
    fpr = fp / max(1, n_neg) if n_neg > 0 else float("nan")

    res = {
        "n": int(len(y_true)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6) if not math.isnan(rec) else None,
        "f1": round(float(f1), 6) if not math.isnan(f1) else None,
        "fpr": round(float(fpr), 6) if not math.isnan(fpr) else None,
        "bootstrap_95ci": bootstrap_metrics_95ci(y_true, y_pred),
    }
    if n_neg > 0:
        res["fpr_clopper_pearson"] = clopper_pearson_95ci(fp, n_neg)
    if n_pos > 0:
        res["recall_clopper_pearson"] = clopper_pearson_95ci(tp, n_pos)
    if n_pos > 0 and n_neg > 0:
        res["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 6)
        res["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 6)
    return res


def build_crs_v4_tiered_rules() -> list[tuple[int, str, re.Pattern]]:
    specs = [
        (1, "942100_sqli_tautology_quote", r"(?:'\s*(?:or|and)\s*'[^']*'\s*=\s*'[^']*'|\"\s*(?:or|and)\s*\"[^\"]*\"\s*=\s*\"[^\"]*\")"),
        (1, "942190_union_select", r"\bunion\b[\s/\*!\d]*?(?:all[\s/\*!\d]*?)?\bselect\b"),
        (1, "942160_blind_sleep_benchmark", r"\b(?:sleep|pg_sleep)\s*\(\s*\d+|\bbenchmark\s*\(\s*\d+\s*,|\bwaitfor\s+(?:delay|time)\b"),
        (1, "942150_error_xml_extract", r"\b(?:extractvalue|updatexml|xmltype|floor\s*\(\s*rand)\s*\("),
        (1, "942140_schema_catalog_probe", r"\b(?:information_schema|pg_catalog|sys\.objects|sys\.tables|mysql\.user|sqlite_master)\b"),
        (1, "942220_file_cmd_exec", r"\b(?:load_file|into\s+outfile|into\s+dumpfile|xp_cmdshell|sp_executesql|pg_read_file)\b"),
        (1, "942500_mysql_versioned_comment", r"/\*!\d{0,5}[a-zA-Z]"),
        (1, "942280_stacked_ddl_dml", r";\s*(?:select|insert|update|delete|drop|alter|truncate|exec|execute|declare)\b"),
        (2, "942180_boolean_op_cmp", r"\b(?:or|and|xor)\s+[\d'\"\w]+\s*[=<>!]+\s*[\d'\"\w]+"),
        (2, "942360_chained_sql_dml", r"\bselect\b.{1,200}?\bfrom\b.{1,200}?\bwhere\b|\binsert\b[\s/\*]+?\binto\b.{1,150}?\bvalues\b"),
        (2, "942440_sql_comment_seq", r"(?:/\*.*?\*/|--\s.*$|#\s.*$|;\s*--)"),
        (2, "942430_char_hex_encoding", r"\b(?:chr|char|ascii|ord|hex|unhex|concat_ws)\s*\(|\b0x[0-9a-f]{2,}\b"),
        (2, "942330_quote_bool_tail", r"(?:['\"]\s*(?:and|or|xor|div|mod)\s+['\"\d]+)"),
        (2, "942260_sysvar_version", r"(?:@@version|@@datadir|version\s*\(\s*\)|database\s*\(\s*\)|current_user)"),
        (2, "942380_case_when_having", r"(?:\bcase\b.{1,120}?\bwhen\b.{1,120}?\bthen\b|\bhaving\b[\s/\*]+?[\d'\"\w]+\s*[=<>!]+)"),
        (2, "942410_json_typecast_op", r"(?:!\s*=|<\s*>|\|\||&&|::\w+|\bjsonb_path_query\s*\()"),
    ]
    return [(pl, rid, re.compile(pat, re.IGNORECASE | re.DOTALL)) for pl, rid, pat in specs]


class TransparentCrsV4Evaluator:
    def __init__(self):
        self.rules = build_crs_v4_tiered_rules()
        self.ws_re = re.compile(r"\s+")
        self.cmt_re = re.compile(r"/\*.*?\*/", re.DOTALL)

    def score_batch(self, queries: list[str], max_pl: int = 2) -> tuple[np.ndarray, np.ndarray]:
        n = len(queries)
        scores = np.zeros(n, dtype=np.float32)
        lat_ms = np.zeros(n, dtype=np.float64)
        active = [(rid, rx) for pl, rid, rx in self.rules if pl <= max_pl]

        for i, q in enumerate(queries):
            t0 = time.perf_counter_ns()
            s0 = q if isinstance(q, str) else ""
            s1 = html.unescape(urllib.parse.unquote_plus(s0)).replace("\x00", " ")
            s2 = self.ws_re.sub(" ", self.cmt_re.sub(" ", s1)).strip()
            sc = 0
            for _, rx in active:
                if rx.search(s1) or rx.search(s2):
                    sc += 5
            lat_ms[i] = (time.perf_counter_ns() - t0) / 1e6
            scores[i] = sc
        return scores, lat_ms


class StructuralSqlglotAstBaseline:
    SQL_START_RE = re.compile(r"^\s*(SELECT|INSERT|UPDATE|DELETE|WITH|SHOW|EXPLAIN)\b", re.IGNORECASE)
    DANGEROUS_FUNC_RE = re.compile(r"\b(pg_sleep|sleep|benchmark|extractvalue|updatexml|load_file|xp_cmdshell)\b", re.IGNORECASE)

    def evaluate(self, queries: list[str], dialects: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(queries)
        preds = np.zeros(n, dtype=np.int64)
        probs = np.zeros(n, dtype=np.float32)
        lat_ms = np.zeros(n, dtype=np.float64)

        for i, (q, d) in enumerate(zip(queries, dialects)):
            t0 = time.perf_counter_ns()
            s = q.strip()
            sg_d = "postgres" if d == "postgresql" else "mysql"
            anomaly = 0.0

            if len(s) > 8192 or "/*!" in s or "--" in s:
                anomaly += 0.6
            if self.DANGEROUS_FUNC_RE.search(s):
                anomaly += 0.8

            if self.SQL_START_RE.search(s):
                try:
                    stmts = sqlglot.parse(s, read=sg_d, error_level=sqlglot.ErrorLevel.RAISE)
                    if len(stmts) > 1:
                        anomaly += 0.9
                    elif stmts and stmts[0] is not None:
                        sql_norm = stmts[0].sql(dialect=sg_d).upper()
                        if "INFORMATION_SCHEMA" in sql_norm or "PG_CATALOG" in sql_norm:
                            anomaly += 0.8
                        for eq_node in stmts[0].find_all(sqlglot.exp.EQ):
                            if isinstance(eq_node.left, sqlglot.exp.Literal) and isinstance(eq_node.right, sqlglot.exp.Literal):
                                if eq_node.left.this == eq_node.right.this:
                                    anomaly += 0.85
                except Exception:
                    anomaly += 0.75
            else:
                if re.search(r"['\"].*?\b(OR|AND|UNION|SELECT)\b", s, re.IGNORECASE):
                    anomaly += 0.85

            prob = min(1.0, anomaly)
            probs[i] = prob
            preds[i] = 1 if prob >= 0.5 else 0
            lat_ms[i] = (time.perf_counter_ns() - t0) / 1e6
        return preds, probs, lat_ms


def build_hard_benign_orm_2000() -> pd.DataFrame:
    rows = []
    for i in range(500):
        q1 = (
            f"WITH regional_kpi_{i % 20} AS ("
            f"SELECT tenant_id, dept_code, SUM(net_amount) AS total_rev, "
            f"ROW_NUMBER() OVER (PARTITION BY dept_code ORDER BY SUM(net_amount) DESC) AS rk "
            f"FROM billing_ledger WHERE fiscal_quarter = {(i % 4) + 1} AND is_void = FALSE "
            f"GROUP BY tenant_id, dept_code) "
            f"SELECT tenant_id, dept_code, total_rev FROM regional_kpi_{i % 20} WHERE rk <= {(i % 10) + 5};"
        )
        rows.append({"query": q1, "dialect": "postgresql", "category": "cte_window_analytics"})

        q2 = (
            f"SELECT order_id, customer_ref, created_at, 'web_checkout' AS channel "
            f"FROM orders_2025 WHERE store_region = 'APAC_{i % 15}' AND status = 'PAID' "
            f"UNION ALL "
            f"SELECT order_id, customer_ref, created_at, 'mobile_pos' AS channel "
            f"FROM archived_orders_2024 WHERE store_region = 'APAC_{i % 15}' AND status = 'PAID' "
            f"ORDER BY created_at DESC LIMIT {(i % 25) + 10};"
        )
        rows.append({"query": q2, "dialect": "mysql", "category": "legitimate_union_report"})

        q3 = (
            f"SELECT event_uuid::text, payload_json->>'session_id' AS sid, "
            f"(payload_json->'metrics'->>'latency_ms')::numeric AS lat "
            f"FROM telemetry_events WHERE payload_json @> '{{\"env\": \"prod\", \"tier\": {i % 5}}}'::jsonb "
            f"AND recorded_at >= NOW() - INTERVAL '{(i % 24) + 1} hours' LIMIT 50;"
        )
        rows.append({"query": q3, "dialect": "postgresql", "category": "pg_jsonb_typecast"})

        prose_templates = [
            f"Please select the union representative and update the drop-off schedule for order #{1000 + i} before Friday.",
            f"Customer note {i}: union credit card holder requested to alter delivery address and delete duplicate gift wrap.",
            f"Seminar abstract {i}: how labor union policy and federal select committees create table discussions on tax reform.",
            f"Support ticket {i}: user cannot insert SIM card into slot 1 or select network operator after system update.",
            f"Warehouse memo {i}: do not drop pallet from forklift; group by SKU and order replacement labels.",
        ]
        rows.append({"query": prose_templates[i % 5], "dialect": "mysql", "category": "homograph_prose_trap"})
    return pd.DataFrame(rows)


def _extract_pred_prob(out: dict) -> tuple[int, float]:
    pred = int(out["pred"] if "pred" in out else out["prediction"])
    if "final_prob" in out:
        prob = float(out["final_prob"])
    elif "p2" in out and out["p2"] is not None:
        prob = float(out["p2"])
    elif "p1" in out and out["p1"] is not None:
        prob = float(out["p1"])
    elif "final_score" in out:
        prob = float(out["final_score"])
    else:
        prob = float(pred)
    return pred, prob


def run_cascade_single_vs_strided(cfg: dict, queries: list[str], dialects: list[str]) -> dict:
    init_params = inspect.signature(CascadeSQLOnnxEngine.__init__).parameters
    supports_wm = "window_mode" in init_params

    eng_strided = (
        CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")
        if supports_wm
        else CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"])
    )
    eng_single = (
        CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="naive_truncated_256")
        if supports_wm
        else None
    )

    for i in range(min(40, len(queries))):
        eng_strided.inspect_single_query_timed(queries[i], dialects[i])
        if eng_single is not None:
            eng_single.inspect_single_query_timed(queries[i], dialects[i])

    n = len(queries)
    st_preds = np.zeros(n, dtype=np.int64)
    st_probs = np.zeros(n, dtype=np.float32)
    st_lat = np.zeros(n, dtype=np.float64)
    st_esc = 0

    for i, (q, d) in enumerate(zip(queries, dialects)):
        out = eng_strided.inspect_single_query_timed(q, d)
        pr, pb = _extract_pred_prob(out)
        st_preds[i] = pr
        st_probs[i] = pb
        st_lat[i] = float(out["total_ms"])
        if out.get("route") == "escalated_stage2":
            st_esc += 1

    sw_preds = np.zeros(n, dtype=np.int64)
    sw_probs = np.zeros(n, dtype=np.float32)
    sw_lat = np.zeros(n, dtype=np.float64)
    sw_esc = 0

    if eng_single is not None:
        for i, (q, d) in enumerate(zip(queries, dialects)):
            out = eng_single.inspect_single_query_timed(q, d)
            pr, pb = _extract_pred_prob(out)
            sw_preds[i] = pr
            sw_probs[i] = pb
            sw_lat[i] = float(out["total_ms"])
            if out.get("route") == "escalated_stage2":
                sw_esc += 1
    else:
        from char_tokenizer import encode_query_bytes
        s1_sess = next(v for v in vars(eng_strided).values() if isinstance(v, ort.InferenceSession))
        s1_in = s1_sess.get_inputs()[0].name
        tl, th = cfg["tau_low"], cfg["tau_high"]
        for i, (q, d) in enumerate(zip(queries, dialects)):
            t0 = time.perf_counter_ns()
            if len(q.encode("utf-8", errors="ignore")) > 8192:
                sw_preds[i], sw_probs[i] = 1, 1.0
                sw_lat[i] = (time.perf_counter_ns() - t0) / 1e6
                continue
            arr = encode_query_bytes(q, max_len=256).reshape(1, 256)
            lg = float(s1_sess.run(None, {s1_in: arr})[0].reshape(-1)[0])
            p1 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
            if p1 <= tl:
                sw_preds[i], sw_probs[i] = 0, p1
            elif p1 >= th:
                sw_preds[i], sw_probs[i] = 1, p1
            else:
                sw_esc += 1
                out2 = eng_strided.inspect_single_query_timed(q, d)
                sw_preds[i], sw_probs[i] = _extract_pred_prob(out2)
            sw_lat[i] = (time.perf_counter_ns() - t0) / 1e6

    return {
        "strided_hardened": {"preds": st_preds, "probs": st_probs, "lat_ms": st_lat, "escalated": st_esc},
        "single_window_fast": {"preds": sw_preds, "probs": sw_probs, "lat_ms": sw_lat, "escalated": sw_esc},
    }


def benchmark_optimized_onnx_int8_transformer(queries_val: list[str], queries_test: list[str], queries_adv: list[str]) -> dict:
    onnx_tf_fp32 = ONNX_DIR / "baseline_subword_transformer_fp32.onnx"
    onnx_tf_int8 = ONNX_DIR / "baseline_subword_transformer_int8.onnx"

    class SubwordTransformerEncoder(torch.nn.Module):
        def __init__(self, vocab_size: int = 4096, d_model: int = 128, nhead: int = 4, num_layers: int = 4, max_len: int = 256):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab_size, d_model, padding_idx=0)
            self.pos = torch.nn.Embedding(max_len, d_model)
            enc_layer = torch.nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=512, dropout=0.1, batch_first=True, activation="gelu"
            )
            self.encoder = torch.nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.head = torch.nn.Sequential(torch.nn.Linear(d_model, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, seq = x.shape
            pos_ids = torch.arange(seq, device=x.device).unsqueeze(0).expand(b, seq)
            h = self.emb(x) + self.pos(pos_ids)
            h = self.encoder(h)
            return self.head(h.mean(dim=1)).squeeze(-1)

    tok_re = re.compile(r"[a-zA-Z_]\w*|\d+|!=|<>|<=|>=|::|/\*!|\*/|--|\S")
    df_tr = pd.read_csv(ROOT / "01_datasets" / "processed" / "train.csv", low_memory=False)
    df_va = pd.read_csv(VAL_CSV, low_memory=False)

    cnt = Counter()
    for q in df_tr["query"].fillna("").astype(str):
        cnt.update(tok.lower() for tok in tok_re.findall(q[:1024]))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for w, _ in cnt.most_common(4094):
        vocab[w] = len(vocab)

    def encode_subword(qs: list[str], max_len: int = 256) -> np.ndarray:
        arr = np.zeros((len(qs), max_len), dtype=np.int64)
        for i, q in enumerate(qs):
            toks = tok_re.findall(str(q)[:1500])[:max_len]
            for j, t in enumerate(toks):
                arr[i, j] = vocab.get(t.lower(), 1)
        return arr

    X_tr = encode_subword(df_tr["query"].fillna("").astype(str).tolist())
    y_tr = df_tr["label"].to_numpy(dtype=np.float32)
    X_va = encode_subword(queries_val)
    y_va = df_va["label"].to_numpy(dtype=np.int64)
    X_te = encode_subword(queries_test)
    X_ad = encode_subword(queries_adv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    model = SubwordTransformerEncoder(vocab_size=max(4096, len(vocab))).to(device)
    param_cnt = sum(p.numel() for p in model.parameters())

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    ds_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=128, shuffle=True
    )
    best_f1, best_state = -1.0, None
    for _ in range(5):
        model.train()
        for xb, yb in ds_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_logits = [model(torch.from_numpy(X_va[k:k+256]).to(device)).cpu().numpy() for k in range(0, len(X_va), 256)]
            va_p = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate(va_logits), -50.0, 50.0)))
            f1_v = f1_score(y_va, (va_p >= 0.5).astype(int))
            if f1_v > best_f1:
                best_f1 = f1_v
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.cpu().eval()

    dummy = torch.zeros((1, 256), dtype=torch.int64)
    torch.onnx.export(
        model, dummy, str(onnx_tf_fp32),
        input_names=["input_ids"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}}, opset_version=17, dynamo=False
    )
    quantize_dynamic(
        model_input=str(onnx_tf_fp32),
        model_output=str(onnx_tf_int8),
        weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"],
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess_fp32 = ort.InferenceSession(str(onnx_tf_fp32), sess_options=so, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(onnx_tf_int8), sess_options=so, providers=["CPUExecutionProvider"])

    for i in range(30):
        sess_fp32.run(None, {"input_ids": X_te[i:i+1]})
        sess_int8.run(None, {"input_ids": X_te[i:i+1]})

    lat_fp32 = np.zeros(len(queries_test), dtype=np.float64)
    lat_int8 = np.zeros(len(queries_test), dtype=np.float64)
    probs_fp32 = np.zeros(len(queries_test), dtype=np.float32)
    probs_int8 = np.zeros(len(queries_test), dtype=np.float32)

    for i, q in enumerate(queries_test):
        t0 = time.perf_counter_ns()
        arr = np.zeros((1, 256), dtype=np.int64)
        for j, t in enumerate(tok_re.findall(q[:1500])[:256]):
            arr[0, j] = vocab.get(t.lower(), 1)
        lg = float(sess_fp32.run(None, {"input_ids": arr})[0].reshape(-1)[0])
        probs_fp32[i] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
        lat_fp32[i] = (time.perf_counter_ns() - t0) / 1e6

    for i, q in enumerate(queries_test):
        t0 = time.perf_counter_ns()
        arr = np.zeros((1, 256), dtype=np.int64)
        for j, t in enumerate(tok_re.findall(q[:1500])[:256]):
            arr[0, j] = vocab.get(t.lower(), 1)
        lg = float(sess_int8.run(None, {"input_ids": arr})[0].reshape(-1)[0])
        probs_int8[i] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg))))
        lat_int8[i] = (time.perf_counter_ns() - t0) / 1e6

    adv_probs_int8 = np.zeros(len(queries_adv), dtype=np.float32)
    for k in range(0, len(X_ad), 256):
        lg = sess_int8.run(None, {"input_ids": X_ad[k:k+256]})[0].reshape(-1)
        adv_probs_int8[k:k+256] = 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))

    return {
        "parameters": param_cnt,
        "fp32_size_kb": round(onnx_tf_fp32.stat().st_size / 1024.0, 2),
        "int8_size_kb": round(onnx_tf_int8.stat().st_size / 1024.0, 2),
        "probs_fp32": probs_fp32,
        "probs_int8": probs_int8,
        "lat_fp32_ms": lat_fp32,
        "lat_int8_ms": lat_int8,
        "adv_probs_int8": adv_probs_int8,
    }


def compute_cloud_run_cost_per_1m(mean_ms: float, ram_gib: float = 0.25) -> float:
    sec_per_1m = (mean_ms / 1000.0) * 1_000_000.0
    vcpu_cost = sec_per_1m * 0.00002400
    mem_cost = sec_per_1m * ram_gib * 0.00000250
    return round(vcpu_cost + mem_cost, 5)


def main() -> None:
    t_start = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))

    df_val = pd.read_csv(VAL_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_adv = pd.read_csv(ADV_CSV, low_memory=False)
    df_orm = build_hard_benign_orm_2000()

    q_val, y_val = df_val["query"].fillna("").astype(str).tolist(), df_val["label"].to_numpy(dtype=np.int64)
    q_test, d_test, y_test = df_test["query"].fillna("").astype(str).tolist(), df_test["dialect"].fillna("mysql").astype(str).tolist(), df_test["label"].to_numpy(dtype=np.int64)
    q_adv, d_adv, y_adv = df_adv["query"].fillna("").astype(str).tolist(), df_adv["dialect"].fillna("mysql").astype(str).tolist(), df_adv["label"].to_numpy(dtype=np.int64)
    q_orm, d_orm = df_orm["query"].tolist(), df_orm["dialect"].tolist()
    y_orm = np.zeros(len(df_orm), dtype=np.int64)

    print("[1/5] Benchmarking BOTH CASCADE-SQL modes (Single-Window Fast vs Strided Multi-Window Hardened)...", flush=True)
    cas_test = run_cascade_single_vs_strided(cfg, q_test, d_test)
    cas_adv = run_cascade_single_vs_strided(cfg, q_adv, d_adv)
    cas_orm = run_cascade_single_vs_strided(cfg, q_orm, d_orm)

    print("[2/5] Calibrating & evaluating OWASP CRS v4 across PL1, PL2 Default, and Validation-Tuned Thresholds...", flush=True)
    crs = TransparentCrsV4Evaluator()
    crs_val_pl2, _ = crs.score_batch(q_val, max_pl=2)
    crs_test_pl2, crs_lat_pl2 = crs.score_batch(q_test, max_pl=2)
    crs_adv_pl2, _ = crs.score_batch(q_adv, max_pl=2)
    crs_orm_pl2, _ = crs.score_batch(q_orm, max_pl=2)

    crs_test_pl1, crs_lat_pl1 = crs.score_batch(q_test, max_pl=1)
    crs_adv_pl1, _ = crs.score_batch(q_adv, max_pl=1)
    crs_orm_pl1, _ = crs.score_batch(q_orm, max_pl=1)

    best_th_f1, best_val_f1 = 5, -1.0
    best_th_lowfpr = 25
    for th in range(5, 45, 5):
        p_v = (crs_val_pl2 >= th).astype(np.int64)
        f1_v = f1_score(y_val, p_v, zero_division=0)
        fpr_v = np.sum((y_val == 0) & (p_v == 1)) / max(1, np.sum(y_val == 0))
        if f1_v > best_val_f1:
            best_val_f1 = f1_v
            best_th_f1 = th
        if fpr_v <= 0.01 and best_th_lowfpr == 25:
            best_th_lowfpr = th

    print("[3/5] Evaluating Pure Structural SQL Parser Baseline (sqlglot Strict AST Validator)...", flush=True)
    ast_base = StructuralSqlglotAstBaseline()
    ast_pred_te, ast_prob_te, ast_lat_te = ast_base.evaluate(q_test, d_test)
    ast_pred_adv, ast_prob_adv, _ = ast_base.evaluate(q_adv, d_adv)
    ast_pred_orm, ast_prob_orm, _ = ast_base.evaluate(q_orm, d_orm)

    print("[4/5] Training, Exporting & Quantizing 4-Layer Subword Transformer to ONNX FP32 & ONNX INT8...", flush=True)
    tf_res = benchmark_optimized_onnx_int8_transformer(q_val, q_test, q_adv)
    tf_pred_fp32 = (tf_res["probs_fp32"] >= 0.5).astype(np.int64)
    tf_pred_int8 = (tf_res["probs_int8"] >= 0.5).astype(np.int64)
    tf_adv_pred_int8 = (tf_res["adv_probs_int8"] >= 0.5).astype(np.int64)

    print("[5/5] Computing 1,000-round Bootstrap CIs, Clopper-Pearson Exact CIs, McNemar (b,c) pairs & FinOps...", flush=True)
    st_lat_summary = bootstrap_mean_latency_95ci(cas_test["strided_hardened"]["lat_ms"])
    sw_lat_summary = bootstrap_mean_latency_95ci(cas_test["single_window_fast"]["lat_ms"])
    tf_fp32_lat_summary = bootstrap_mean_latency_95ci(tf_res["lat_fp32_ms"])
    tf_int8_lat_summary = bootstrap_mean_latency_95ci(tf_res["lat_int8_ms"])
    crs_pl2_lat_summary = bootstrap_mean_latency_95ci(crs_lat_pl2)
    ast_lat_summary = bootstrap_mean_latency_95ci(ast_lat_te)

    cost_cas_sw = compute_cloud_run_cost_per_1m(sw_lat_summary["mean_ms"], ram_gib=0.25)
    cost_cas_st = compute_cloud_run_cost_per_1m(st_lat_summary["mean_ms"], ram_gib=0.25)
    cost_tf_fp32 = compute_cloud_run_cost_per_1m(tf_fp32_lat_summary["mean_ms"], ram_gib=0.50)
    cost_tf_int8 = compute_cloud_run_cost_per_1m(tf_int8_lat_summary["mean_ms"], ram_gib=0.25)
    cost_ast_only = compute_cloud_run_cost_per_1m(ast_lat_summary["mean_ms"], ram_gib=0.25)

    orm_cat_breakdown = {}
    for cat, grp in df_orm.groupby("category"):
        idx = grp.index.to_numpy()
        n_c = len(idx)
        orm_cat_breakdown[cat] = {
            "n": n_c,
            "cascade_strided": clopper_pearson_95ci(int(np.sum(cas_orm["strided_hardened"]["preds"][idx])), n_c),
            "crs_pl2_default_th5": clopper_pearson_95ci(int(np.sum(crs_orm_pl2[idx] >= 5)), n_c),
            "crs_pl1_strict_th5": clopper_pearson_95ci(int(np.sum(crs_orm_pl1[idx] >= 5)), n_c),
            f"crs_pl2_val_tuned_th{best_th_f1}": clopper_pearson_95ci(int(np.sum(crs_orm_pl2[idx] >= best_th_f1)), n_c),
            "sqlglot_structural_parser": clopper_pearson_95ci(int(np.sum(ast_pred_orm[idx])), n_c),
        }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "reconciled_cascade_modes_explanation": {
            "single_window_256b_fast_mode": {
                "held_out_test": compute_full_eval_block(y_test, cas_test["single_window_fast"]["preds"], cas_test["single_window_fast"]["probs"]),
                "adversarial_obfuscated_recall": clopper_pearson_95ci(int(np.sum(cas_adv["single_window_fast"]["preds"])), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(cas_orm["single_window_fast"]["preds"])), len(y_orm)),
                "latency_ms": sw_lat_summary,
                "escalation_rate_pct": round(100.0 * cas_test["single_window_fast"]["escalated"] / len(y_test), 3),
            },
            "strided_multi_window_hardened_mode_w256_s192": {
                "held_out_test": compute_full_eval_block(y_test, cas_test["strided_hardened"]["preds"], cas_test["strided_hardened"]["probs"]),
                "adversarial_obfuscated_recall": clopper_pearson_95ci(int(np.sum(cas_adv["strided_hardened"]["preds"])), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(cas_orm["strided_hardened"]["preds"])), len(y_orm)),
                "latency_ms": st_lat_summary,
                "escalation_rate_pct": round(100.0 * cas_test["strided_hardened"]["escalated"] / len(y_test), 3),
            },
        },
        "fair_owasp_crs_v4_tuning_analysis": {
            "crs_config_documented": "16 SQLi rules spanning OWASP CRS v4 942100-942500 with explicit PL1 (8 core signatures) and PL2 (8 broader heuristics), +5 anomaly score per rule.",
            "validation_tuned_best_f1_threshold": best_th_f1,
            "validation_tuned_low_fpr_threshold": best_th_lowfpr,
            "pl2_default_th5": {
                "held_out_test": compute_full_eval_block(y_test, (crs_test_pl2 >= 5).astype(np.int64), np.clip(crs_test_pl2 / 25.0, 0, 1)),
                "adv_recall": clopper_pearson_95ci(int(np.sum(crs_adv_pl2 >= 5)), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(crs_orm_pl2 >= 5)), len(y_orm)),
                "latency_ms": crs_pl2_lat_summary,
            },
            "pl1_only_th5": {
                "held_out_test": compute_full_eval_block(y_test, (crs_test_pl1 >= 5).astype(np.int64), np.clip(crs_test_pl1 / 20.0, 0, 1)),
                "adv_recall": clopper_pearson_95ci(int(np.sum(crs_adv_pl1 >= 5)), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(crs_orm_pl1 >= 5)), len(y_orm)),
                "latency_ms": bootstrap_mean_latency_95ci(crs_lat_pl1),
            },
            "pl2_val_tuned_best_f1": {
                "threshold": best_th_f1,
                "held_out_test": compute_full_eval_block(y_test, (crs_test_pl2 >= best_th_f1).astype(np.int64), np.clip(crs_test_pl2 / 25.0, 0, 1)),
                "adv_recall": clopper_pearson_95ci(int(np.sum(crs_adv_pl2 >= best_th_f1)), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(crs_orm_pl2 >= best_th_f1)), len(y_orm)),
            },
            "pl2_val_tuned_low_fpr": {
                "threshold": best_th_lowfpr,
                "held_out_test": compute_full_eval_block(y_test, (crs_test_pl2 >= best_th_lowfpr).astype(np.int64), np.clip(crs_test_pl2 / 25.0, 0, 1)),
                "adv_recall": clopper_pearson_95ci(int(np.sum(crs_adv_pl2 >= best_th_lowfpr)), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(crs_orm_pl2 >= best_th_lowfpr)), len(y_orm)),
            },
        },
        "additional_sota_and_structural_baselines": {
            "subword_transformer_4layer_onnx_fp32": {
                "parameters": tf_res["parameters"],
                "size_kb": tf_res["fp32_size_kb"],
                "held_out_test": compute_full_eval_block(y_test, tf_pred_fp32, tf_res["probs_fp32"]),
                "latency_ms": tf_fp32_lat_summary,
            },
            "subword_transformer_4layer_onnx_int8": {
                "parameters": tf_res["parameters"],
                "size_kb": tf_res["int8_size_kb"],
                "held_out_test": compute_full_eval_block(y_test, tf_pred_int8, tf_res["probs_int8"]),
                "adv_recall": clopper_pearson_95ci(int(np.sum(tf_adv_pred_int8)), len(y_adv)),
                "latency_ms": tf_int8_lat_summary,
            },
            "sqlglot_structural_ast_validator": {
                "held_out_test": compute_full_eval_block(y_test, ast_pred_te, ast_prob_te),
                "adv_recall": clopper_pearson_95ci(int(np.sum(ast_pred_adv)), len(y_adv)),
                "hard_benign_orm_2000_fpr": clopper_pearson_95ci(int(np.sum(ast_pred_orm)), len(y_orm)),
                "latency_ms": ast_lat_summary,
            },
        },
        "hard_benign_orm_per_category_clopper_pearson": orm_cat_breakdown,
        "mcnemar_discordant_pairs_vs_strided_cascade": {
            "vs_single_window_cascade_test": mcnemar_full_pair(y_test, cas_test["strided_hardened"]["preds"], cas_test["single_window_fast"]["preds"]),
            "vs_transformer_onnx_int8_test": mcnemar_full_pair(y_test, cas_test["strided_hardened"]["preds"], tf_pred_int8),
            "vs_transformer_onnx_int8_adv": mcnemar_full_pair(y_adv, cas_adv["strided_hardened"]["preds"], tf_adv_pred_int8),
            "vs_crs_pl2_tuned_test": mcnemar_full_pair(y_test, cas_test["strided_hardened"]["preds"], (crs_test_pl2 >= best_th_f1).astype(np.int64)),
            "vs_sqlglot_structural_test": mcnemar_full_pair(y_test, cas_test["strided_hardened"]["preds"], ast_pred_te),
        },
        "fair_finops_cloud_run_usd_per_1m_requests": {
            "cascade_single_window_int8_256mb": cost_cas_sw,
            "cascade_strided_hardened_int8_256mb": cost_cas_st,
            "transformer_4layer_onnx_fp32_512mb": cost_tf_fp32,
            "transformer_4layer_onnx_int8_256mb": cost_tf_int8,
            "sqlglot_ast_parser_only_256mb": cost_ast_only,
            "savings_strided_cascade_vs_transformer_onnx_fp32_pct": round(100.0 * (1.0 - cost_cas_st / cost_tf_fp32), 2),
            "savings_strided_cascade_vs_transformer_onnx_int8_pct": round(100.0 * (1.0 - cost_cas_st / cost_tf_int8), 2),
            "savings_single_window_vs_transformer_onnx_int8_pct": round(100.0 * (1.0 - cost_cas_sw / cost_tf_int8), 2),
            "speedup_strided_vs_transformer_onnx_int8": round(tf_int8_lat_summary["mean_ms"] / st_lat_summary["mean_ms"], 2),
            "speedup_single_window_vs_transformer_onnx_int8": round(tf_int8_lat_summary["mean_ms"] / sw_lat_summary["mean_ms"], 2),
        },
    }

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "wall_time_sec": report["wall_time_sec"],
        "cascade_single_window": {
            "f1": report["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]["held_out_test"]["f1"],
            "adv_recall": report["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]["adversarial_obfuscated_recall"]["point"],
            "mean_ms": sw_lat_summary["mean_ms"],
            "p99_ms": sw_lat_summary["p99_ms"],
        },
        "cascade_strided_hardened": {
            "f1": report["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["held_out_test"]["f1"],
            "f1_95ci": report["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["held_out_test"]["bootstrap_95ci"]["f1_95ci"],
            "fpr_cp_95ci": report["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["held_out_test"]["fpr_clopper_pearson"]["two_sided_95"],
            "adv_recall": report["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["adversarial_obfuscated_recall"]["point"],
            "orm_2000_fpr_cp_95ci": report["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["hard_benign_orm_2000_fpr"],
            "mean_ms": st_lat_summary["mean_ms"],
            "p99_ms": st_lat_summary["p99_ms"],
        },
        "crs_v4_fair_comparison": {
            "pl2_default_th5_f1_fpr_orm": [
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]["held_out_test"]["f1"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]["held_out_test"]["fpr"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]["hard_benign_orm_2000_fpr"]["point"],
            ],
            "pl1_strict_th5_f1_fpr_orm": [
                report["fair_owasp_crs_v4_tuning_analysis"]["pl1_only_th5"]["held_out_test"]["f1"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl1_only_th5"]["held_out_test"]["fpr"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl1_only_th5"]["hard_benign_orm_2000_fpr"]["point"],
            ],
            "pl2_val_tuned_best_f1": [
                best_th_f1,
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_val_tuned_best_f1"]["held_out_test"]["f1"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_val_tuned_best_f1"]["held_out_test"]["fpr"],
                report["fair_owasp_crs_v4_tuning_analysis"]["pl2_val_tuned_best_f1"]["hard_benign_orm_2000_fpr"]["point"],
            ],
        },
        "transformer_onnx_int8": {
            "size_kb": tf_res["int8_size_kb"],
            "f1": report["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]["held_out_test"]["f1"],
            "adv_recall": report["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]["adv_recall"]["point"],
            "mean_ms": tf_int8_lat_summary["mean_ms"],
            "p99_ms": tf_int8_lat_summary["p99_ms"],
        },
        "sqlglot_structural_baseline": {
            "f1": report["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]["held_out_test"]["f1"],
            "fpr": report["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]["held_out_test"]["fpr"],
            "orm_2000_fpr": report["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]["hard_benign_orm_2000_fpr"]["point"],
            "mean_ms": ast_lat_summary["mean_ms"],
        },
        "fair_finops_summary": report["fair_finops_cloud_run_usd_per_1m_requests"],
        "mcnemar_pairs": report["mcnemar_discordant_pairs_vs_strided_cascade"],
        "sha256": hashlib.sha256(OUT_JSON.read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()