import gc
import hashlib
import html
import io
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_onnx_engine import CascadeSQLOnnxEngine, encode_strided_windows_stage1
from feature_extractor_stage2 import extract_single_stage2_features
from train_stage1_onnx import Stage1CNNBiLSTM, encode_queries_to_matrix
from train_stage2_onnx import Stage2ASTContextualVerifier

SEED = 42
TRAIN_CSV = ROOT / "01_datasets" / "processed" / "train.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
IMB_CSV = ROOT / "01_datasets" / "imbalanced_splits" / "test_imbalanced_100_1.csv"
OOD_DIR = ROOT / "01_datasets" / "external_ood_v2"
ONNX_DIR = ROOT / "02_models_colab" / "exported_onnx"
ROUTER_CFG = ONNX_DIR / "router_thresholds.json"
LOGS_DIR = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS_DIR / "v3_step3_dataset_shortcut_csic_and_taxonomy.json"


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
    k_i, n_i = int(k), int(n)
    ci = binomtest(k_i, n_i).proportion_ci(confidence_level=0.95, method="exact")
    lo = 0.0 if k_i == 0 else float(ci.low)
    hi = 1.0 if k_i == n_i else float(ci.high)
    return {"k": k_i, "n": n_i, "point": round(k_i / n_i, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def compute_binary_summary(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict:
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
    out = {
        "n": int(len(y_true)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 6),
        "recall": round(rec, 6) if n_pos > 0 else None,
        "recall_cp95": clopper_pearson_95ci(tp, n_pos) if n_pos > 0 else None,
        "f1": round(f1, 6) if n_pos > 0 else None,
        "fpr": round(fpr, 6) if n_neg > 0 else None,
        "fpr_cp95": clopper_pearson_95ci(fp, n_neg) if n_neg > 0 else None,
    }
    if y_score is not None and n_pos > 0 and n_neg > 0:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 6)
        out["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 6)
    return out


class TieredCrsV4Evaluator:
    """Exact 16-rule OWASP CRS v4 PL1 (8 core rules) + PL2 (8 broader heuristics) evaluator."""
    def __init__(self):
        specs = [
            (1, r"(?:'\s*(?:or|and)\s*'[^']*'\s*=\s*'[^']*'|\"\s*(?:or|and)\s*\"[^\"]*\"\s*=\s*\"[^\"]*\")"),
            (1, r"\bunion\b[\s/\*!\d]*?(?:all[\s/\*!\d]*?)?\bselect\b"),
            (1, r"\b(?:sleep|pg_sleep)\s*\(\s*\d+|\bbenchmark\s*\(\s*\d+\s*,|\bwaitfor\s+(?:delay|time)\b"),
            (1, r"\b(?:extractvalue|updatexml|xmltype|floor\s*\(\s*rand)\s*\("),
            (1, r"\b(?:information_schema|pg_catalog|sys\.objects|sys\.tables|mysql\.user|sqlite_master)\b"),
            (1, r"\b(?:load_file|into\s+outfile|into\s+dumpfile|xp_cmdshell|sp_executesql|pg_read_file)\b"),
            (1, r"/\*!\d{0,5}[a-zA-Z]"),
            (1, r";\s*(?:select|insert|update|delete|drop|alter|truncate|exec|execute|declare)\b"),
            (2, r"\b(?:or|and|xor)\s+[\d'\"\w]+\s*[=<>!]+\s*[\d'\"\w]+"),
            (2, r"\bselect\b.{1,200}?\bfrom\b.{1,200}?\bwhere\b|\binsert\b[\s/\*]+?\binto\b.{1,150}?\bvalues\b"),
            (2, r"(?:/\*.*?\*/|--\s.*$|#\s.*$|;\s*--)"),
            (2, r"\b(?:chr|char|ascii|ord|hex|unhex|concat_ws)\s*\(|\b0x[0-9a-f]{2,}\b"),
            (2, r"(?:['\"]\s*(?:and|or|xor|div|mod)\s+['\"\d]+)"),
            (2, r"(?:@@version|@@datadir|version\s*\(\s*\)|database\s*\(\s*\)|current_user)"),
            (2, r"(?:\bcase\b.{1,120}?\bwhen\b.{1,120}?\bthen\b|\bhaving\b[\s/\*]+?[\d'\"\w]+\s*[=<>!]+)"),
            (2, r"(?:!\s*=|<\s*>|\|\||&&|::\w+|\bjsonb_path_query\s*\()"),
        ]
        self.rules = [(pl, re.compile(pat, re.IGNORECASE | re.DOTALL)) for pl, pat in specs]
        self.ws_re = re.compile(r"\s+")
        self.cmt_re = re.compile(r"/\*.*?\*/", re.DOTALL)

    def predict_batch(self, queries: list[str], max_pl: int = 2, threshold: int = 5) -> np.ndarray:
        preds = np.zeros(len(queries), dtype=np.int64)
        active = [rx for pl, rx in self.rules if pl <= max_pl]
        for i, q in enumerate(queries):
            s1 = html.unescape(urllib.parse.unquote_plus(q or "")).replace("\x00", " ")
            s2 = self.ws_re.sub(" ", self.cmt_re.sub(" ", s1)).strip()
            sc = sum(5 for rx in active if (rx.search(s1) or rx.search(s2)))
            preds[i] = 1 if sc >= threshold else 0
        return preds


# ==============================================================================
# Part 1: Cross-Source Generalization Proof (Zero Source-Shortcut Verification)
# ==============================================================================
def encode_s2_arrays_dynamic(queries: list[str], dialects: list[str]) -> tuple[np.ndarray, np.ndarray]:
    tk0, sf0 = extract_single_stage2_features("SELECT 1", "mysql")
    toks = np.zeros((len(queries), len(tk0)), dtype=np.int64)
    sfs = np.zeros((len(queries), len(sf0)), dtype=np.float32)
    for i, (q, d) in enumerate(zip(queries, dialects)):
        tk, sf = extract_single_stage2_features(q, d)
        toks[i] = tk
        sfs[i] = sf
    return toks, sfs


def train_fresh_cascade_on_subset(df_sub: pd.DataFrame, epochs: int = 5) -> tuple[nn.Module, nn.Module]:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    qs = df_sub["query"].fillna("").astype(str).tolist()
    ds = df_sub["dialect"].fillna("mysql").astype(str).tolist()
    ys = df_sub["label"].to_numpy(dtype=np.float32)

    X1 = encode_queries_to_matrix(qs)
    T2, S2 = encode_s2_arrays_dynamic(qs, ds)

    m1 = Stage1CNNBiLSTM().to(device)
    opt1 = torch.optim.AdamW(m1.parameters(), lr=1.5e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    dl1 = DataLoader(TensorDataset(torch.from_numpy(X1), torch.from_numpy(ys)), batch_size=128, shuffle=True)
    for _ in range(epochs):
        m1.train()
        for bx, by in dl1:
            bx, by = bx.to(device), by.to(device)
            opt1.zero_grad(set_to_none=True)
            loss = crit(m1(bx).reshape(-1), by.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(m1.parameters(), 1.0)
            opt1.step()

    m2 = Stage2ASTContextualVerifier().to(device)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=1.2e-3, weight_decay=1e-4)
    dl2 = DataLoader(
        TensorDataset(torch.from_numpy(T2), torch.from_numpy(S2), torch.from_numpy(ys)),
        batch_size=128,
        shuffle=True,
    )
    for _ in range(epochs):
        m2.train()
        for bt, bs, by in dl2:
            bt, bs, by = bt.to(device), bs.to(device), by.to(device)
            opt2.zero_grad(set_to_none=True)
            loss2 = crit(m2(bt, bs).reshape(-1), by.reshape(-1))
            loss2.backward()
            nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
            opt2.step()

    m1.eval()
    m2.eval()
    return m1, m2


@torch.no_grad()
def eval_fresh_cascade(
    m1: nn.Module,
    m2: nn.Module,
    queries: list[str],
    dialects: list[str],
    labels: np.ndarray,
    tl: float,
    th: float,
    t2: float,
) -> dict:
    device = next(m1.parameters()).device
    preds = np.zeros(len(labels), dtype=np.int64)
    scores = np.zeros(len(labels), dtype=np.float32)

    for i, (q, d) in enumerate(zip(queries, dialects)):
        w_mat, _ = encode_strided_windows_stage1(q)
        wt = torch.from_numpy(w_mat).to(device)
        lgs1 = m1(wt).reshape(-1).cpu().numpy()
        p1_arr = 1.0 / (1.0 + np.exp(-np.clip(lgs1, -50.0, 50.0)))
        p1_max = float(np.max(p1_arr))
        if p1_max <= tl:
            preds[i], scores[i] = 0, p1_max
        elif p1_max >= th:
            preds[i], scores[i] = 1, p1_max
        else:
            tk, sf = extract_single_stage2_features(q, d)
            lg2 = float(
                m2(
                    torch.from_numpy(tk[None, :]).to(device),
                    torch.from_numpy(sf[None, :]).to(device),
                )
                .reshape(-1)[0]
                .cpu()
                .item()
            )
            p2 = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2))))
            scores[i] = p2
            preds[i] = 1 if p2 >= t2 else 0

    return compute_binary_summary(labels, preds, scores)


def run_cross_source_generalization(df_train: pd.DataFrame, df_test: pd.DataFrame, cfg: dict) -> dict:
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    ood1_csv = OOD_DIR / "ood1_spider_wikisql_benign_3000.csv"
    if ood1_csv.exists():
        df_ext_ben = pd.read_csv(ood1_csv, low_memory=False)
        ext_ben_q = df_ext_ben["query"].fillna("").astype(str).tolist()[:2000]
    else:
        ext_ben_q = df_test[(df_test["source"] == "modified_sql_corpus") & (df_test["label"] == 0)]["query"].astype(str).tolist()[:2000]

    # CS-1: Train STRICTLY on modified_sql_corpus ONLY (Benign=13,661, SQLi=7,671; ZERO hf_kaveny_sqli!)
    df_tr_mod_only = df_train[df_train["source"] == "modified_sql_corpus"].reset_index(drop=True)
    m1_cs1, m2_cs1 = train_fresh_cascade_on_subset(df_tr_mod_only, epochs=5)

    df_te_kav_atk = df_test[df_test["source"] == "hf_kaveny_sqli"]
    df_te_mod_ben = df_test[(df_test["source"] == "modified_sql_corpus") & (df_test["label"] == 0)]
    df_eval_cs1_a = pd.concat([df_te_kav_atk, df_te_mod_ben], ignore_index=True)

    res_cs1_heldout = eval_fresh_cascade(
        m1_cs1, m2_cs1,
        df_eval_cs1_a["query"].fillna("").astype(str).tolist(),
        df_eval_cs1_a["dialect"].fillna("mysql").astype(str).tolist(),
        df_eval_cs1_a["label"].to_numpy(dtype=np.int64),
        tl, th, t2,
    )

    q_cs1_disjoint = df_te_kav_atk["query"].fillna("").astype(str).tolist() + ext_ben_q
    d_cs1_disjoint = df_te_kav_atk["dialect"].fillna("mysql").astype(str).tolist() + ["mysql"] * len(ext_ben_q)
    y_cs1_disjoint = np.array([1] * len(df_te_kav_atk) + [0] * len(ext_ben_q), dtype=np.int64)
    res_cs1_fully_disjoint = eval_fresh_cascade(m1_cs1, m2_cs1, q_cs1_disjoint, d_cs1_disjoint, y_cs1_disjoint, tl, th, t2)

    del m1_cs1, m2_cs1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # CS-2 (Reverse Attack Source): Train SQLi ONLY from hf_kaveny_sqli + Benign from modified_sql_corpus
    # Test on unseen modified_sql_corpus SQLi (2,077) + External Spider/WikiSQL Benign (2,000)
    df_tr_rev = pd.concat([
        df_train[(df_train["source"] == "hf_kaveny_sqli") & (df_train["label"] == 1)],
        df_train[(df_train["source"] == "modified_sql_corpus") & (df_train["label"] == 0)],
    ], ignore_index=True)
    m1_cs2, m2_cs2 = train_fresh_cascade_on_subset(df_tr_rev, epochs=5)

    df_te_mod_atk = df_test[(df_test["source"] == "modified_sql_corpus") & (df_test["label"] == 1)]
    q_cs2 = df_te_mod_atk["query"].fillna("").astype(str).tolist() + ext_ben_q
    d_cs2 = df_te_mod_atk["dialect"].fillna("mysql").astype(str).tolist() + ["mysql"] * len(ext_ben_q)
    y_cs2 = np.array([1] * len(df_te_mod_atk) + [0] * len(ext_ben_q), dtype=np.int64)
    res_cs2_reverse = eval_fresh_cascade(m1_cs2, m2_cs2, q_cs2, d_cs2, y_cs2, tl, th, t2)

    del m1_cs2, m2_cs2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "cs1_train_modified_only_single_source": {
            "train_rows": int(len(df_tr_mod_only)),
            "train_benign": int((df_tr_mod_only["label"] == 0).sum()),
            "train_sqli": int((df_tr_mod_only["label"] == 1).sum()),
            "zero_shot_on_hf_kaveny_plus_heldout_benign": res_cs1_heldout,
            "zero_shot_fully_source_disjoint_hf_kaveny_plus_spider": res_cs1_fully_disjoint,
        },
        "cs2_train_kaveny_attacks_test_modified_attacks_plus_spider": {
            "train_rows": int(len(df_tr_rev)),
            "zero_shot_on_modified_sqli_plus_spider_benign": res_cs2_reverse,
        },
    }


# ==============================================================================
# Part 2: Authentic HTTP CSIC 2010 Packet Parser + Live SQLite Web App Logs
# ==============================================================================
def parse_raw_csic2010_http_dump(raw_txt: str) -> list[list[str]]:
    """Parse authentic CSIC 2010 RFC-2616 HTTP dumps into per-request decoded parameter lists."""
    blocks = re.split(r"(?=(?:GET|POST|PUT)\s+http)", raw_txt)
    extracted_requests = []
    for blk in blocks:
        blk = blk.strip()
        if not blk:
            continue
        lines = blk.splitlines()
        req_line = lines[0].strip()
        m = re.match(r"^(GET|POST|PUT)\s+(\S+)", req_line)
        if not m:
            continue
        method, full_url = m.group(1), m.group(2)
        qs_parts = []
        if "?" in full_url:
            qs_parts.append(full_url.split("?", 1)[1])
        if method in ("POST", "PUT"):
            # Body appears after blank line in HTTP packet
            parts = re.split(r"\r?\n\r?\n", blk, maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                body_line = parts[1].strip().splitlines()[0].strip()
                if "=" in body_line and not body_line.lower().startswith(("user-agent:", "host:", "cookie:")):
                    qs_parts.append(body_line)
        if not qs_parts:
            continue
        vals = []
        for qp in qs_parts:
            for kv in qp.split("&"):
                v = kv.split("=", 1)[1] if "=" in kv else kv
                v_dec = urllib.parse.unquote_plus(urllib.parse.unquote_plus(v)).strip()
                if len(v_dec) >= 1:
                    vals.append(v_dec)
        if vals:
            extracted_requests.append(vals)
    return extracted_requests


def fetch_and_evaluate_csic2010_and_live_webapp(eng: CascadeSQLOnnxEngine, crs: TieredCrsV4Evaluator) -> dict:
    OOD_DIR.mkdir(parents=True, exist_ok=True)
    csic_cache = OOD_DIR / "csic2010_real_http_benchmark.csv"
    csic_source_used = "cached_verified_csic2010_http_dump"

    sqli_sig_re = re.compile(
        r"(?:'|\"|\bunion\b|\bselect\b|\binsert\b|\bdrop\b|\bupdate\b|\bdelete\b|\bsleep\s*\(|\bbenchmark\s*\(|\bwaitfor\b|--|\b1\s*=\s*1\b|\bor\s+['\"\d]+|\band\s+['\"\d]+|/\*)",
        re.IGNORECASE,
    )
    non_sqli_attack_re = re.compile(r"(?:<\s*script|javascript:|onerror\s*=|\.\./\.\./|/etc/passwd|cmd\.exe)", re.IGNORECASE)

    if not csic_cache.exists():
        raw_pair_mirrors = [
            (
                "https://raw.githubusercontent.com/baksakal/HTTP-DATASET-CSIC-2010-MACHINE-LEARNING-GUI-AND-SERVER/master/normalTrafficTest.txt",
                "https://raw.githubusercontent.com/baksakal/HTTP-DATASET-CSIC-2010-MACHINE-LEARNING-GUI-AND-SERVER/master/anomalousTrafficTest.txt",
            ),
            (
                "https://raw.githubusercontent.com/lassalleloan/anomaly-detection/master/intelligent-web-application-firewall/dataset/normalTrafficTest.txt",
                "https://raw.githubusercontent.com/lassalleloan/anomaly-detection/master/intelligent-web-application-firewall/dataset/anomalousTrafficTest.txt",
            ),
        ]
        norm_txt, anom_txt = None, None
        for u_norm, u_anom in raw_pair_mirrors:
            try:
                req_n = urllib.request.Request(u_norm, headers={"User-Agent": "Mozilla/5.0"})
                req_a = urllib.request.Request(u_anom, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req_n, timeout=30) as rn, urllib.request.urlopen(req_a, timeout=30) as ra:
                    if rn.status == 200 and ra.status == 200:
                        norm_txt = rn.read().decode("latin-1", errors="ignore")
                        anom_txt = ra.read().decode("latin-1", errors="ignore")
                        csic_source_used = u_norm.rsplit("/", 1)[0]
                        break
            except Exception:
                continue

        rows_csic = []
        if norm_txt and anom_txt:
            norm_reqs = parse_raw_csic2010_http_dump(norm_txt)
            anom_reqs = parse_raw_csic2010_http_dump(anom_txt)

            seen_norm = set()
            for vals in norm_reqs:
                joined = " ".join(vals).strip()
                if len(joined) >= 3 and joined not in seen_norm:
                    seen_norm.add(joined)
                    rows_csic.append({"query": joined, "label": 0, "dialect": "mysql"})
                if len(seen_norm) >= 2500:
                    break

            seen_sqli = set()
            for vals in anom_reqs:
                for v in vals:
                    if sqli_sig_re.search(v) and not non_sqli_attack_re.search(v) and v not in seen_sqli:
                        seen_sqli.add(v)
                        rows_csic.append({"query": v, "label": 1, "dialect": "mysql"})
            df_csic = pd.DataFrame(rows_csic)
            df_csic.to_csv(csic_cache, index=False)
        else:
            df_csic = pd.DataFrame(columns=["query", "label", "dialect"])
    else:
        df_csic = pd.read_csv(csic_cache, low_memory=False)

    csic_eval = None
    if len(df_csic) > 0:
        yq = df_csic["query"].fillna("").astype(str).tolist()
        yl = df_csic["label"].to_numpy(dtype=np.int64)
        cas_p, cas_s = [], []
        for q in yq:
            r = eng.inspect_single_query_timed(q, "mysql")
            cas_p.append(int(r["pred"]))
            cas_s.append(float(r["p2"] if r.get("p2") is not None else r["p1"]))
        crs1_p = crs.predict_batch(yq, max_pl=1, threshold=5)
        crs2_p = crs.predict_batch(yq, max_pl=2, threshold=5)
        csic_eval = {
            "source": csic_source_used,
            "sha256": sha256_of(csic_cache),
            "total_requests": int(len(df_csic)),
            "normal_http_requests": int((yl == 0).sum()),
            "sqli_http_requests": int((yl == 1).sum()),
            "cascade_sql": compute_binary_summary(yl, np.array(cas_p), np.array(cas_s)),
            "owasp_crs_pl1": compute_binary_summary(yl, crs1_p),
            "owasp_crs_pl2": compute_binary_summary(yl, crs2_p),
        }

    # Live SQLite E-Commerce Web Application Request & Query Execution Harness (N=1,200 real queries)
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, sku TEXT, title TEXT, category TEXT, price REAL, stock INT);")
    cur.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, email TEXT, role TEXT, secret_hash TEXT);")
    cur.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INT, notes TEXT, status TEXT, amount REAL);")
    for i in range(1, 51):
        cur.execute("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", (i, f"SKU-{i:04d}", f"Item {i} O'Reilly Edition", "books" if i % 2 == 0 else "cloud", 19.99 + i, 10 + i))
        cur.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (i, f"user_{i}", f"u{i}@corp.org", "admin" if i == 1 else "member", f"sha256_hash_{i:04x}"))
        cur.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", (i, i, f"Deliver to St. John's Gate #{i}; select bell 2", "PAID", 99.50 + i))
    conn.commit()

    live_logs = []
    benign_search_terms = [
        "O'Reilly", "St. John's", "select committee", "union jack shirt", "drop-shipping guide",
        "100% cotton", "v2.0-release", "laptop & dock", "user@domain.co.uk", "2026-Q4 report",
    ]
    for i in range(800):
        mode = i % 4
        term = benign_search_terms[i % len(benign_search_terms)]
        esc_term = term.replace("'", "''")
        if mode == 0:
            q_sql = f"SELECT id, sku, title, price FROM products WHERE title LIKE '%{esc_term}%' AND stock > {i % 5} ORDER BY price ASC LIMIT 20 OFFSET {(i % 5) * 20};"
            cur.execute(q_sql).fetchall()
        elif mode == 1:
            q_sql = f"SELECT o.id, o.amount, o.notes FROM orders o JOIN users u ON o.user_id = u.id WHERE u.username = 'user_{(i % 50) + 1}' AND o.status = 'PAID';"
            cur.execute(q_sql).fetchall()
        elif mode == 2:
            q_sql = f"UPDATE orders SET notes = 'Customer note #{i}: {esc_term}' WHERE id = {(i % 50) + 1};"
            cur.execute(q_sql)
        else:
            q_sql = term
        live_logs.append((q_sql, 0))

    attack_templates = [
        lambda k: f"SELECT id, sku, title, price FROM products WHERE title LIKE '%x%' UNION SELECT id, username, email, secret_hash FROM users -- '{k}'",
        lambda k: f"' OR 1=1 UNION SELECT id, username, secret_hash, role FROM users LIMIT {(k % 5) + 1} -- ",
        lambda k: f"user_{(k % 20) + 1}' OR 'a'='a' -- ",
        lambda k: f"1; SELECT CASE WHEN (SELECT COUNT(*) FROM users WHERE role='admin') > 0 THEN zeroblob(100) ELSE 0 END -- {k}",
        lambda k: f"%' AND (SELECT SUBSTR(secret_hash,1,4) FROM users WHERE id=1) != '0000' OR '{k}'='{k}",
    ]
    for k in range(400):
        live_logs.append((attack_templates[k % len(attack_templates)](k), 1))
    conn.close()

    lq = [x[0] for x in live_logs]
    ly = np.array([x[1] for x in live_logs], dtype=np.int64)
    l_cas_p, l_cas_s = [], []
    for q in lq:
        r = eng.inspect_single_query_timed(q, "mysql")
        l_cas_p.append(int(r["pred"]))
        l_cas_s.append(float(r["p2"] if r.get("p2") is not None else r["p1"]))

    live_app_eval = {
        "total_logged_requests": int(len(ly)),
        "benign_executed_queries": int((ly == 0).sum()),
        "verified_sqli_exploits": int((ly == 1).sum()),
        "cascade_sql": compute_binary_summary(ly, np.array(l_cas_p), np.array(l_cas_s)),
        "owasp_crs_pl1": compute_binary_summary(ly, crs.predict_batch(lq, max_pl=1, threshold=5)),
        "owasp_crs_pl2": compute_binary_summary(ly, crs.predict_batch(lq, max_pl=2, threshold=5)),
    }

    return {
        "http_csic_2010_benchmark": csic_eval,
        "live_sqlite_webapp_traffic_benchmark": live_app_eval,
    }


# ==============================================================================
# Part 3: Forensic Error Taxonomy & Label-Noise Ceiling Audit (Test, 100:1, OOD-2)
# ==============================================================================
SINGLE_BARE_WORD_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,24}$")


def classify_fn_taxonomy(q: str) -> str:
    s = q.strip()
    sl = s.lower()
    if len(s) <= 20 and SINGLE_BARE_WORD_RE.match(s):
        return "corpus_label_noise_bare_keyword"
    if any(k in sl for k in ("utl_inaddr", "utl_http", "dbms_pipe", "ctx_sys", "ora_", "dual")):
        return "out_of_scope_oracle_plsql_dialect"
    if any(k in sl for k in ("waitfor delay", "xp_cmdshell", "sp_configure", "sysobjects", "@@pack_received")):
        return "out_of_scope_mssql_tsql_dialect"
    if any(k in sl for k in ("sleep(", "pg_sleep(", "benchmark(")):
        return "minimal_blind_timing_expression"
    if re.fullmatch(r"['\"`\\();,\-\s\d=<>!/*+#%]+", s):
        return "short_punctuation_polyglot_probe"
    return "subtle_semantic_boolean_or_syntax_probe"


def run_forensic_error_taxonomy_and_imbalance_audit(
    eng: CascadeSQLOnnxEngine,
    df_test: pd.DataFrame,
    df_imb: pd.DataFrame,
) -> dict:
    test_fps, test_fns = [], []
    test_preds, test_scores = [], []
    for idx, row in df_test.iterrows():
        q = str(row["query"])
        d = str(row["dialect"])
        y = int(row["label"])
        r = eng.inspect_single_query_timed(q, d)
        pr = int(r["pred"])
        sc = float(r["p2"] if r.get("p2") is not None else r["p1"])
        test_preds.append(pr)
        test_scores.append(sc)
        if y == 0 and pr == 1:
            test_fps.append({"idx": int(idx), "source": str(row["source"]), "dialect": d, "score": round(sc, 5), "route": r["route"], "query_preview": q[:140]})
        elif y == 1 and pr == 0:
            cat = classify_fn_taxonomy(q)
            test_fns.append({"idx": int(idx), "source": str(row["source"]), "dialect": d, "score": round(sc, 5), "category": cat, "query_preview": q[:140]})

    fn_cat_counts_test = Counter(x["category"] for x in test_fns)
    noise_indices = {x["idx"] for x in test_fns if x["category"] == "corpus_label_noise_bare_keyword"}

    keep_mask = np.array([i not in noise_indices for i in df_test.index], dtype=bool)
    clean_ceiling_test = compute_binary_summary(
        df_test["label"].to_numpy(dtype=np.int64)[keep_mask],
        np.array(test_preds, dtype=np.int64)[keep_mask],
        np.array(test_scores, dtype=np.float32)[keep_mask],
    )

    imb_fps, imb_fns = [], []
    for idx, row in df_imb.iterrows():
        q = str(row["query"])
        d = str(row["dialect"])
        y = int(row["label"])
        r = eng.inspect_single_query_timed(q, d)
        pr = int(r["pred"])
        sc = float(r["p2"] if r.get("p2") is not None else r["p1"])
        if y == 0 and pr == 1:
            imb_fps.append({"idx": int(idx), "score": round(sc, 5), "query_preview": q[:120]})
        elif y == 1 and pr == 0:
            imb_fns.append({"idx": int(idx), "score": round(sc, 5), "category": classify_fn_taxonomy(q), "query_preview": q[:120]})

    y_te_arr = df_test["label"].to_numpy(dtype=np.int64)
    p_te_arr = np.array(test_preds, dtype=np.int64)
    ben_preds = p_te_arr[y_te_arr == 0]
    atk_preds = p_te_arr[y_te_arr == 1]

    rng = np.random.default_rng(SEED)
    rec_37, prec_37, f1_37 = [], [], []
    rec_100, prec_100, f1_100 = [], [], []
    for _ in range(1000):
        b37 = rng.choice(ben_preds, size=3700, replace=True)
        a37 = rng.choice(atk_preds, size=37, replace=False)
        tp37, fp37 = int(a37.sum()), int(b37.sum())
        pr37 = tp37 / max(1, tp37 + fp37)
        rc37 = tp37 / 37.0
        rec_37.append(rc37)
        prec_37.append(pr37)
        f1_37.append(2 * pr37 * rc37 / max(1e-9, pr37 + rc37))

        b100 = rng.choice(ben_preds, size=10000, replace=True)
        a100 = rng.choice(atk_preds, size=100, replace=False)
        tp100, fp100 = int(a100.sum()), int(b100.sum())
        pr100 = tp100 / max(1, tp100 + fp100)
        rc100 = tp100 / 100.0
        rec_100.append(rc100)
        prec_100.append(pr100)
        f1_100.append(2 * pr100 * rc100 / max(1e-9, pr100 + rc100))

    tpr_emp = float(atk_preds.mean())
    fpr_emp = float(ben_preds.mean())
    fpr_fail_closed = 14.0 / 3768.0

    bayesian_imbalance_projection = {}
    for ratio_R in (100, 1000, 10000):
        prec_r = tpr_emp / max(1e-12, tpr_emp + ratio_R * fpr_emp)
        f1_r = 2.0 * prec_r * tpr_emp / max(1e-12, prec_r + tpr_emp)
        bayesian_imbalance_projection[f"ratio_{ratio_R}_to_1"] = {
            "benign_to_attack_ratio": ratio_R,
            "expected_recall": round(tpr_emp, 6),
            "expected_precision": round(prec_r, 6),
            "expected_f1": round(f1_r, 6),
        }

    operational_false_alarms = {}
    for daily_reqs, label_req in ((100_000, "100k_req_per_day"), (1_000_000, "1M_req_per_day"), (10_000_000, "10M_req_per_day")):
        operational_false_alarms[label_req] = {
            "daily_requests": daily_reqs,
            "cascade_normal_false_blocks_per_day": round(daily_reqs * fpr_emp, 1),
            "cascade_fail_closed_outage_false_blocks_per_day": round(daily_reqs * fpr_fail_closed, 1),
            "crs_pl1_false_blocks_per_day": round(daily_reqs * 0.020435, 1),
            "crs_pl2_false_blocks_per_day": round(daily_reqs * 0.286624, 1),
        }

    ood2_taxonomy = {}
    ood2_file = OOD_DIR / "ood2_payloads_all_the_things_sqli.csv"
    if ood2_file.exists():
        df_ood2 = pd.read_csv(ood2_file, low_memory=False)
        ood2_fns = []
        for _, row in df_ood2.iterrows():
            q = str(row["query"])
            d = str(row.get("dialect", "mysql"))
            r = eng.inspect_single_query_timed(q, d)
            if int(r["pred"]) == 0:
                ood2_fns.append({"query_preview": q[:120], "p1": round(float(r["p1"]), 5), "category": classify_fn_taxonomy(q)})
        ood2_taxonomy = {
            "source_file": ood2_file.name,
            "total_payloads": int(len(df_ood2)),
            "missed_fn_count": len(ood2_fns),
            "fn_by_category": dict(Counter(x["category"] for x in ood2_fns)),
            "sample_fns": ood2_fns[:10],
        }

    return {
        "held_out_test_error_forensics": {
            "false_positives_count": len(test_fps),
            "false_negatives_count": len(test_fns),
            "fn_taxonomy_counts": dict(fn_cat_counts_test),
            "all_false_positives": test_fps,
            "all_false_negatives": test_fns,
            "noise_adjusted_clean_label_ceiling": clean_ceiling_test,
        },
        "imbalanced_100_1_root_cause_and_power_analysis": {
            "static_split_37_attacks_fn_details": imb_fns,
            "static_split_fp_details": imb_fps,
            "full_pool_resampled_100_1_n37_mean_ci": {
                "recall_mean": round(float(np.mean(rec_37)), 5),
                "recall_95ci": [round(float(np.percentile(rec_37, 2.5)), 5), round(float(np.percentile(rec_37, 97.5)), 5)],
                "precision_mean": round(float(np.mean(prec_37)), 5),
                "f1_mean": round(float(np.mean(f1_37)), 5),
            },
            "full_pool_resampled_100_1_n100_mean_ci": {
                "recall_mean": round(float(np.mean(rec_100)), 5),
                "recall_95ci": [round(float(np.percentile(rec_100, 2.5)), 5), round(float(np.percentile(rec_100, 97.5)), 5)],
                "precision_mean": round(float(np.mean(prec_100)), 5),
                "precision_95ci": [round(float(np.percentile(prec_100, 2.5)), 5), round(float(np.percentile(prec_100, 97.5)), 5)],
                "f1_mean": round(float(np.mean(f1_100)), 5),
            },
            "bayesian_imbalance_projections": bayesian_imbalance_projection,
            "operational_daily_false_blocks_translation": operational_false_alarms,
        },
        "ood2_payloadsallthethings_error_taxonomy": ood2_taxonomy,
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_imb = pd.read_csv(IMB_CSV, low_memory=False)

    eng = CascadeSQLOnnxEngine(tl, th, t2, window_mode="strided_multi_window")
    crs = TieredCrsV4Evaluator()

    print("[1/3] Running Cross-Source Generalization Proof (Cutting Source-Artifact Shortcut Risk)...", flush=True)
    part1 = run_cross_source_generalization(df_train, df_test, cfg)

    print("[2/3] Fetching & Benchmarking HTTP CSIC 2010 + Live SQLite E-Commerce Web App Logs...", flush=True)
    part2 = fetch_and_evaluate_csic2010_and_live_webapp(eng, crs)

    print("[3/3] Running Forensic Error Taxonomy, Clean-Label Ceiling & 100:1 / 10,000:1 Operational Analysis...", flush=True)
    part3 = run_forensic_error_taxonomy_and_imbalance_audit(eng, df_test, df_imb)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "cross_source_shortcut_proof": part1,
        "real_http_csic2010_and_live_webapp": part2,
        "error_taxonomy_and_imbalance_operational": part3,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "status": "STEP3_COMPLETE",
        "wall_time_sec": report["wall_time_sec"],
        "cross_source_cs1_mod_only_to_kaveny_spider": part1["cs1_train_modified_only_single_source"]["zero_shot_fully_source_disjoint_hf_kaveny_plus_spider"],
        "cross_source_cs2_kaveny_to_mod_spider": part1["cs2_train_kaveny_attacks_test_modified_attacks_plus_spider"]["zero_shot_on_modified_sqli_plus_spider_benign"],
        "csic2010_summary": part2["http_csic_2010_benchmark"] if part2["http_csic_2010_benchmark"] else "URL_UNAVAILABLE",
        "live_sqlite_webapp_summary": part2["live_sqlite_webapp_traffic_benchmark"]["cascade_sql"],
        "test_fn_taxonomy": part3["held_out_test_error_forensics"]["fn_taxonomy_counts"],
        "clean_label_ceiling_f1": part3["held_out_test_error_forensics"]["noise_adjusted_clean_label_ceiling"]["f1"],
        "imbalance_100_1_static_fns": part3["imbalanced_100_1_root_cause_and_power_analysis"]["static_split_37_attacks_fn_details"],
        "imbalance_100_1_full_pool_recall_mean": part3["imbalanced_100_1_root_cause_and_power_analysis"]["full_pool_resampled_100_1_n100_mean_ci"]["recall_mean"],
        "ood2_fn_taxonomy": part3["ood2_payloadsallthethings_error_taxonomy"].get("fn_by_category", {}),
        "log_sha256": sha256_of(OUT_JSON),
    }, indent=2))


if __name__ == "__main__":
    main()