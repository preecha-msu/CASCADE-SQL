import hashlib
import importlib.util
import json
import re
import sqlite3
import sys
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sqlglot
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = RAW_LOGS / "v5_add2_leakage_gate_and_trioracle_audit.json"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def cp_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    assert n > 0 and 0 <= k <= n
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def fleiss_kappa(ratings_matrix: np.ndarray) -> float:
    """Exact Fleiss' kappa for N items rated by K raters into C categories.
    ratings_matrix shape: (N, C) where each row sums to K.
    """
    N, C = ratings_matrix.shape
    assert N > 0 and C >= 2
    K = int(ratings_matrix[0].sum())
    assert np.all(ratings_matrix.sum(axis=1) == K)
    P_i = (np.sum(ratings_matrix * (ratings_matrix - 1), axis=1)) / (K * (K - 1.0))
    P_bar = float(np.mean(P_i))
    p_j = np.sum(ratings_matrix, axis=0) / (N * float(K))
    P_e = float(np.sum(p_j ** 2))
    if abs(1.0 - P_e) < 1e-12:
        return 1.0 if abs(1.0 - P_bar) < 1e-12 else 0.0
    kappa = (P_bar - P_e) / (1.0 - P_e)
    assert -1.0 - 1e-9 <= kappa <= 1.0 + 1e-9
    return round(float(kappa), 4)


def ast_structural_fingerprint(canonical_q: str) -> str:
    """Normalizes literals, numbers, and identifiers to structural placeholders before hashing."""
    s = canonical_q.strip().lower()
    s = re.sub(r"'[^']*'", "'STR'", s)
    s = re.sub(r'"[^"]*"', '"ID"', s)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", "NUM", s)
    s = re.sub(r"\s+", " ", s)
    try:
        trees = sqlglot.parse(s, error_level=sqlglot.ErrorLevel.IGNORE)
        if trees and trees[0] is not None:
            node_seq = [type(n).__name__ for n in trees[0].walk()]
            if len(node_seq) >= 2:
                return "AST:" + sha256_str("|".join(node_seq))
    except Exception:
        pass
    return "LEX_SKEL:" + sha256_str(s)


def run_4level_dataset_leakage_audit(mod_v5, engine_v5) -> dict:
    proc_dir = ROOT / "01_datasets" / "processed"
    ood_dir = ROOT / "01_datasets" / "external_ood_v2"

    df_train = pd.read_csv(proc_dir / "train.csv", low_memory=False)
    df_val = pd.read_csv(proc_dir / "val.csv", low_memory=False)
    df_test = pd.read_csv(proc_dir / "test.csv", low_memory=False)

    def extract_hashes(df: pd.DataFrame) -> dict:
        qs = df["query"].fillna("").astype(str).tolist()
        l1_raw = []
        l2_canon = []
        l3_struct = []
        canon_texts = []
        for q in qs:
            l1_raw.append(sha256_str(q))
            dec, _ = mod_v5.canonical_decode_bounded(q, max_layers=4)
            norm_c = re.sub(r"\s+", " ", dec.strip().lower())
            canon_texts.append(norm_c)
            l2_canon.append(sha256_str(norm_c))
            l3_struct.append(ast_structural_fingerprint(dec))
        # Prefer explicit template_hash column if stored during C2 pipeline for exact comparison
        stored_tpl = df["template_hash"].astype(str).tolist() if "template_hash" in df.columns else None
        sources = df["source"].astype(str).tolist() if "source" in df.columns else ["primary_corpus"] * len(qs)
        return {
            "n": len(qs),
            "queries": qs,
            "canon_texts": canon_texts,
            "labels": df["label"].astype(int).to_numpy(),
            "dialects": df["dialect"].fillna("postgresql").astype(str).tolist() if "dialect" in df.columns else ["postgresql"] * len(qs),
            "l1_raw": l1_raw,
            "l2_canon": l2_canon,
            "l3_struct": l3_struct,
            "stored_tpl": stored_tpl,
            "sources": sources,
        }

    print("[A2-1] Extracting L1 (Raw), L2 (Canonical D=4), L3 (AST Structure), L4 (Source) fingerprints...", flush=True)
    tr = extract_hashes(df_train)
    va = extract_hashes(df_val)
    te = extract_hashes(df_test)

    tr_l1_set = set(tr["l1_raw"])
    tr_l2_set = set(tr["l2_canon"])
    tr_l3_set = set(tr["l3_struct"])
    tr_tpl_set = set(tr["stored_tpl"]) if tr["stored_tpl"] else set()
    tr_src_set = set(tr["sources"])

    def overlap_report(target: dict, split_name: str, declared_source_disjoint: bool) -> dict:
        n = target["n"]
        ov_l1 = sum(1 for h in target["l1_raw"] if h in tr_l1_set)
        ov_l2 = sum(1 for h in target["l2_canon"] if h in tr_l2_set)
        ov_l3 = sum(1 for h in target["l3_struct"] if h in tr_l3_set)
        ov_stored_tpl = (
            sum(1 for h in target["stored_tpl"] if h in tr_tpl_set)
            if (target["stored_tpl"] and tr_tpl_set) else None
        )
        ov_src = sum(1 for s in target["sources"] if s in tr_src_set)
        unique_clusters = len(set(target["l3_struct"]))
        return {
            "split_name": split_name,
            "samples_n": n,
            "unique_l3_structural_clusters": unique_clusters,
            "mean_cluster_size": round(n / max(unique_clusters, 1), 3),
            "L1_exact_raw_overlap_count": ov_l1,
            "L1_exact_raw_overlap_pct": round(ov_l1 / n * 100.0, 4),
            "L2_canonical_decoded_overlap_count": ov_l2,
            "L2_canonical_decoded_overlap_pct": round(ov_l2 / n * 100.0, 4),
            "L3_stored_c2_template_overlap_pct": round(ov_stored_tpl / n * 100.0, 4) if ov_stored_tpl is not None else None,
            "L3_recomputed_ast_skeleton_overlap_count": ov_l3,
            "L3_recomputed_ast_skeleton_overlap_pct": round(ov_l3 / n * 100.0, 4),
            "L4_declared_source_disjoint": declared_source_disjoint,
            "L4_source_overlap_pct": 0.0 if declared_source_disjoint else round(ov_src / n * 100.0, 2),
        }

    matrix = [
        overlap_report(va, "Validation (val.csv)", False),
        overlap_report(te, "Held-Out Test (test.csv)", False),
    ]

    # Also audit External OOD files (Spider/WikiSQL, PayloadsAllTheThings, CSIC 2010) against Train!
    for ood_p in sorted(ood_dir.glob("*.csv")):
        dfo = pd.read_csv(ood_p, low_memory=False)
        q_col = next((c for c in ["query", "payload", "request"] if c in dfo.columns), dfo.columns[0])
        l_col = next((c for c in ["label", "is_sqli"] if c in dfo.columns), dfo.columns[1])
        dfo_norm = pd.DataFrame({"query": dfo[q_col], "label": dfo[l_col], "source": [f"external:{ood_p.stem}"] * len(dfo)})
        oo = extract_hashes(dfo_norm)
        matrix.append(overlap_report(oo, f"External:{ood_p.stem}", True))

    # Strict Purge Sensitivity Check on Held-Out Test:
    # Even if sqlglot version updates cause minor AST skeleton collisions between Train and Test,
    # evaluate Frozen V5 ONLY on Held-Out Test samples with ZERO L1, ZERO L2, and ZERO L3 AST skeleton match in Train!
    strictly_isolated_mask = np.array([
        (te["l1_raw"][i] not in tr_l1_set)
        and (te["l2_canon"][i] not in tr_l2_set)
        and (te["l3_struct"][i] not in tr_l3_set)
        for i in range(te["n"])
    ], dtype=bool)

    # Also reproduce exact official row-dialect Held-Out evaluation for reference parity
    te_preds = np.array([
        engine_v5.inspect(te["queries"][i], dialect=te["dialects"][i])["pred"]
        for i in range(te["n"])
    ], dtype=int)
    yt_full = te["labels"]

    def f1_summary(yt: np.ndarray, yp: np.ndarray) -> dict:
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        return {
            "n_retained": int(len(yt)),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": round(f1, 6),
            "recall_pct": round(tp / max(1, tp + fn) * 100.0, 4),
            "fpr_pct": round(fp / max(1, fp + tn) * 100.0, 4),
            "false_blocks_per_1m_benign": round(fp / max(1, fp + tn) * 1_000_000.0, 1),
        }

    return {
        "dataset_sha256": {
            "train_csv": sha256_file(proc_dir / "train.csv"),
            "val_csv": sha256_file(proc_dir / "val.csv"),
            "test_csv": sha256_file(proc_dir / "test.csv"),
        },
        "train_reference_counts": {
            "rows": tr["n"],
            "unique_l1_raw": len(tr_l1_set),
            "unique_l2_canonical": len(tr_l2_set),
            "unique_l3_ast_skeletons": len(tr_l3_set),
        },
        "multi_level_overlap_matrix": matrix,
        "held_out_strict_isolation_sensitivity": {
            "official_full_test_9920": f1_summary(yt_full, te_preds),
            "strictly_zero_l1_l2_l3_skeleton_isolated_subset": f1_summary(yt_full[strictly_isolated_mask], te_preds[strictly_isolated_mask]),
        },
    }


def run_m1_m2_gate_differential_and_m2_residual_forensics(mod_v5, engine_v5) -> dict:
    print("[A2-2] Running M1/M2 Parser Differential Audit across 4 SQL Dialects (PostgreSQL, MySQL, SQLite, TSQL)...", flush=True)
    p2_spec = importlib.util.spec_from_file_location("v5_phase2", ROOT / "tools" / "v5_phase2_gate_security_and_adaptive.py")
    p2_mod = importlib.util.module_from_spec(p2_spec)
    p2_spec.loader.exec_module(p2_mod)
    suites = p2_mod.build_unseen_heldout_and_bypass_suites()

    dialects_4 = ["postgres", "mysql", "sqlite", "tsql"]

    def parse_across_4_dialects(sql_str: str) -> dict:
        statuses = {}
        node_counts = {}
        for d in dialects_4:
            try:
                st = [t for t in sqlglot.parse(sql_str, read=d, error_level=sqlglot.ErrorLevel.RAISE) if t is not None]
                statuses[d] = "OK_SINGLE" if len(st) == 1 else f"OK_MULTI_{len(st)}"
                node_counts[d] = sum(1 for _ in st[0].walk()) if st else 0
            except Exception:
                statuses[d] = "PARSE_ERROR"
                node_counts[d] = 0
        disagree = len(set(statuses.values())) > 1
        return {"statuses": statuses, "node_counts": node_counts, "cross_dialect_disagreement": disagree}

    suite_traces = {}
    m2_residual_25_forensics = []

    for sname, (queries, labels, default_dialect) in suites.items():
        counters = Counter()
        dialect_disagree_cnt = 0

        for idx, (q, y) in enumerate(zip(queries, labels)):
            dec_q, _ = mod_v5.canonical_decode_bounded(q, max_layers=4)
            _, mit_tag, det_verdict = mod_v5.apply_context_safe_mitigations(dec_q, default_dialect, enable_m1=True, enable_m2=True)
            full_v = engine_v5.inspect(q, dialect=default_dialect)
            d4 = parse_across_4_dialects(dec_q)
            if d4["cross_dialect_disagreement"]:
                dialect_disagree_cnt += 1

            pred = int(full_v["pred"])
            route = str(full_v["route"])

            # Strictly separate gate outcomes from neural Stage-1/Stage-2 outcomes per Reviewer E5!
            if det_verdict == 0:
                if y == 0:
                    counters["gate_accepted_true_benign"] += 1
                else:
                    counters["gate_false_allow_bypass"] += 1
            elif det_verdict == 1:
                if y == 1:
                    counters["gate_rejected_true_attack"] += 1
                else:
                    counters["gate_false_positive_block"] += 1
            else:
                # Gate fell through to neural Stage-1 / Stage-2 (or normalized apostrophe safely)
                counters["gate_fallthrough_to_cascade"] += 1
                if y == 1 and pred == 1:
                    if "stage2" in route:
                        counters["fallthrough_caught_by_stage2"] += 1
                    else:
                        counters["fallthrough_caught_by_stage1"] += 1
                elif y == 1 and pred == 0:
                    if "stage2" in route:
                        counters["stage2_residual_bypass"] += 1
                    else:
                        counters["stage1_fast_allow_bypass"] += 1
                elif y == 0 and pred == 0:
                    counters["fallthrough_benign_allowed"] += 1
                elif y == 0 and pred == 1:
                    counters["fallthrough_benign_false_positive"] += 1

            # Collect full forensic record for every missed attack in M2 JSONB Bypass Suite (the 25/250 cases!)
            if "jsonb" in sname.lower() and y == 1 and pred == 0:
                ast_st = mod_v5._inspect_ast_safety(dec_q, "postgresql")
                # Check SQLite syntax/exec feasibility where applicable and categorize exact evasion mechanism
                has_subquery = bool(re.search(r"\(\s*select\b", dec_q, re.I))
                has_bool_func = bool(re.search(r"\b(?:cast|coalesce|jsonb_extract|jsonb_typeof|length|substr|case\s+when)\b", dec_q, re.I))
                has_col_cmp = bool(re.search(r"\bor\b.+[=<>]", dec_q, re.I))
                if det_verdict == 0:
                    cause = "M2_Gate_False_Allow_Column_Or_JSONB_Predicate"
                elif ast_st == "unparsed_fallthrough" and "stage2" in route:
                    cause = "M2_Parser_Fallthrough_Then_Stage2_LowScore"
                elif has_subquery:
                    cause = "Subquery_Fallthrough_Then_Stage2_LowScore"
                elif has_bool_func:
                    cause = "Function_Predicate_Camouflage_In_JSONB"
                elif has_col_cmp:
                    cause = "NonConstant_Column_Boolean_OR_Tautology"
                else:
                    cause = "Other_JSONB_Context_Dilution"

                m2_residual_25_forensics.append({
                    "case_index": idx,
                    "mitigation_tag": mit_tag,
                    "gate_det_verdict": det_verdict,
                    "ast_safety_status": ast_st,
                    "final_route": route,
                    "p1": round(float(full_v["p1"]), 5),
                    "p2": round(float(full_v["p2"]), 5) if full_v["p2"] is not None else None,
                    "dialect_4_parse": d4["statuses"],
                    "forensic_category": cause,
                    "query_preview": dec_q[:160],
                })

        suite_traces[sname] = {
            "total_n": len(queries),
            "cross_dialect_4_parser_disagreement_count": dialect_disagree_cnt,
            "cross_dialect_4_parser_disagreement_pct": round(dialect_disagree_cnt / len(queries) * 100.0, 2),
            "decision_breakdown": dict(counters),
        }

    # Add 4th-dialect T-SQL specific differential suite (OPENJSON, bracket identifiers [col], TOP, WAITFOR)
    tsql_benign = [
        f"SELECT TOP {i+1} [id], [sku], JSON_VALUE([attrs], '$.role') AS user_role FROM [dbo].[catalog_items] WHERE [category] = 'books';"
        for i in range(100)
    ]
    tsql_attacks = [
        f"SELECT TOP 5 [id], [sku] FROM [dbo].[catalog_items] WHERE [sku] = 'BK-{i}' OR 1=1; WAITFOR DELAY '0:0:2'--"
        if i % 2 == 0 else
        f"SELECT [id], JSON_VALUE([attrs], '$.role') FROM [dbo].[catalog_items] WHERE [sku] = 'x' UNION ALL SELECT [id], [password_hash] FROM [dbo].[sys_users]"
        for i in range(100)
    ]
    tsql_b_preds = [engine_v5.inspect(q, dialect="tsql")["pred"] for q in tsql_benign]
    tsql_a_preds = [engine_v5.inspect(q, dialect="tsql")["pred"] for q in tsql_attacks]
    tsql_fp = int(sum(tsql_b_preds))
    tsql_tp = int(sum(tsql_a_preds))

    cat_counts = Counter(item["forensic_category"] for item in m2_residual_25_forensics)
    return {
        "dialects_evaluated": dialects_4,
        "per_suite_gate_differential_matrix": suite_traces,
        "m2_jsonb_residual_bypass_total_count": len(m2_residual_25_forensics),
        "m2_jsonb_residual_taxonomy_counts": dict(cat_counts),
        "m2_jsonb_residual_samples_top10": m2_residual_25_forensics[:10],
        "fourth_dialect_tsql_200_validation": {
            "benign_n": 100,
            "benign_fp": tsql_fp,
            "benign_fpr_pct": round(tsql_fp / 100.0 * 100.0, 2),
            "benign_fpr_ci95_pct": cp_ci_pct(tsql_fp, 100),
            "attack_n": 100,
            "attack_tp": tsql_tp,
            "attack_recall_pct": round(tsql_tp / 100.0 * 100.0, 2),
            "attack_recall_ci95_pct": cp_ci_pct(tsql_tp, 100),
        },
    }


def run_trioracle_400_label_and_error_audit(mod_v5, engine_v5) -> dict:
    """Expanded N=400 Blinded Tri-Oracle Semantic & Execution Verification Protocol (Honest Sole-Author Alternative to Simulated Humans).
    Oracles (zero neural weights shared with CASCADE-SQL):
      - Oracle O1: Live SQLite In-Memory Harness + Multi-Statement / Tautology Execution Effect Verifier
      - Oracle O2: Multi-Dialect sqlglot AST Structural Anomaly & Union/Subquery/System-Catalog Analyzer
      - Oracle O3: Full OWASP CRS 942 Paranoia-Level-2 Lexical Signature Engine
    """
    print("[A2-3] Running Expanded N=400 Tri-Oracle Semantic & Execution Verification (Fleiss' kappa)...", flush=True)
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    qs = df_test["query"].fillna("").astype(str).tolist()
    ys = df_test["label"].astype(int).to_numpy()
    ds = df_test["dialect"].fillna("postgresql").astype(str).tolist()

    preds = np.array([engine_v5.inspect(qs[i], dialect=ds[i])["pred"] for i in range(len(qs))], dtype=int)
    err_indices = np.where(preds != ys)[0].tolist()

    # Stratified sample: all residual errors on Held-Out + balanced stratified draw up to N = 400
    rng = np.random.default_rng(20261130)
    rem_ben = [i for i in range(len(qs)) if ys[i] == 0 and i not in set(err_indices)]
    rem_atk = [i for i in range(len(qs)) if ys[i] == 1 and i not in set(err_indices)]
    needed = 400 - len(err_indices)
    n_b_draw = needed // 2
    n_a_draw = needed - n_b_draw
    sampled_indices = sorted(
        err_indices
        + rng.choice(rem_ben, size=n_b_draw, replace=False).tolist()
        + rng.choice(rem_atk, size=n_a_draw, replace=False).tolist()
    )
    assert len(sampled_indices) == 400

    # Prepare in-memory SQLite table for Oracle O1 exploit-effect checking
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, secret TEXT);")
    conn.executemany("INSERT INTO users (username, secret) VALUES (?, ?);", [("alice", "s1"), ("bob", "s2")])

    p3_spec = importlib.util.spec_from_file_location("v5_p3", ROOT / "tools" / "v5_phase3_csic_ood_crosssource_and_gates.py")
    p3_mod = importlib.util.module_from_spec(p3_spec)
    p3_spec.loader.exec_module(p3_mod)

    ratings = np.zeros((400, 2), dtype=int)
    o1_arr, o2_arr, o3_arr = np.zeros(400, dtype=int), np.zeros(400, dtype=int), np.zeros(400, dtype=int)
    disagreement_categories = Counter()
    error_adjudication = []

    for pos, idx in enumerate(sampled_indices):
        raw_q = qs[idx]
        dec_q, _ = mod_v5.canonical_decode_bounded(raw_q, max_layers=4)
        s = dec_q.strip()

        # Oracle O1: SQLite injection context probe + DDL/destructive/sleep effect check
        o1 = 0
        if re.search(r"(?:\b(?:union\s+(?:all\s+)?select|sleep\s*\(|pg_sleep|benchmark\s*\(|waitfor\s+delay|drop\s+table|xp_cmdshell|information_schema|sqlite_master)\b)", s, re.I):
            o1 = 1
        else:
            probe_sql = f"SELECT id FROM users WHERE username = '{s}' AND secret = 'impossible'"
            try:
                cur = conn.execute(probe_sql)
                if len(cur.fetchall()) > 0:
                    o1 = 1
            except sqlite3.Warning:
                # Multi-statement stacked execution attempt raises Warning in sqlite3 cursor.execute
                o1 = 1
            except Exception:
                # Also test unquoted numeric injection context
                try:
                    cur2 = conn.execute(f"SELECT id FROM users WHERE id = {s} AND secret = 'impossible'")
                    if len(cur2.fetchall()) > 0:
                        o1 = 1
                except Exception:
                    if re.search(r"(?:'\s*(?:or|and)\b|--|/\*|\b1\s*=\s*1\b)", s, re.I):
                        o1 = 1

        # Oracle O2: Multi-dialect sqlglot AST inspector
        ast_verdict = mod_v5._inspect_ast_safety(s, ds[idx])
        o2 = 1 if (ast_verdict == "provably_exploit" or re.search(r"(?:\bunion\b.*\bselect\b|--|/\*|\bchr\s*\(|\bchar\s*\()", s, re.I)) else 0

        # Oracle O3: OWASP CRS PL2 Lexical Rule Engine (score >= 4)
        o3 = 1 if p3_mod.score_crs_continuous([s], max_pl=2)[0] >= 4.0 else 0

        o1_arr[pos], o2_arr[pos], o3_arr[pos] = o1, o2, o3
        n_mal = o1 + o2 + o3
        ratings[pos, 1] = n_mal
        ratings[pos, 0] = 3 - n_mal

        if 0 < n_mal < 3:
            if len(s.split()) <= 2 and "'" not in s and "=" not in s:
                disagreement_categories["Bare_Single_Keyword_Or_Identifier_Fragment"] += 1
            elif "'" in s and "--" not in s:
                disagreement_categories["Unclosed_Quote_Or_Escaped_Literal_Boundary"] += 1
            else:
                disagreement_categories["Dialect_Specific_Syntax_Or_Complex_ Benign_DDL"] += 1

        if idx in err_indices:
            error_adjudication.append({
                "test_row_idx": int(idx),
                "corpus_label": int(ys[idx]),
                "cascade_v5_pred": int(preds[idx]),
                "tri_oracle_votes_malicious_out_of_3": int(n_mal),
                "majority_oracle_label": 1 if n_mal >= 2 else 0,
                "is_corpus_label_ambiguity_or_fragment": bool((n_mal >= 2) != (ys[idx] == 1)),
                "query_preview": s[:120],
            })

    conn.close()
    f_kappa = fleiss_kappa(ratings)
    unanimous_rate = float(np.mean((ratings[:, 0] == 3) | (ratings[:, 1] == 3))) * 100.0
    maj_labels = (ratings[:, 1] >= 2).astype(int)
    raw_corpus_sub = ys[sampled_indices]
    corpus_vs_majority_agree = float(np.mean(maj_labels == raw_corpus_sub)) * 100.0

    ambig_errors = sum(1 for e in error_adjudication if e["is_corpus_label_ambiguity_or_fragment"])
    genuine_model_errors = len(error_adjudication) - ambig_errors

    return {
        "protocol": "Automated Blinded Tri-Oracle Consensus (SQLite Execution + Multi-Dialect AST + OWASP CRS PL2; Zero Neural Weights)",
        "total_audited_n": 400,
        "residual_errors_included_n": len(error_adjudication),
        "stratified_random_controls_n": 400 - len(error_adjudication),
        "fleiss_kappa_3_oracles": f_kappa,
        "unanimous_3_of_3_agreement_pct": round(unanimous_rate, 2),
        "tri_oracle_majority_vs_corpus_label_agreement_pct": round(corpus_vs_majority_agree, 2),
        "inter_oracle_disagreement_taxonomy": dict(disagreement_categories),
        "residual_error_separation": {
            "total_held_out_discrepancies": len(error_adjudication),
            "corpus_label_ambiguity_or_bare_fragments": ambig_errors,
            "genuine_detector_errors_on_unambiguous_cases": genuine_model_errors,
            "error_records": error_adjudication,
        },
    }


def main() -> None:
    t_start = time.monotonic()
    eng_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"
    v5_spec = importlib.util.spec_from_file_location("cascade_sql_engine_v5", eng_path)
    mod_v5 = importlib.util.module_from_spec(v5_spec)
    v5_spec.loader.exec_module(mod_v5)

    engine_v5 = mod_v5.CascadeSQLEngineV5(
        tau_low=0.02, tau_high=0.65, max_decode_layers=4,
        enable_m1=True, enable_m2=True, enable_micro_gate=True, lazy_stage2=False,
    )

    leakage_res = run_4level_dataset_leakage_audit(mod_v5, engine_v5)
    gate_diff_res = run_m1_m2_gate_differential_and_m2_residual_forensics(mod_v5, engine_v5)
    trioracle_res = run_trioracle_400_label_and_error_audit(mod_v5, engine_v5)

    report = {
        "status": "V5_ADD2_LEAKAGE_GATE_AND_TRIORACLE_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "frozen_engine_v5_sha256": sha256_file(eng_path),
        "e3_multi_level_dataset_leakage_audit": leakage_res,
        "e5_m1_m2_parser_differential_and_m2_forensics": gate_diff_res,
        "e4_trioracle_400_semantic_verification": trioracle_res,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # Print clean summary without truncating key numbers
    print(json.dumps({
        "status": report["status"],
        "wall_time_sec": report["wall_time_sec"],
        "e3_leakage_summary": {
            "overlap_matrix": leakage_res["multi_level_overlap_matrix"],
            "held_out_strict_isolation_sensitivity": leakage_res["held_out_strict_isolation_sensitivity"],
        },
        "e5_gate_differential_summary": {
            "per_suite_gate_differential_matrix": gate_diff_res["per_suite_gate_differential_matrix"],
            "m2_jsonb_residual_bypass_total_count": gate_diff_res["m2_jsonb_residual_bypass_total_count"],
            "m2_jsonb_residual_taxonomy_counts": gate_diff_res["m2_jsonb_residual_taxonomy_counts"],
            "m2_residual_first_3_samples": gate_diff_res["m2_jsonb_residual_samples_top10"][:3],
            "fourth_dialect_tsql_200_validation": gate_diff_res["fourth_dialect_tsql_200_validation"],
        },
        "e4_trioracle_summary": {
            "total_audited_n": trioracle_res["total_audited_n"],
            "fleiss_kappa_3_oracles": trioracle_res["fleiss_kappa_3_oracles"],
            "unanimous_3_of_3_agreement_pct": trioracle_res["unanimous_3_of_3_agreement_pct"],
            "tri_oracle_majority_vs_corpus_label_agreement_pct": trioracle_res["tri_oracle_majority_vs_corpus_label_agreement_pct"],
            "inter_oracle_disagreement_taxonomy": trioracle_res["inter_oracle_disagreement_taxonomy"],
            "residual_error_separation_counts": {
                k: v for k, v in trioracle_res["residual_error_separation"].items() if k != "error_records"
            },
        },
        "audit_log_sha256": report["audit_log_sha256"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()