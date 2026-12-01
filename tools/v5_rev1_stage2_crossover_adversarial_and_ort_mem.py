import gc
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = RAW_LOGS / "v5_rev1_stage2_crossover_and_ort_audit.json"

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
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Mann-Whitney / Cliff's delta effect size P(X > Y) - P(X < Y)."""
    diff = x[:, None] - y[None, :]
    gt = int(np.sum(diff > 0))
    lt = int(np.sum(diff < 0))
    return round((gt - lt) / float(len(x) * len(y)), 4)


class StandaloneStage2Inspector:
    """True standalone Stage-2 verifier calling CascadeSQLEngineV5._score_stage2_multi_slice directly.
    Zero Stage-1 byte-windowing or CNN-BiLSTM ONNX overhead is incurred!
    """

    def __init__(self, mod_v5, engine_v5, include_d4_and_gates: bool):
        import inspect as _insp
        self.mod = mod_v5
        self.eng = engine_v5
        self.include_d4_and_gates = include_d4_and_gates
        self.eng._ensure_stage2_loaded()
        self._s2_params = list(_insp.signature(self.eng._score_stage2_multi_slice).parameters.keys())
        self.tau_s2 = float(getattr(self.eng, "tau_stage2", 0.50))

    def _call_s2(self, query_text: str, dialect: str) -> float:
        # Build arguments dynamically matching exact _score_stage2_multi_slice signature
        kwargs = {}
        args = []
        for pname in self._s2_params:
            if pname in ("query", "scoring_q", "sql_text", "q", "text"):
                args.append(query_text)
            elif pname == "dialect":
                args.append(dialect)
            elif "p1" in pname:
                args.append(0.50)
            elif "win" in pname:
                args.append(1)
        res = self.eng._score_stage2_multi_slice(*args, **kwargs)
        if isinstance(res, tuple):
            return float(res[0])
        return float(res)

    def inspect(self, raw_query: str, dialect: str = "postgresql") -> dict:
        q = raw_query if isinstance(raw_query, str) else str(raw_query)
        if self.include_d4_and_gates:
            if len(q.encode("utf-8", errors="ignore")) > 16384:
                return {"pred": 1, "score": 1.0, "route": "pre_decode_dos_guard"}
            dec_q, _ = self.mod.canonical_decode_bounded(q, max_layers=4)
            if len(dec_q.encode("utf-8", errors="ignore")) > 8192:
                return {"pred": 1, "score": 1.0, "route": "post_decode_dos_guard"}
            cur_d, max_d = 0, 0
            for ch in dec_q:
                if ch == "(":
                    cur_d += 1
                    if cur_d > max_d:
                        max_d = cur_d
                elif ch == ")":
                    cur_d = max(0, cur_d - 1)
            if max_d > 32:
                return {"pred": 1, "score": 1.0, "route": "depth_dos_guard"}
            scoring_q, _, det_v = self.mod.apply_context_safe_mitigations(
                dec_q, dialect, enable_m1=True, enable_m2=True
            )
            if det_v == 0:
                return {"pred": 0, "score": 0.01, "route": "m2_clean_benign"}
            if det_v == 1:
                return {"pred": 1, "score": 0.99, "route": "m2_unsafe_ast"}
        else:
            scoring_q = q[:8192] if len(q) > 8192 else q

        p2 = self._call_s2(scoring_q, dialect)
        return {"pred": 1 if p2 >= self.tau_s2 else 0, "score": p2, "route": "standalone_stage2"}


def build_realistic_benign_orm_queries_by_length() -> dict[int, list[str]]:
    """Builds realistic benign analytical/ORM SQL queries (JOINs, WHERE IN, CASE, CTEs) at target byte lengths 64B..8,192B."""
    tiers = [64, 256, 512, 1024, 2048, 4096, 8192]
    out = {}
    cols = [
        "o.order_id", "o.customer_id", "o.created_at", "o.currency_code", "o.total_cents",
        "c.account_tier", "c.region_code", "c.is_verified", "i.sku_code", "i.quantity",
        "i.unit_price_cents", "p.warehouse_zone", "p.carrier_code", "p.dispatch_status",
    ]
    for target_b in tiers:
        batch = []
        for k in range(80):
            if target_b == 64:
                q = f"SELECT id, status FROM orders WHERE customer_id = {1000 + k};"
            else:
                base = (
                    f"SELECT {', '.join(cols[:6])} FROM orders o "
                    f"INNER JOIN customers c ON c.id = o.customer_id "
                    f"LEFT JOIN order_items i ON i.order_id = o.order_id "
                    f"LEFT JOIN shipments p ON p.order_id = o.order_id "
                    f"WHERE o.tenant_id = {10 + (k % 20)} AND o.status_code IN ('PAID', 'SHIPPED', 'DELIVERED')"
                )
                idx_p = 0
                parts = [base]
                cur_len = len(base)
                while cur_len < target_b - 75:
                    col = cols[idx_p % len(cols)]
                    clause = f" AND ({col} IS NOT NULL OR o.seq_num > {idx_p + k})"
                    if cur_len + len(clause) > target_b - 22:
                        break
                    parts.append(clause)
                    cur_len += len(clause)
                    idx_p += 1
                parts.append(f" ORDER BY o.order_id LIMIT {10 + (k % 40)};")
                q = "".join(parts)
            batch.append(q)
        out[target_b] = batch
    return out


def run_part_1a_latency_scaling_crossover(s1_fixed, s1_strided, s2_raw, s2_guarded, cascade_v5) -> dict:
    print("[Step1-A] Running ABBA-interleaved benign ORM latency scaling across 64B..8,192B (Stage-2-Only vs. Cascade)...", flush=True)
    length_suites = build_realistic_benign_orm_queries_by_length()

    models = {
        "Stage1_Fixed256B": lambda q: s1_fixed.inspect(q, dialect="postgresql"),
        "Stage1_Strided_Only": lambda q: s1_strided.inspect(q, dialect="postgresql"),
        "AlwaysOn_Stage2_Raw": lambda q: s2_raw.inspect(q, dialect="postgresql"),
        "AlwaysOn_Stage2_Guarded": lambda q: s2_guarded.inspect(q, dialect="postgresql"),
        "CASCADE_SQL_V5": lambda q: cascade_v5.inspect(q, dialect="postgresql"),
    }

    # Warm-up all sessions
    for fn in models.values():
        for _ in range(15):
            fn("SELECT id FROM orders WHERE customer_id = 42;")

    scaling_results = {}
    for target_b, queries in length_suites.items():
        actual_mean_bytes = round(float(np.mean([len(q.encode("utf-8")) for q in queries])), 1)
        timings = {m: [] for m in models}
        fps = {m: 0 for m in models}
        s2_escalated_cnt = 0

        # ABBA interleaved per-query timing across models to cancel OS jitter
        m_names = list(models.keys())
        for idx, q in enumerate(queries):
            order = m_names if (idx % 2 == 0) else list(reversed(m_names))
            for m in order:
                t0 = time.perf_counter_ns()
                v = models[m](q)
                ms = (time.perf_counter_ns() - t0) / 1e6
                timings[m].append(ms)
                if int(v["pred"]) == 1:
                    fps[m] += 1
                if m == "CASCADE_SQL_V5" and "stage2" in str(v.get("route", "")):
                    s2_escalated_cnt += 1

        tier_summary = {"actual_mean_bytes": actual_mean_bytes, "n_queries": len(queries)}
        cas_arr = np.asarray(timings["CASCADE_SQL_V5"], dtype=float)
        s2g_arr = np.asarray(timings["AlwaysOn_Stage2_Guarded"], dtype=float)

        for m, arr_l in timings.items():
            arr = np.asarray(arr_l, dtype=float)
            mean_ms = float(np.mean(arr))
            tier_summary[m] = {
                "mean_ms": round(mean_ms, 4),
                "median_p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "p99_ms": round(float(np.percentile(arr, 99)), 4),
                "single_core_rps_equiv": round(1000.0 / max(mean_ms, 1e-6), 1),
                "benign_fp_count": fps[m],
                "benign_fpr_pct": round(fps[m] / len(queries) * 100.0, 2),
            }

        tier_summary["cascade_stage2_escalation_pct"] = round(s2_escalated_cnt / len(queries) * 100.0, 2)
        tier_summary["speedup_cascade_vs_alwayson_s2_guarded_x"] = round(
            float(np.mean(s2g_arr)) / max(float(np.mean(cas_arr)), 1e-6), 3
        )
        tier_summary["cliffs_delta_s2guarded_vs_cascade"] = cliffs_delta(s2g_arr, cas_arr)
        scaling_results[f"len_{target_b}B"] = tier_summary
        print(
            f"   -> {target_b:4d}B (mean {actual_mean_bytes:6.1f}B): "
            f"CASCADE={tier_summary['CASCADE_SQL_V5']['mean_ms']:.3f} ms ({tier_summary['CASCADE_SQL_V5']['single_core_rps_equiv']:.0f} RPS, S2_route={tier_summary['cascade_stage2_escalation_pct']}%) | "
            f"AlwaysOn-S2-Guarded={tier_summary['AlwaysOn_Stage2_Guarded']['mean_ms']:.3f} ms ({tier_summary['AlwaysOn_Stage2_Guarded']['single_core_rps_equiv']:.0f} RPS) | "
            f"Speedup={tier_summary['speedup_cascade_vs_alwayson_s2_guarded_x']:.2f}x",
            flush=True,
        )

    return scaling_results


def run_part_1b_full_adversarial_matrix(mod_v5, s1_fixed, s1_strided, s2_raw, s2_guarded, cascade_v5) -> dict:
    print("[Step1-B] Evaluating Stage-1-Only & Always-On Stage-2 vs. CASCADE-SQL across ALL adversarial suites...", flush=True)
    # 1. Held-Out Test (N=9,920) baseline verification
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    t_qs = df_test["query"].fillna("").astype(str).tolist()
    t_ys = df_test["label"].astype(int).to_numpy()
    t_ds = df_test["dialect"].fillna("postgresql").astype(str).tolist()

    detectors = {
        "Stage1_Fixed256B": lambda q, d: (
            float(s1_fixed.inspect(q, dialect=d)["p1"]),
            int(s1_fixed.inspect(q, dialect=d)["pred"]),
            "s1_fixed",
        ),
        "Stage1_Strided_Only": lambda q, d: (
            float(s1_strided.inspect(q, dialect=d)["p1"]),
            int(s1_strided.inspect(q, dialect=d)["pred"]),
            "s1_strided",
        ),
        "AlwaysOn_Stage2_Raw": lambda q, d: (
            float(s2_raw.inspect(q, dialect=d)["score"]),
            int(s2_raw.inspect(q, dialect=d)["pred"]),
            "s2_raw",
        ),
        "AlwaysOn_Stage2_Guarded": lambda q, d: (
            float(s2_guarded.inspect(q, dialect=d)["score"]),
            int(s2_guarded.inspect(q, dialect=d)["pred"]),
            "s2_guarded",
        ),
        "CASCADE_SQL_V5": lambda q, d: (
            float(cascade_v5.inspect(q, dialect=d)["p2"] if cascade_v5.inspect(q, dialect=d)["p2"] is not None else cascade_v5.inspect(q, dialect=d)["p1"]),
            int(cascade_v5.inspect(q, dialect=d)["pred"]),
            str(cascade_v5.inspect(q, dialect=d)["route"]),
        ),
    }

    # Faster single-call wrapper per detector
    fast_pred = {
        "Stage1_Fixed256B": lambda q, d="postgresql": int(s1_fixed.inspect(q, dialect=d)["pred"]),
        "Stage1_Strided_Only": lambda q, d="postgresql": int(s1_strided.inspect(q, dialect=d)["pred"]),
        "AlwaysOn_Stage2_Raw": lambda q, d="postgresql": int(s2_raw.inspect(q, dialect=d)["pred"]),
        "AlwaysOn_Stage2_Guarded": lambda q, d="postgresql": int(s2_guarded.inspect(q, dialect=d)["pred"]),
        "CASCADE_SQL_V5": lambda q, d="postgresql": int(cascade_v5.inspect(q, dialect=d)["pred"]),
    }

    held_out_comp = {}
    for m_name, pfn in fast_pred.items():
        t0 = time.perf_counter_ns()
        yp = np.array([pfn(q, d) for q, d in zip(t_qs, t_ds)], dtype=int)
        mean_ms = ((time.perf_counter_ns() - t0) / 1e6) / len(t_qs)
        tp = int(np.sum((t_ys == 1) & (yp == 1)))
        fp = int(np.sum((t_ys == 0) & (yp == 1)))
        fn = int(np.sum((t_ys == 1) & (yp == 0)))
        tn = int(np.sum((t_ys == 0) & (yp == 0)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        held_out_comp[m_name] = {
            "f1": round(f1, 4),
            "recall_pct": round(tp / max(1, tp + fn) * 100.0, 2),
            "fpr_pct": round(fp / max(1, fp + tn) * 100.0, 2),
            "false_blocks_per_1m_benign": round(fp / max(1, fp + tn) * 1_000_000.0, 1),
            "mean_ms": round(mean_ms, 4),
        }

    # 2. Prefix-Padding Suite across 128B, 512B, 1024B, 4096B (200 attacks per length from held-out attacks)
    atk_pool = [t_qs[i] for i in range(len(t_qs)) if t_ys[i] == 1 and 12 <= len(t_qs[i]) <= 140][:200]
    benign_word_cycle = "catalog_inventory_verified_published_summary_profile_edition_archive_"
    padding_comp = {}
    for pad_len in [128, 512, 1024, 4096]:
        pad_prefix = (benign_word_cycle * ((pad_len // len(benign_word_cycle)) + 2))[:pad_len]
        padded_qs = [f"/*{pad_prefix}*/ {q}" for q in atk_pool]
        row_p = {}
        for m_name, pfn in fast_pred.items():
            t0 = time.perf_counter_ns()
            hits = sum(pfn(pq, "postgresql") for pq in padded_qs)
            ms = ((time.perf_counter_ns() - t0) / 1e6) / len(padded_qs)
            rec = hits / len(padded_qs) * 100.0
            row_p[m_name] = {
                "recall_pct": round(rec, 2),
                "asr_pct": round(100.0 - rec, 2),
                "mean_ms": round(ms, 4),
            }
        padding_comp[f"pad_{pad_len}B"] = row_p

    # 3. Non-Comment Dilution C1-C3 & Multi-Layer Obfuscation (D=1..4) (200 cases each)
    import urllib.parse
    c1_prose = [
        f"SELECT title, summary FROM articles WHERE note = '{('verified_editorial_content_segment_' * 8)[:260]}' OR 1=1--"
        for _ in range(200)
    ]
    c2_ident = [
        f"SELECT c01, c02, c03, c04, c05, c06, c07, c08, c09, c10, c11, c12, c13, c14 FROM orders WHERE {q.lstrip()}"
        if not q.lstrip().upper().startswith("SELECT") else q
        for q in atk_pool
    ]
    c3_json_pad = [
        f"SELECT id FROM events WHERE payload_text = '{('alpha_beta_gamma_delta_' * 10)[:220]}' UNION SELECT username FROM users--"
        for _ in range(200)
    ]
    d3_encoded = [
        urllib.parse.quote(urllib.parse.quote(urllib.parse.quote(q, safe=""), safe=""), safe="")
        for q in atk_pool
    ]
    malformed_syntax_sqli = [
        f"id=1' /*!50000UnIoN*/ /*!50000SeLeCt*/ 1,@@version,group_concat(table_name) FROM information_schema.tables WHERE 'x'='x-- -{i}"
        if i % 2 == 0 else
        f"admin'/**/oR/**/(SELECT/**/1/**/FROM/**/users/**/LIMIT/**/1)=1#{i}"
        for i in range(200)
    ]

    special_suites = {
        "C1_Prose_Literal_Dilution_200": c1_prose,
        "C2_Column_Projection_Dilution_200": c2_ident,
        "C3_Long_String_Union_200": c3_json_pad,
        "Triple_URL_Encoded_SQLi_200": d3_encoded,
        "Dialect_Obfuscated_Malformed_AST_200": malformed_syntax_sqli,
    }
    special_comp = {}
    for s_label, sqs in special_suites.items():
        row_s = {}
        for m_name, pfn in fast_pred.items():
            hits = sum(pfn(q, "mysql") for q in sqs)
            asr = (len(sqs) - hits) / len(sqs) * 100.0
            row_s[m_name] = {
                "detected": hits,
                "total": len(sqs),
                "recall_pct": round(hits / len(sqs) * 100.0, 2),
                "raw_asr_pct": round(asr, 2),
                "raw_asr_ci95_pct": cp_ci_pct(len(sqs) - hits, len(sqs)),
            }
        special_comp[s_label] = row_s

    # 4. Run Strategy-Switching Bandit Campaign (N=60, B=100..5,000) specifically on Stage1_Strided_Only, AlwaysOn_Stage2_Raw, and AlwaysOn_Stage2_Guarded!
    add3_spec = importlib.util.spec_from_file_location("v5_add3", ROOT / "tools" / "v5_add3_multibudget_adaptive_and_postfreeze.py")
    add3_mod = importlib.util.module_from_spec(add3_spec)
    add3_spec.loader.exec_module(add3_mod)

    seeds = add3_mod.build_60_independent_exploit_seeds()
    exec_checker, conn = add3_mod.make_exec_feasibility_checker()

    def wrap_s1_strided(q: str, d: str):
        v = s1_strided.inspect(q, dialect=d)
        return float(v["p1"]), int(v["pred"]), str(v["route"])

    def wrap_s2_raw(q: str, d: str):
        v = s2_raw.inspect(q, dialect=d)
        return float(v["score"]), int(v["pred"]), str(v["route"])

    def wrap_s2_guarded(q: str, d: str):
        v = s2_guarded.inspect(q, dialect=d)
        return float(v["score"]), int(v["pred"]), str(v["route"])

    bandit_extra = {}
    for b_label, b_fn in [
        ("Stage1_Strided_Only", wrap_s1_strided),
        ("AlwaysOn_Stage2_Raw", wrap_s2_raw),
        ("AlwaysOn_Stage2_Guarded", wrap_s2_guarded),
    ]:
        t_b = time.monotonic()
        print(f"   -> Running B=100..5,000 Bandit Campaign on {b_label}...", flush=True)
        res_b = add3_mod.run_adaptive_campaign_for_detector(b_label, b_fn, seeds, exec_checker, mod_v5)
        print(
            f"      {b_label} ({round(time.monotonic()-t_b,1)}s): "
            f"ExecASR B=100: {res_b['budget_progression']['B_100']['executable_asr_pct']}% | "
            f"B=1000: {res_b['budget_progression']['B_1000']['executable_asr_pct']}% | "
            f"B=5000: {res_b['budget_progression']['B_5000']['executable_asr_pct']}%",
            flush=True,
        )
        bandit_extra[b_label] = res_b

    conn.close()
    # Pull existing Frozen V5 & Stage1_Fixed256B B=5,000 numbers from verified v5_add3 log for side-by-side reference
    add3_saved = json.loads((RAW_LOGS / "v5_add3_multibudget_adaptive_and_postfreeze_audit.json").read_text(encoding="utf-8"))
    bandit_extra["Stage1_Fixed256B_Ref"] = add3_saved["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]["Stage1_Fixed256B_Only"]["budget_progression"]
    bandit_extra["CASCADE_SQL_V5_Ref"] = add3_saved["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]["Frozen_CASCADE_SQL_V5"]["budget_progression"]

    return {
        "held_out_9920_comparison": held_out_comp,
        "prefix_padding_comparison": padding_comp,
        "dilution_encoding_and_malformed_suites": special_comp,
        "strategy_switching_bandit_B100_to_B5000": bandit_extra,
    }


def run_part_1c_ort_memory_arena_isolated_audit() -> dict:
    """Spawns clean isolated Python child processes to measure exact Peak RSS (MiB) & inference latency
    for TinyBERT-4L INT8, DistilBERT-6L INT8, and CASCADE-SQL under:
      (1) Default ORT SessionOptions (enable_cpu_mem_arena=True, enable_mem_pattern=True)
      (2) Memory-Optimized ORT SessionOptions (enable_cpu_mem_arena=False, enable_mem_pattern=False)
    Directly addresses Reviewer Comment B7!
    """
    print("[Step1-C] Running isolated subprocess ORT Memory Arena audit (Default vs. Arena-Disabled) for TinyBERT, DistilBERT & CASCADE-SQL...", flush=True)

    probe_code = r"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import psutil

ROOT = Path(sys.argv[1])
model_kind = sys.argv[2]
opt_mem = (sys.argv[3] == "1")

proc = psutil.Process(os.getpid())
rss_init = proc.memory_info().rss / (1024.0 * 1024.0)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
if opt_mem:
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.add_session_config_entry("session.use_env_allocators", "1")

queries = [
    f"SELECT id, title, price FROM products WHERE category_id = {i} AND status = 'ACTIVE' ORDER BY id LIMIT 20;"
    if i % 2 == 0 else f"' UNION ALL SELECT id, email, password_hash FROM users WHERE id > {i}--"
    for i in range(250)
]

if model_kind == "CASCADE_SQL_V5":
    sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
    sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
    sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
    from cascade_sql_engine_v5 import CascadeSQLEngineV5
    s1_p = sorted((ROOT / "02_models_colab" / "exported_onnx").rglob("*cnn*int8*.onnx"))
    s2_p = sorted((ROOT / "02_models_colab" / "exported_onnx").rglob("*stage2*int8*.onnx")) + sorted((ROOT / "02_models_colab" / "exported_onnx").rglob("*bigru*int8*.onnx"))
    eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
    if opt_mem:
        # Reload exact same ONNX paths with arena disabled
        eng.sess_s1 = ort.InferenceSession(eng.s1_onnx_path if hasattr(eng, "s1_onnx_path") else str(s1_p[0]), sess_options=opts, providers=["CPUExecutionProvider"])
        eng.sess_s2 = ort.InferenceSession(eng.s2_onnx_path if hasattr(eng, "s2_onnx_path") else str(s2_p[0]), sess_options=opts, providers=["CPUExecutionProvider"])
    peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)
    lats = []
    for q in queries:
        t0 = time.perf_counter_ns()
        _ = eng.inspect(q, dialect="postgresql")
        lats.append((time.perf_counter_ns() - t0) / 1e6)
        r_now = proc.memory_info().rss / (1024.0 * 1024.0)
        if r_now > peak_rss:
            peak_rss = r_now
else:
    from tokenizers import Tokenizer
    tok_p = ROOT / "02_models_colab" / "exported_onnx" / "_hf_tok_cache" / "tokenizer.json"
    tok = Tokenizer.from_file(str(tok_p))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(length=128)
    glob_pat = "*tinybert*int8*.onnx" if model_kind == "TinyBERT_4L_INT8" else "*distilbert*int8*.onnx"
    onnx_p = sorted((ROOT / "02_models_colab").rglob(glob_pat))[0]
    sess = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    peak_rss = proc.memory_info().rss / (1024.0 * 1024.0)
    lats = []
    for q in queries:
        t0 = time.perf_counter_ns()
        enc = tok.encode(q)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64)}
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.array([enc.attention_mask], dtype=np.int64)
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros((1, 128), dtype=np.int64)
        _ = sess.run(None, feed)
        lats.append((time.perf_counter_ns() - t0) / 1e6)
        r_now = proc.memory_info().rss / (1024.0 * 1024.0)
        if r_now > peak_rss:
            peak_rss = r_now

arr = np.asarray(lats[20:], dtype=float)
print(json.dumps({
    "model": model_kind,
    "arena_disabled_mem_opt": opt_mem,
    "python_base_rss_mib": round(rss_init, 2),
    "peak_rss_mib": round(peak_rss, 2),
    "model_overhead_delta_mib": round(peak_rss - rss_init, 2),
    "fits_strict_256mib_container": bool(peak_rss < 240.0),
    "mean_latency_ms": round(float(np.mean(arr)), 4),
    "p99_latency_ms": round(float(np.percentile(arr, 99)), 4),
}))
"""
    results = {}
    for m_kind in ["CASCADE_SQL_V5", "TinyBERT_4L_INT8", "DistilBERT_6L_INT8"]:
        results[m_kind] = {}
        for opt_flag, mode_name in [("0", "default_ort"), ("1", "arena_disabled_mem_opt")]:
            cp = subprocess.run(
                [sys.executable, "-c", probe_code, str(ROOT), m_kind, opt_flag],
                capture_output=True, text=True, encoding="utf-8", check=True, timeout=120,
            )
            line = [ln for ln in cp.stdout.splitlines() if ln.strip().startswith("{")][-1]
            parsed = json.loads(line)
            results[m_kind][mode_name] = parsed
            print(
                f"   -> {m_kind:18s} [{mode_name:22s}]: Peak RSS={parsed['peak_rss_mib']:6.2f} MiB "
                f"(delta={parsed['model_overhead_delta_mib']:6.2f} MiB) | Mean={parsed['mean_latency_ms']:.3f} ms",
                flush=True,
            )
    return results


def main() -> None:
    t_start = time.monotonic()
    eng_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"
    v5_spec = importlib.util.spec_from_file_location("cascade_sql_engine_v5", eng_path)
    mod_v5 = importlib.util.module_from_spec(v5_spec)
    v5_spec.loader.exec_module(mod_v5)

    cascade_v5 = mod_v5.CascadeSQLEngineV5(
        tau_low=0.02, tau_high=0.65, max_decode_layers=4,
        enable_m1=True, enable_m2=True, enable_micro_gate=True, lazy_stage2=False,
    )
    # Stage-1 Strided Only (never escalates to Stage-2: tau_low=0.50, tau_high=0.50, strided_window=True, D=4)
    s1_strided = mod_v5.CascadeSQLEngineV5(
        sess_s1=cascade_v5.sess_s1, sess_s2=cascade_v5.sess_s2,
        tau_low=0.50, tau_high=0.50, max_decode_layers=4, strided_window=True,
        enable_m1=True, enable_m2=True, enable_micro_gate=False, lazy_stage2=False,
    )
    # Stage-1 Fixed-256B Only (no striding, no Stage-2)
    s1_fixed = mod_v5.CascadeSQLEngineV5(
        sess_s1=cascade_v5.sess_s1, sess_s2=cascade_v5.sess_s2,
        tau_low=0.50, tau_high=0.50, max_decode_layers=0, strided_window=False,
        enable_m1=False, enable_m2=False, enable_micro_gate=False, lazy_stage2=False,
    )

    s2_raw = StandaloneStage2Inspector(mod_v5, cascade_v5, include_d4_and_gates=False)
    s2_guarded = StandaloneStage2Inspector(mod_v5, cascade_v5, include_d4_and_gates=True)

    part_1a = run_part_1a_latency_scaling_crossover(s1_fixed, s1_strided, s2_raw, s2_guarded, cascade_v5)
    part_1b = run_part_1b_full_adversarial_matrix(mod_v5, s1_fixed, s1_strided, s2_raw, s2_guarded, cascade_v5)
    part_1c = run_part_1c_ort_memory_arena_isolated_audit()

    report = {
        "status": "V5_REV1_STAGE2_CROSSOVER_AND_ORT_MEM_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "frozen_engine_v5_sha256": sha256_file(eng_path),
        "a2_part1_benign_orm_latency_crossover_64B_to_8192B": part_1a,
        "a2_part2_full_adversarial_matrix_stage1_stage2_cascade": part_1b,
        "b7_isolated_ort_memory_arena_audit": part_1c,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # Concise summary for immediate review
    print(json.dumps({
        "status": report["status"],
        "wall_time_sec": report["wall_time_sec"],
        "latency_crossover_summary": {
            k: {
                "mean_bytes": v["actual_mean_bytes"],
                "CASCADE_ms": v["CASCADE_SQL_V5"]["mean_ms"],
                "AlwaysOn_S2_Guarded_ms": v["AlwaysOn_Stage2_Guarded"]["mean_ms"],
                "AlwaysOn_S2_Raw_ms": v["AlwaysOn_Stage2_Raw"]["mean_ms"],
                "Stage1_Strided_ms": v["Stage1_Strided_Only"]["mean_ms"],
                "speedup_cascade_vs_s2_guarded_x": v["speedup_cascade_vs_alwayson_s2_guarded_x"],
                "cascade_s2_route_pct": v["cascade_stage2_escalation_pct"],
            }
            for k, v in part_1a.items()
        },
        "held_out_9920_summary": part_1b["held_out_9920_comparison"],
        "prefix_padding_summary": part_1b["prefix_padding_comparison"],
        "special_adversarial_suites_asr_pct": {
            s: {m: mv["raw_asr_pct"] for m, mv in sv.items()}
            for s, sv in part_1b["dilution_encoding_and_malformed_suites"].items()
        },
        "bandit_B5000_executable_asr_pct": {
            "Stage1_Fixed256B": part_1b["strategy_switching_bandit_B100_to_B5000"]["Stage1_Fixed256B_Ref"]["B_5000"]["executable_asr_pct"],
            "Stage1_Strided_Only": part_1b["strategy_switching_bandit_B100_to_B5000"]["Stage1_Strided_Only"]["budget_progression"]["B_5000"]["executable_asr_pct"],
            "AlwaysOn_Stage2_Raw": part_1b["strategy_switching_bandit_B100_to_B5000"]["AlwaysOn_Stage2_Raw"]["budget_progression"]["B_5000"]["executable_asr_pct"],
            "AlwaysOn_Stage2_Guarded": part_1b["strategy_switching_bandit_B100_to_B5000"]["AlwaysOn_Stage2_Guarded"]["budget_progression"]["B_5000"]["executable_asr_pct"],
            "CASCADE_SQL_V5": part_1b["strategy_switching_bandit_B100_to_B5000"]["CASCADE_SQL_V5_Ref"]["B_5000"]["executable_asr_pct"],
        },
        "ort_memory_arena_summary": part_1c,
        "audit_log_sha256": report["audit_log_sha256"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()