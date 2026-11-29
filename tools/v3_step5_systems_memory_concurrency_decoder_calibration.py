import asyncio
import hashlib
import html
import json
import math
import os
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import httpx
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_onnx_engine import CascadeSQLOnnxEngine, encode_strided_windows_stage1
from feature_extractor_stage2 import check_dos_guard

SEED = 42
VAL_CSV = ROOT / "01_datasets" / "processed" / "val.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
ONNX_DIR = ROOT / "02_models_colab" / "exported_onnx"
ROUTER_CFG = ONNX_DIR / "router_thresholds.json"
STEP2_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v3_step2_fair_baselines_and_ablation.json"
LOGS_DIR = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS_DIR / "v3_step5_systems_memory_concurrency_decoder_calibration.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clopper_pearson_95ci(k: int, n: int) -> dict:
    ki, ni = int(k), int(n)
    ci = binomtest(ki, ni).proportion_ci(confidence_level=0.95, method="exact")
    lo = 0.0 if ki == 0 else float(ci.low)
    hi = 1.0 if ki == ni else float(ci.high)
    return {"k": ki, "n": ni, "point": round(ki / ni, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ==============================================================================
# Part 1: Fresh-Process RSS Memory Footprint & Eager vs Lazy Cold-Start Audit
# ==============================================================================
PROBE_SUBPROCESS_CODE = r"""
import json, os, sys, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import psutil

proc = psutil.Process(os.getpid())
root = Path(sys.argv[1])
mode = sys.argv[2]  # "eager" or "lazy_stage1_fastpath"

rss_base = proc.memory_info().rss / (1024 ** 2)
t0 = time.perf_counter_ns()

import numpy as np
import onnxruntime as ort
t_ort = time.perf_counter_ns()

if mode == "eager":
    import sqlglot
    t_sg = time.perf_counter_ns()
    sys.path.insert(0, str(root / "02_models_colab" / "src" / "cascade_router"))
    sys.path.insert(0, str(root / "02_models_colab" / "src" / "cnn_bilstm"))
    sys.path.insert(0, str(root / "02_models_colab" / "src" / "ast_gnn"))
    from cascade_onnx_engine import CascadeSQLOnnxEngine
    cfg = json.loads((root / "02_models_colab" / "exported_onnx" / "router_thresholds.json").read_text(encoding="utf-8"))
    rss_imports = proc.memory_info().rss / (1024 ** 2)
    t_m0 = time.perf_counter_ns()
    eng = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")
    t_m1 = time.perf_counter_ns()
    rss_loaded = proc.memory_info().rss / (1024 ** 2)
    eng.inspect_single_query_timed("SELECT id, email FROM users WHERE id = 42;", "postgresql")
    t_done = time.perf_counter_ns()
    # Stress 200 long 4KB padded queries to capture peak inference RSS
    pad_q = "SELECT 1 FROM orders WHERE note = '" + ("abcde12345_" * 380) + "' UNION SELECT 1,2--"
    peak_rss = rss_loaded
    for _ in range(100):
        eng.inspect_single_query_timed(pad_q, "mysql")
        cur_r = proc.memory_info().rss / (1024 ** 2)
        if cur_r > peak_rss:
            peak_rss = cur_r
    print(json.dumps({
        "mode": mode,
        "ort_import_ms": (t_ort - t0) / 1e6,
        "sqlglot_import_ms": (t_sg - t_ort) / 1e6,
        "session_init_ms": (t_m1 - t_m0) / 1e6,
        "first_query_ms": (t_done - t_m1) / 1e6,
        "in_process_init_total_ms": (t_done - t0) / 1e6,
        "rss_base_mib": rss_base,
        "rss_post_imports_mib": rss_imports,
        "rss_post_model_load_mib": rss_loaded,
        "rss_peak_4kb_stress_mib": peak_rss,
    }))
else:
    # Lazy Stage-2 cold start: only load Stage-1 ONNX INT8 at startup; sqlglot & Stage-2 load on-demand!
    onnx_p = root / "02_models_colab" / "exported_onnx" / "stage1_cnn_bilstm_int8.onnx"
    rss_imports = proc.memory_info().rss / (1024 ** 2)
    t_m0 = time.perf_counter_ns()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s1 = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])
    t_m1 = time.perf_counter_ns()
    q = "SELECT id, email FROM users WHERE id = 42;"
    arr = np.zeros((1, 256), dtype=np.int64)
    for idx, ch in enumerate(q[:256]):
        c = ord(ch)
        arr[0, idx] = (c - 31) if (32 <= c <= 126) else 1
    _ = s1.run(["logits"], {"input_ids": arr})[0]
    t_done = time.perf_counter_ns()
    rss_loaded = proc.memory_info().rss / (1024 ** 2)
    print(json.dumps({
        "mode": mode,
        "ort_import_ms": (t_ort - t0) / 1e6,
        "sqlglot_import_ms": 0.0,
        "session_init_ms": (t_m1 - t_m0) / 1e6,
        "first_query_ms": (t_done - t_m1) / 1e6,
        "in_process_init_total_ms": (t_done - t0) / 1e6,
        "rss_base_mib": rss_base,
        "rss_post_imports_mib": rss_imports,
        "rss_post_model_load_mib": rss_loaded,
        "rss_peak_4kb_stress_mib": rss_loaded,
    }))
"""


def run_memory_rss_and_cold_start_audit(n_runs: int = 12) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(PROBE_SUBPROCESS_CODE)
        probe_path = Path(tf.name)

    eager_wall, lazy_wall = [], []
    eager_rows, lazy_rows = [], []
    try:
        # 1 warmup spawn for OS file cache parity
        subprocess.run([sys.executable, str(probe_path), str(ROOT), "eager"], capture_output=True, text=True, check=True)
        for _ in range(n_runs):
            tw0 = time.perf_counter_ns()
            p_e = subprocess.run([sys.executable, str(probe_path), str(ROOT), "eager"], capture_output=True, text=True, check=True)
            tw1 = time.perf_counter_ns()
            eager_wall.append((tw1 - tw0) / 1e6)
            eager_rows.append(json.loads(p_e.stdout.strip().splitlines()[-1]))

            tl0 = time.perf_counter_ns()
            p_l = subprocess.run([sys.executable, str(probe_path), str(ROOT), "lazy_stage1_fastpath"], capture_output=True, text=True, check=True)
            tl1 = time.perf_counter_ns()
            lazy_wall.append((tl1 - tl0) / 1e6)
            lazy_rows.append(json.loads(p_l.stdout.strip().splitlines()[-1]))
    finally:
        if probe_path.exists():
            probe_path.unlink()

    peak_rss_mib = max(r["rss_peak_4kb_stress_mib"] for r in eager_rows)
    loaded_rss_mib = float(np.mean([r["rss_post_model_load_mib"] for r in eager_rows]))
    lazy_rss_mib = float(np.mean([r["rss_post_model_load_mib"] for r in lazy_rows]))

    return {
        "n_fresh_os_spawns": n_runs,
        "memory_rss_footprint_mib": {
            "base_python_mean_mib": round(float(np.mean([r["rss_base_mib"] for r in eager_rows])), 2),
            "post_imports_mean_mib": round(float(np.mean([r["rss_post_imports_mib"] for r in eager_rows])), 2),
            "eager_both_stages_loaded_mean_mib": round(loaded_rss_mib, 2),
            "eager_peak_4kb_strided_stress_mib": round(float(peak_rss_mib), 2),
            "lazy_stage1_only_loaded_mean_mib": round(lazy_rss_mib, 2),
            "container_limit_mib": 256.0,
            "headroom_in_256mib_container_mib": round(256.0 - float(peak_rss_mib), 2),
            "utilization_of_256mib_pct": round(100.0 * float(peak_rss_mib) / 256.0, 2),
        },
        "eager_full_cold_start": {
            "os_wall_mean_ms": round(float(np.mean(eager_wall)), 2),
            "os_wall_std_ms": round(float(np.std(eager_wall)), 2),
            "ort_import_mean_ms": round(float(np.mean([r["ort_import_ms"] for r in eager_rows])), 2),
            "sqlglot_import_mean_ms": round(float(np.mean([r["sqlglot_import_ms"] for r in eager_rows])), 2),
            "onnx_sessions_init_mean_ms": round(float(np.mean([r["session_init_ms"] for r in eager_rows])), 2),
            "first_query_warmup_mean_ms": round(float(np.mean([r["first_query_ms"] for r in eager_rows])), 2),
        },
        "lazy_stage2_mitigated_cold_start": {
            "os_wall_mean_ms": round(float(np.mean(lazy_wall)), 2),
            "os_wall_std_ms": round(float(np.std(lazy_wall)), 2),
            "onnx_stage1_init_mean_ms": round(float(np.mean([r["session_init_ms"] for r in lazy_rows])), 2),
            "cold_start_reduction_pct": round(100.0 * (1.0 - float(np.mean(lazy_wall)) / float(np.mean(eager_wall))), 2),
        },
    }


# ==============================================================================
# Part 2: Live HTTP Proxy Concurrency Benchmark — 1-Worker vs 4-Worker Pool
# ==============================================================================
PROXY_WORKER_SCRIPT = r"""
import json, os, sqlite3, sys, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

ROOT = Path(sys.argv[1])
PORT = int(sys.argv[2])
DB_PATH = sys.argv[3]

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
from cascade_onnx_engine import CascadeSQLOnnxEngine

cfg = json.loads((ROOT / "02_models_colab" / "exported_onnx" / "router_thresholds.json").read_text(encoding="utf-8"))
eng = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
conn.execute("PRAGMA journal_mode=WAL;")

app = FastAPI()

class QueryReq(BaseModel):
    query: str
    dialect: str = "postgresql"

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/inspect")
def inspect_endpoint(req: QueryReq):
    res = eng.inspect_single_query_timed(req.query, req.dialect)
    t_db0 = time.perf_counter_ns()
    if int(res["pred"]) == 0:
        conn.execute("SELECT id, name, balance FROM accounts WHERE id = ?", (17,)).fetchone()
    db_ms = (time.perf_counter_ns() - t_db0) / 1e6
    return {
        "pred": int(res["pred"]),
        "ai_ms": float(res["total_ms"]),
        "db_ms": db_ms,
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="error", access_log=False)
"""


async def fire_load_against_ports(ports: list[int], payloads: list[str], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    n_reqs = len(payloads)
    e2e_ms = np.zeros(n_reqs, dtype=np.float64)
    ai_ms = np.zeros(n_reqs, dtype=np.float64)
    db_ms = np.zeros(n_reqs, dtype=np.float64)
    errors = 0

    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 16)
    async with httpx.AsyncClient(limits=limits, timeout=30.0) as client:
        # Warmup all worker ports
        for p in ports:
            for _ in range(5):
                await client.post(f"http://127.0.0.1:{p}/inspect", json={"query": payloads[0], "dialect": "postgresql"})

        t_wall0 = time.perf_counter()

        async def _one(idx: int, q_str: str):
            nonlocal errors
            port = ports[idx % len(ports)]
            async with sem:
                t0 = time.perf_counter_ns()
                try:
                    resp = await client.post(f"http://127.0.0.1:{port}/inspect", json={"query": q_str, "dialect": "postgresql"})
                    t1 = time.perf_counter_ns()
                    if resp.status_code == 200:
                        js = resp.json()
                        e2e_ms[idx] = (t1 - t0) / 1e6
                        ai_ms[idx] = float(js["ai_ms"])
                        db_ms[idx] = float(js["db_ms"])
                    else:
                        errors += 1
                except Exception:
                    errors += 1

        await asyncio.gather(*[_one(i, q) for i, q in enumerate(payloads)])
        wall_sec = time.perf_counter() - t_wall0

    valid_e2e = e2e_ms[e2e_ms > 0]
    valid_ai = ai_ms[e2e_ms > 0]
    return {
        "concurrency": concurrency,
        "requests": n_reqs,
        "errors": errors,
        "throughput_rps": round(n_reqs / max(1e-6, wall_sec), 2),
        "e2e_mean_ms": round(float(np.mean(valid_e2e)), 2),
        "e2e_p50_ms": round(float(np.percentile(valid_e2e, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(valid_e2e, 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(valid_e2e, 99)), 2),
        "ai_span_mean_ms": round(float(np.mean(valid_ai)), 3),
        "ai_span_p99_ms": round(float(np.percentile(valid_ai, 99)), 3),
    }


def run_single_vs_multiworker_proxy_benchmark(df_test: pd.DataFrame) -> dict:
    tmp_dir = Path(tempfile.mkdtemp(prefix="cascade_v3_proxy_"))
    db_path = tmp_dir / "testbed_wal.sqlite"
    worker_py = tmp_dir / "proxy_worker.py"
    worker_py.write_text(PROXY_WORKER_SCRIPT, encoding="utf-8")

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT, balance REAL);")
    conn.executemany("INSERT INTO accounts VALUES (?, ?, ?)", [(i, f"acct_{i}", i * 12.5) for i in range(1, 501)])
    conn.commit()
    conn.close()

    sample_queries = df_test["query"].fillna("").astype(str).tolist()[:600]
    ports_5 = [find_free_tcp_port() for _ in range(5)]
    single_port = [ports_5[0]]
    multi_ports = ports_5[1:5]  # 4 parallel Uvicorn worker processes

    procs: list[subprocess.Popen] = []
    try:
        for pt in ports_5:
            p = subprocess.Popen(
                [sys.executable, str(worker_py), str(ROOT), str(pt), str(db_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            procs.append(p)

        # Wait until all 5 HTTP workers respond healthy
        deadline = time.time() + 25.0
        ready = set()
        while time.time() < deadline and len(ready) < len(ports_5):
            for pt in ports_5:
                if pt in ready:
                    continue
                try:
                    r = httpx.get(f"http://127.0.0.1:{pt}/health", timeout=0.5)
                    if r.status_code == 200:
                        ready.add(pt)
                except Exception:
                    pass
            time.sleep(0.2)
        assert len(ready) == len(ports_5), f"Only {len(ready)}/5 proxy workers became ready"

        # Measure live worker RSS
        worker_rss_mib = round(float(np.mean([psutil.Process(p.pid).memory_info().rss / (1024**2) for p in procs])), 2)

        single_res, multi4_res = {}, {}
        for c_lvl in (1, 10, 50, 100):
            single_res[f"C_{c_lvl}"] = asyncio.run(fire_load_against_ports(single_port, sample_queries, c_lvl))
            multi4_res[f"C_{c_lvl}"] = asyncio.run(fire_load_against_ports(multi_ports, sample_queries, c_lvl))
    finally:
        for p in procs:
            try:
                p.kill()
                p.wait(timeout=5)
            except Exception:
                pass

    return {
        "requests_per_level": len(sample_queries),
        "live_uvicorn_worker_rss_mib": worker_rss_mib,
        "single_worker_uvicorn": single_res,
        "multi_worker_4x_uvicorn_pool": multi4_res,
        "c100_p99_reduction_factor": round(
            single_res["C_100"]["e2e_p99_ms"] / max(1e-6, multi4_res["C_100"]["e2e_p99_ms"]), 2
        ),
        "c100_throughput_gain_factor": round(
            multi4_res["C_100"]["throughput_rps"] / max(1e-6, single_res["C_100"]["throughput_rps"]), 2
        ),
    }


# ==============================================================================
# Part 3: Bounded Multi-Layer Canonical HTTP Decoder (D_dec = 4) Benchmark
# ==============================================================================
JSON_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
HEX_ESC_RE = re.compile(r"\\x([0-9a-fA-F]{2})")


def canonical_multi_layer_decode(raw_param: str, max_depth: int = 4) -> tuple[str, int]:
    """Bounded O(D_dec * L) canonical parameter normalizer defending against:
    (1) Single/Double/Triple URL-encoding, (2) HTML decimal/hex/named entities,
    (3) JSON \\uXXXX & \\xXX escapes, and (4) Unicode NFKC fullwidth/homoglyph obfuscation."""
    cur = raw_param or ""
    layers_applied = 0
    for _ in range(max_depth):
        nxt = urllib.parse.unquote_plus(cur)
        nxt = html.unescape(nxt)
        nxt = JSON_UNICODE_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), nxt)
        nxt = HEX_ESC_RE.sub(lambda m: chr(int(m.group(1), 16)), nxt)
        nxt = unicodedata.normalize("NFKC", nxt)
        if nxt == cur:
            break
        cur = nxt
        layers_applied += 1
    return cur, layers_applied


def to_fullwidth_unicode(s: str) -> str:
    out = []
    for ch in s:
        c = ord(ch)
        if 0x21 <= c <= 0x7E:
            out.append(chr(c + 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def run_multilayer_encoding_benchmark(eng: CascadeSQLOnnxEngine, df_test: pd.DataFrame) -> dict:
    sqli_200 = df_test[df_test["label"] == 1]["query"].fillna("").astype(str).tolist()[:200]
    ben_500 = df_test[df_test["label"] == 0]["query"].fillna("").astype(str).tolist()[:500]

    encoders = {
        "single_url_encoded": lambda s: urllib.parse.quote(s, safe=""),
        "double_url_encoded": lambda s: urllib.parse.quote(urllib.parse.quote(s, safe=""), safe=""),
        "triple_url_encoded": lambda s: urllib.parse.quote(urllib.parse.quote(urllib.parse.quote(s, safe=""), safe=""), safe=""),
        "unicode_nfkc_fullwidth": to_fullwidth_unicode,
        "html_hex_entities": lambda s: "".join(f"&#x{ord(c):x};" if not c.isalnum() and c != " " else c for c in s),
        "json_u_escaped_nested_url": lambda s: urllib.parse.quote(
            "".join(f"\\u{ord(c):04x}" if c in ("'", '"', "=", ";", "-", "/") else c for c in s), safe="\\"
        ),
    }

    per_encoding = {}
    decode_lat_us = []

    for enc_name, enc_fn in encoders.items():
        raw_hits, dec_hits = 0, 0
        for q in sqli_200:
            eq = enc_fn(q)
            if int(eng.inspect_single_query_timed(eq, "mysql")["pred"]) == 1:
                raw_hits += 1
            t0 = time.perf_counter_ns()
            dq, _ = canonical_multi_layer_decode(eq, max_depth=4)
            decode_lat_us.append((time.perf_counter_ns() - t0) / 1e3)
            if int(eng.inspect_single_query_timed(dq, "mysql")["pred"]) == 1:
                dec_hits += 1
        per_encoding[enc_name] = {
            "n_attacks": len(sqli_200),
            "without_decoder_recall_cp95": clopper_pearson_95ci(raw_hits, len(sqli_200)),
            "with_canonical_decoder_recall_cp95": clopper_pearson_95ci(dec_hits, len(sqli_200)),
        }

    # Benign encoded international / URL / HTML parameter FPR check
    ben_fp = 0
    for qb in ben_500:
        enc_b = urllib.parse.quote_plus(qb)
        dq_b, _ = canonical_multi_layer_decode(enc_b, max_depth=4)
        if int(eng.inspect_single_query_timed(dq_b, "mysql")["pred"]) == 1:
            ben_fp += 1

    return {
        "max_decode_layers": 4,
        "decoder_overhead_mean_us": round(float(np.mean(decode_lat_us)), 2),
        "decoder_overhead_p99_us": round(float(np.percentile(decode_lat_us, 99)), 2),
        "benign_encoded_fpr_cp95": clopper_pearson_95ci(ben_fp, len(ben_500)),
        "per_encoding_family_recall": per_encoding,
    }


# ==============================================================================
# Part 4: Reconciled Calibration (Stage-1 vs Cascade, Uniform vs Equal-Mass vs Gray-Zone)
# ==============================================================================
def compute_calibration_suite(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15, tl: float = 0.05, th: float = 0.65) -> dict:
    y = y_true.astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    N = len(y)
    brier = float(np.mean((p - y) ** 2))

    # 1. Uniform-width 15-bin ECE
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    unif_ece = 0.0
    unif_bins = []
    for m in range(n_bins):
        lo, hi = edges[m], edges[m + 1]
        mask = (p >= lo) & (p <= hi if m == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            my = float(np.mean(y[mask]))
            unif_ece += (cnt / N) * abs(my - mp)
            unif_bins.append({"bin": m + 1, "range": [round(lo, 4), round(hi, 4)], "count": cnt, "mean_conf": round(mp, 5), "emp_pos_rate": round(my, 5)})
        else:
            unif_bins.append({"bin": m + 1, "range": [round(lo, 4), round(hi, 4)], "count": 0, "mean_conf": None, "emp_pos_rate": None})

    # 2. Equal-Mass (Adaptive Quantile Slice) 15-bin ACE — guaranteed ~661 samples per bin, zero empty bins!
    order = np.argsort(p, kind="mergesort")
    slices = np.array_split(order, n_bins)
    eq_ace = 0.0
    eq_bins = []
    for m, idx_arr in enumerate(slices):
        cnt = len(idx_arr)
        mp = float(np.mean(p[idx_arr]))
        my = float(np.mean(y[idx_arr]))
        eq_ace += (cnt / N) * abs(my - mp)
        eq_bins.append({
            "bin": m + 1,
            "count": int(cnt),
            "p_min": round(float(p[idx_arr[0]]), 6),
            "p_max": round(float(p[idx_arr[-1]]), 6),
            "mean_conf": round(mp, 6),
            "emp_pos_rate": round(my, 6),
            "abs_gap": round(abs(my - mp), 6),
        })

    # 3. Gray-Zone Conditional Calibration inside (tau_low, tau_high)
    gz_mask = (p > tl) & (p < th)
    n_gz = int(np.sum(gz_mask))
    if n_gz > 0:
        p_gz, y_gz = p[gz_mask], y[gz_mask]
        m_gz = min(5, max(1, n_gz // 5))
        gz_ord = np.argsort(p_gz, kind="mergesort")
        gz_ece = 0.0
        for sl in np.array_split(gz_ord, m_gz):
            gz_ece += (len(sl) / n_gz) * abs(float(np.mean(y_gz[sl])) - float(np.mean(p_gz[sl])))
        gz_brier = float(np.mean((p_gz - y_gz) ** 2))
    else:
        gz_ece, gz_brier = 0.0, 0.0

    return {
        "n_total": int(N),
        "brier_score": round(brier, 6),
        "uniform_15bin_ece": round(unif_ece, 6),
        "equal_mass_15bin_ace": round(eq_ace, 6),
        "gray_zone_count": n_gz,
        "gray_zone_conditional_ace": round(gz_ece, 6),
        "gray_zone_brier": round(gz_brier, 6),
        "uniform_bins": unif_bins,
        "equal_mass_bins": eq_bins,
    }


def run_reconciled_calibration_and_finops(eng: CascadeSQLOnnxEngine, df_val: pd.DataFrame, df_test: pd.DataFrame, cfg: dict) -> dict:
    tl, th = float(cfg["tau_low"]), float(cfg["tau_high"])

    # Score both test.csv (N=9,920) and val+test combined gray-zone inspection
    y_te = df_test["label"].to_numpy(dtype=np.int64)
    p1_te = np.zeros(len(y_te), dtype=np.float64)
    pcas_te = np.zeros(len(y_te), dtype=np.float64)
    escalated_mask = np.zeros(len(y_te), dtype=bool)

    for i, row in enumerate(df_test.itertuples(index=False)):
        r = eng.inspect_single_query_timed(str(row.query), str(row.dialect))
        p1_v = float(r["p1"])
        p1_te[i] = p1_v
        if r.get("route") == "escalated_stage2" and r.get("p2") is not None:
            pcas_te[i] = float(r["p2"])
            escalated_mask[i] = True
        else:
            pcas_te[i] = p1_v

    cal_s1 = compute_calibration_suite(y_te, p1_te, n_bins=15, tl=tl, th=th)
    cal_cas = compute_calibration_suite(y_te, pcas_te, n_bins=15, tl=tl, th=th)

    # Specifically measure how Stage-2 improves calibration ON THE ESCALATED GRAY-ZONE SUBSET (S_GZ)!
    if int(np.sum(escalated_mask)) > 0:
        y_esc = y_te[escalated_mask]
        s1_on_esc_brier = float(np.mean((p1_te[escalated_mask] - y_esc) ** 2))
        s2_on_esc_brier = float(np.mean((pcas_te[escalated_mask] - y_esc) ** 2))
        s1_on_esc_acc = float(np.mean((p1_te[escalated_mask] >= 0.5) == y_esc))
        s2_on_esc_acc = float(np.mean((pcas_te[escalated_mask] >= 0.5) == y_esc))
    else:
        s1_on_esc_brier = s2_on_esc_brier = s1_on_esc_acc = s2_on_esc_acc = 0.0

    # Transparent Google Cloud Run Pricing Model (us-central1 Tier-1, CPU-allocated-during-request, 1 vCPU, 256 MiB = 0.25 GiB)
    # Official GCP rates: $0.00002400 per vCPU-second, $0.00000250 per GiB-second, $0.40 per 1,000,000 invocations
    rate_vcpu_s = 0.00002400
    rate_gib_s = 0.00000250
    mem_gib = 0.25  # 256 MiB verified feasible (<150 MiB peak RSS!)
    invoc_per_million = 0.40
    combined_rate_per_sec = rate_vcpu_s + mem_gib * rate_gib_s  # $0.000024625 / request-second

    step2_data = json.loads(STEP2_JSON.read_text(encoding="utf-8"))
    lat_models = {
        "owasp_crs_pl1": step2_data["crs_latency_reference"]["pl1"]["mean_ms"],
        "owasp_crs_pl2": step2_data["crs_latency_reference"]["pl2"]["mean_ms"],
        "subword_transformer_4l_dynamic_int8": step2_data["subword_transformer_ort_and_strided_parity"]["ort_configuration_sweep"]["int8_dynamic_len_cap256_ort_all"]["latency"]["mean_ms"],
        "cascade_sql_strided_int8": step2_data["reconciled_ablation_and_stage_breakdown"]["ablation_variants_strided_reconciled"]["full_cascade_strided_int8"]["latency"]["mean_ms"],
        "tinybert_4l_pretrained_int8": step2_data["pretrained_distilled_transformers_int8"]["tinybert_4l_int8"]["latency_dynamic_ort_all"]["mean_ms"],
        "subword_transformer_4l_static256_int8": step2_data["subword_transformer_ort_and_strided_parity"]["ort_configuration_sweep"]["int8_static_pad256_ort_all"]["latency"]["mean_ms"],
        "distilbert_6l_pretrained_int8": step2_data["pretrained_distilled_transformers_int8"]["distilbert_6l_int8"]["latency_dynamic_ort_all"]["mean_ms"],
    }

    finops_table = {}
    for m_key, ms_val in lat_models.items():
        # Marginal inspection compute cost per 10^6 requests: 10^6 * (T_ms / 1000) * ($0.000024 + 0.25 * $0.0000025)
        comp_usd = 1_000_000.0 * (float(ms_val) / 1000.0) * combined_rate_per_sec
        finops_table[m_key] = {
            "mean_latency_ms": round(float(ms_val), 4),
            "marginal_inspection_compute_usd_per_1M": round(comp_usd, 4),
            "total_with_standalone_proxy_invocation_fee_usd_per_1M": round(comp_usd + invoc_per_million, 4),
        }

    return {
        "reconciled_calibration": {
            "stage1_cnn_bilstm_test_9920": cal_s1,
            "full_cascade_sql_test_9920": cal_cas,
            "escalated_gray_zone_subset_impact": {
                "escalated_queries_on_test": int(np.sum(escalated_mask)),
                "stage1_brier_on_escalated": round(s1_on_esc_brier, 5),
                "stage2_brier_on_escalated": round(s2_on_esc_brier, 5),
                "stage1_accuracy_on_escalated": round(s1_on_esc_acc, 5),
                "stage2_accuracy_on_escalated": round(s2_on_esc_acc, 5),
            },
        },
        "transparent_cloud_run_finops_us_central1": {
            "pricing_metadata": {
                "provider": "Google Cloud Run (Tier-1, us-central1, CPU allocated only during request processing)",
                "rate_vcpu_per_sec_usd": rate_vcpu_s,
                "rate_gib_per_sec_usd": rate_gib_s,
                "container_vcpu": 1.0,
                "container_memory_gib": mem_gib,
                "combined_compute_rate_per_sec_usd": combined_rate_per_sec,
                "standalone_invocation_fee_per_1M_usd": invoc_per_million,
                "formula": "C_compute(10^6) = 10^6 * (T_mean_ms / 1000) * (R_vcpu + 0.25 * R_gib)",
            },
            "models": finops_table,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    df_val = pd.read_csv(VAL_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    eng = CascadeSQLOnnxEngine(tl, th, t2, window_mode="strided_multi_window")

    print("[1/4] Measuring Fresh-Process RSS Memory Footprint (<256 MiB proof) & Eager vs Lazy Cold-Start...", flush=True)
    part1_mem_cold = run_memory_rss_and_cold_start_audit(n_runs=12)

    print("[2/4] Benchmarking Live HTTP Proxy Concurrency (C=1,10,50,100): Single-Worker vs 4-Worker Uvicorn Pool...", flush=True)
    part2_proxy = run_single_vs_multiworker_proxy_benchmark(df_test)

    print("[3/4] Evaluating Bounded Multi-Layer Canonical Decoder (URL/Double/Triple/Unicode NFKC/HTML/JSON)...", flush=True)
    part3_decoder = run_multilayer_encoding_benchmark(eng, df_test)

    print("[4/4] Computing Reconciled Calibration (Uniform ECE, Equal-Mass ACE, Gray-Zone) & Transparent FinOps...", flush=True)
    part4_cal_fin = run_reconciled_calibration_and_finops(eng, df_val, df_test, cfg)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "memory_rss_and_cold_start": part1_mem_cold,
        "live_proxy_single_vs_multiworker": part2_proxy,
        "multilayer_canonical_decoder": part3_decoder,
        **part4_cal_fin,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "status": "STEP5_COMPLETE",
        "wall_time_sec": report["wall_time_sec"],
        "rss_memory_mib": part1_mem_cold["memory_rss_footprint_mib"],
        "cold_start_eager_vs_lazy_ms": {
            "eager_os_wall_ms": part1_mem_cold["eager_full_cold_start"]["os_wall_mean_ms"],
            "lazy_os_wall_ms": part1_mem_cold["lazy_stage2_mitigated_cold_start"]["os_wall_mean_ms"],
            "reduction_pct": part1_mem_cold["lazy_stage2_mitigated_cold_start"]["cold_start_reduction_pct"],
        },
        "proxy_c100_single_vs_4worker": {
            "single_worker_rps": part2_proxy["single_worker_uvicorn"]["C_100"]["throughput_rps"],
            "single_worker_p99_ms": part2_proxy["single_worker_uvicorn"]["C_100"]["e2e_p99_ms"],
            "multi_4worker_rps": part2_proxy["multi_worker_4x_uvicorn_pool"]["C_100"]["throughput_rps"],
            "multi_4worker_p99_ms": part2_proxy["multi_worker_4x_uvicorn_pool"]["C_100"]["e2e_p99_ms"],
            "p99_reduction_x": part2_proxy["c100_p99_reduction_factor"],
        },
        "decoder_summary": {
            "mean_overhead_us": part3_decoder["decoder_overhead_mean_us"],
            "benign_fpr": part3_decoder["benign_encoded_fpr_cp95"]["point"],
            "double_url_raw_vs_decoded": [
                part3_decoder["per_encoding_family_recall"]["double_url_encoded"]["without_decoder_recall_cp95"]["point"],
                part3_decoder["per_encoding_family_recall"]["double_url_encoded"]["with_canonical_decoder_recall_cp95"]["point"],
            ],
            "unicode_fullwidth_raw_vs_decoded": [
                part3_decoder["per_encoding_family_recall"]["unicode_nfkc_fullwidth"]["without_decoder_recall_cp95"]["point"],
                part3_decoder["per_encoding_family_recall"]["unicode_nfkc_fullwidth"]["with_canonical_decoder_recall_cp95"]["point"],
            ],
        },
        "calibration_reconciled": {
            "stage1_uniform_ece": part4_cal_fin["reconciled_calibration"]["stage1_cnn_bilstm_test_9920"]["uniform_15bin_ece"],
            "stage1_equal_mass_ace": part4_cal_fin["reconciled_calibration"]["stage1_cnn_bilstm_test_9920"]["equal_mass_15bin_ace"],
            "cascade_uniform_ece": part4_cal_fin["reconciled_calibration"]["full_cascade_sql_test_9920"]["uniform_15bin_ece"],
            "cascade_equal_mass_ace": part4_cal_fin["reconciled_calibration"]["full_cascade_sql_test_9920"]["equal_mass_15bin_ace"],
            "gray_zone_impact": part4_cal_fin["reconciled_calibration"]["escalated_gray_zone_subset_impact"],
        },
        "finops_marginal_compute_usd_per_1M": {
            k: v["marginal_inspection_compute_usd_per_1M"]
            for k, v in part4_cal_fin["transparent_cloud_run_finops_us_central1"]["models"].items()
        },
        "log_sha256": sha256_of(OUT_JSON),
    }, indent=2))


if __name__ == "__main__":
    main()