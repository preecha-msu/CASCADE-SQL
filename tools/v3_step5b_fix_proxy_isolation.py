import asyncio
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
STEP5_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v3_step5_systems_memory_concurrency_decoder_calibration.json"

STATELESS_WORKER_CODE = r"""
import json, os, sqlite3, sys, time
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

ROOT = Path(sys.argv[1])
PORT = int(sys.argv[2])

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
from cascade_onnx_engine import CascadeSQLOnnxEngine

cfg = json.loads((ROOT / "02_models_colab" / "exported_onnx" / "router_thresholds.json").read_text(encoding="utf-8"))
eng = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")

# Independent per-container in-memory relational backend (eliminates Windows NTFS shared-file lock serialization)
conn = sqlite3.connect(":memory:", check_same_thread=False)
conn.execute("CREATE TABLE accounts (id INTEGER PRIMARY KEY, name TEXT, balance REAL);")
conn.executemany("INSERT INTO accounts VALUES (?, ?, ?)", [(i, f"acct_{i}", i * 12.5) for i in range(1, 501)])
conn.commit()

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
    return {"pred": int(res["pred"]), "ai_ms": float(res["total_ms"]), "db_ms": db_ms}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="error", access_log=False)
"""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def bench_pool(ports: list[int], payloads: list[str], concurrency: int) -> dict:
    sem = asyncio.Semaphore(concurrency)
    n = len(payloads)
    e2e = np.zeros(n, dtype=np.float64)
    ai = np.zeros(n, dtype=np.float64)
    errs = 0

    limits = httpx.Limits(max_connections=concurrency * 2 + 32, max_keepalive_connections=concurrency * 2 + 32)
    clients = [httpx.AsyncClient(base_url=f"http://127.0.0.1:{pt}", limits=limits, timeout=30.0) for pt in ports]
    try:
        for cl in clients:
            for q0 in payloads[:8]:
                await cl.post("/inspect", json={"query": q0, "dialect": "postgresql"})

        t_w0 = time.perf_counter()

        async def _req(i: int, q_s: str):
            nonlocal errs
            cl = clients[i % len(clients)]
            async with sem:
                t0 = time.perf_counter_ns()
                try:
                    r = await cl.post("/inspect", json={"query": q_s, "dialect": "postgresql"})
                    t1 = time.perf_counter_ns()
                    if r.status_code == 200:
                        js = r.json()
                        e2e[i] = (t1 - t0) / 1e6
                        ai[i] = float(js["ai_ms"])
                    else:
                        errs += 1
                except Exception:
                    errs += 1

        await asyncio.gather(*[_req(i, q) for i, q in enumerate(payloads)])
        wall = time.perf_counter() - t_w0
    finally:
        for cl in clients:
            await cl.aclose()

    ok = e2e > 0
    return {
        "concurrency": concurrency,
        "requests": n,
        "errors": errs,
        "throughput_rps": round(n / max(1e-6, wall), 2),
        "e2e_mean_ms": round(float(np.mean(e2e[ok])), 2),
        "e2e_p50_ms": round(float(np.percentile(e2e[ok], 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e[ok], 95)), 2),
        "e2e_p99_ms": round(float(np.percentile(e2e[ok], 99)), 2),
        "ai_span_mean_ms": round(float(np.mean(ai[ok])), 3),
        "ai_span_p99_ms": round(float(np.percentile(ai[ok], 99)), 3),
    }


def main() -> None:
    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    sample_q = df_test["query"].fillna("").astype(str).tolist()[:800]

    tmp_d = Path(tempfile.mkdtemp(prefix="v3_stateless_proxy_"))
    w_py = tmp_d / "worker.py"
    w_py.write_text(STATELESS_WORKER_CODE, encoding="utf-8")

    # Benchmark 1-Worker isolated first, then 4-Worker isolated (no CPU contention between test harnesses!)
    def run_for_k_workers(k_workers: int) -> tuple[dict, float]:
        pts = [free_port() for _ in range(k_workers)]
        ps = [
            subprocess.Popen([sys.executable, str(w_py), str(ROOT), str(pt)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for pt in pts
        ]
        try:
            deadline = time.time() + 25.0
            ready = set()
            while time.time() < deadline and len(ready) < k_workers:
                for pt in pts:
                    if pt not in ready:
                        try:
                            if httpx.get(f"http://127.0.0.1:{pt}/health", timeout=0.5).status_code == 200:
                                ready.add(pt)
                        except Exception:
                            pass
                time.sleep(0.15)
            assert len(ready) == k_workers
            rss_m = round(float(np.mean([psutil.Process(p.pid).memory_info().rss / (1024**2) for p in ps])), 2)
            out = {}
            for c_lvl in (1, 10, 50, 100):
                out[f"C_{c_lvl}"] = asyncio.run(bench_pool(pts, sample_q, c_lvl))
            return out, rss_m
        finally:
            for p in ps:
                try:
                    p.kill()
                    p.wait(timeout=5)
                except Exception:
                    pass

    res_1w, rss_1w = run_for_k_workers(1)
    res_4w, rss_4w = run_for_k_workers(4)

    data = json.loads(STEP5_JSON.read_text(encoding="utf-8"))
    data["live_proxy_single_vs_multiworker"] = {
        "requests_per_level": len(sample_q),
        "live_uvicorn_worker_rss_mib": rss_1w,
        "four_worker_total_rss_mib": round(rss_4w * 4.0, 2),
        "single_worker_uvicorn": res_1w,
        "multi_worker_4x_uvicorn_pool": res_4w,
        "c100_p99_reduction_factor": round(res_1w["C_100"]["e2e_p99_ms"] / max(1e-6, res_4w["C_100"]["e2e_p99_ms"]), 2),
        "c100_throughput_gain_factor": round(res_4w["C_100"]["throughput_rps"] / max(1e-6, res_1w["C_100"]["throughput_rps"]), 2),
    }
    STEP5_JSON.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    sha = hashlib.sha256(STEP5_JSON.read_bytes()).hexdigest()

    print(json.dumps({
        "status": "STEP5B_PROXY_FIXED",
        "single_worker_C100": res_1w["C_100"],
        "multi_4worker_C100": res_4w["C_100"],
        "c100_p99_reduction_factor": data["live_proxy_single_vs_multiworker"]["c100_p99_reduction_factor"],
        "c100_throughput_gain_factor": data["live_proxy_single_vs_multiworker"]["c100_throughput_gain_factor"],
        "all_decoder_families": {
            k: [
                v["without_decoder_recall_cp95"]["point"],
                v["with_canonical_decoder_recall_cp95"]["point"],
            ]
            for k, v in data["multilayer_canonical_decoder"]["per_encoding_family_recall"].items()
        },
        "updated_step5_sha256": sha,
    }, indent=2))


if __name__ == "__main__":
    main()