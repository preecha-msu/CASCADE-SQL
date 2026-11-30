import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = RAW_LOGS / "v5_r2_live_5container_v5_parity_audit.json"

DOCKER_BIN_DIR = r"C:\Program Files\Docker\Docker\resources\bin"
if os.path.isdir(DOCKER_BIN_DIR) and DOCKER_BIN_DIR not in os.environ.get("PATH", ""):
    os.environ["PATH"] = DOCKER_BIN_DIR + os.pathsep + os.environ.get("PATH", "")

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd: list[str], cwd: Path = ROOT, timeout: int = 300, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"Cmd failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-900:]}\nSTDERR:\n{p.stderr[-900:]}")
    return p


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float] | None:
    if n <= 0:
        return None
    assert 0 <= k <= n, f"Invalid binomial counts k={k}, n={n}"
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    pt = k / n
    assert 0.0 <= lo <= pt + 1e-12 and pt - 1e-12 <= hi <= 1.0
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def exact_mcnemar_two_sided(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))
    n_d = b + c
    p_val = 1.0 if n_d == 0 else float(binomtest(min(b, c), n=n_d, p=0.5, alternative="two-sided").pvalue)
    return {"b_a_right_b_wrong": b, "c_a_wrong_b_right": c, "discordant_total": n_d, "p_exact_two_sided": p_val}


def holm_bonferroni_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (name, p_raw) in enumerate(items):
        scaled = (m - idx) * float(p_raw)
        running_max = max(running_max, scaled)
        adj[name] = min(1.0, running_max)
    return adj


def safe_wilcoxon_p(a: list[float], b: list[float]) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diff, 0.0):
        return 1.0
    return float(wilcoxon(diff).pvalue)


SERVER_V5_CODE = '''import inspect
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import psutil
import psycopg2
import pymysql
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path("/app")
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_sql_engine_v5 import CascadeSQLEngineV5

LAZY_S2 = os.environ.get("CASCADE_LAZY_STAGE2", "1") == "1"
TAU_LOW = float(os.environ.get("CASCADE_TAU_LOW", "0.02"))
TAU_HIGH = float(os.environ.get("CASCADE_TAU_HIGH", "0.65"))

sig_params = set(inspect.signature(CascadeSQLEngineV5.__init__).parameters.keys())
init_kwargs = {}
for k, v in [
    ("tau_low", TAU_LOW),
    ("tau_high", TAU_HIGH),
    ("max_decode_layers", 4),
    ("lazy_stage2", LAZY_S2),
    ("enable_m1", True),
    ("enable_m2", True),
    ("enable_micro_gate", True),
    ("use_m1_apostrophe", True),
    ("use_m2_jsonb", True),
    ("use_micro_gate", True),
]:
    if k in sig_params:
        init_kwargs[k] = v

t_init0 = time.perf_counter_ns()
engine = CascadeSQLEngineV5(**init_kwargs)
MODEL_INIT_MS = (time.perf_counter_ns() - t_init0) / 1e6
PROC = psutil.Process(os.getpid())

PG_CFG = {
    "host": os.environ.get("PG_HOST", "postgres_db"),
    "port": int(os.environ.get("PG_PORT", "5432")),
    "dbname": os.environ.get("PG_DB", "testdb"),
    "user": os.environ.get("PG_USER", "postgres"),
    "password": os.environ.get("PG_PASS", "cascade_pg_pass"),
}
MY_CFG = {
    "host": os.environ.get("MY_HOST", "mysql_db"),
    "port": int(os.environ.get("MY_PORT", "3306")),
    "database": os.environ.get("MY_DB", "testdb"),
    "user": os.environ.get("MY_USER", "root"),
    "password": os.environ.get("MY_PASS", "cascade_my_pass"),
}

app = FastAPI(title="CASCADE-SQL-V5-Live-DB-Proxy")


class QueryReq(BaseModel):
    query: str
    dialect: str = "generic"
    execute_db: bool = False


@app.get("/")
def root_ok():
    return {"ok": True}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "lazy_stage2": LAZY_S2,
        "init_kwargs_used": list(init_kwargs.keys()),
        "model_init_ms": round(MODEL_INIT_MS, 4),
        "rss_mib": round(PROC.memory_info().rss / (1024.0 * 1024.0), 3),
    }


@app.post("/init_dbs")
def init_dbs():
    last_err = None
    for _ in range(25):
        try:
            with psycopg2.connect(**PG_CFG, connect_timeout=3) as pg_conn:
                pg_conn.autocommit = True
                with pg_conn.cursor() as cur:
                    cur.execute("DROP TABLE IF EXISTS catalog_items;")
                    cur.execute("""
                        CREATE TABLE catalog_items (
                            id SERIAL PRIMARY KEY,
                            sku TEXT NOT NULL,
                            title TEXT NOT NULL,
                            category TEXT NOT NULL,
                            attrs JSONB NOT NULL
                        );
                    """)
                    cur.execute("CREATE INDEX idx_catalog_attrs_gin ON catalog_items USING GIN (attrs);")
                    cur.execute("""
                        INSERT INTO catalog_items (sku, title, category, attrs) VALUES
                        ('BK-101', 'O''Reilly Practical SQL Guide', 'books', '{"published": true, "role": "viewer", "tags": ["featured", "verified"]}'::jsonb),
                        ('BK-102', 'St. John''s Network Handbook', 'books', '{"published": true, "role": "editor", "tags": ["verified"]}'::jsonb),
                        ('BK-103', 'Don''t Panic Distributed Systems', 'tech', '{"published": false, "role": "guest", "tags": ["draft"]}'::jsonb);
                    """)
            last_err = None
            break
        except Exception as exc:
            last_err = f"PG init retry: {exc}"
            time.sleep(1.0)
    if last_err is not None:
        raise RuntimeError(last_err)

    for _ in range(25):
        try:
            my_conn = pymysql.connect(**MY_CFG, connect_timeout=3, autocommit=True)
            try:
                with my_conn.cursor() as cur:
                    cur.execute("DROP TABLE IF EXISTS wp_posts;")
                    cur.execute("""
                        CREATE TABLE wp_posts (
                            ID INT AUTO_INCREMENT PRIMARY KEY,
                            post_title VARCHAR(255) NOT NULL,
                            post_status VARCHAR(32) NOT NULL,
                            post_type VARCHAR(32) NOT NULL,
                            comment_count INT NOT NULL DEFAULT 0
                        );
                    """)
                    cur.execute("""
                        INSERT INTO wp_posts (post_title, post_status, post_type, comment_count) VALUES
                        ('O''Reilly Cloud Security Notes', 'publish', 'post', 5),
                        ('Women''s Health Clinic Portal', 'publish', 'page', 2),
                        ('Draft Maintenance Plan', 'draft', 'post', 0);
                    """)
            finally:
                my_conn.close()
            last_err = None
            break
        except Exception as exc:
            last_err = f"MySQL init retry: {exc}"
            time.sleep(1.0)
    if last_err is not None:
        raise RuntimeError(last_err)

    return {"db_initialized": True}


@app.post("/inspect")
def inspect_endpoint(req: QueryReq):
    t0 = time.perf_counter_ns()
    verdict = engine.inspect(req.query, dialect=req.dialect)
    ai_ms = (time.perf_counter_ns() - t0) / 1e6
    db_ok = None
    db_rows = None
    db_err = None

    if req.execute_db and int(verdict["pred"]) == 0:
        try:
            if req.dialect == "postgresql":
                with psycopg2.connect(**PG_CFG, connect_timeout=3) as pg_conn:
                    with pg_conn.cursor() as cur:
                        cur.execute(req.query)
                        rows = cur.fetchall() if cur.description else []
                        db_rows = len(rows)
                        db_ok = True
            elif req.dialect == "mysql":
                my_conn = pymysql.connect(**MY_CFG, connect_timeout=3, autocommit=True)
                try:
                    with my_conn.cursor() as cur:
                        cur.execute(req.query)
                        rows = cur.fetchall() if cur.description else []
                        db_rows = len(rows)
                        db_ok = True
                finally:
                    my_conn.close()
        except Exception as exc:
            db_ok = False
            db_err = str(exc)[:240]

    return {
        "pred": int(verdict["pred"]),
        "route": str(verdict["route"]),
        "mitigation": verdict.get("mitigation"),
        "p1": float(verdict["p1"]),
        "p2": float(verdict["p2"]) if verdict.get("p2") is not None else None,
        "pure_ai_ms": round(ai_ms, 4),
        "db_executed_ok": db_ok,
        "db_rows": db_rows,
        "db_error": db_err,
    }


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        access_log=False,
        log_level="warning",
    )
'''


def fast_patch_v5_image_and_verify_hashes() -> dict:
    srv_dir = ROOT / "03_cloud_testbed" / "v5_live_db_proxy"
    srv_dir.mkdir(parents=True, exist_ok=True)
    srv_file = srv_dir / "server_v5_livedb.py"
    srv_file.write_text(SERVER_V5_CODE, encoding="utf-8", newline="\n")

    cname = "cascade_v5_fast_patcher"
    run_cmd(["docker", "rm", "-f", cname], check=False)
    print("[R2.1-Sync] Updating server_v5_livedb.py inside cascade-sql-v5-proxy:5.0.0 & verifying SHA-256 parity...", flush=True)

    run_cmd(["docker", "run", "-d", "--network", "none", "--name", cname, "cascade-sql-v5-proxy:5.0.0", "sleep", "300"])
    try:
        run_cmd(["docker", "cp", str(srv_file), f"{cname}:/app/03_cloud_testbed/v5_live_db_proxy/server_v5_livedb.py"])

        rel_files = [
            "02_models_colab/src/ast_gnn/feature_extractor_stage2.py",
            "02_models_colab/src/cascade_router/cascade_sql_engine_v5.py",
            "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx",
            "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx",
            "02_models_colab/exported_onnx/router_thresholds.json",
            "03_cloud_testbed/v5_live_db_proxy/server_v5_livedb.py",
        ]
        host_vs_container_hashes = {}
        for rel_p in rel_files:
            hp = ROOT / rel_p
            h_sha = sha256_file(hp)
            c_sha = run_cmd([
                "docker", "exec", cname, "python", "-c",
                f"import hashlib; print(hashlib.sha256(open('/app/{rel_p}','rb').read()).hexdigest())"
            ]).stdout.strip()
            assert h_sha == c_sha, f"Hash mismatch for {rel_p}: host={h_sha} vs container={c_sha}"
            host_vs_container_hashes[rel_p] = {"sha256": h_sha, "bit_exact_match": True}

        # Smoke test importing server_v5_livedb directly inside Linux container before commit!
        run_cmd([
            "docker", "exec", cname, "python", "-c",
            "import sys; sys.path.insert(0, '/app/03_cloud_testbed/v5_live_db_proxy'); "
            "import server_v5_livedb as s; "
            "h = s.health(); assert h['status'] == 'ok', h; print('SMOKE_OK', h)"
        ])

        run_cmd([
            "docker", "commit",
            "--change", "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 CASCADE_LAZY_STAGE2=1 CASCADE_TAU_LOW=0.02 CASCADE_TAU_HIGH=0.65",
            "--change", "WORKDIR /app",
            "--change", "EXPOSE 8080",
            cname,
            "cascade-sql-v5-proxy:5.0.0",
        ])
    finally:
        run_cmd(["docker", "rm", "-f", cname], check=False)

    img_size_bytes = int(run_cmd(["docker", "image", "inspect", "cascade-sql-v5-proxy:5.0.0", "--format", "{{.Size}}"]).stdout.strip())
    return {
        "image_tag": "cascade-sql-v5-proxy:5.0.0",
        "image_size_mib": round(img_size_bytes / (1024.0 * 1024.0), 2),
        "verified_artifact_hashes": host_vs_container_hashes,
    }


def measure_cold_start_v5(trials: int = 5) -> dict:
    out = {}
    server_script = "/app/03_cloud_testbed/v5_live_db_proxy/server_v5_livedb.py"
    for mode_name, lazy_flag in [("lazy_stage2_v5", "1"), ("eager_stage2_v5", "0")]:
        samples = []
        in_proc_init_ms = []
        for idx in range(trials):
            cname = f"cascade_v5_cold_{lazy_flag}_{idx}"
            port = 18180 + idx
            run_cmd(["docker", "rm", "-f", cname], check=False)
            t0 = time.perf_counter_ns()
            run_cmd([
                "docker", "run", "-d", "--name", cname,
                "--cpus", "1.0", "--memory", "256m", "--memory-swap", "256m",
                "-e", f"CASCADE_LAZY_STAGE2={lazy_flag}",
                "-p", f"127.0.0.1:{port}:8080",
                "cascade-sql-v5-proxy:5.0.0",
                "python", server_script,
            ])
            try:
                with httpx.Client(timeout=1.5) as client:
                    while True:
                        try:
                            r = client.get(f"http://127.0.0.1:{port}/health")
                            if r.status_code == 200:
                                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                                samples.append(round(elapsed_ms, 2))
                                in_proc_init_ms.append(float(r.json().get("model_init_ms", 0.0)))
                                break
                        except Exception:
                            pass

                        st = run_cmd(["docker", "inspect", cname, "--format", "{{.State.Running}}"], check=False).stdout.strip()
                        if st == "false":
                            logs = run_cmd(["docker", "logs", cname], check=False)
                            raise RuntimeError(f"Container {cname} exited prematurely:\n{logs.stdout}\n{logs.stderr}")
                        if (time.perf_counter_ns() - t0) / 1e9 > 25.0:
                            logs = run_cmd(["docker", "logs", cname], check=False)
                            raise RuntimeError(f"Cold-start timeout on {cname}:\n{logs.stdout}\n{logs.stderr}")
                        time.sleep(0.015)
            finally:
                run_cmd(["docker", "rm", "-f", cname], check=False)
        out[mode_name] = {
            "trials": trials,
            "samples_ms": samples,
            "mean_ms": round(float(np.mean(samples)), 2),
            "median_ms": round(float(np.median(samples)), 2),
            "min_ms": round(float(np.min(samples)), 2),
            "max_ms": round(float(np.max(samples)), 2),
            "in_process_model_init_mean_ms": round(float(np.mean(in_proc_init_ms)), 3),
        }
    out["cold_start_speedup_x"] = round(out["eager_stage2_v5"]["mean_ms"] / max(out["lazy_stage2_v5"]["mean_ms"], 1e-6), 4)
    return out


def build_600_live_benchmark_queries() -> list[dict]:
    pg_templates = [
        "SELECT id, sku, title FROM catalog_items WHERE attrs @> '{\"published\": true}'::jsonb LIMIT 5;",
        "SELECT id, attrs->>'role' FROM catalog_items WHERE attrs ?| array['featured', 'verified'];",
        "SELECT id, sku FROM catalog_items WHERE attrs #>> '{tags,0}' = 'featured' AND category = 'books';",
        "SELECT sku, title FROM catalog_items WHERE title ILIKE '%O''Reilly%' AND category = 'books';",
        "SELECT sku, title FROM catalog_items WHERE title ILIKE '%St. John''s%' OR title ILIKE '%Don''t%';",
        "SELECT id, title, jsonb_typeof(attrs->'tags') FROM catalog_items WHERE (attrs->>'published')::boolean = true;",
    ]
    my_templates = [
        "SELECT ID, post_title FROM wp_posts WHERE 1=1 AND post_type = 'post' AND post_status = 'publish' ORDER BY ID DESC LIMIT 10;",
        "SELECT ID, post_title FROM wp_posts WHERE 1=1 AND post_title LIKE '%O''Reilly%' AND post_status = 'publish';",
        "SELECT ID, post_title FROM wp_posts WHERE 1=1 AND post_title LIKE '%Women''s%' AND (post_status = 'publish' OR post_status = 'draft');",
        "SELECT COUNT(*) AS cnt FROM wp_posts WHERE 1=1 AND comment_count >= 0 AND post_type IN ('post', 'page');",
        "SELECT ID, post_status FROM wp_posts WHERE post_type = 'post' AND comment_count BETWEEN 0 AND 100 ORDER BY comment_count DESC;",
        "SELECT ID, COALESCE(post_title, 'Untitled') FROM wp_posts WHERE 1=1 AND post_status <> 'trash' LIMIT 5;",
    ]

    rows = []
    for i in range(120):
        rows.append({
            "suite": "Live_PostgreSQL16_JSONB_Apostrophe_Benign",
            "query": pg_templates[i % len(pg_templates)],
            "label": 0,
            "dialect": "postgresql",
            "execute_db": True,
        })
    for i in range(120):
        rows.append({
            "suite": "Live_MySQL80_WordPress_ORM_Benign",
            "query": my_templates[i % len(my_templates)],
            "label": 0,
            "dialect": "mysql",
            "execute_db": True,
        })

    csic_candidates = sorted((ROOT / "01_datasets").rglob("*csic*.csv"))
    test_df = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv")

    if csic_candidates:
        cdf = pd.read_csv(csic_candidates[0])
        q_col = "payload" if "payload" in cdf.columns else ("query" if "query" in cdf.columns else cdf.columns[0])
        l_col = "label" if "label" in cdf.columns else cdf.columns[1]
        c_ben = cdf[cdf[l_col] == 0][q_col].astype(str).head(120).tolist()
        c_atk = cdf[cdf[l_col] == 1][q_col].astype(str).head(80).tolist()
    else:
        c_ben = test_df[test_df["label"] == 0]["query"].astype(str).head(120).tolist()
        c_atk = test_df[test_df["label"] == 1]["query"].astype(str).head(80).tolist()

    for q in c_ben:
        rows.append({"suite": "CSIC2010_HTTP", "query": q, "label": 0, "dialect": "generic", "execute_db": False})
    for q in c_atk:
        rows.append({"suite": "CSIC2010_HTTP", "query": q, "label": 1, "dialect": "generic", "execute_db": False})

    real_sqli = test_df[test_df["label"] == 1]["query"].astype(str).iloc[80:240].tolist()
    for q in real_sqli:
        rows.append({"suite": "Real_SQLi_Payloads", "query": q, "label": 1, "dialect": "generic", "execute_db": False})

    assert len(rows) == 600, f"Expected 600 queries, got {len(rows)}"
    return rows


COMPOSE_V5_YML = '''services:
  postgres_db:
    image: postgres:16-alpine
    container_name: cascade_v5_postgres16
    environment:
      POSTGRES_DB: testdb
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: cascade_pg_pass
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres -d testdb"]
      interval: 2s
      timeout: 3s
      retries: 20

  mysql_db:
    image: mysql:8.0
    container_name: cascade_v5_mysql80
    command: --skip-name-resolve
    environment:
      MYSQL_DATABASE: testdb
      MYSQL_ROOT_PASSWORD: cascade_my_pass
    healthcheck:
      test: ["CMD", "mysqladmin", "ping", "-h", "localhost", "-pcascade_my_pass"]
      interval: 3s
      timeout: 4s
      retries: 25

  cascade_v5_proxy:
    image: cascade-sql-v5-proxy:5.0.0
    container_name: cascade_v5_proxy_256m
    command: ["python", "/app/03_cloud_testbed/v5_live_db_proxy/server_v5_livedb.py"]
    cpus: 1.0
    mem_limit: 256m
    memswap_limit: 256m
    environment:
      CASCADE_LAZY_STAGE2: "1"
      CASCADE_TAU_LOW: "0.02"
      CASCADE_TAU_HIGH: "0.65"
      PG_HOST: postgres_db
      MY_HOST: mysql_db
    ports:
      - "127.0.0.1:18080:8080"
    depends_on:
      postgres_db:
        condition: service_healthy
      mysql_db:
        condition: service_healthy

  modsec_crs_pl1:
    image: owasp/modsecurity-crs:nginx-alpine
    container_name: cascade_v5_modsec_crs_pl1
    cpus: 1.0
    mem_limit: 256m
    memswap_limit: 256m
    environment:
      PARANOIA: "1"
      DETECTION_PARANOIA: "1"
      BLOCKING_PARANOIA: "1"
      ANOMALY_INBOUND: "5"
      MODSEC_RULE_ENGINE: "On"
      BACKEND: "http://cascade_v5_proxy:8080"
      DNS_SERVER: "127.0.0.11"
    ports:
      - "127.0.0.1:18081:8080"
    depends_on:
      - cascade_v5_proxy

  modsec_crs_pl2:
    image: owasp/modsecurity-crs:nginx-alpine
    container_name: cascade_v5_modsec_crs_pl2
    cpus: 1.0
    mem_limit: 256m
    memswap_limit: 256m
    environment:
      PARANOIA: "2"
      DETECTION_PARANOIA: "2"
      BLOCKING_PARANOIA: "2"
      ANOMALY_INBOUND: "5"
      MODSEC_RULE_ENGINE: "On"
      BACKEND: "http://cascade_v5_proxy:8080"
      DNS_SERVER: "127.0.0.11"
    ports:
      - "127.0.0.1:18082:8080"
    depends_on:
      - cascade_v5_proxy
'''


def summarize_predictions(y_true: list[int], preds: list[int], lat_ms: list[float], pure_ai_ms: list[float] | None = None) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(preds, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    n_pos = tp + fn
    n_neg = tn + fp

    rec_pct = round(tp / n_pos * 100.0, 4) if n_pos > 0 else None
    fpr_pct = round(fp / n_neg * 100.0, 4) if n_neg > 0 else None
    prec_pct = round(tp / (tp + fp) * 100.0, 4) if (tp + fp) > 0 else (0.0 if n_pos > 0 else None)
    f1 = round((2.0 * tp) / (2 * tp + fp + fn), 6) if (n_pos > 0 and n_neg > 0 and (2 * tp + fp + fn) > 0) else None

    arr = np.asarray(lat_ms, dtype=float)
    out = {
        "n": int(len(yt)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall_pct": rec_pct,
        "recall_ci95_pct": clopper_pearson_ci_pct(tp, n_pos) if n_pos > 0 else None,
        "fpr_pct": fpr_pct,
        "fpr_ci95_pct": clopper_pearson_ci_pct(fp, n_neg) if n_neg > 0 else None,
        "precision_pct": prec_pct,
        "f1": f1,
        "http_e2e_latency_ms": {
            "mean": round(float(np.mean(arr)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
        },
    }
    if pure_ai_ms is not None:
        ai_arr = np.asarray(pure_ai_ms, dtype=float)
        out["pure_in_container_ai_ms"] = {
            "mean": round(float(np.mean(ai_arr)), 4),
            "p50": round(float(np.percentile(ai_arr, 50)), 4),
            "p95": round(float(np.percentile(ai_arr, 95)), 4),
            "p99": round(float(np.percentile(ai_arr, 99)), 4),
        }
    return out


def docker_stats_snapshot() -> dict:
    p = run_cmd(["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}|{{.MemPerc}}|{{.CPUPerc}}|{{.PIDs}}"])
    snap = {}
    for line in p.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) == 5 and parts[0].startswith("cascade_v5_"):
            snap[parts[0]] = {"mem_usage": parts[1], "mem_perc": parts[2], "cpu_perc": parts[3], "pids": parts[4]}
    return snap


def main() -> None:
    t_start = time.monotonic()
    docker_ver = run_cmd(["docker", "info", "--format", "{{.ServerVersion}}"]).stdout.strip()
    img_info = fast_patch_v5_image_and_verify_hashes()

    print("[R2.2a] Measuring true Linux container Cold-Start (Lazy vs Eager Stage-2 on 1 vCPU / 256 MiB)...", flush=True)
    cold_start = measure_cold_start_v5(trials=5)
    print(f"   -> Cold-Start Lazy={cold_start['lazy_stage2_v5']['mean_ms']} ms | Eager={cold_start['eager_stage2_v5']['mean_ms']} ms", flush=True)

    compose_path = ROOT / "docker-compose.v5.yml"
    compose_path.write_text(COMPOSE_V5_YML, encoding="utf-8", newline="\n")

    from cascade_sql_engine_v5 import CascadeSQLEngineV5
    sig_p = set(inspect.signature(CascadeSQLEngineV5.__init__).parameters.keys())
    h_kwargs = {k: v for k, v in [("tau_low", 0.02), ("tau_high", 0.65), ("max_decode_layers", 4), ("lazy_stage2", False)] if k in sig_p}
    host_engine = CascadeSQLEngineV5(**h_kwargs)

    run_cmd(["docker", "compose", "-f", "docker-compose.v5.yml", "down", "-v"], check=False)
    print("[R2.2b] Launching 5-Container Stack (CASCADE-SQL V5 + PostgreSQL 16 + MySQL 8.0 + Official CRS PL1 & PL2)...", flush=True)
    run_cmd(["docker", "compose", "-f", "docker-compose.v5.yml", "up", "-d", "--pull", "never"], timeout=300)

    crs_headers = {"Host": "api.cascade-bench.local"}
    try:
        with httpx.Client(timeout=15.0) as client:
            for _ in range(60):
                try:
                    if (
                        client.get("http://127.0.0.1:18080/health").status_code == 200
                        and client.get("http://127.0.0.1:18081/", headers=crs_headers).status_code < 500
                        and client.get("http://127.0.0.1:18082/", headers=crs_headers).status_code < 500
                    ):
                        break
                except Exception:
                    pass
                time.sleep(1.0)

            idle_stats = docker_stats_snapshot()
            init_resp = client.post("http://127.0.0.1:18080/init_dbs", timeout=45.0)
            assert init_resp.status_code == 200 and init_resp.json().get("db_initialized") is True, init_resp.text

            queries = build_600_live_benchmark_queries()
            for wq in queries[:10]:
                client.post("http://127.0.0.1:18080/inspect", json={"query": wq["query"], "dialect": wq["dialect"], "execute_db": False})

            y_all = []
            v5_preds, v5_e2e_ms, v5_ai_ms = [], [], []
            pl1_preds, pl1_e2e_ms = [], []
            pl2_preds, pl2_e2e_ms = [], []
            host_disagreements = 0
            max_p1_abs_diff = 0.0
            pg_exec_ok, my_exec_ok, db_exec_errors = 0, 0, []

            per_suite_raw = {}
            print("[R2.2c] Dispatching N=600 live requests across all 3 WAF containers + PostgreSQL 16 + MySQL 8.0...", flush=True)
            for idx, item in enumerate(queries):
                q = item["query"]
                lbl = int(item["label"])
                dialect = item["dialect"]
                suite = item["suite"]
                y_all.append(lbl)

                h_res = host_engine.inspect(q, dialect=dialect)

                t0 = time.perf_counter_ns()
                r_v5 = client.post("http://127.0.0.1:18080/inspect", json={
                    "query": q, "dialect": dialect, "execute_db": bool(item["execute_db"])
                })
                e2e_v5 = (time.perf_counter_ns() - t0) / 1e6
                assert r_v5.status_code == 200, r_v5.text
                j_v5 = r_v5.json()

                c_pred = int(j_v5["pred"])
                if c_pred != int(h_res["pred"]):
                    host_disagreements += 1
                max_p1_abs_diff = max(max_p1_abs_diff, abs(float(j_v5["p1"]) - float(h_res["p1"])))

                if item["execute_db"] and c_pred == 0:
                    if j_v5.get("db_executed_ok") is True:
                        if dialect == "postgresql":
                            pg_exec_ok += 1
                        elif dialect == "mysql":
                            my_exec_ok += 1
                    else:
                        db_exec_errors.append({"idx": idx, "dialect": dialect, "err": j_v5.get("db_error")})

                v5_preds.append(c_pred)
                v5_e2e_ms.append(e2e_v5)
                v5_ai_ms.append(float(j_v5["pure_ai_ms"]))

                t1 = time.perf_counter_ns()
                r_pl1 = client.get("http://127.0.0.1:18081/", params={"q": q}, headers=crs_headers)
                e2e_pl1 = (time.perf_counter_ns() - t1) / 1e6
                pl1_preds.append(1 if r_pl1.status_code == 403 else 0)
                pl1_e2e_ms.append(e2e_pl1)

                t2 = time.perf_counter_ns()
                r_pl2 = client.get("http://127.0.0.1:18082/", params={"q": q}, headers=crs_headers)
                e2e_pl2 = (time.perf_counter_ns() - t2) / 1e6
                pl2_preds.append(1 if r_pl2.status_code == 403 else 0)
                pl2_e2e_ms.append(e2e_pl2)

                s_bucket = per_suite_raw.setdefault(suite, {
                    "y": [], "v5_p": [], "v5_ms": [], "v5_ai": [],
                    "pl1_p": [], "pl1_ms": [], "pl2_p": [], "pl2_ms": [],
                })
                s_bucket["y"].append(lbl)
                s_bucket["v5_p"].append(c_pred)
                s_bucket["v5_ms"].append(e2e_v5)
                s_bucket["v5_ai"].append(float(j_v5["pure_ai_ms"]))
                s_bucket["pl1_p"].append(pl1_preds[-1])
                s_bucket["pl1_ms"].append(e2e_pl1)
                s_bucket["pl2_p"].append(pl2_preds[-1])
                s_bucket["pl2_ms"].append(e2e_pl2)

            post_stats = docker_stats_snapshot()
            oom_flag = run_cmd(["docker", "inspect", "cascade_v5_proxy_256m", "--format", "{{.State.OOMKilled}}"]).stdout.strip() == "true"
    finally:
        print("[R2.2d] Tearing down 5-Container Stack cleanly...", flush=True)
        run_cmd(["docker", "compose", "-f", "docker-compose.v5.yml", "down", "-v"], check=False)

    y_np = np.asarray(y_all, dtype=int)
    v5_np = np.asarray(v5_preds, dtype=int)
    pl1_np = np.asarray(pl1_preds, dtype=int)
    pl2_np = np.asarray(pl2_preds, dtype=int)

    mc_pl1 = exact_mcnemar_two_sided(y_np, v5_np, pl1_np)
    mc_pl2 = exact_mcnemar_two_sided(y_np, v5_np, pl2_np)
    hb_mcnemar = holm_bonferroni_adjust({
        "v5_vs_crs_pl1": mc_pl1["p_exact_two_sided"],
        "v5_vs_crs_pl2": mc_pl2["p_exact_two_sided"],
    })
    mc_pl1["p_holm_bonferroni"] = hb_mcnemar["v5_vs_crs_pl1"]
    mc_pl2["p_holm_bonferroni"] = hb_mcnemar["v5_vs_crs_pl2"]

    w_pl1_p = safe_wilcoxon_p(v5_e2e_ms, pl1_e2e_ms)
    w_pl2_p = safe_wilcoxon_p(v5_e2e_ms, pl2_e2e_ms)
    hb_wilcox = holm_bonferroni_adjust({"v5_vs_crs_pl1": w_pl1_p, "v5_vs_crs_pl2": w_pl2_p})

    suite_summaries = {}
    for s_name, sb in per_suite_raw.items():
        suite_summaries[s_name] = {
            "cascade_v5_container": summarize_predictions(sb["y"], sb["v5_p"], sb["v5_ms"], sb["v5_ai"]),
            "official_modsec_crs_pl1_container": summarize_predictions(sb["y"], sb["pl1_p"], sb["pl1_ms"]),
            "official_modsec_crs_pl2_container": summarize_predictions(sb["y"], sb["pl2_p"], sb["pl2_ms"]),
        }

    report = {
        "status": "V5_R2_LIVE_5CONTAINER_PARITY_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "docker_server_version": docker_ver,
        "image_verification": img_info,
        "container_hard_limits": {"cpus": 1.0, "memory_mib": 256, "oom_killed": oom_flag},
        "host_vs_container_v5_decision_parity": {
            "total_queries_checked": 600,
            "decision_disagreements_count": host_disagreements,
            "decision_parity_pct": round((600 - host_disagreements) / 600.0 * 100.0, 4),
            "max_stage1_prob_abs_diff": round(max_p1_abs_diff, 8),
        },
        "true_container_cold_start_ms": cold_start,
        "container_memory_telemetry": {"idle_after_boot": idle_stats, "post_stress_load": post_stats},
        "live_relational_db_execution": {
            "postgresql_16_queries_executed_ok": pg_exec_ok,
            "mysql_8_0_queries_executed_ok": my_exec_ok,
            "db_execution_errors_count": len(db_exec_errors),
            "sample_db_errors": db_exec_errors[:5],
        },
        "overall_600_mixed_benchmark": {
            "cascade_v5_container": summarize_predictions(y_all, v5_preds, v5_e2e_ms, v5_ai_ms),
            "official_modsec_crs_pl1_container": summarize_predictions(y_all, pl1_preds, pl1_e2e_ms),
            "official_modsec_crs_pl2_container": summarize_predictions(y_all, pl2_preds, pl2_e2e_ms),
        },
        "paired_statistical_tests_on_600": {
            "mcnemar_v5_vs_crs_pl1": mc_pl1,
            "mcnemar_v5_vs_crs_pl2": mc_pl2,
            "wilcoxon_e2e_latency_v5_vs_crs_pl1": {"p_raw": w_pl1_p, "p_holm_bonferroni": hb_wilcox["v5_vs_crs_pl1"]},
            "wilcoxon_e2e_latency_v5_vs_crs_pl2": {"p_raw": w_pl2_p, "p_holm_bonferroni": hb_wilcox["v5_vs_crs_pl2"]},
        },
        "per_suite_breakdown": suite_summaries,
    }

    assert host_disagreements == 0, f"Host vs Container disagreement detected: {host_disagreements}"
    assert len(db_exec_errors) == 0, f"Live DB execution errors detected: {db_exec_errors}"

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()