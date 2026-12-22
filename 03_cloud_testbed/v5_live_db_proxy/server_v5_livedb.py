import inspect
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
