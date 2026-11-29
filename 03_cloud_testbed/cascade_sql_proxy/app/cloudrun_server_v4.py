import os
import sys
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))

from cascade_production_engine_v4 import CascadeSQLProductionEngineV4

engine = CascadeSQLProductionEngineV4()

PG_DSN = os.getenv("POSTGRES_DSN", "")
MYSQL_HOST = os.getenv("MYSQL_HOST", "")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "cascade_user")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "cascade_pass")
MYSQL_DB = os.getenv("MYSQL_DB", "cascade_shop")

_pg_conn = None
_my_conn = None


def exec_postgres_readonly(sql_stmt: str) -> int:
    global _pg_conn
    import psycopg2
    if _pg_conn is None or _pg_conn.closed:
        _pg_conn = psycopg2.connect(PG_DSN)
        _pg_conn.autocommit = True
    with _pg_conn.cursor() as cur:
        cur.execute(sql_stmt)
        if cur.description is not None:
            return len(cur.fetchall())
        return cur.rowcount


def exec_mysql_readonly(sql_stmt: str) -> int:
    global _my_conn
    import pymysql
    if _my_conn is None or not _my_conn.open:
        _my_conn = pymysql.connect(
            host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
            password=MYSQL_PASSWORD, database=MYSQL_DB, autocommit=True,
        )
    with _my_conn.cursor() as cur:
        cur.execute(sql_stmt)
        if cur.description is not None:
            return len(cur.fetchall())
        return cur.rowcount


app = FastAPI(title="CASCADE-SQL V4 Serverless & Multi-DB Security Proxy", version="4.0.0")


class InspectRequest(BaseModel):
    query: str
    dialect: str = "postgresql"
    exec_backend: Optional[str] = None
    exec_sql: Optional[str] = None


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "version": "4.0.0",
        "window_mode": engine.window_mode,
        "lazy_stage2_loaded": engine.sess_s2 is not None,
        "tau_low": engine.tau_low,
        "tau_high": engine.tau_high,
    }


@app.post("/v1/inspect")
def inspect_endpoint(req: InspectRequest):
    t_req0 = time.perf_counter_ns()
    verdict = engine.inspect_single_query_timed(req.query, req.dialect)

    if verdict["pred"] == 1:
        srv_ms = (time.perf_counter_ns() - t_req0) / 1e6
        return JSONResponse(
            status_code=403,
            content={
                "allowed": False,
                "route": verdict["route"],
                "mitigation": verdict["mitigation"],
                "decode_layers": verdict["decode_layers"],
                "p1": round(float(verdict["p1"]), 6),
                "p2": round(float(verdict["p2"]), 6) if verdict["p2"] is not None else None,
                "guard_ms": round(verdict["guard_ms"], 4),
                "stage1_ms": round(verdict["stage1_ms"], 4),
                "stage2_ms": round(verdict["stage2_ms"], 4),
                "ai_total_ms": round(verdict["total_ms"], 4),
                "db_ms": 0.0,
                "rows": 0,
                "server_total_ms": round(srv_ms, 4),
            },
        )

    db_ms = 0.0
    rows = 0
    db_err = None
    if req.exec_backend and req.exec_sql:
        t_db0 = time.perf_counter_ns()
        try:
            if req.exec_backend == "postgresql" and PG_DSN:
                rows = exec_postgres_readonly(req.exec_sql)
            elif req.exec_backend == "mysql" and MYSQL_HOST:
                rows = exec_mysql_readonly(req.exec_sql)
        except Exception as e:
            db_err = str(e)[:160]
        db_ms = (time.perf_counter_ns() - t_db0) / 1e6

    srv_ms = (time.perf_counter_ns() - t_req0) / 1e6
    return {
        "allowed": True,
        "route": verdict["route"],
        "mitigation": verdict["mitigation"],
        "decode_layers": verdict["decode_layers"],
        "p1": round(float(verdict["p1"]), 6),
        "p2": round(float(verdict["p2"]), 6) if verdict["p2"] is not None else None,
        "guard_ms": round(verdict["guard_ms"], 4),
        "stage1_ms": round(verdict["stage1_ms"], 4),
        "stage2_ms": round(verdict["stage2_ms"], 4),
        "ai_total_ms": round(verdict["total_ms"], 4),
        "db_ms": round(db_ms, 4),
        "rows": rows,
        "db_error": db_err,
        "server_total_ms": round(srv_ms, 4),
    }


@app.get("/echo")
@app.post("/echo")
async def echo_upstream(request: Request):
    """Lightweight backend target for head-to-head comparison with ModSecurity CRS reverse proxy."""
    return {"ok": True, "path": request.url.path}


@app.post("/admin/init_dbs")
def admin_init_dbs():
    import psycopg2
    import pymysql

    pg_rows, my_rows = 0, 0
    last_err = None

    if PG_DSN:
        for _ in range(30):
            try:
                conn = psycopg2.connect(PG_DSN, connect_timeout=3)
                conn.autocommit = True
                with conn.cursor() as cur:
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS catalog_items (
                            id SERIAL PRIMARY KEY,
                            sku VARCHAR(32) NOT NULL,
                            title TEXT NOT NULL,
                            category VARCHAR(64) NOT NULL,
                            attrs JSONB NOT NULL
                        );
                    """)
                    cur.execute("SELECT COUNT(*) FROM catalog_items;")
                    if cur.fetchone()[0] == 0:
                        cur.execute("""
                            INSERT INTO catalog_items (sku, title, category, attrs) VALUES
                            ('BK-001', 'O''Reilly Media Rust Programming', 'books', '{"published": true, "role": "editor", "tier": 1, "tags": ["featured", "verified"]}'::jsonb),
                            ('HL-002', 'St. John''s Wort Herbal Extract', 'health', '{"published": true, "role": "viewer", "tier": 2, "tags": ["seasonal"]}'::jsonb),
                            ('AP-003', 'Men''s Trail Running Shoes', 'apparel', '{"published": true, "color": "navy", "price": 89.50, "tags": ["featured"]}'::jsonb),
                            ('CS-004', 'L''Oreal Paris Vitamin C Serum', 'cosmetics', '{"published": true, "region": "ap-southeast-1", "tags": ["verified"]}'::jsonb),
                            ('MU-005', 'Don''t Stop Believin'' Vinyl', 'music', '{"published": true, "edition": 2026, "currency": "USD"}'::jsonb);
                        """)
                        cur.execute("CREATE INDEX IF NOT EXISTS idx_catalog_attrs_gin ON catalog_items USING GIN (attrs);")
                    cur.execute("SELECT COUNT(*) FROM catalog_items;")
                    pg_rows = int(cur.fetchone()[0])
                conn.close()
                last_err = None
                break
            except Exception as e:
                last_err = f"PG16: {repr(e)}"
                time.sleep(1.5)
        if last_err is not None:
            return JSONResponse(status_code=500, content={"status": "error", "detail": last_err})

    if MYSQL_HOST:
        for _ in range(40):
            try:
                mconn = pymysql.connect(
                    host=MYSQL_HOST, port=MYSQL_PORT, user=MYSQL_USER,
                    password=MYSQL_PASSWORD, database=MYSQL_DB,
                    connect_timeout=3, autocommit=True,
                )
                with mconn.cursor() as cur:
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS wp_posts (
                            ID INT AUTO_INCREMENT PRIMARY KEY,
                            post_title VARCHAR(255) NOT NULL,
                            post_type VARCHAR(32) NOT NULL,
                            post_status VARCHAR(32) NOT NULL
                        );
                    """)
                    cur.execute("SELECT COUNT(*) FROM wp_posts;")
                    if cur.fetchone()[0] == 0:
                        cur.execute("""
                            INSERT INTO wp_posts (post_title, post_type, post_status) VALUES
                            ('O''Reilly Cloud Security Guide', 'product', 'publish'),
                            ('Sean O''Connor Audio Interface', 'product', 'publish'),
                            ('Enterprise Serverless Architecture', 'post', 'publish'),
                            ('Seasonal Sale Banner', 'page', 'private');
                        """)
                    cur.execute("SELECT COUNT(*) FROM wp_posts;")
                    my_rows = int(cur.fetchone()[0])
                mconn.close()
                last_err = None
                break
            except Exception as e:
                last_err = f"MySQL8: {repr(e)}"
                time.sleep(1.5)
        if last_err is not None:
            return JSONResponse(status_code=500, content={"status": "error", "detail": last_err})

    return {"status": "initialized", "pg_rows": pg_rows, "mysql_rows": my_rows}
