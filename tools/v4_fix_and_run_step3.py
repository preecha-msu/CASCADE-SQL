import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v4", f"Unexpected ROOT: {ROOT}"

# 1. Make sqlglot & Stage-2 feature extractor truly lazy when CASCADE_LAZY_STAGE2=1
eng_p = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py"
eng_txt = eng_p.read_text(encoding="utf-8")

old_imports = """import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from feature_extractor_stage2 import check_dos_guard, extract_single_stage2_features"""

new_imports = """ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def check_dos_guard(q: str) -> bool:
    if len(q.encode("utf-8", errors="ignore")) > 8192:
        return True
    depth = 0
    for ch in q:
        if ch == "(":
            depth += 1
            if depth > 32:
                return True
        elif ch == ")":
            depth = max(0, depth - 1)
    return False"""

if old_imports in eng_txt:
    eng_txt = eng_txt.replace(old_imports, new_imports)

if "import sqlglot\n    from sqlglot import exp" not in eng_txt:
    eng_txt = eng_txt.replace(
        "def _ast_has_sqli_semantics(sql_text: str, dialect: str) -> bool:\n",
        "def _ast_has_sqli_semantics(sql_text: str, dialect: str) -> bool:\n    import sqlglot\n    from sqlglot import exp\n",
    )

if "from feature_extractor_stage2 import extract_single_stage2_features" not in eng_txt:
    eng_txt = eng_txt.replace(
        "        if not self.lazy_stage2:\n            self._ensure_stage2_loaded()",
        "        if not self.lazy_stage2:\n            import sqlglot  # noqa: F401\n            from feature_extractor_stage2 import extract_single_stage2_features  # noqa: F401\n            self._ensure_stage2_loaded()",
    )
    eng_txt = eng_txt.replace(
        "        sess2 = self._ensure_stage2_loaded()\n        tok, sfeat = extract_single_stage2_features(scoring_q, dialect)",
        "        from feature_extractor_stage2 import extract_single_stage2_features\n        sess2 = self._ensure_stage2_loaded()\n        tok, sfeat = extract_single_stage2_features(scoring_q, dialect)",
    )

eng_p.write_text(eng_txt, encoding="utf-8", newline="\n")
py_compile.compile(str(eng_p), doraise=True)

# 2. Harden /admin/init_dbs in cloudrun_server_v4.py with built-in TCP readiness retry for PostgreSQL 16 & MySQL 8.0
srv_p = ROOT / "03_cloud_testbed" / "cascade_sql_proxy" / "app" / "cloudrun_server_v4.py"
srv_txt = srv_p.read_text(encoding="utf-8")
marker = "@app.post(\"/admin/init_dbs\")"
if marker in srv_txt:
    srv_txt = srv_txt[: srv_txt.index(marker)].rstrip() + "\n"

robust_init_dbs = '''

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
'''

srv_p.write_text(srv_txt + robust_init_dbs, encoding="utf-8", newline="\n")
py_compile.compile(str(srv_p), doraise=True)

# 3. Ensure distinct ports per cold-start trial & extended timeout on /admin/init_dbs in benchmark script
s3_p = ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py"
s3_txt = s3_p.read_text(encoding="utf-8")
if "trial_port = host_port + trial" not in s3_txt:
    s3_txt = s3_txt.replace(
        'for mode_name, lazy_flag, host_port in [("lazy_stage2_v4", "1", 18091), ("eager_stage2_v4", "0", 18092)]:',
        'for mode_name, lazy_flag, host_port in [("lazy_stage2_v4", "1", 18090), ("eager_stage2_v4", "0", 18100)]:',
    )
    s3_txt = s3_txt.replace(
        "        for trial in range(5):\n            t0 = time.perf_counter_ns()",
        "        for trial in range(5):\n            trial_port = host_port + trial\n            t0 = time.perf_counter_ns()",
    )
    s3_txt = s3_txt.replace('f"{host_port}:8080"', 'f"{trial_port}:8080"')
    s3_txt = s3_txt.replace('f"http://127.0.0.1:{host_port}/v1/inspect"', 'f"http://127.0.0.1:{trial_port}/v1/inspect"')

s3_txt = s3_txt.replace(
    'init_r = requests.post("http://127.0.0.1:18080/admin/init_dbs", timeout=15)',
    'init_r = requests.post("http://127.0.0.1:18080/admin/init_dbs", timeout=90)',
)
s3_p.write_text(s3_txt, encoding="utf-8", newline="\n")
py_compile.compile(str(s3_p), doraise=True)

# 4. Update fast layer on top of cascade-sql-v4-proxy:4.0.0 in <3 seconds (no pip reinstall needed!)
cname = "cascade_v4_fast_patch"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
subprocess.run(["docker", "run", "-d", "--network", "none", "--name", cname, "cascade-sql-v4-proxy:4.0.0", "sleep", "120"], check=True)
try:
    subprocess.run(["docker", "cp", str(eng_p), f"{cname}:/app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py"], check=True)
    subprocess.run(["docker", "cp", str(srv_p), f"{cname}:/app/03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py"], check=True)
    subprocess.run([
        "docker", "commit",
        "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
        cname,
        "cascade-sql-v4-proxy:4.0.0",
    ], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("FAST_CONTAINER_PATCH_COMPLETE -> RUNNING 5-CONTAINER BENCHMARK...", flush=True)
p = subprocess.run([sys.executable, "-W", "ignore::ResourceWarning", "-u", str(s3_p)], cwd=str(ROOT))
sys.exit(p.returncode)