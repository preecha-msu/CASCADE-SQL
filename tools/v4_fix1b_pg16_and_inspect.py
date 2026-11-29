import json
import py_compile
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
eng_p = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py"
txt = eng_p.read_text(encoding="utf-8")

# Normalize PostgreSQL JSONB ?|, ?&, ? existence operators to @> on temporary AST-parse string so sqlglot==25.29.0 never misparses '?' as placeholder
old_parse_line = 'stmts = [st for st in sqlglot.parse(sql_text, read=read_d) if st is not None]'
new_parse_block = '''parse_sql = sql_text
        if read_d == "postgres":
            parse_sql = re.sub(r"\\?\\||\\?&", "@>", parse_sql)
            parse_sql = re.sub(r"(?<=[A-Za-z0-9_\\)\\\"])\\s*\\?\\s*(?=['\\\"a-zA-Z0-9_])", " @> ", parse_sql)
        stmts = [st for st in sqlglot.parse(parse_sql, read=read_d) if st is not None]'''

if "parse_sql = sql_text" not in txt:
    assert old_parse_line in txt, "Target sqlglot.parse line not found"
    txt = txt.replace(old_parse_line, new_parse_block, 1)
    eng_p.write_text(txt, encoding="utf-8", newline="\n")
    py_compile.compile(str(eng_p), doraise=True)

# Update container layer & verify inside Linux container that all 4 PG16 queries return pred == 0
cname = "cascade_v4_pg_jsonb_qmark"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
subprocess.run(["docker", "run", "-d", "--network", "none", "--name", cname, "cascade-sql-v4-proxy:4.0.0", "sleep", "120"], check=True)
try:
    subprocess.run(["docker", "cp", str(eng_p), f"{cname}:/app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py"], check=True)
    subprocess.run([
        "docker", "exec", cname, "python", "-c",
        "import sys; sys.path.insert(0, '/app/02_models_colab/src/cascade_router'); "
        "from cascade_production_engine_v4 import CascadeSQLProductionEngineV4; "
        "e = CascadeSQLProductionEngineV4(lazy_stage2=False); "
        "q = \"SELECT id, attrs->>'role' FROM catalog_items WHERE attrs ?| array['featured', 'verified'];\"; "
        "r = e.inspect_single_query_timed(q, 'postgresql'); "
        "assert r['pred'] == 0, f'Failed inside container: {r}'"
    ], check=True)
    subprocess.run([
        "docker", "commit",
        "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
        cname,
        "cascade-sql-v4-proxy:4.0.0",
    ], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("[1/2] Re-running Step 2 & Step 3 Docker to lock 120/120 PostgreSQL 16 + 120/120 MySQL 8.0...", flush=True)
subprocess.run([sys.executable, "-W", "error", "-u", str(ROOT / "tools" / "v4_step2_verify_production_mitigations.py")], cwd=str(ROOT), check=True)
subprocess.run([sys.executable, "-W", "ignore::ResourceWarning", "-u", str(ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py")], cwd=str(ROOT), check=True)

print("[2/2] Inspecting macro & figure anchor structure in main.tex...", flush=True)
main_txt = (ROOT / "05_results_and_paper" / "manuscript" / "main.tex").read_text(encoding="utf-8")
fig_calls = re.findall(r"\\IncludeVFourFig\{[^}]*\}\{([^}]+)\}", main_txt)
macros_used = sorted(set(re.findall(r"\\VFour[A-Za-z0-9]+", main_txt)))
raw_logs = sorted(p.name for p in (ROOT / "05_results_and_paper" / "raw_logs").glob("*.json"))

print(json.dumps({
    "fig_calls_in_main_tex": fig_calls,
    "v4_macros_referenced_in_main_count": len(macros_used),
    "available_raw_logs": raw_logs,
}, indent=2))