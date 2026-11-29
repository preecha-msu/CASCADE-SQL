import json
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
eng_p = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py"
txt = eng_p.read_text(encoding="utf-8")

txt = txt.replace(
    r're.sub(r"(?<=[A-Za-z])\'\'(?=[A-Za-z]|\s+[A-Za-z])", "", s)',
    r're.sub(r"(?<=[A-Za-z])\'\'(?=[A-Za-z%_]|\s+[A-Za-z])", "", s)',
)
eng_p.write_text(txt, encoding="utf-8", newline="\n")
py_compile.compile(str(eng_p), doraise=True)

# Update container image layer in <3s
cname = "cascade_v4_wildcard_patch"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
subprocess.run(["docker", "run", "-d", "--network", "none", "--name", cname, "cascade-sql-v4-proxy:4.0.0", "sleep", "120"], check=True)
try:
    subprocess.run(["docker", "cp", str(eng_p), f"{cname}:/app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py"], check=True)
    subprocess.run([
        "docker", "commit",
        "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
        cname,
        "cascade-sql-v4-proxy:4.0.0",
    ], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("[1/2] Re-verifying Step 2 Mitigations with unified Engine V4 SHA-256...", flush=True)
subprocess.run([sys.executable, "-W", "error", "-u", str(ROOT / "tools" / "v4_step2_verify_production_mitigations.py")], cwd=str(ROOT), check=True)

print("[2/2] Re-running 5-Container Live PostgreSQL 16 + MySQL 8.0 + Official CRS Benchmark...", flush=True)
subprocess.run([sys.executable, "-W", "ignore::ResourceWarning", "-u", str(ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py")], cwd=str(ROOT), check=True)