import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEEL_DIR = ROOT / ".docker_wheels"
WHEEL_DIR.mkdir(parents=True, exist_ok=True)

PKGS = [
    "numpy==1.26.4",
    "onnxruntime==1.19.2",
    "sqlglot==25.29.0",
    "fastapi==0.115.5",
    "uvicorn==0.32.1",
    "pydantic==2.9.2",
    "psycopg2-binary==2.9.10",
    "pymysql==1.1.1",
    "cryptography==43.0.3",
]


def run_checked(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Cmd failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-800:]}\nSTDERR:\n{p.stderr[-800:]}")
    return p


print("[1/3] Downloading verified Linux cp311 wheels via Windows HTTPS into .docker_wheels...", flush=True)
run_checked([
    sys.executable, "-m", "pip", "download",
    "--dest", str(WHEEL_DIR),
    "--platform", "manylinux_2_28_x86_64",
    "--platform", "manylinux_2_17_x86_64",
    "--platform", "manylinux2014_x86_64",
    "--python-version", "311",
    "--implementation", "cp",
    "--abi", "cp311",
    "--only-binary=:all:",
    *PKGS,
])
whl_files = list(WHEEL_DIR.glob("*.whl"))
print(f"   -> Verified {len(whl_files)} Linux wheel files in .docker_wheels.", flush=True)
assert len(whl_files) >= 9, "Wheel cache incomplete!"

print("[2/3] Assembling production image cascade-sql-v4-proxy:4.0.0 100% offline from local python:3.11-slim...", flush=True)
cname = "cascade_v4_offline_builder"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

# Start local python:3.11-slim container without any network/registry lookup
run_checked(["docker", "run", "-d", "--network", "none", "--name", cname, "python:3.11-slim", "sleep", "600"])
try:
    run_checked(["docker", "exec", cname, "mkdir", "-p",
                 "/tmp/wheels",
                 "/app/02_models_colab/src/ast_gnn",
                 "/app/02_models_colab/src/cascade_router",
                 "/app/02_models_colab/exported_onnx",
                 "/app/03_cloud_testbed/cascade_sql_proxy/app"])

    run_checked(["docker", "cp", f"{WHEEL_DIR}/.", f"{cname}:/tmp/wheels/"])
    run_checked([
        "docker", "exec", cname,
        "pip", "install", "--no-cache-dir", "--no-index", "--find-links=/tmp/wheels", *PKGS,
    ])
    run_checked(["docker", "exec", cname, "rm", "-rf", "/tmp/wheels"])

    files_to_copy = [
        ("02_models_colab/src/ast_gnn/feature_extractor_stage2.py", "/app/02_models_colab/src/ast_gnn/feature_extractor_stage2.py"),
        ("02_models_colab/src/cascade_router/cascade_production_engine_v4.py", "/app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py"),
        ("02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx", "/app/02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx"),
        ("02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx", "/app/02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx"),
        ("02_models_colab/exported_onnx/router_thresholds.json", "/app/02_models_colab/exported_onnx/router_thresholds.json"),
        ("03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py", "/app/03_cloud_testbed/cascade_sql_proxy/app/cloudrun_server_v4.py"),
    ]
    for src_rel, dst_in_c in files_to_copy:
        run_checked(["docker", "cp", str(ROOT / src_rel), f"{cname}:{dst_in_c}"])

    # Quick internal smoke test of ONNX INT8 engine inside Linux container before committing
    run_checked([
        "docker", "exec", cname, "python", "-c",
        "import sys; sys.path.insert(0, '/app/02_models_colab/src/cascade_router'); "
        "from cascade_production_engine_v4 import CascadeSQLProductionEngineV4; "
        "e = CascadeSQLProductionEngineV4(); "
        "r = e.inspect_single_query_timed('SELECT 1;', 'postgresql'); "
        "assert r['pred'] == 0, r"
    ])

    commit_cmd = [
        "docker", "commit",
        "--change", "ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=8080 CASCADE_LAZY_STAGE2=1 CASCADE_TAU_LOW=0.02 CASCADE_TAU_HIGH=0.65 CASCADE_TAU_STAGE2=0.50 CASCADE_MICRO_GATE=1 CASCADE_FP_MITIGATIONS=1",
        "--change", "WORKDIR /app",
        "--change", "EXPOSE 8080",
        "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
        cname,
        "cascade-sql-v4-proxy:4.0.0",
    ]
    run_checked(commit_cmd)
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("   -> Image cascade-sql-v4-proxy:4.0.0 built & smoke-tested offline successfully!", flush=True)

# Update v4_step3_docker_multidb_and_crs_benchmark.py to use the pre-built image directly (skipping docker build registry check)
s3 = ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py"
txt = s3.read_text(encoding="utf-8")
txt = txt.replace('env["DOCKER_BUILDKIT"] = "0"', 'env["DOCKER_BUILDKIT"] = "1"')
txt = txt.replace('env["COMPOSE_DOCKER_CLI_BUILD"] = "0"', 'env["COMPOSE_DOCKER_CLI_BUILD"] = "1"')
txt = txt.replace(
    'run_cmd(["docker", "build", "-f", "Dockerfile.local", "-t", "cascade-sql-v4-proxy:4.0.0", "."], timeout=600)',
    'run_cmd(["docker", "image", "inspect", "cascade-sql-v4-proxy:4.0.0"], timeout=30)',
)
s3.write_text(txt, encoding="utf-8", newline="\n")
py_compile.compile(str(s3), doraise=True)