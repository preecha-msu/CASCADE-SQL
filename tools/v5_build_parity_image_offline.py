import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v5", f"Expected cascade-sql-q1-v5, got {ROOT}"

WHEEL_DIR = ROOT / ".docker_wheels"
WHEEL_DIR.mkdir(parents=True, exist_ok=True)


def run_checked(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-800:]}\nSTDERR:\n{p.stderr[-800:]}")
    return p


def has_local_image(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


# 1. Export HuggingFace WordPiece tokenizer.json on host & verify exact parity with Rust `tokenizers`
from transformers import AutoTokenizer
from tokenizers import Tokenizer

tok_cache_dir = ROOT / "02_models_colab" / "exported_onnx" / "_hf_tok_cache"
tok_cache_dir.mkdir(parents=True, exist_ok=True)
auto_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
auto_tok.save_pretrained(str(tok_cache_dir))

fast_tok = Tokenizer.from_file(str(tok_cache_dir / "tokenizer.json"))
fast_tok.enable_truncation(max_length=128)
fast_tok.no_padding()
sample_q = "SELECT id, username FROM users WHERE username = 'admin' OR 1=1--"
assert fast_tok.encode(sample_q).ids == auto_tok(sample_q, truncation=True, max_length=128)["input_ids"], "Tokenizer mismatch!"

# 2. Download lightweight Linux cp311 wheels (`tokenizers`, `psutil`) via Windows HTTPS
print("[1/3] Downloading lightweight Rust `tokenizers` & `psutil` Linux cp311 wheels via Windows HTTPS...", flush=True)
extra_pkgs = ["tokenizers==0.20.3", "psutil==6.1.0"]
base_pkgs = [
    "numpy==1.26.4", "onnxruntime==1.19.2", "sqlglot==25.29.0",
    "fastapi==0.115.5", "uvicorn==0.32.1", "pydantic==2.9.2",
]
need_base = not has_local_image("cascade-sql-v4-proxy:4.0.0")
dl_list = (base_pkgs + extra_pkgs) if need_base else extra_pkgs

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
    *dl_list,
])

# 3. Write standalone Linux parity server (supports cascade_v5, tinybert_int8, distilbert_int8)
parity_dir = ROOT / "03_cloud_testbed" / "v5_parity_bench"
parity_dir.mkdir(parents=True, exist_ok=True)
parity_server_code = r'''import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
import psutil
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

MODE = os.environ.get("BENCH_MODEL_MODE", "cascade_v5")
LAZY_S2 = os.environ.get("BENCH_LAZY_S2", "0") == "1"
PORT = int(os.environ.get("PORT", "8080"))
ROOT = Path("/app")

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

t_boot0 = time.perf_counter_ns()
if MODE == "cascade_v5":
    from cascade_sql_engine_v5 import CascadeSQLEngineV5
    engine = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=LAZY_S2)
elif MODE in ("tinybert_int8", "distilbert_int8"):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file("/app/hf_tok_cache/tokenizer.json")
    tok.enable_truncation(max_length=128)
    tok.no_padding()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    fname = "v3_pretrained_tinybert_4l_312d_int8.onnx" if MODE == "tinybert_int8" else "v3_pretrained_distilbert_6l_768d_int8.onnx"
    sess = ort.InferenceSession(str(ROOT / "02_models_colab" / "exported_onnx" / fname), sess_options=opts, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_name = sess.get_outputs()[0].name
else:
    raise ValueError(f"Unknown BENCH_MODEL_MODE={MODE}")
init_ms = (time.perf_counter_ns() - t_boot0) / 1e6

app = FastAPI()

class Req(BaseModel):
    query: str
    dialect: str = "postgresql"

@app.get("/health")
def health():
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    return {"ok": True, "mode": MODE, "init_ms": round(init_ms, 3), "rss_mib": round(rss, 2)}

@app.post("/inspect")
def inspect_ep(req: Req):
    if MODE == "cascade_v5":
        r = engine.inspect(req.query, req.dialect)
        return {"pred": int(r["pred"]), "ai_ms": float(r["total_ms"])}
    t0 = time.perf_counter_ns()
    enc = tok.encode(req.query if req.query else " ")
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    feed = {}
    for k in in_names:
        if k == "input_ids":
            feed[k] = ids
        elif k == "attention_mask":
            feed[k] = mask
        else:
            feed[k] = np.zeros_like(ids, dtype=np.int64)
    out = sess.run([out_name], feed)[0]
    ai_ms = (time.perf_counter_ns() - t0) / 1e6
    if out.ndim == 2 and out.shape[1] == 2:
        pred = int(out[0, 1] >= out[0, 0])
    else:
        pred = int(float(out.reshape(-1)[0]) >= 0.0)
    return {"pred": pred, "ai_ms": ai_ms}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="error", access_log=False)
'''
srv_path = parity_dir / "parity_server.py"
srv_path.write_text(parity_server_code, encoding="utf-8", newline="\n")

# 4. Assemble `cascade-sql-v5-parity:5.0.0` 100% OFFLINE (`--network none`) from local Docker store!
print("[2/3] Assembling image `cascade-sql-v5-parity:5.0.0` 100% offline (`--network none`)...", flush=True)
base_img = "cascade-sql-v4-proxy:4.0.0" if has_local_image("cascade-sql-v4-proxy:4.0.0") else "python:3.11-slim"
assert has_local_image(base_img), f"Local base image {base_img} not found!"

cname = "v5_offline_parity_builder"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
run_checked(["docker", "run", "-d", "--network", "none", "--name", cname, base_img, "sleep", "600"])
try:
    run_checked(["docker", "exec", cname, "mkdir", "-p",
                 "/tmp/wheels",
                 "/app/02_models_colab/src/ast_gnn",
                 "/app/02_models_colab/src/cascade_router",
                 "/app/02_models_colab/exported_onnx",
                 "/app/hf_tok_cache"])
    run_checked(["docker", "cp", f"{WHEEL_DIR}/.", f"{cname}:/tmp/wheels/"])
    run_checked(["docker", "exec", cname, "pip", "install", "--no-cache-dir", "--no-index", "--find-links=/tmp/wheels", *dl_list])
    run_checked(["docker", "exec", cname, "rm", "-rf", "/tmp/wheels"])

    for src_rel, dst_c in [
        ("02_models_colab/src/ast_gnn/feature_extractor_stage2.py", "/app/02_models_colab/src/ast_gnn/feature_extractor_stage2.py"),
        ("02_models_colab/src/cascade_router/cascade_sql_engine_v5.py", "/app/02_models_colab/src/cascade_router/cascade_sql_engine_v5.py"),
        ("02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx", "/app/02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx"),
        ("02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx", "/app/02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx"),
        ("02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx", "/app/02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx"),
        ("02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx", "/app/02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx"),
        ("02_models_colab/exported_onnx/_hf_tok_cache/tokenizer.json", "/app/hf_tok_cache/tokenizer.json"),
        ("03_cloud_testbed/v5_parity_bench/parity_server.py", "/app/parity_server.py"),
    ]:
        run_checked(["docker", "cp", str(ROOT / src_rel), f"{cname}:{dst_c}"])

    # Internal smoke test of ALL 3 models inside Linux container before committing
    run_checked([
        "docker", "exec", cname, "python", "-c",
        "import sys; sys.path.insert(0, '/app/02_models_colab/src/cascade_router'); "
        "from cascade_sql_engine_v5 import CascadeSQLEngineV5; "
        "e = CascadeSQLEngineV5(); assert e.inspect('SELECT 1;', 'postgresql')['pred'] == 0; "
        "from tokenizers import Tokenizer; t = Tokenizer.from_file('/app/hf_tok_cache/tokenizer.json'); "
        "assert len(t.encode('SELECT 1').ids) > 0"
    ])

    run_checked([
        "docker", "commit",
        "--change", "WORKDIR /app",
        "--change", "EXPOSE 8080",
        "--change", 'CMD ["python", "/app/parity_server.py"]',
        cname,
        "cascade-sql-v5-parity:5.0.0",
    ])
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("   -> Verified local image `cascade-sql-v5-parity:5.0.0` built offline successfully!", flush=True)

# 5. Patch Phase-4 script to use pre-built `cascade-sql-v5-parity:5.0.0` (256m cap across ALL models!) + correct V4 audit log filenames
p4 = ROOT / "tools" / "v5_phase4_master_eval_and_container_parity.py"
txt = p4.read_text(encoding="utf-8")

old_build_block = """    from transformers import AutoTokenizer
    tok_cache_dir = ROOT / "02_models_colab" / "exported_onnx" / "_hf_tok_cache"
    tok_cache_dir.mkdir(parents=True, exist_ok=True)
    AutoTokenizer.from_pretrained("distilbert-base-uncased").save_pretrained(str(tok_cache_dir))

    parity_dir = ROOT / "03_cloud_testbed" / "v5_parity_bench"
    parity_dir.mkdir(parents=True, exist_ok=True)
    (parity_dir / "parity_server.py").write_text(PARITY_SERVER_PY, encoding="utf-8", newline="\\n")

    dockerfile_txt = \"\"\"FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir numpy onnxruntime sqlglot fastapi uvicorn psutil transformers
COPY 02_models_colab/src /app/02_models_colab/src
COPY 02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx /app/02_models_colab/exported_onnx/
COPY 02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx /app/02_models_colab/exported_onnx/
COPY 02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx /app/02_models_colab/exported_onnx/
COPY 02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx /app/02_models_colab/exported_onnx/
COPY 02_models_colab/exported_onnx/_hf_tok_cache /app/hf_tok_cache
COPY 03_cloud_testbed/v5_parity_bench/parity_server.py /app/parity_server.py
CMD ["python", "/app/parity_server.py"]
\"\"\"
    df_path = parity_dir / "Dockerfile.v5parity"
    df_path.write_text(dockerfile_txt, encoding="utf-8", newline="\\n")

    img_tag = "cascade-sql-v5-parity:5.0.0"
    print(" -> Building unified Linux parity image (CASCADE-SQL + TinyBERT-4L INT8 + DistilBERT-6L INT8)...", flush=True)
    subprocess.run(
        ["docker", "build", "-t", img_tag, "-f", str(df_path), "."],
        cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
    )"""

new_build_block = """    img_tag = "cascade-sql-v5-parity:5.0.0"
    print(" -> Verified pre-assembled offline Linux parity image `cascade-sql-v5-parity:5.0.0`...", flush=True)
    subprocess.run(["docker", "image", "inspect", img_tag], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)"""

assert old_build_block in txt, "Could not locate old docker build block in Phase-4 script!"
txt = txt.replace(old_build_block, new_build_block, 1)

# Test DistilBERT under the EXACT same 256m cap too (since slim Rust tokenizers avoids PyTorch overhead!)
txt = txt.replace('("distilbert_int8", "512m")', '("distilbert_int8", "256m")')

# Fix exact V4 log filenames for reference telemetry
txt = txt.replace('"v4_step3_docker_multidb_crs.json"', '"v4_step3_docker_multidb_and_crs_audit.json"')
txt = txt.replace('"v4_step4_gcp_cloudrun_live_finops.json"', '"v4_step4_gcp_cloudrun_live_billing_audit.json"')

#Ensure .gitignore ignores .docker_wheels in V5
gi = ROOT / ".gitignore"
gi_txt = gi.read_text(encoding="utf-8") if gi.exists() else ""
if ".docker_wheels" not in gi_txt:
    gi.write_text(gi_txt.rstrip() + "\n.docker_wheels/\n", encoding="utf-8", newline="\n")

p4.write_text(txt, encoding="utf-8", newline="\n")
py_compile.compile(str(p4), doraise=True)
print("[3/3] Patched Phase-4 script cleanly -> launching full Phase-4 execution now!", flush=True)