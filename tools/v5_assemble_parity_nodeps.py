import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v5", f"Expected cascade-sql-q1-v5, got {ROOT}"
WHEEL_DIR = ROOT / ".docker_wheels"


def run_checked(cmd: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{p.stdout[-800:]}\nSTDERR:\n{p.stderr[-800:]}")
    return p


def has_local_image(tag: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0


# 1. Verify the two standalone binary wheels (`tokenizers` & `psutil`) already downloaded in `.docker_wheels`
tok_whls = sorted(WHEEL_DIR.glob("tokenizers-0.20.3-*manylinux*.whl"))
psu_whls = sorted(WHEEL_DIR.glob("psutil-6.1.0-*manylinux*.whl"))
assert tok_whls and psu_whls, "Missing tokenizers or psutil wheel in .docker_wheels!"

base_img = "cascade-sql-v4-proxy:4.0.0"
assert has_local_image(base_img), f"Expected local image {base_img} in Docker store!"

print("[1/2] Assembling `cascade-sql-v5-parity:5.0.0` offline using `--no-deps` (zero hf-xet dependency)...", flush=True)
cname = "v5_offline_parity_builder"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
run_checked(["docker", "run", "-d", "--network", "none", "--name", cname, base_img, "sleep", "600"])
try:
    run_checked([
        "docker", "exec", cname, "mkdir", "-p",
        "/tmp/wheels",
        "/app/02_models_colab/src/ast_gnn",
        "/app/02_models_colab/src/cascade_router",
        "/app/02_models_colab/exported_onnx",
        "/app/hf_tok_cache",
    ])
    for w in (tok_whls[0], psu_whls[0]):
        run_checked(["docker", "cp", str(w), f"{cname}:/tmp/wheels/{w.name}"])

    # Install ONLY the two standalone binary wheels with `--no-deps`!
    run_checked([
        "docker", "exec", cname,
        "pip", "install", "--no-cache-dir", "--no-index", "--no-deps",
        f"/tmp/wheels/{tok_whls[0].name}",
        f"/tmp/wheels/{psu_whls[0].name}",
    ])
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

    # Smoke test CASCADE-SQL + Rust Tokenizer + TinyBERT ONNX inside the Linux container
    run_checked([
        "docker", "exec", cname, "python", "-c",
        "import sys, psutil, onnxruntime as ort; "
        "sys.path.insert(0, '/app/02_models_colab/src/cascade_router'); "
        "from cascade_sql_engine_v5 import CascadeSQLEngineV5; "
        "e = CascadeSQLEngineV5(); assert e.inspect('SELECT 1;', 'postgresql')['pred'] == 0; "
        "from tokenizers import Tokenizer; t = Tokenizer.from_file('/app/hf_tok_cache/tokenizer.json'); "
        "assert len(t.encode('SELECT 1').ids) > 0; "
        "s = ort.InferenceSession('/app/02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx', providers=['CPUExecutionProvider']); "
        "print('SMOKE_TEST_OK')"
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

assert has_local_image("cascade-sql-v5-parity:5.0.0"), "Image commit failed!"
print("   -> [OK] Image `cascade-sql-v5-parity:5.0.0` assembled & smoke-tested 100% offline!", flush=True)

# 2. Patch Phase-4 script so it uses `cascade-sql-v5-parity:5.0.0` AND caches host_eval checkpoint
p4 = ROOT / "tools" / "v5_phase4_master_eval_and_container_parity.py"
txt = p4.read_text(encoding="utf-8")

if "Dockerfile.v5parity" in txt:
    import re
    txt = re.sub(
        r"    from transformers import AutoTokenizer.*?subprocess\.run\(\s*\[\"docker\", \"build\".*?\)",
        '    img_tag = "cascade-sql-v5-parity:5.0.0"\n    print(" -> Verified pre-assembled offline Linux parity image `cascade-sql-v5-parity:5.0.0`...", flush=True)\n    subprocess.run(["docker", "image", "inspect", img_tag], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)',
        txt,
        count=1,
        flags=re.DOTALL,
    )

txt = txt.replace('("distilbert_int8", "512m")', '("distilbert_int8", "256m")')
txt = txt.replace('"v4_step3_docker_multidb_crs.json"', '"v4_step3_docker_multidb_and_crs_audit.json"')
txt = txt.replace('"v4_step4_gcp_cloudrun_live_finops.json"', '"v4_step4_gcp_cloudrun_live_billing_audit.json"')

# Add host_eval checkpoint cache so Step [1/3] never needs to re-run if interrupted
old_call_host = '    print("[1/3] Running Unified Single-Pass Host Evaluation across Configurations, Ablations & SOTA Baselines...", flush=True)\n    host_eval = run_host_unified_evaluation(mod_v5, p3_mod)'
new_call_host = '''    host_ckpt = LOGS / "v5_phase4_host_eval_checkpoint.json"
    if host_ckpt.exists():
        print("[1/3] Loading cached Unified Host Evaluation checkpoint...", flush=True)
        host_eval = json.loads(host_ckpt.read_text(encoding="utf-8"))
    else:
        print("[1/3] Running Unified Single-Pass Host Evaluation across Configurations, Ablations & SOTA Baselines...", flush=True)
        host_eval = run_host_unified_evaluation(mod_v5, p3_mod)
        host_ckpt.write_text(json.dumps(host_eval, indent=2) + "\\n", encoding="utf-8", newline="\\n")'''

if old_call_host in txt:
    txt = txt.replace(old_call_host, new_call_host, 1)

p4.write_text(txt, encoding="utf-8", newline="\n")
py_compile.compile(str(p4), doraise=True)
print("[2/2] Phase-4 script patched & compiled cleanly!", flush=True)