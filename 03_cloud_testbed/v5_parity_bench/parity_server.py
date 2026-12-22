import os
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
