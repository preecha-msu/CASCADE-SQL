import ctypes
import html
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd

MODE = sys.argv[1]
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

def read_linux_peak_rss_mib() -> float:
    # Read VmHWM (Peak Resident Set Size of process inside Linux container) + cgroup memory.peak if available
    vm_hwm_kib = 0.0
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith("VmHWM:"):
                vm_hwm_kib = float(ln.split()[1])
                break
    except Exception:
        pass
    cg_peak_b = 0.0
    for cg_p in ["/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"]:
        p = Path(cg_p)
        if p.exists():
            try:
                cg_peak_b = float(p.read_text().strip())
                break
            except Exception:
                pass
    vm_mib = vm_hwm_kib / 1024.0
    cg_mib = cg_peak_b / (1024.0 * 1024.0)
    return round(max(vm_mib, cg_mib), 2)

def bounded_decode_4(s: str) -> str:
    cur = s
    for _ in range(4):
        nxt = html.unescape(urllib.parse.unquote_plus(cur))
        if nxt == cur:
            break
        cur = nxt
    return cur

df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
q_test = df_test["query"].fillna("").astype(str).tolist()
d_test = df_test["dialect"].fillna("postgresql").astype(str).tolist()

df_csic = pd.read_csv(ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv", low_memory=False)
q_col = next(c for c in ["payload", "query", "request", "url", "content"] if c in df_csic.columns)
q_csic = df_csic[q_col].fillna("").astype(str).tolist()

if MODE in ("libinjection_raw", "libinjection_decoded"):
    lib = ctypes.CDLL(str(ROOT / "04_evaluation" / "v7_jisa_overhaul" / "c_libinjection" / "libinjection.so"))
    lib.libinjection_sqli.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
    lib.libinjection_sqli.restype = ctypes.c_int
    fp_buf = ctypes.create_string_buffer(16)

    def _pred_one(s: str) -> int:
        txt = bounded_decode_4(s) if MODE == "libinjection_decoded" else s
        # Extract parameter values if query string a=1&b=2, plus check raw string (matching ModSecurity ARGS + REQUEST_URI)
        b_raw = txt.encode("utf-8", errors="ignore")
        if lib.libinjection_sqli(b_raw, len(b_raw), fp_buf) == 1:
            return 1
        if "=" in txt or "&" in txt:
            qs = txt.split("?", 1)[-1]
            for _, v in urllib.parse.parse_qsl(qs, keep_blank_values=True):
                bv = bounded_decode_4(v).encode("utf-8", errors="ignore")
                if bv and lib.libinjection_sqli(bv, len(bv), fp_buf) == 1:
                    return 1
        return 0

    # Warmup
    for x in q_test[:30]:
        _pred_one(x)
    lats = np.empty(len(q_test), dtype=float)
    preds_test = np.empty(len(q_test), dtype=int)
    for i, x in enumerate(q_test):
        t0 = time.perf_counter_ns()
        preds_test[i] = _pred_one(x)
        lats[i] = (time.perf_counter_ns() - t0) / 1e6
    preds_csic = [int(_pred_one(x)) for x in q_csic]

elif MODE in ("tinybert_4l_int8", "distilbert_6l_int8"):
    import unicodedata
    tok_json = json.loads((ROOT / "02_models_colab" / "exported_onnx" / "_hf_tok_cache" / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok_json["model"]["vocab"]
    do_lower = True
    if isinstance(tok_json.get("normalizer"), dict) and tok_json["normalizer"].get("lowercase") is False:
        do_lower = False
    cls_id, sep_id, unk_id = vocab.get("[CLS]", 101), vocab.get("[SEP]", 102), vocab.get("[UNK]", 100)

    def _wp_encode(text: str, max_len: int) -> list[int]:
        clean = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or unicodedata.category(ch) == "Cc":
                if ch in ("\t", "\n", "\r"):
                    clean.append(" ")
                continue
            clean.append(" " if unicodedata.category(ch).startswith("Z") else ch)
        st = "".join(clean)
        if do_lower:
            st = "".join(c for c in unicodedata.normalize("NFD", st.lower()) if unicodedata.category(c) != "Mn")
        btoks, buf = [], []
        for ch in st:
            if ch == " ":
                if buf:
                    btoks.append("".join(buf)); buf = []
            else:
                cp = ord(ch)
                if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126) or unicodedata.category(ch).startswith(("P", "S")):
                    if buf:
                        btoks.append("".join(buf)); buf = []
                    btoks.append(ch)
                else:
                    buf.append(ch)
        if buf:
            btoks.append("".join(buf))
        wids = [cls_id]
        bud = max_len - 2
        for tk in btoks:
            if len(wids) - 1 >= bud:
                break
            if len(tk) > 100:
                wids.append(unk_id); continue
            pos, sids, bad = 0, [], False
            while pos < len(tk):
                end, cid = len(tk), None
                while pos < end:
                    sub = ("##" + tk[pos:end]) if pos > 0 else tk[pos:end]
                    if sub in vocab:
                        cid = vocab[sub]; break
                    end -= 1
                if cid is None:
                    bad = True; break
                sids.append(cid); pos = end
            if bad:
                wids.append(unk_id)
            else:
                wids.extend(sids[:bud - (len(wids) - 1)])
        wids.append(sep_id)
        return wids

    onnx_name = (
        "v3_pretrained_tinybert_4l_312d_int8.onnx"
        if MODE == "tinybert_4l_int8"
        else "v3_pretrained_distilbert_6l_768d_int8.onnx"
    )
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ROOT / "02_models_colab" / "exported_onnx" / onnx_name), sess_options=so, providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()
    in_names = [inp.name for inp in in_meta]
    seq_dim = in_meta[0].shape[1] if len(in_meta[0].shape) > 1 else None
    fixed_len = int(seq_dim) if isinstance(seq_dim, int) and seq_dim > 0 else None
    max_cap = fixed_len if fixed_len is not None else 256

    def _pred_bert(s: str) -> int:
        raw_ids = _wp_encode(bounded_decode_4(s), max_cap)
        if not raw_ids:
            raw_ids = [101, 102]
        n_tok = len(raw_ids)
        if fixed_len is not None and n_tok < fixed_len:
            ids = np.zeros((1, fixed_len), dtype=np.int64)
            mask = np.zeros((1, fixed_len), dtype=np.int64)
            ids[0, :n_tok] = raw_ids
            mask[0, :n_tok] = 1
        else:
            ids = np.array([raw_ids], dtype=np.int64)
            mask = np.ones((1, n_tok), dtype=np.int64)
        feed = {in_names[0]: ids}
        if "attention_mask" in in_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = sess.run(None, feed)[0][0]
        if len(logits) == 1:
            prob = 1.0 / (1.0 + np.exp(-float(logits[0])))
        else:
            e = np.exp(logits - np.max(logits))
            prob = float((e / np.sum(e))[1])
        return 1 if prob >= 0.5 else 0

    for x in q_test[:15]:
        _pred_bert(x)
    lats = np.empty(len(q_test), dtype=float)
    preds_test = np.empty(len(q_test), dtype=int)
    for i, x in enumerate(q_test):
        t0 = time.perf_counter_ns()
        preds_test[i] = _pred_bert(x)
        lats[i] = (time.perf_counter_ns() - t0) / 1e6
    preds_csic = [int(_pred_bert(x)) for x in q_csic]

elif MODE in ("cascade_sql_s192", "always_on_stage2"):
    from cascade_sql_engine_v5 import CascadeSQLEngineV5
    # For always_on_stage2, force tau_low=-1.0, tau_high=2.0 so 100% route to Stage-2 AST Verifier!
    if MODE == "cascade_sql_s192":
        eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
    else:
        eng = CascadeSQLEngineV5(tau_low=-1.0, tau_high=2.0, max_decode_layers=4, lazy_stage2=False)

    for x, d in zip(q_test[:25], d_test[:25]):
        eng.inspect(x, dialect=d)
    lats = np.empty(len(q_test), dtype=float)
    preds_test = np.empty(len(q_test), dtype=int)
    for i, (x, d) in enumerate(zip(q_test, d_test)):
        t0 = time.perf_counter_ns()
        preds_test[i] = int(eng.inspect(x, dialect=d)["pred"])
        lats[i] = (time.perf_counter_ns() - t0) / 1e6
    preds_csic = [int(eng.inspect(x, dialect="mysql")["pred"]) for x in q_csic]
else:
    raise ValueError(f"Unknown mode {MODE}")

peak_mib = read_linux_peak_rss_mib()
out = {
    "mode": MODE,
    "container_peak_rss_mib": peak_mib,
    "latency_1vcpu_container_ms": {
        "mean": round(float(np.mean(lats)), 4),
        "p50": round(float(np.percentile(lats, 50)), 4),
        "p95": round(float(np.percentile(lats, 95)), 4),
        "p99": round(float(np.percentile(lats, 99)), 4),
    },
    "preds_test": preds_test.tolist(),
    "preds_csic": preds_csic,
}
Path(f"/workspace/04_evaluation/v7_jisa_overhaul/_out_{MODE}.json").write_text(json.dumps(out), encoding="utf-8")
print(json.dumps({"mode": MODE, "peak_mib": peak_mib, "mean_ms": out["latency_1vcpu_container_ms"]["mean"]}))
