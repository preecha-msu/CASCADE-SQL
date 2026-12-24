import gc
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import onnxruntime as ort

MODE = sys.argv[1]
PROFILE = sys.argv[2]
STAGE2_LOCK_MODE = sys.argv[3] if len(sys.argv) > 3 else "bounded_sem1"
ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
from cascade_sql_engine_v5 import CascadeSQLEngineV5


def read_cgroup_and_proc_mem() -> dict:
    vm_rss_kib, vm_hwm_kib = 0.0, 0.0
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                vm_rss_kib = float(ln.split()[1])
            elif ln.startswith("VmHWM:"):
                vm_hwm_kib = float(ln.split()[1])
    except Exception:
        pass
    cg_cur_b, cg_peak_b, cg_max_b, oom_kills = 0.0, 0.0, 0.0, 0
    for p_cur in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if Path(p_cur).exists():
            try:
                cg_cur_b = float(Path(p_cur).read_text().strip())
                break
            except Exception:
                pass
    for p_pk in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        if Path(p_pk).exists():
            try:
                cg_peak_b = float(Path(p_pk).read_text().strip())
                break
            except Exception:
                pass
    for p_mx in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if Path(p_mx).exists():
            try:
                raw_mx = Path(p_mx).read_text().strip()
                if raw_mx.isdigit():
                    cg_max_b = float(raw_mx)
                    break
            except Exception:
                pass
    if Path("/sys/fs/cgroup/memory.events").exists():
        try:
            for ln in Path("/sys/fs/cgroup/memory.events").read_text().splitlines():
                if ln.startswith("oom_kill "):
                    oom_kills = int(ln.split()[1])
        except Exception:
            pass
    return {
        "vm_rss_mib": round(vm_rss_kib / 1024.0, 2),
        "vm_hwm_mib": round(vm_hwm_kib / 1024.0, 2),
        "cgroup_current_mib": round(cg_cur_b / (1024.0 * 1024.0), 2),
        "cgroup_peak_mib": round(max(cg_peak_b, cg_cur_b) / (1024.0 * 1024.0), 2),
        "cgroup_limit_mib": round(cg_max_b / (1024.0 * 1024.0), 2) if cg_max_b > 0 else None,
        "cgroup_oom_kill_events": oom_kills,
    }


class ArenaDisabledWordPieceVerifier:
    def __init__(self, onnx_path: Path, tok_path: Path, max_len: int = 128) -> None:
        tok_json = json.loads(tok_path.read_text(encoding="utf-8"))
        self.vocab = tok_json["model"]["vocab"]
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.max_len = max_len
        del tok_json
        gc.collect()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        so.enable_mem_reuse = True
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def encode_ids(self, text: str) -> list[int]:
        st = "".join(
            c for c in unicodedata.normalize("NFD", text.lower())
            if unicodedata.category(c) != "Mn" and ord(c) >= 32
        )
        btoks = re.findall(r"[a-z0-9_]+|[^\s]", st)
        wids, bud = [self.cls_id], self.max_len - 2
        for tk in btoks:
            if len(wids) - 1 >= bud:
                break
            if len(tk) > 80:
                wids.append(self.unk_id)
                continue
            pos, sids, bad = 0, [], False
            while pos < len(tk):
                end, cid = len(tk), None
                while pos < end:
                    sub = ("##" + tk[pos:end]) if pos > 0 else tk[pos:end]
                    if sub in self.vocab:
                        cid = self.vocab[sub]
                        break
                    end -= 1
                if cid is None:
                    bad = True
                    break
                sids.append(cid)
                pos = end
            if bad:
                wids.append(self.unk_id)
            else:
                wids.extend(sids[:bud - (len(wids) - 1)])
        wids.append(self.sep_id)
        return wids

    def score_text(self, text: str) -> float:
        rids = self.encode_ids(text)
        ids = np.array([rids], dtype=np.int64)
        mask = np.ones((1, len(rids)), dtype=np.int64)
        feed = {self.in_names[0]: ids}
        if "attention_mask" in self.in_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.in_names:
            feed["token_type_ids"] = np.zeros_like(ids)
        logits = self.sess.run(None, feed)[0][0]
        if len(logits) == 1:
            return float(1.0 / (1.0 + math.exp(-float(logits[0]))))
        e = np.exp(logits - np.max(logits))
        return float((e / np.sum(e))[1])


t_init0 = time.perf_counter()
if PROFILE == "lite":
    eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
else:
    ver = ArenaDisabledWordPieceVerifier(
        ROOT / "02_models_colab" / "exported_onnx" / "v3_pretrained_distilbert_6l_768d_int8.onnx",
        ROOT / "02_models_colab" / "exported_onnx" / "_hf_tok_cache" / "tokenizer.json",
        128,
    )
    eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
    if STAGE2_LOCK_MODE == "bounded_sem1":
        s2_lock = threading.Semaphore(1)
        def _b_s2(sq: str, d: str) -> float:
            with s2_lock:
                return ver.score_text(sq)
        eng._score_stage2_multi_slice = _b_s2
    else:
        eng._score_stage2_multi_slice = lambda sq, d: ver.score_text(sq)

_ = eng.inspect("SELECT id, name FROM products WHERE category = 'electronics'", dialect="postgresql")
_ = eng.inspect("SELECT id, name FROM products WHERE note = 'quarterly catalog summary'", dialect="postgresql")
_ = eng.inspect("SELECT id, name FROM products WHERE active = 1 ORDER BY id DESC LIMIT 10", dialect="postgresql")
cold_init_ms = round((time.perf_counter() - t_init0) * 1000.0, 2)

if MODE == "cold_probe":
    mem = read_cgroup_and_proc_mem()
    mem["cold_start_ms"] = cold_init_ms
    print(json.dumps(mem))
    sys.exit(0)


class InlineWAFHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path.startswith("/metrics"):
            m = read_cgroup_and_proc_mem()
            m["cold_start_ms"] = cold_init_ms
            b = json.dumps(m).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(ln).decode("utf-8", errors="replace") if ln > 0 else ""
        t0 = time.perf_counter_ns()
        res = eng.inspect(body, dialect="postgresql")
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        out_b = json.dumps({"pred": int(res["pred"]), "route": res["route"], "in_container_ms": round(dt_ms, 4)}).encode("utf-8")
        self.send_response(403 if int(res["pred"]) == 1 else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out_b)))
        self.end_headers()
        self.wfile.write(out_b)


ThreadingHTTPServer(("0.0.0.0", 8090), InlineWAFHandler).serve_forever()
