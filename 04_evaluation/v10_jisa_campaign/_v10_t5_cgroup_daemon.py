import gc
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path("/workspace")
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(ROOT / "04_evaluation" / "v7_jisa_overhaul"))

from cascade_sql_engine_v5 import CascadeSQLEngineV5
import importlib.util

PROFILE_KIND = os.environ.get("CASCADE_PROFILE", "C1_Lite")
PORT = int(os.environ.get("CASCADE_PORT", "18080"))

t_boot0 = time.perf_counter()
if PROFILE_KIND == "C1_Lite":
    ENGINE = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
elif PROFILE_KIND == "C2_Semantic":
    spec_s45 = importlib.util.spec_from_file_location(
        "s45_mod", str(ROOT / "04_evaluation" / "v7_jisa_overhaul" / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py")
    )
    s45_mod = importlib.util.module_from_spec(spec_s45)
    spec_s45.loader.exec_module(s45_mod)
    DISTIL_V = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
    ENGINE = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
    ENGINE._score_stage2_multi_slice = lambda sq, d: DISTIL_V.score_text(sq)
else:
    raise ValueError(f"Unknown CASCADE_PROFILE: {PROFILE_KIND}")

# Warmup 3 inferences (including 1 gray-zone query forcing Stage-2 instantiation)
_ = ENGINE.inspect("SELECT id, name FROM users WHERE id = 42", dialect="postgresql")
_ = ENGINE.inspect("SELECT TOP 1 id FROM accounts WHERE JSON_VALUE(settings, '$.region') = 'us-east'", dialect="tsql")
_ = ENGINE.inspect("SELECT * FROM users WHERE username = 'admin' OR 1=1 --", dialect="postgresql")
BOOT_MS = round((time.perf_counter() - t_boot0) * 1000.0, 2)


def read_linux_mem_telemetry() -> dict:
    rss_kb, hwm_kb = 0, 0
    try:
        st = Path("/proc/self/status").read_text(encoding="utf-8", errors="replace")
        m_rss = re.search(r"^VmRSS:\s+(\d+)\s+kB", st, re.M)
        m_hwm = re.search(r"^VmHWM:\s+(\d+)\s+kB", st, re.M)
        if m_rss:
            rss_kb = int(m_rss.group(1))
        if m_hwm:
            hwm_kb = int(m_hwm.group(1))
    except Exception:
        pass

    cg_cur_b, cg_peak_b, cg_anon_b, oom_kill_cnt = None, None, None, 0
    for p_cur in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        if os.path.exists(p_cur):
            try:
                cg_cur_b = int(Path(p_cur).read_text().strip())
                break
            except Exception:
                pass
    for p_pk in ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"):
        if os.path.exists(p_pk):
            try:
                cg_peak_b = int(Path(p_pk).read_text().strip())
                break
            except Exception:
                pass
    if os.path.exists("/sys/fs/cgroup/memory.stat"):
        try:
            ms_txt = Path("/sys/fs/cgroup/memory.stat").read_text()
            ma = re.search(r"^anon\s+(\d+)", ms_txt, re.M)
            if ma:
                cg_anon_b = int(ma.group(1))
        except Exception:
            pass
    if os.path.exists("/sys/fs/cgroup/memory.events"):
        try:
            ev_txt = Path("/sys/fs/cgroup/memory.events").read_text()
            mk = re.search(r"^oom_kill\s+(\d+)", ev_txt, re.M)
            if mk:
                oom_kill_cnt = int(mk.group(1))
        except Exception:
            pass

    rss_mib = round(rss_kb / 1024.0, 2)
    hwm_mib = round(hwm_kb / 1024.0, 2)
    cg_cur_mib = round(cg_cur_b / (1024.0 * 1024.0), 2) if cg_cur_b is not None else rss_mib
    cg_peak_mib = round(cg_peak_b / (1024.0 * 1024.0), 2) if cg_peak_b is not None else max(hwm_mib, cg_cur_mib)
    cg_anon_mib = round(cg_anon_b / (1024.0 * 1024.0), 2) if cg_anon_b is not None else rss_mib
    return {
        "vm_rss_mib": rss_mib,
        "vm_hwm_mib": hwm_mib,
        "cgroup_current_mib": cg_cur_mib,
        "cgroup_peak_mib": cg_peak_mib,
        "cgroup_anon_mib": cg_anon_mib,
        "cgroup_oom_kill": oom_kill_cnt,
        "boot_ms": BOOT_MS,
    }


class WAFHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path.startswith("/health"):
            body = json.dumps({"ok": True, "profile": PROFILE_KIND, "mem": read_linux_mem_telemetry()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(ln).decode("utf-8", errors="replace")
        obj = json.loads(raw)
        q = str(obj.get("sql", ""))
        d = str(obj.get("dialect", "postgresql"))
        t0 = time.perf_counter()
        res = ENGINE.inspect(q, dialect=d)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = {"pred": int(res["pred"]), "route": str(res.get("route", "")), "in_container_ms": round(dt_ms, 4)}
        if obj.get("sample_mem", False):
            out["mem"] = read_linux_mem_telemetry()
        body = json.dumps(out).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    gc.collect()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), WAFHandler)
    srv.serve_forever()
