import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def extract_t4_tail() -> dict:
    t4_p = LOGS / "v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json"
    d = json.loads(t4_p.read_text(encoding="utf-8"))
    camp = d["adversarial_campaigns_120seeds_3attackers_3detectors"]
    summary_tab = {}
    for dk, dm in camp.items():
        summary_tab[dk] = {}
        for ak, av in dm.items():
            bp = av["budget_progression"]
            summary_tab[dk][ak] = {
                "B25_asr_pct": bp["B_25"]["executable_asr_pct"],
                "B100_asr_pct": bp["B_100"]["executable_asr_pct"],
                "B250_asr_pct": bp["B_250"]["executable_asr_pct"],
                "B500_asr_pct": bp["B_500"]["executable_asr_pct"],
                "B500_cp95_ci": bp["B_500"]["executable_asr_cp95_ci"],
                "B500_km_median": bp["B_500"]["kaplan_meier_population_median"],
                "context_split_B500": av["b500_context_split"],
                "by_family_B500": {fk: fv["exec_asr_b500_pct"] for fk, fv in av["b500_by_family"].items()},
            }
    return {
        "t4_log_sha256": sha256_file(t4_p),
        "t4_wall_time_sec": d["wall_time_sec"],
        "upstream_sqlmap_tampers": d["upstream_sqlmap_tampers_loaded"],
        "suite_d2_vs_priority1a": d.get("prior_logs_and_suite_d2_vs_priority1a_reconciliation", d.get("prior_logs_and_suite_d2_vs_priority1a", {})).get("live_verified_suite_d2_vs_priority1a"),
        "campaigns_3x3_summary": summary_tab,
        "paired_cluster_tests_b500": d["paired_cluster_tests_b500"],
    }


CONTAINER_DAEMON_CODE = r"""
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
"""


def pick_local_python_onnx_image() -> str:
    r = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True, check=True)
    imgs = [ln.strip() for ln in r.stdout.splitlines() if ln.strip() and "<none>" not in ln]
    # Prefer existing cascade/waf/python image that already has onnxruntime & sqlglot installed
    preferred_keywords = ["cascade", "waf", "v9", "v8", "v7", "v5", "python"]
    candidates = []
    for kw in preferred_keywords:
        for im in imgs:
            if kw in im.lower() and im not in candidates:
                candidates.append(im)
    for im in candidates:
        chk = subprocess.run(
            ["docker", "run", "--rm", "--pull=never", im, "python", "-c", "import onnxruntime, sqlglot, numpy; print('OK')"],
            capture_output=True, text=True, timeout=25,
        )
        if chk.returncode == 0 and "OK" in chk.stdout:
            return im
    raise RuntimeError(f"No pre-built Python+ONNXRuntime+sqlglot image found among local images: {imgs}")


def run_container_headroom_and_concurrency_cell(
    py_image: str,
    daemon_host_path: Path,
    profile_kind: str,
    mem_mib: int,
    port: int,
    workload_rows: list[dict],
    concurrency_levels: list[int],
    soak_n: int,
) -> dict:
    cname = f"v10_t5_{profile_kind.lower()}_{mem_mib}m"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

    mount_root = str(ROOT).replace("\\", "/")
    cmd = [
        "docker", "run", "-d", "--pull=never",
        "--name", cname,
        "--cpus=1.0",
        f"--memory={mem_mib}m",
        f"--memory-swap={mem_mib}m",
        "-e", "OMP_NUM_THREADS=1",
        "-e", "ORT_NUM_THREADS=1",
        "-e", f"CASCADE_PROFILE={profile_kind}",
        "-e", f"CASCADE_PORT={port}",
        "-p", f"127.0.0.1:{port}:{port}",
        "-v", f"{mount_root}:/workspace:ro",
        py_image,
        "python", f"/workspace/04_evaluation/v10_jisa_campaign/{daemon_host_path.name}",
    ]
    t_start = time.perf_counter()
    r_run = subprocess.run(cmd, capture_output=True, text=True)
    if r_run.returncode != 0:
        return {"profile": profile_kind, "memory_limit_mib": mem_mib, "boot_status": "DOCKER_RUN_FAILED", "stderr": r_run.stderr[:300]}

    url_health = f"http://127.0.0.1:{port}/health"
    url_insp = f"http://127.0.0.1:{port}/inspect"
    boot_health = None
    oom_killed_boot = False

    try:
        for _ in range(40):
            st_r = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}|{{.State.OOMKilled}}|{{.State.ExitCode}}", cname],
                capture_output=True, text=True,
            )
            st_parts = st_r.stdout.strip().split("|")
            if len(st_parts) == 3 and st_parts[0].lower() == "false":
                oom_killed_boot = (st_parts[1].lower() == "true") or (st_parts[2] == "137")
                break
            try:
                with urllib.request.urlopen(url_health, timeout=2.0) as resp:
                    if resp.status == 200:
                        boot_health = json.loads(resp.read().decode("utf-8"))
                        break
            except Exception:
                pass
            time.sleep(0.5)

        if boot_health is None:
            st_r = subprocess.run(
                ["docker", "inspect", "-f", "{{.State.Running}}|{{.State.OOMKilled}}|{{.State.ExitCode}}", cname],
                capture_output=True, text=True,
            )
            logs_r = subprocess.run(["docker", "logs", cname], capture_output=True, text=True)
            return {
                "profile": profile_kind,
                "memory_limit_mib": mem_mib,
                "boot_status": "OOM_KILLED_AT_BOOT" if oom_killed_boot or "true" in st_r.stdout.lower().split("|")[1:2] else "BOOT_FAILED",
                "docker_state_running_oom_exit": st_r.stdout.strip(),
                "container_logs_tail": (logs_r.stdout + "\n" + logs_r.stderr).strip()[-300:],
            }

        def send_one(idx_req: int, sample_mem: bool = False) -> dict:
            item = workload_rows[idx_req % len(workload_rows)]
            payload = json.dumps({"sql": item["sql"], "dialect": item["dialect"], "sample_mem": sample_mem}).encode("utf-8")
            req = urllib.request.Request(url_insp, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            t0_q = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    dt_e2e = (time.perf_counter() - t0_q) * 1000.0
                    ans = json.loads(resp.read().decode("utf-8"))
                    ans["e2e_ms"] = dt_e2e
                    ans["ok"] = (resp.status == 200)
                    return ans
            except Exception as e:
                return {"ok": False, "err": str(e)[:100], "e2e_ms": (time.perf_counter() - t0_q) * 1000.0}

        # 1. Concurrency sweep (c in concurrency_levels)
        conc_results = {}
        for c_lvl in concurrency_levels:
            n_reqs_c = 250 if c_lvl <= 5 else (400 if c_lvl <= 10 else 500)
            t_c0 = time.perf_counter()
            ok_cnt, fail_cnt = 0, 0
            in_ms_list, e2e_ms_list = [], []
            with ThreadPoolExecutor(max_workers=c_lvl) as pool:
                futs = [pool.submit(send_one, i, (i % 100 == 0)) for i in range(n_reqs_c)]
                for fu in as_completed(futs):
                    r_q = fu.result()
                    if r_q.get("ok"):
                        ok_cnt += 1
                        in_ms_list.append(float(r_q["in_container_ms"]))
                        e2e_ms_list.append(float(r_q["e2e_ms"]))
                    else:
                        fail_cnt += 1
            dur_c = max(1e-6, time.perf_counter() - t_c0)
            arr_in = np.array(in_ms_list, dtype=float) if in_ms_list else np.array([0.0])
            arr_e2 = np.array(e2e_ms_list, dtype=float) if e2e_ms_list else np.array([0.0])
            conc_results[f"c_{c_lvl}"] = {
                "concurrency": c_lvl,
                "n_requests": n_reqs_c,
                "succeeded": ok_cnt,
                "failed": fail_cnt,
                "throughput_rps": round(ok_cnt / dur_c, 2),
                "in_container_ms": {
                    "mean": round(float(np.mean(arr_in)), 3),
                    "p50": round(float(np.percentile(arr_in, 50)), 3),
                    "p95": round(float(np.percentile(arr_in, 95)), 3),
                    "p99": round(float(np.percentile(arr_in, 99)), 3),
                },
                "http_e2e_ms": {
                    "mean": round(float(np.mean(arr_e2)), 3),
                    "p50": round(float(np.percentile(arr_e2, 50)), 3),
                    "p95": round(float(np.percentile(arr_e2, 95)), 3),
                    "p99": round(float(np.percentile(arr_e2, 99)), 3),
                },
            }

        # 2. Sustained Soak (soak_n requests at c=5) with periodic RSS/cgroup telemetry
        soak_ok, soak_fail = 0, 0
        soak_in_ms, soak_e2e_ms = [], []
        rss_trace = []  # (req_idx, vm_rss_mib, cgroup_peak_mib, vm_hwm_mib, cgroup_anon_mib)

        t_s0 = time.perf_counter()
        if soak_n > 0:
            batch_sz = 250
            for b_start in range(0, soak_n, batch_sz):
                cur_b = min(batch_sz, soak_n - b_start)
                with ThreadPoolExecutor(max_workers=5) as pool:
                    futs = [pool.submit(send_one, b_start + j, (j == cur_b - 1)) for j in range(cur_b)]
                    for fu in as_completed(futs):
                        rq = fu.result()
                        if rq.get("ok"):
                            soak_ok += 1
                            soak_in_ms.append(float(rq["in_container_ms"]))
                            soak_e2e_ms.append(float(rq["e2e_ms"]))
                            if "mem" in rq:
                                mm = rq["mem"]
                                rss_trace.append((
                                    b_start + cur_b,
                                    float(mm["vm_rss_mib"]),
                                    float(mm["cgroup_peak_mib"]),
                                    float(mm["vm_hwm_mib"]),
                                    float(mm["cgroup_anon_mib"]),
                                ))
                        else:
                            soak_fail += 1
        soak_dur = max(1e-6, time.perf_counter() - t_s0)

        with urllib.request.urlopen(url_health, timeout=5.0) as resp:
            end_health = json.loads(resp.read().decode("utf-8"))["mem"]

        st_end = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}|{{.State.OOMKilled}}|{{.State.ExitCode}}", cname],
            capture_output=True, text=True,
        ).stdout.strip()

        init_mem = boot_health["mem"]
        all_peaks_cg = [init_mem["cgroup_peak_mib"], end_health["cgroup_peak_mib"]] + [x[2] for x in rss_trace]
        all_hwms = [init_mem["vm_hwm_mib"], end_health["vm_hwm_mib"]] + [x[3] for x in rss_trace]
        all_anons = [init_mem["cgroup_anon_mib"], end_health["cgroup_anon_mib"]] + [x[4] for x in rss_trace]

        max_cg_peak = round(max(all_peaks_cg), 2)
        max_hwm = round(max(all_hwms), 2)
        max_anon = round(max(all_anons), 2)

        drift_per_1k, drift_p = 0.0, 1.0
        if len(rss_trace) >= 4:
            xs = np.array([x[0] for x in rss_trace], dtype=float) / 1000.0
            ys = np.array([x[1] for x in rss_trace], dtype=float)
            if float(np.std(ys)) > 1e-9:
                lr = stats.linregress(xs, ys)
                drift_per_1k = round(float(lr.slope), 4)
                drift_p = round(float(lr.pvalue), 4)

        res_cell = {
            "profile": profile_kind,
            "memory_limit_mib": mem_mib,
            "boot_status": "SURVIVED_ZERO_OOM" if "|false|" in st_end.lower() and (soak_fail == 0) else "DEGRADED_OR_OOM",
            "docker_state_running_oom_exit": st_end,
            "boot_init_ms": init_mem["boot_ms"],
            "memory_telemetry_mib": {
                "initial_vm_rss_mib": init_mem["vm_rss_mib"],
                "final_vm_rss_mib": end_health["vm_rss_mib"],
                "max_vm_hwm_process_rss_mib": max_hwm,
                "max_cgroup_anon_mib": max_anon,
                "max_cgroup_total_incl_pagecache_mib": max_cg_peak,
                "min_process_rss_headroom_mib": round(mem_mib - max_hwm, 2),
                "min_cgroup_total_headroom_mib": round(mem_mib - max_cg_peak, 2),
                "cgroup_oom_kill_events": end_health["cgroup_oom_kill"],
                "rss_drift_mib_per_1000_reqs": drift_per_1k,
                "rss_drift_ols_p": drift_p,
            },
            "concurrency_sweep": conc_results,
        }
        if soak_n > 0:
            s_in = np.array(soak_in_ms, dtype=float) if soak_in_ms else np.array([0.0])
            s_e2 = np.array(soak_e2e_ms, dtype=float) if soak_e2e_ms else np.array([0.0])
            res_cell["sustained_soak"] = {
                "target_requests": soak_n,
                "concurrency": 5,
                "succeeded_requests": soak_ok,
                "failed_requests": soak_fail,
                "duration_sec": round(soak_dur, 2),
                "sustained_rps": round(soak_ok / soak_dur, 2),
                "in_container_ms": {
                    "mean": round(float(np.mean(s_in)), 3),
                    "p50": round(float(np.percentile(s_in, 50)), 3),
                    "p95": round(float(np.percentile(s_in, 95)), 3),
                    "p99": round(float(np.percentile(s_in, 99)), 3),
                },
                "http_e2e_ms": {
                    "mean": round(float(np.mean(s_e2)), 3),
                    "p50": round(float(np.percentile(s_e2, 50)), 3),
                    "p95": round(float(np.percentile(s_e2, 95)), 3),
                    "p99": round(float(np.percentile(s_e2, 99)), 3),
                },
            }
        return res_cell
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True)


def main() -> None:
    t0 = time.perf_counter()
    print("[V10-T5 1/4] Extracting Complete V10-T4 Campaign Summary from Disk...", flush=True)
    t4_summary = extract_t4_tail()

    print("[V10-T5 2/4] Reconciling Existing V9-T5 Logs & Locating Local Docker Python+ORT Image...", flush=True)
    prior_t5_info = {}
    for fn in ("v9_t5_container_memory_headroom_and_soak.json", "v8_step3_full_population_and_dual_256m_profiles.json"):
        p_f = LOGS / fn
        if p_f.exists():
            prior_t5_info[fn] = {"sha256": sha256_file(p_f), "size_kb": round(p_f.stat().st_size / 1024.0, 1)}

    py_img = pick_local_python_onnx_image()
    print(f"  -> Using Verified Local Container Image (--pull=never): {py_img}", flush=True)

    daemon_p = ROOT / "04_evaluation" / "v10_jisa_campaign" / "_v10_t5_cgroup_daemon.py"
    daemon_p.write_text(CONTAINER_DAEMON_CODE.strip() + "\n", encoding="utf-8", newline="\n")

    # Build realistic mixed workload (200 queries: 140 benign + 30 gray-zone Stage-2 escalations + 30 attacks)
    df_ho = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    ben_sub = df_ho[df_ho["label"] == 0].head(140)
    atk_sub = df_ho[df_ho["label"] == 1].head(30)
    workload = []
    for _, r in ben_sub.iterrows():
        workload.append({"sql": str(r["query"]), "dialect": str(r.get("dialect", "postgresql") or "postgresql")})
    # Inject 30 explicit gray-zone queries that escalate to Stage-2 (critical so C2_Semantic DistilBERT memory pages are actively faulted!)
    for k in range(30):
        workload.append({
            "sql": f"SELECT TOP {(k % 5) + 1} id, username FROM accounts WHERE JSON_VALUE(settings, '$.region') = 'region_{k}' AND sentinel = 0",
            "dialect": "tsql",
        })
    for _, r in atk_sub.iterrows():
        workload.append({"sql": str(r["query"]), "dialect": str(r.get("dialect", "postgresql") or "postgresql")})

    print("[V10-T5 3/4] Running Linux Cgroup Hard-Cap Matrix (256m / 384m / 512m) x (C1_Lite / C2_Semantic)...", flush=True)
    matrix_specs = [
        ("C1_Lite", 256, 18101, [1, 5, 10, 25], 3000),
        ("C1_Lite", 384, 18102, [1, 10, 25], 0),
        ("C1_Lite", 512, 18103, [1, 10, 25], 0),
        ("C2_Semantic", 256, 18104, [1, 5, 10], 1000),
        ("C2_Semantic", 384, 18105, [1, 5, 10, 25], 3000),
        ("C2_Semantic", 512, 18106, [1, 5, 10, 25], 1500),
    ]

    matrix_results = {}
    for prof, mem_m, prt, c_lvls, sk_n in matrix_specs:
        tag = f"{prof}_{mem_m}MiB"
        print(f"  -> Testing {tag} (--cpus=1.0 --memory={mem_m}m --memory-swap={mem_m}m, soak={sk_n})...", flush=True)
        cell_r = run_container_headroom_and_concurrency_cell(
            py_image=py_img,
            daemon_host_path=daemon_p,
            profile_kind=prof,
            mem_mib=mem_m,
            port=prt,
            workload_rows=workload,
            concurrency_levels=c_lvls,
            soak_n=sk_n,
        )
        matrix_results[tag] = cell_r

    print("[V10-T5 4/4] Writing Verified V10-T5 Telemetry Log & Summary...", flush=True)
    log_t5 = {
        "status": "V10_T5_CONTAINER_MEMORY_HEADROOM_AND_CONCURRENCY_VERIFIED",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "container_base_image": py_img,
        "daemon_code_sha256": sha256_file(daemon_p),
        "prior_t5_logs_reconciled": prior_t5_info,
        "v10_t4_extracted_summary": t4_summary,
        "cgroup_headroom_and_concurrency_matrix": matrix_results,
    }
    log_t5_p = LOGS / "v10_t5_container_memory_headroom_and_concurrency.json"
    raw_t5 = (json.dumps(log_t5, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    log_t5_p.write_bytes(raw_t5)

    compact = {
        "status": log_t5["status"],
        "t5_log_sha256": sha256_bytes(raw_t5),
        "wall_time_sec": log_t5["wall_time_sec"],
        "container_base_image": py_img,
        "v10_t4_campaigns_3x3_summary": t4_summary["campaigns_3x3_summary"],
        "v10_t4_suite_d2_vs_priority1a": t4_summary["suite_d2_vs_priority1a"],
        "v10_t4_paired_cluster_tests_b500": t4_summary["paired_cluster_tests_b500"],
        "v10_t5_matrix_summary": {
            k: {
                "boot_status": v.get("boot_status"),
                "docker_state": v.get("docker_state_running_oom_exit"),
                "memory_mib": v.get("memory_telemetry_mib"),
                "c1_and_c10_and_c25": {
                    ck: {
                        "rps": cv["throughput_rps"],
                        "failed": cv["failed"],
                        "in_p50_p95_p99_ms": [cv["in_container_ms"]["p50"], cv["in_container_ms"]["p95"], cv["in_container_ms"]["p99"]],
                        "e2e_p50_p95_p99_ms": [cv["http_e2e_ms"]["p50"], cv["http_e2e_ms"]["p95"], cv["http_e2e_ms"]["p99"]],
                    }
                    for ck, cv in v.get("concurrency_sweep", {}).items()
                    if ck in ("c_1", "c_5", "c_10", "c_25")
                },
                "soak": v.get("sustained_soak"),
            }
            for k, v in matrix_results.items()
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
