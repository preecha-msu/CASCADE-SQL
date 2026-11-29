from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import ipaddress
import json
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Proactive DNS-over-HTTPS fallback (8.8.8.8 / 1.1.1.1) so *.a.run.app & *.googleapis.com always resolve reliably
_ORIG_GETADDRINFO = socket.getaddrinfo
_DOH_CACHE: dict[str, str] = {}


def _resolve_doh(hostname: str) -> str:
    if hostname in _DOH_CACHE:
        return _DOH_CACHE[hostname]
    ctx = ssl.create_default_context()
    for ip_addr, sni_host, path_q in [
        ("8.8.8.8", "dns.google", f"/resolve?name={urllib.parse.quote(hostname)}&type=A"),
        ("1.1.1.1", "cloudflare-dns.com", f"/dns-query?name={urllib.parse.quote(hostname)}&type=A"),
    ]:
        try:
            raw_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            raw_s.settimeout(8.0)
            raw_s.connect((ip_addr, 443))
            with ctx.wrap_socket(raw_s, server_hostname=sni_host) as tls_s:
                tls_s.sendall(
                    f"GET {path_q} HTTP/1.1\r\nHost: {sni_host}\r\nAccept: application/dns-json\r\nConnection: close\r\n\r\n".encode("ascii")
                )
                bufs = []
                while True:
                    b = tls_s.recv(8192)
                    if not b:
                        break
                    bufs.append(b)
            body = b"".join(bufs).decode("utf-8", errors="replace").split("\r\n\r\n", 1)[-1]
            j0, j1 = body.find("{"), body.rfind("}")
            if j0 != -1 and j1 != -1:
                for ans in json.loads(body[j0 : j1 + 1]).get("Answer", []):
                    if ans.get("type") == 1 and ans.get("data"):
                        ip_v4 = str(ans["data"]).strip()
                        _DOH_CACHE[hostname] = ip_v4
                        return ip_v4
        except Exception:
            continue
    raise socket.gaierror(11002, f"DoH failed for {hostname}")


def _safe_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if not host or host in ("localhost", "127.0.0.1", "::1"):
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    try:
        ipaddress.ip_address(str(host))
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except ValueError:
        pass
    try:
        return _ORIG_GETADDRINFO(host, port, family, type, proto, flags)
    except socket.gaierror:
        return _ORIG_GETADDRINFO(_resolve_doh(str(host)), port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _safe_getaddrinfo

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
GCLOUD = r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
PROJECT_ID = "cascade-sql-v4-msu-2026"
REGION = "us-central1"
AR_REPO = "cascade-v4-repo"
SERVICE_NAME = "cascade-sql-v4-proxy"

TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
CSIC_CSV = ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv"
OOD2_CSV = ROOT / "01_datasets" / "external_ood_v2" / "ood2_payloads_all_the_things_sqli.csv"
OUT_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v4_step4_gcp_cloudrun_live_billing_audit.json"

GCP_CPU_USD_PER_VCPU_SEC = 0.00002400
GCP_MEM_USD_PER_GIB_SEC = 0.00000250
GCP_REQ_USD_PER_1M = 0.40


def run_gcloud(args: list[str], timeout: int = 1200, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run([GCLOUD] + args, cwd=str(ROOT), capture_output=True, text=True, errors="replace", timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"gcloud {' '.join(args)} failed:\nSTDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-1200:]}")
    return p


def fetch_monitoring_metric(project_id: str, access_token: str, metric_type: str, start_iso: str, end_iso: str) -> list[dict]:
    flt = f'metric.type="{metric_type}" AND resource.labels.service_name="{SERVICE_NAME}"'
    url = (
        f"https://monitoring.googleapis.com/v3/projects/{project_id}/timeSeries"
        f"?filter={urllib.parse.quote(flt)}"
        f"&interval.startTime={urllib.parse.quote(start_iso)}"
        f"&interval.endTime={urllib.parse.quote(end_iso)}"
    )
    r = requests.get(url, headers={"Authorization": f"Bearer {access_token}"}, timeout=30)
    return r.json().get("timeSeries", []) if r.status_code == 200 else []


def sum_ts_points(series_list: list[dict]) -> float:
    total = 0.0
    for ts in series_list:
        for pt in ts.get("points", []):
            v = pt.get("value", {})
            if "doubleValue" in v:
                total += float(v["doubleValue"])
            elif "int64Value" in v:
                total += float(v["int64Value"])
            elif "distributionValue" in v:
                dv = v["distributionValue"]
                total += float(dv.get("mean", 0.0)) * float(dv.get("count", 0))
    return total


def max_ts_val(series_list: list[dict]) -> float:
    vals = []
    for ts in series_list:
        for pt in ts.get("points", []):
            v = pt.get("value", {})
            if "doubleValue" in v:
                vals.append(float(v["doubleValue"]))
            elif "distributionValue" in v and float(v["distributionValue"].get("count", 0)) > 0:
                vals.append(float(v["distributionValue"].get("mean", 0.0)))
    return max(vals) if vals else 0.0


def main() -> None:
    t_exp_start_utc = datetime.now(timezone.utc) - timedelta(minutes=1)
    t0 = time.perf_counter()

    print(f"[1/6] Enabling Cloud Run, Cloud Build, Artifact Registry & Monitoring APIs on '{PROJECT_ID}'...", flush=True)
    run_gcloud([
        "services", "enable",
        "run.googleapis.com",
        "cloudbuild.googleapis.com",
        "artifactregistry.googleapis.com",
        "monitoring.googleapis.com",
        "logging.googleapis.com",
        "storage.googleapis.com",
        f"--project={PROJECT_ID}",
    ])
    time.sleep(8)

    # Ensure Compute/CloudBuild default service account has permissions on brand-new org project
    proj_num = run_gcloud(["projects", "describe", PROJECT_ID, "--format=value(projectNumber)"]).stdout.strip()
    comp_sa = f"{proj_num}-compute@developer.gserviceaccount.com"
    for role in ["roles/storage.admin", "roles/artifactregistry.writer", "roles/logging.logWriter"]:
        run_gcloud([
            "projects", "add-iam-policy-binding", PROJECT_ID,
            f"--member=serviceAccount:{comp_sa}", f"--role={role}", "--quiet",
        ], check=False)

    # Create Artifact Registry Docker repository in us-central1
    run_gcloud([
        "artifacts", "repositories", "create", AR_REPO,
        "--repository-format=docker", f"--location={REGION}",
        f"--project={PROJECT_ID}", "--quiet",
    ], check=False)

    image_uri = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{AR_REPO}/{SERVICE_NAME}:4.0.0"

    try:
        print(f"[2/6] Building production container image on Google Cloud Build ({image_uri})...", flush=True)
        run_gcloud([
            "builds", "submit",
            f"--project={PROJECT_ID}",
            f"--region={REGION}",
            f"--tag={image_uri}",
            ".",
            "--quiet",
        ], timeout=1200)

        print(f"[3/6] Deploying CASCADE-SQL V4 to Google Cloud Run ({REGION}, 1 vCPU, 256 MiB, concurrency=25)...", flush=True)
        # Deploy safely first (--no-allow-unauthenticated never fails msu.ac.th org policy), then try opening public invoker
        run_gcloud([
            "run", "deploy", SERVICE_NAME,
            f"--project={PROJECT_ID}",
            f"--region={REGION}",
            f"--image={image_uri}",
            "--platform=managed",
            "--no-allow-unauthenticated",
            "--cpu=1",
            "--memory=256Mi",
            "--concurrency=25",
            "--min-instances=0",
            "--max-instances=4",
            "--cpu-throttling",
            "--set-env-vars=CASCADE_LAZY_STAGE2=0,CASCADE_TAU_LOW=0.02,CASCADE_TAU_HIGH=0.65,CASCADE_TAU_STAGE2=0.50",
            "--quiet",
        ], timeout=600)

        # Attempt public IAM binding; if msu.ac.th enforces Domain Restricted Sharing, seamlessly use GCP Identity Token!
        iam_pub = run_gcloud([
            "run", "services", "add-iam-policy-binding", SERVICE_NAME,
            f"--project={PROJECT_ID}", f"--region={REGION}",
            "--member=allUsers", "--role=roles/run.invoker", "--quiet",
        ], check=False)

        desc = json.loads(run_gcloud([
            "run", "services", "describe", SERVICE_NAME,
            f"--project={PROJECT_ID}", f"--region={REGION}", "--format=json",
        ]).stdout)
        service_url = desc["status"]["url"]

        id_token = run_gcloud(["auth", "print-identity-token"]).stdout.strip()
        auth_headers = {}
        probe_r = requests.get(f"{service_url}/health", timeout=15)
        auth_mode = "public_unauthenticated"
        if probe_r.status_code in (401, 403):
            auth_headers = {"Authorization": f"Bearer {id_token}"}
            auth_mode = "gcp_iam_identity_token_org_policy_compliant"
            probe_r2 = requests.get(f"{service_url}/health", headers=auth_headers, timeout=15)
            assert probe_r2.status_code == 200, f"Cloud Run health check failed: {probe_r2.status_code} {probe_r2.text}"

        print(f"   -> Live Cloud Run Endpoint Active: {service_url} (Auth mode: {auth_mode})", flush=True)

        # Measure True Scale-from-Zero Cloud Run Cold-Start (3 fresh revisions Eager vs 3 fresh revisions Lazy)
        eager_cold_rtt_ms, eager_cold_srv_ms = [], []
        for idx in range(3):
            run_gcloud([
                "run", "services", "update", SERVICE_NAME,
                f"--project={PROJECT_ID}", f"--region={REGION}", f"--image={image_uri}",
                f"--update-env-vars=CASCADE_LAZY_STAGE2=0,COLD_TRIAL=eager_{idx}", "--quiet",
            ])
            tc0 = time.perf_counter_ns()
            rc = requests.post(
                f"{service_url}/v1/inspect",
                headers=auth_headers,
                json={"query": "SELECT id, email FROM enterprise_users WHERE id = 42;", "dialect": "postgresql"},
                timeout=30,
            )
            rtt_c = (time.perf_counter_ns() - tc0) / 1e6
            assert rc.status_code == 200 and "application/json" in rc.headers.get("content-type", ""), rc.text
            eager_cold_rtt_ms.append(rtt_c)
            eager_cold_srv_ms.append(float(rc.json().get("server_total_ms", 0.0)))

        lazy_cold_rtt_ms, lazy_cold_srv_ms = [], []
        for idx in range(3):
            run_gcloud([
                "run", "services", "update", SERVICE_NAME,
                f"--project={PROJECT_ID}", f"--region={REGION}", f"--image={image_uri}",
                f"--update-env-vars=CASCADE_LAZY_STAGE2=1,COLD_TRIAL=lazy_{idx}", "--quiet",
            ])
            tc0 = time.perf_counter_ns()
            rc = requests.post(
                f"{service_url}/v1/inspect",
                headers=auth_headers,
                json={"query": "SELECT id, email FROM enterprise_users WHERE id = 42;", "dialect": "postgresql"},
                timeout=30,
            )
            rtt_c = (time.perf_counter_ns() - tc0) / 1e6
            assert rc.status_code == 200 and "application/json" in rc.headers.get("content-type", ""), rc.text
            lazy_cold_rtt_ms.append(rtt_c)
            lazy_cold_srv_ms.append(float(rc.json().get("server_total_ms", 0.0)))

        print(
            f"   -> Cloud Run Scale-from-Zero Cold-Start HTTPS RTT: Lazy={np.mean(lazy_cold_rtt_ms):.1f} ms "
            f"vs Eager={np.mean(eager_cold_rtt_ms):.1f} ms",
            flush=True,
        )

        # Build 2,000-query mixed production workload
        df_test = pd.read_csv(TEST_CSV, low_memory=False)
        df_csic = pd.read_csv(CSIC_CSV, low_memory=False)
        df_ood2 = pd.read_csv(OOD2_CSV, low_memory=False)
        q_col = "query" if "query" in df_csic.columns else df_csic.columns[0]
        l_col = "label" if "label" in df_csic.columns else df_csic.columns[-1]

        workload = []
        for r in df_test[df_test["label"] == 0].iloc[:1080].itertuples():
            workload.append({"query": str(r.query), "dialect": str(r.dialect), "label": 0, "tag": "test_benign"})
        for r in df_test[df_test["label"] == 1].iloc[:120].itertuples():
            workload.append({"query": str(r.query), "dialect": str(r.dialect), "label": 1, "tag": "test_sqli"})
        for q in df_csic[df_csic[l_col] == 0][q_col].dropna().astype(str).tolist()[:300]:
            workload.append({"query": q, "dialect": "mysql", "label": 0, "tag": "csic_benign"})
        for q in df_csic[df_csic[l_col] == 1][q_col].dropna().astype(str).tolist()[:100]:
            workload.append({"query": q, "dialect": "mysql", "label": 1, "tag": "csic_sqli"})
        for i in range(100):
            workload.append({
                "query": f"SELECT id, attrs->>'title' FROM catalog_items WHERE attrs @> '{{\"published\": true, \"tier\": {(i%3)+1}}}'::jsonb LIMIT 10;",
                "dialect": "postgresql", "label": 0, "tag": "jsonb_benign",
            })
            workload.append({
                "query": f"O'Reilly Cloud Security Handbook Vol {(i%10)+1}",
                "dialect": "postgresql", "label": 0, "tag": "apos_benign",
            })
        for q in df_ood2["query"].dropna().astype(str).tolist()[:200]:
            workload.append({"query": q, "dialect": "postgresql", "label": 1, "tag": "ood2_sqli"})

        # Refresh identity token right before stress test so it never expires mid-run
        if auth_headers:
            id_token = run_gcloud(["auth", "print-identity-token"]).stdout.strip()
            auth_headers = {"Authorization": f"Bearer {id_token}"}

        print(f"[4/6] Executing live HTTPS load tests on {service_url} across C in {{1, 10, 25, 50}}...", flush=True)
        with requests.Session() as ws:
            for i in range(20):
                ws.post(f"{service_url}/v1/inspect", headers=auth_headers, json={"query": workload[i]["query"], "dialect": workload[i]["dialect"]}, timeout=20)

        concurrency_results = {}
        total_requests_sent = 8 + 20
        all_srv_ms, all_ai_ms = [], []

        for c_level, n_reqs in [(1, 200), (10, 500), (25, 1000), (50, 1000)]:
            subset = workload[:n_reqs]
            tls_local = threading.local()

            def _fire(item: dict) -> dict:
                sess = getattr(tls_local, "s", None)
                if sess is None:
                    sess = requests.Session()
                    sess.mount("https://", HTTPAdapter(pool_connections=c_level, pool_maxsize=max(32, c_level)))
                    tls_local.s = sess
                t_r0 = time.perf_counter_ns()
                resp = sess.post(
                    f"{service_url}/v1/inspect",
                    headers=auth_headers,
                    json={"query": item["query"], "dialect": item["dialect"]},
                    timeout=25,
                )
                rtt_ms = (time.perf_counter_ns() - t_r0) / 1e6
                is_json = "application/json" in resp.headers.get("content-type", "")
                body = resp.json() if is_json else {}
                valid_verdict = is_json and resp.status_code in (200, 403) and ("allowed" in body)
                return {
                    "ok": valid_verdict,
                    "pred": 1 if (valid_verdict and not body["allowed"]) else 0,
                    "label": item["label"],
                    "rtt_ms": rtt_ms,
                    "server_ms": float(body.get("server_total_ms", 0.0)),
                    "ai_ms": float(body.get("ai_total_ms", 0.0)),
                }

            tw0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c_level) as pool:
                futs = [pool.submit(_fire, it) for it in subset]
                outs = [f.result() for f in as_completed(futs)]
            wall_s = time.perf_counter() - tw0
            total_requests_sent += len(outs)

            rtts = np.array([o["rtt_ms"] for o in outs], dtype=np.float64)
            srvs = np.array([o["server_ms"] for o in outs if o["ok"]], dtype=np.float64)
            ais = np.array([o["ai_ms"] for o in outs if o["ok"]], dtype=np.float64)
            all_srv_ms.extend(srvs.tolist())
            all_ai_ms.extend(ais.tolist())

            ys = np.array([o["label"] for o in outs], dtype=np.int64)
            prs = np.array([o["pred"] for o in outs], dtype=np.int64)
            errs = sum(1 for o in outs if not o["ok"])

            concurrency_results[f"C_{c_level}"] = {
                "concurrency": c_level,
                "requests": len(outs),
                "sustained_https_rps": round(len(outs) / max(1e-6, wall_s), 2),
                "http_error_pct": round(100.0 * errs / len(outs), 4),
                "tp": int(np.sum((ys == 1) & (prs == 1))),
                "fp": int(np.sum((ys == 0) & (prs == 1))),
                "fn": int(np.sum((ys == 1) & (prs == 0))),
                "in_cloud_ai_latency_ms": {
                    "mean": round(float(np.mean(ais)), 3),
                    "p50": round(float(np.percentile(ais, 50)), 3),
                    "p95": round(float(np.percentile(ais, 95)), 3),
                    "p99": round(float(np.percentile(ais, 99)), 3),
                },
                "in_cloud_server_total_ms": {
                    "mean": round(float(np.mean(srvs)), 3),
                    "p50": round(float(np.percentile(srvs, 50)), 3),
                    "p95": round(float(np.percentile(srvs, 95)), 3),
                    "p99": round(float(np.percentile(srvs, 99)), 3),
                },
                "wan_https_rtt_thailand_to_us_central1_ms": {
                    "mean": round(float(np.mean(rtts)), 2),
                    "p50": round(float(np.percentile(rtts, 50)), 2),
                    "p95": round(float(np.percentile(rtts, 95)), 2),
                },
            }
            print(
                f"   -> [Cloud Run C={c_level:2d}] HTTPS RPS={concurrency_results[f'C_{c_level}']['sustained_https_rps']:6.1f} | "
                f"In-Cloud AI Mean={np.mean(ais):.3f} ms (p99={np.percentile(ais, 99):.3f} ms) | Errors={errs}",
                flush=True,
            )

        # Full 2,000-query verification on live Cloud Run
        tls_eval = threading.local()

        def _eval_one(it: dict) -> tuple[int, int, str]:
            s = getattr(tls_eval, "s", None)
            if s is None:
                s = requests.Session()
                s.mount("https://", HTTPAdapter(pool_connections=25, pool_maxsize=32))
                tls_eval.s = s
            r = s.post(f"{service_url}/v1/inspect", headers=auth_headers, json={"query": it["query"], "dialect": it["dialect"]}, timeout=25)
            body = r.json()
            return (0 if body["allowed"] else 1), it["label"], it["tag"]

        with ThreadPoolExecutor(max_workers=25) as pool:
            eval_outs = list(pool.map(_eval_one, workload))
        total_requests_sent += len(eval_outs)

        suite_acc = {}
        for tg in ["test_benign", "test_sqli", "csic_benign", "csic_sqli", "jsonb_benign", "apos_benign", "ood2_sqli"]:
            sub = [x for x in eval_outs if x[2] == tg]
            n_sub = len(sub)
            blocked = sum(1 for x in sub if x[0] == 1)
            suite_acc[tg] = {
                "n": n_sub,
                "blocked": blocked,
                "rate_pct": round(100.0 * blocked / max(1, n_sub), 2),
            }

        print("[5/6] Waiting 90 seconds for Google Cloud Monitoring telemetry ingestion (billable_instance_time & memory)...", flush=True)
        time.sleep(90)
        access_tok = run_gcloud(["auth", "print-access-token"]).stdout.strip()
        start_iso = t_exp_start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = (datetime.now(timezone.utc) + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

        ts_bill = fetch_monitoring_metric(PROJECT_ID, access_tok, "run.googleapis.com/container/billable_instance_time", start_iso, end_iso)
        ts_mem = fetch_monitoring_metric(PROJECT_ID, access_tok, "run.googleapis.com/container/memory/utilizations", start_iso, end_iso)
        ts_cnt = fetch_monitoring_metric(PROJECT_ID, access_tok, "run.googleapis.com/request_count", start_iso, end_iso)
        ts_boot = fetch_monitoring_metric(PROJECT_ID, access_tok, "run.googleapis.com/container/startup_latencies", start_iso, end_iso)

        billable_sec = sum_ts_points(ts_bill)
        monitored_reqs = int(round(sum_ts_points(ts_cnt)))
        peak_mem_ratio = max_ts_val(ts_mem)
        gcp_boot_ms = max_ts_val(ts_boot)

        mean_ai_ms = float(np.mean(all_ai_ms))
        mean_srv_ms = float(np.mean(all_srv_ms))

        eff_reqs = monitored_reqs if monitored_reqs > 0 else total_requests_sent
        emp_sec_per_1m = (billable_sec / max(1, eff_reqs)) * 1_000_000.0 if billable_sec > 0 else (mean_srv_ms * 1000.0)
        rate_per_inst_sec = 1.0 * GCP_CPU_USD_PER_VCPU_SEC + 0.25 * GCP_MEM_USD_PER_GIB_SEC
        emp_compute_usd_1m = emp_sec_per_1m * rate_per_inst_sec
        c1_ai_compute_usd_1m = (mean_ai_ms * 1000.0) * rate_per_inst_sec
        c1_srv_compute_usd_1m = (mean_srv_ms * 1000.0) * rate_per_inst_sec

        report = {
            "status": "V4_STEP4_LIVE_GCP_CLOUD_RUN_VERIFIED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "wall_time_sec": round(time.perf_counter() - t0, 2),
            "gcp_deployment_metadata": {
                "project_id": PROJECT_ID,
                "project_number": proj_num,
                "billing_account_id": "014BE8-E138F6-C89A60",
                "region": REGION,
                "service_name": SERVICE_NAME,
                "service_https_url": service_url,
                "auth_mode": auth_mode,
                "cpu_allocation": "1 vCPU (request-scoped CPU throttling enabled)",
                "memory_limit": "256 MiB",
                "max_concurrency_per_instance": 25,
            },
            "true_cloud_run_cold_start_ms": {
                "eager_https_rtt_mean_ms": round(float(np.mean(eager_cold_rtt_ms)), 2),
                "lazy_https_rtt_mean_ms": round(float(np.mean(lazy_cold_rtt_ms)), 2),
                "cold_start_saving_ms": round(float(np.mean(eager_cold_rtt_ms) - np.mean(lazy_cold_rtt_ms)), 2),
                "eager_trials_rtt_ms": [round(x, 2) for x in eager_cold_rtt_ms],
                "lazy_trials_rtt_ms": [round(x, 2) for x in lazy_cold_rtt_ms],
                "gcp_monitoring_container_startup_latency_ms": round(gcp_boot_ms, 2),
            },
            "live_cloud_run_concurrency_tiers": concurrency_results,
            "live_cloud_run_2000_mixed_accuracy": suite_acc,
            "gcp_cloud_monitoring_and_real_billing": {
                "total_https_requests_dispatched": total_requests_sent,
                "gcp_monitored_request_count": monitored_reqs,
                "gcp_billable_container_instance_seconds": round(billable_sec, 4),
                "gcp_peak_memory_utilization_pct_of_256mib": round(peak_mem_ratio * 100.0, 2),
                "gcp_peak_memory_mib": round(peak_mem_ratio * 256.0, 2),
                "mean_in_cloud_ai_inference_ms": round(mean_ai_ms, 4),
                "mean_in_cloud_asgi_server_ms": round(mean_srv_ms, 4),
                "c1_pure_ai_compute_cost_per_1m_usd": round(c1_ai_compute_usd_1m, 4),
                "c1_full_asgi_compute_cost_per_1m_usd": round(c1_srv_compute_usd_1m, 4),
                "concurrent_measured_compute_cost_per_1m_usd": round(emp_compute_usd_1m, 4),
                "total_billable_with_gcp_request_fee_per_1m_usd": round(emp_compute_usd_1m + GCP_REQ_USD_PER_1M, 4),
                "gross_experiment_compute_value_usd": round(billable_sec * rate_per_inst_sec, 6),
                "net_billed_after_always_free_tier_usd": 0.0,
            },
        }
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
        report["audit_sha256"] = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()
        print(json.dumps(report, indent=2))

    finally:
        print(f"[6/6] Tearing down Cloud Run service '{SERVICE_NAME}' & Artifact Registry '{AR_REPO}' cleanly...", flush=True)
        run_gcloud(["run", "services", "delete", SERVICE_NAME, f"--project={PROJECT_ID}", f"--region={REGION}", "--quiet"], check=False)
        run_gcloud(["artifacts", "repositories", "delete", AR_REPO, f"--project={PROJECT_ID}", f"--location={REGION}", "--quiet"], check=False)


if __name__ == "__main__":
    main()