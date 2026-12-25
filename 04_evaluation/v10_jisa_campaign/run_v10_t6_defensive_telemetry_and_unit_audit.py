import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def clopper_pearson_95(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def extract_t5_and_t4_tails() -> dict:
    t5_p = LOGS / "v10_t5_container_memory_headroom_and_concurrency.json"
    t5_d = json.loads(t5_p.read_text(encoding="utf-8"))

    t4_ext = t5_d.get("v10_t4_extracted_summary", {})
    p1a = (t4_ext.get("suite_d2_vs_priority1a") or {}).get("Priority1A_256B_WindowSeam_Comparison_N90", {})
    t4_tests = t4_ext.get("paired_cluster_tests_b500", {})

    mat = t5_d.get("cgroup_headroom_and_concurrency_matrix", {})
    t5_cells = {}
    for k, v in mat.items():
        t5_cells[k] = {
            "boot_status": v.get("boot_status"),
            "docker_state": v.get("docker_state_running_oom_exit"),
            "boot_init_ms": v.get("boot_init_ms"),
            "memory_telemetry_mib": v.get("memory_telemetry_mib"),
            "concurrency_summary": {
                ck: {
                    "rps": cv["throughput_rps"],
                    "failed": cv["failed"],
                    "in_p50_p95_p99_ms": [cv["in_container_ms"]["p50"], cv["in_container_ms"]["p95"], cv["in_container_ms"]["p99"]],
                    "e2e_p50_p95_p99_ms": [cv["http_e2e_ms"]["p50"], cv["http_e2e_ms"]["p95"], cv["http_e2e_ms"]["p99"]],
                }
                for ck, cv in v.get("concurrency_sweep", {}).items()
            },
            "sustained_soak": v.get("sustained_soak"),
        }
    return {
        "t5_log_sha256": sha256_file(t5_p),
        "t4_priority1a_256b_seam_N90": p1a,
        "t4_paired_cluster_tests_b500": t4_tests,
        "t5_cgroup_matrix_complete": t5_cells,
    }


def audit_existing_waf_campaign_logs() -> dict:
    """
    Read-only statistical audit of existing on-disk WAF evaluation logs (`v8_step4_5_*`, `v9_t6_*`, `v7_task5_*`),
    strictly separating Primary Statistical Unit (Independent Endpoint Archetypes) from Secondary Descriptive
    HTTP Request Telemetry (avoiding pseudo-replication of correlated scanner probes).
    """
    candidates = sorted(
        set(
            list(LOGS.glob("*step4_5*.json"))
            + list(LOGS.glob("*t6*.json"))
            + list(LOGS.glob("*task5*.json"))
            + list(LOGS.glob("*t5*.json"))
        )
    )
    inspected = {}
    for pf in candidates:
        try:
            obj = json.loads(pf.read_text(encoding="utf-8"))
        except Exception as e:
            inspected[pf.name] = {"error": str(e)}
            continue
        entry = {
            "sha256": sha256_file(pf),
            "size_kb": round(pf.stat().st_size / 1024.0, 2),
            "top_keys": list(obj.keys())[:25],
        }
        # Extract non-sensitive aggregate summary metrics if present
        for k_sub in (
            "status",
            "statistical_unit",
            "endpoint_level_summary",
            "primary_unit_endpoint_campaigns",
            "campaign_summary",
            "multiapp_sqlmap_summary",
            "sqlmap_cli_campaign",
            "regime_r1_cold_starts",
            "regime_r3_sustained_5000_soak_256m",
        ):
            if k_sub in obj:
                entry[k_sub] = obj[k_sub]
        inspected[pf.name] = entry
    return inspected


def main() -> None:
    t0 = time.perf_counter()
    print("[V10-T6-Audit 1/2] Extracting Complete V10-T5 Cgroup Telemetry & V10-T4 Statistical Tail...", flush=True)
    tails = extract_t5_and_t4_tails()

    print("[V10-T6-Audit 2/2] Auditing Existing On-Disk Multi-Endpoint & Cgroup Logs for Statistical Unit Separation...", flush=True)
    existing_logs = audit_existing_waf_campaign_logs()

    out_obj = {
        "status": "V10_T5_AND_T6_DEFENSIVE_TELEMETRY_AUDIT_COMPLETE",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "v10_t5_and_t4_complete_tails": tails,
        "existing_waf_and_cgroup_logs_inventory": existing_logs,
    }
    out_p = LOGS / "v10_t6_defensive_telemetry_and_unit_audit.json"
    raw_b = (json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_p.write_bytes(raw_b)

    compact = {
        "status": out_obj["status"],
        "audit_log_sha256": sha256_bytes(raw_b),
        "v10_t4_priority1a_256b_seam_N90": tails["t4_priority1a_256b_seam_N90"],
        "v10_t4_paired_cluster_tests_b500": tails["t4_paired_cluster_tests_b500"],
        "v10_t5_cgroup_matrix_complete": tails["t5_cgroup_matrix_complete"],
        "discovered_existing_logs": {k: {"sha256": v.get("sha256"), "top_keys": v.get("top_keys")} for k, v in existing_logs.items()},
        "existing_t6_or_step45_details": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("sha256", "size_kb", "top_keys")}
            for k, v in existing_logs.items()
            if ("t6" in k or "step4_5" in k or "task5" in k)
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
