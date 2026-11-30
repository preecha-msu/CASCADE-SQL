import ast
import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
MANUSCRIPT_DIR = ROOT / "05_results_and_paper" / "manuscript"
TABLES_DIR = ROOT / "05_results_and_paper" / "tables_latex_v5"
OUT_JSON = RAW_LOGS / "v5_r1_forensic_gap_audit.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_all_python_syntax(root: Path) -> dict:
    py_files = sorted(p for p in root.rglob("*.py") if ".venv" not in p.parts and "__pycache__" not in p.parts)
    syntax_errors = []
    valid_count = 0
    for p in py_files:
        rel = p.relative_to(root).as_posix()
        try:
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            valid_count += 1
        except Exception as exc:
            syntax_errors.append({
                "file": rel,
                "error_type": type(exc).__name__,
                "line": getattr(exc, "lineno", None),
                "msg": str(exc),
            })
    return {
        "total_py_files": len(py_files),
        "valid_syntax_files": valid_count,
        "syntax_error_count": len(syntax_errors),
        "syntax_errors": syntax_errors,
    }


def recursive_ci_sanity_scan(obj, prefix="") -> list:
    violations = []
    if isinstance(obj, dict):
        # Check standard point + ci structures
        for k_pt, k_ci in [
            ("point", "two_sided_95"),
            ("pct", "ci95_pct"),
            ("f1", "f1_95ci"),
            ("recall", "recall_95ci"),
            ("fpr", "fpr_95ci"),
            ("mean_ms", "mean_95ci_ms"),
        ]:
            if k_pt in obj and k_ci in obj and isinstance(obj[k_ci], list) and len(obj[k_ci]) == 2:
                pt = obj[k_pt]
                lo, hi = obj[k_ci][0], obj[k_ci][1]
                if all(isinstance(v, (int, float)) for v in (pt, lo, hi)):
                    if not (lo - 1e-6 <= pt <= hi + 1e-6):
                        violations.append({"path": prefix, "metric": k_pt, "point": pt, "ci": [lo, hi]})
        for k, v in obj.items():
            violations.extend(recursive_ci_sanity_scan(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            violations.extend(recursive_ci_sanity_scan(item, f"{prefix}[{idx}]"))
    return violations


def audit_manuscript_and_macros() -> dict:
    main_tex = MANUSCRIPT_DIR / "main.tex"
    supp_tex = MANUSCRIPT_DIR / "supplementary.tex"
    macros_tex = MANUSCRIPT_DIR / "metrics_v5_macros.tex"

    res = {"files_present": {}, "hardcoded_suspicious_floats_in_main": 0, "macro_count": 0, "table_files_count": 0}
    for name, p in [("main.tex", main_tex), ("supplementary.tex", supp_tex), ("metrics_v5_macros.tex", macros_tex)]:
        res["files_present"][name] = p.exists()
        if p.exists():
            res[f"{name}_sha256"] = sha256_file(p)

    if macros_tex.exists():
        m_txt = macros_tex.read_text(encoding="utf-8", errors="replace")
        res["macro_count"] = len(re.findall(r"\\newcommand\{\\[A-Za-z0-9]+\}", m_txt))

    if main_tex.exists():
        txt = main_tex.read_text(encoding="utf-8", errors="replace")
        # Count raw 4-decimal numbers outside macro definitions/widths to spot un-macroed metrics
        cleaned = re.sub(r"\\IncludeVFiveFig\[[^\]]*\]", "", txt)
        cleaned = re.sub(r"width=[0-9.]+\\[a-zA-Z]+", "", cleaned)
        raw_4dec = re.findall(r"\b0\.\d{4}\b", cleaned)
        res["raw_4decimal_literals_in_main_count"] = len(raw_4dec)
        res["raw_4decimal_samples"] = sorted(set(raw_4dec))[:15]

    if TABLES_DIR.exists():
        t_files = sorted(TABLES_DIR.glob("*.tex"))
        res["table_files_count"] = len(t_files)
        res["tables_sha256_short"] = {p.name: sha256_file(p)[:16] for p in t_files}

    return res


def check_runtime_environment() -> dict:
    env_info = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "docker_ready": False,
        "gpu_cuda_ready": False,
    }
    try:
        r = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=8)
        if r.returncode == 0 and r.stdout.strip():
            env_info["docker_ready"] = True
            env_info["docker_server_version"] = r.stdout.strip()
    except Exception as e:
        env_info["docker_error"] = str(e)

    try:
        import torch
        env_info["gpu_cuda_ready"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            env_info["gpu_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        env_info["torch_error"] = str(e)
    return env_info


def main() -> None:
    RAW_LOGS.mkdir(parents=True, exist_ok=True)
    master_json = RAW_LOGS / "v5_master_metrics.json"
    ci_violations = []
    master_summary = {"exists": master_json.exists()}

    if master_json.exists():
        master_data = json.loads(master_json.read_text(encoding="utf-8"))
        master_summary["sha256"] = sha256_file(master_json)
        master_summary["top_level_keys"] = list(master_data.keys())
        ci_violations = recursive_ci_sanity_scan(master_data)

    pdf_artifacts = {}
    for p in sorted(ROOT.glob("CASCADE-SQL_*V5*.pdf")) + sorted(ROOT.glob("CASCADE-SQL_*V5*.zip")):
        pdf_artifacts[p.name] = {
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    engine_v5 = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"
    parity_srv = ROOT / "03_cloud_testbed" / "v5_parity_bench" / "parity_server.py"

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Zero Estimation / 100% Real Execution / Read-Only Forensic Gap Audit",
        "environment": check_runtime_environment(),
        "python_syntax_audit": check_all_python_syntax(ROOT),
        "master_metrics_audit": master_summary,
        "ci_bounds_violations_count": len(ci_violations),
        "ci_bounds_violations": ci_violations[:20],
        "engine_and_container_hashes": {
            "cascade_sql_engine_v5_exists": engine_v5.exists(),
            "cascade_sql_engine_v5_sha256": sha256_file(engine_v5) if engine_v5.exists() else None,
            "parity_server_exists": parity_srv.exists(),
            "parity_server_sha256": sha256_file(parity_srv) if parity_srv.exists() else None,
        },
        "manuscript_and_tables_audit": audit_manuscript_and_macros(),
        "existing_v5_release_artifacts": pdf_artifacts,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()