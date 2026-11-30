import ast
import hashlib
import json
import py_compile
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
MANUSCRIPT_DIR = ROOT / "05_results_and_paper" / "manuscript"
OUT_JSON = RAW_LOGS / "v5_r1_2_bom_repair_and_deep_inspect.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_bom_and_verify_all_py(root: Path) -> dict:
    py_files = sorted(
        p for p in root.rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )
    repaired = []
    for p in py_files:
        raw = p.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            before_sha = hashlib.sha256(raw).hexdigest()
            clean_bytes = raw[3:]
            p.write_bytes(clean_bytes)
            after_sha = sha256_file(p)
            repaired.append({
                "file": p.relative_to(root).as_posix(),
                "before_sha256": before_sha,
                "after_sha256": after_sha,
            })

    errors = []
    compiled_ok = 0
    for p in py_files:
        rel = p.relative_to(root).as_posix()
        try:
            src = p.read_text(encoding="utf-8")
            ast.parse(src, filename=rel)
            py_compile.compile(str(p), doraise=True)
            compiled_ok += 1
        except Exception as exc:
            errors.append({
                "file": rel,
                "error_type": type(exc).__name__,
                "msg": str(exc),
            })

    return {
        "total_py_files": len(py_files),
        "bom_repaired_count": len(repaired),
        "bom_repaired_files": repaired,
        "compiled_ok_count": compiled_ok,
        "remaining_syntax_errors_count": len(errors),
        "remaining_syntax_errors": errors,
    }


def inspect_main_tex_literals() -> list:
    main_tex = MANUSCRIPT_DIR / "main.tex"
    if not main_tex.exists():
        return []
    targets = {"0.0423", "0.0481", "0.1535", "0.3438", "0.7754", "0.7812", "0.7846", "0.7864"}
    hits = []
    for lineno, line in enumerate(main_tex.read_text(encoding="utf-8").splitlines(), start=1):
        found = [t for t in sorted(targets) if t in line]
        if found:
            hits.append({
                "line": lineno,
                "literals": found,
                "context": line.strip()[:220],
            })
    return hits


def check_local_binaries_and_packages() -> dict:
    docker_candidates = [
        shutil.which("docker"),
        r"C:\Program Files\Docker\Docker\Docker Desktop.exe",
        r"C:\Program Files\Docker\Docker\resources\bin\docker.exe",
    ]
    found_docker_paths = [str(p) for p in docker_candidates if p and Path(p).exists()]

    pkg_status = {}
    for mod_name in ["onnxruntime", "sqlglot", "fastapi", "uvicorn", "httpx", "scipy", "psutil", "sqlite3"]:
        try:
            __import__(mod_name)
            pkg_status[mod_name] = True
        except Exception:
            pkg_status[mod_name] = False

    return {
        "docker_paths_on_disk": found_docker_paths,
        "psql_which": shutil.which("psql"),
        "mysql_which": shutil.which("mysql"),
        "gcloud_which": shutil.which("gcloud"),
        "python_packages": pkg_status,
    }


def summarize_master_and_raw_logs() -> dict:
    raw_files = sorted(p.name for p in RAW_LOGS.glob("*.json"))
    master_path = RAW_LOGS / "v5_master_metrics.json"
    summary = {"raw_json_logs_present": raw_files}
    if not master_path.exists():
        return summary

    m = json.loads(master_path.read_text(encoding="utf-8"))
    summary["frozen_engine_v5_sha256_in_master"] = m.get("frozen_engine_v5_sha256")
    summary["host_unified_keys"] = list(m.get("host_unified_evaluation", {}).keys())
    summary["container_parity"] = m.get("same_hardware_container_parity", {})
    summary["phase2_whitebox_keys"] = list(m.get("phase2_whitebox_and_gate_audit", {}).keys())
    summary["phase2_whitebox_preview"] = {
        k: v for k, v in m.get("phase2_whitebox_and_gate_audit", {}).items()
        if not isinstance(v, list)
    }
    summary["auxiliary_keys"] = list(m.get("auxiliary_verified_benchmarks", {}).keys())
    return summary


def inspect_parity_server() -> dict:
    srv = ROOT / "03_cloud_testbed" / "v5_parity_bench" / "parity_server.py"
    if not srv.exists():
        return {"exists": False}
    txt = srv.read_text(encoding="utf-8")
    return {
        "exists": True,
        "lines": len(txt.splitlines()),
        "imports_cascade_sql_engine_v5": ("cascade_sql_engine_v5" in txt),
        "preview_head": "\n".join(txt.splitlines()[:35]),
    }


def main() -> None:
    repair_res = strip_bom_and_verify_all_py(ROOT)
    assert repair_res["remaining_syntax_errors_count"] == 0, f"Syntax errors remain: {repair_res['remaining_syntax_errors']}"

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "R1_2_BOM_REPAIRED_AND_INSPECTED",
        "py_syntax_and_bom_repair": repair_res,
        "main_tex_raw_4dec_contexts": inspect_main_tex_literals(),
        "binaries_and_packages": check_local_binaries_and_packages(),
        "parity_server_inspection": inspect_parity_server(),
        "master_metrics_and_logs": summarize_master_and_raw_logs(),
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()