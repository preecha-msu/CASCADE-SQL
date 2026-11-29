import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v4", f"Expected cascade-sql-q1-v4, got {ROOT}"


def run_cmd(cmd: list[str], timeout: int = 20) -> dict:
    exe = shutil.which(cmd[0])
    if not exe:
        return {"installed": False, "ok": False, "stdout": "", "stderr": f"{cmd[0]} not found on PATH"}
    try:
        p = subprocess.run([exe] + cmd[1:], capture_output=True, text=True, errors="replace", timeout=timeout)
        return {
            "installed": True,
            "path": exe,
            "ok": p.returncode == 0,
            "returncode": p.returncode,
            "stdout": p.stdout.strip()[:600],
            "stderr": p.stderr.strip()[:400],
        }
    except Exception as e:
        return {"installed": True, "path": exe, "ok": False, "stdout": "", "stderr": str(e)}


# Check common Windows install paths if gcloud or docker isn't immediately in current PowerShell PATH
extra_paths = [
    r"C:\Program Files\Docker\Docker\resources\bin",
    os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin"),
    r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin",
    r"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin",
]
for ep in extra_paths:
    if os.path.isdir(ep) and ep not in os.environ.get("PATH", ""):
        os.environ["PATH"] = ep + os.pathsep + os.environ.get("PATH", "")

docker_ver = run_cmd(["docker", "--version"])
docker_info = run_cmd(["docker", "info", "--format", "{{json .ServerVersion}}"]) if docker_ver["installed"] else {"ok": False, "stderr": "docker not installed"}
compose_ver = run_cmd(["docker", "compose", "version"]) if docker_ver["installed"] else {"ok": False}

gcloud_ver = run_cmd(["gcloud", "--version"])
gcloud_acct = run_cmd(["gcloud", "auth", "list", "--format=json"]) if gcloud_ver["installed"] else {"ok": False}
gcloud_proj = run_cmd(["gcloud", "config", "get-value", "project"]) if gcloud_ver["installed"] else {"ok": False}

report = {
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "workspace": str(ROOT),
    "git_branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=str(ROOT), text=True).strip(),
    "docker": {
        "cli_installed": docker_ver["installed"],
        "cli_version": docker_ver.get("stdout", ""),
        "daemon_running": docker_info.get("ok", False),
        "server_version": docker_info.get("stdout", ""),
        "daemon_error_hint": docker_info.get("stderr", "") if not docker_info.get("ok") else "",
        "compose_ok": compose_ver.get("ok", False),
        "compose_version": compose_ver.get("stdout", ""),
    },
    "gcloud": {
        "cli_installed": gcloud_ver["installed"],
        "cli_path": gcloud_ver.get("path", ""),
        "version_summary": gcloud_ver.get("stdout", "").splitlines()[:2] if gcloud_ver.get("stdout") else [],
        "active_project": gcloud_proj.get("stdout", ""),
        "accounts_json": json.loads(gcloud_acct["stdout"]) if gcloud_acct.get("ok") and gcloud_acct.get("stdout") else [],
    },
}

out_p = ROOT / "05_results_and_paper" / "raw_logs" / "v4_step1_docker_cloud_readiness.json"
out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(report, indent=2))