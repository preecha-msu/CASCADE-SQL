import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v5", f"Expected cascade-sql-q1-v5, got {ROOT}"

BASE_DIR = ROOT.parent
MANU = ROOT / "05_results_and_paper" / "manuscript"
TAB_DIR = ROOT / "05_results_and_paper" / "tables_latex_v5"
if not TAB_DIR.exists():
    TAB_DIR = ROOT / "05_results_and_paper" / "tables_latex_v4"
FIG_DIR = ROOT / "05_results_and_paper" / "figures_pdf_v5"
if not FIG_DIR.exists():
    FIG_DIR = ROOT / "05_results_and_paper" / "figures_pdf_v4"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS / "v5_phase1_forensic_audit.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k_max = min(b, c)
    # Sum probabilities in log-space or float with math.comb to prevent overflow
    tail = sum(math.comb(n, k) * (0.5 ** n) for k in range(k_max + 1))
    return min(1.0, 2.0 * tail)


def audit_tables_for_ci_and_mcnemar() -> dict:
    ci_violations = []
    mcnemar_checks = []
    version_tag_leaks = []

    pat_ci = re.compile(r"(\d+\.\d+)%?\s*\[(\d+\.\d+)\s*,\s*(\d+\.\d+)\]")
    pat_mc = re.compile(r"\(b\s*=\s*(\d+)\s*,\s*c\s*=\s*(\d+)\).*?p\s*([<=])\s*([0-9.eE\-\^\\times\{\}]+)")

    for tf in sorted(TAB_DIR.glob("*.tex")):
        txt = tf.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), start=1):
            for m in pat_ci.finditer(line):
                pt, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
                if not (lo - 1e-6 <= pt <= hi + 1e-6):
                    ci_violations.append({
                        "file": tf.name,
                        "line": lineno,
                        "point": pt,
                        "ci_low": lo,
                        "ci_high": hi,
                        "snippet": line.strip()[:120],
                    })
            for m in pat_mc.finditer(line):
                b_val, c_val = int(m.group(1)), int(m.group(2))
                reported_p = m.group(4)
                true_p = exact_mcnemar_p(b_val, c_val)
                mcnemar_checks.append({
                    "file": tf.name,
                    "line": lineno,
                    "b": b_val,
                    "c": c_val,
                    "reported_p_expr": f"{m.group(3)} {reported_p}",
                    "exact_binomial_two_sided_p": round(true_p, 8),
                })
            if re.search(r"\b(V3|V4|v34-main)\b", line):
                version_tag_leaks.append({"file": tf.name, "line": lineno})

    return {
        "ci_bounds_violations_count": len(ci_violations),
        "ci_bounds_violations": ci_violations,
        "mcnemar_entries_audited": mcnemar_checks,
        "internal_version_tag_lines_in_tables": len(version_tag_leaks),
    }


def audit_main_tex_structure() -> dict:
    main_tex = MANU / "main.tex"
    txt = main_tex.read_text(encoding="utf-8", errors="ignore")

    fig_blocks = re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", txt, flags=re.DOTALL)
    fig_summary = []
    for idx, blk in enumerate(fig_blocks, start=1):
        inc = re.findall(r"(?:\\IncludeV(?:Three|Four|Five)Fig\{[^}]*\}|\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", blk)
        cap_m = re.search(r"\\caption\{([^}]+(?:\{[^}]*\}[^}]*)*)\}", blk)
        lbl_m = re.findall(r"\\label\{([^}]+)\}", blk)
        fig_summary.append({
            "figure_order": idx,
            "included_file": inc[0] if inc else "NONE",
            "labels": lbl_m,
            "caption_preview": (cap_m.group(1)[:110].replace("\n", " ") if cap_m else "NONE"),
        })

    v_tags = re.findall(r"\b(?:V2|V3|V4|v34-main|reproduce_v3_all|reproduce_v4_all)\b", txt)
    eliminates_hits = len(re.findall(r"\beliminat\w*\b", txt, flags=re.IGNORECASE))

    return {
        "main_tex_lines": len(txt.splitlines()),
        "figure_blocks_count": len(fig_blocks),
        "figure_caption_alignment_map": fig_summary,
        "internal_version_tokens_in_main_tex": len(v_tags),
        "eliminate_word_occurrences": eliminates_hits,
    }


def check_environment_capabilities() -> dict:
    env_info = {"python": sys.version.split()[0]}
    try:
        import torch
        env_info["torch_cuda_available"] = bool(torch.cuda.is_available())
        env_info["gpu_name"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU_ONLY"
    except Exception as e:
        env_info["torch_error"] = str(e)

    for tool in ("pdflatex", "bibtex", "docker", "gcloud"):
        env_info[f"{tool}_installed"] = shutil.which(tool) is not None

    if env_info["docker_installed"]:
        p_dk = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], capture_output=True, text=True, timeout=15)
        env_info["docker_daemon_running"] = (p_dk.returncode == 0)
        env_info["docker_version"] = p_dk.stdout.strip() if p_dk.returncode == 0 else None

    if env_info["gcloud_installed"]:
        gcloud_bin = shutil.which("gcloud")
        p_gc = subprocess.run([gcloud_bin, "auth", "list", "--filter=status:ACTIVE", "--format=value(account)"], capture_output=True, text=True, timeout=15)
        p_pj = subprocess.run([gcloud_bin, "config", "get-value", "project"], capture_output=True, text=True, timeout=15)
        env_info["gcloud_active_account"] = p_gc.stdout.strip() if p_gc.returncode == 0 else ""
        env_info["gcloud_project"] = p_pj.stdout.strip() if p_pj.returncode == 0 else ""

    return env_info


def snapshot_prior_repos() -> dict:
    snaps = {}
    for ver, folder, zname in (
        ("V1", "cascade-sql-q1", "CASCADE-SQL_V1.zip"),
        ("V2", "cascade-sql-q1-v2", "CASCADE-SQL_V2.zip"),
        ("V3", "cascade-sql-q1-v3", "CASCADE-SQL_V3.zip"),
        ("V4", "cascade-sql-q1-v4", "CASCADE-SQL_V4.zip"),
    ):
        rp = BASE_DIR / folder
        if rp.exists():
            head = subprocess.check_output(["git", "-C", str(rp), "rev-parse", "HEAD"], text=True).strip()
            zp = rp / zname
            snaps[ver] = {
                "git_head": head,
                "zip_sha256_prefix": sha256_of(zp)[:16] if zp.exists() else "NO_ZIP",
            }
    return snaps


def main() -> None:
    cur_branch = subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip()
    report = {
        "status": "V5_PHASE1_FORENSIC_AUDIT_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "v5_workspace": str(ROOT),
        "v5_git_branch": cur_branch,
        "prior_versions_untouched_snapshot": snapshot_prior_repos(),
        "environment_capabilities": check_environment_capabilities(),
        "table_statistical_audit": audit_tables_for_ci_and_mcnemar(),
        "manuscript_structure_audit": audit_main_tex_structure(),
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    report["audit_log_sha256"] = sha256_of(OUT_JSON)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()