import hashlib
import importlib.util
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = ROOT.parent / "cascade-sql-q1-v2"
V1_ROOT = ROOT.parent / "cascade-sql-q1"
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

LOGS_DIR = ROOT / "05_results_and_paper" / "raw_logs"
MANU_DIR = ROOT / "05_results_and_paper" / "manuscript"
TAB_V3_DIR = ROOT / "05_results_and_paper" / "tables_latex_v3"
OUT_JSON = LOGS_DIR / "v3_step1_forensic_audit.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_cmd(cmd: list[str]) -> bool:
    exe = shutil.which(cmd[0])
    if not exe:
        return False
    try:
        r = subprocess.run([exe] + cmd[1:], capture_output=True, text=True, timeout=8)
        return r.returncode == 0
    except Exception:
        return False


def main() -> None:
    # 1. Verify V1 & V2 baseline integrity snapshot
    v2_head = subprocess.check_output(["git", "-C", str(V2_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v2_zip_sha = sha256_of(V2_ROOT / "CASCADE-SQL_V2.zip")
    v1_zip_sha = sha256_of(V1_ROOT / "CASCADE-SQL_V1.zip")

    # 2. Check Python packages, GPU, Docker, gcloud, sqlite3
    pkgs = {}
    for p in ("torch", "onnx", "onnxruntime", "transformers", "tokenizers", "psutil", "sqlglot", "scipy", "sklearn", "shap", "httpx", "fastapi", "uvicorn"):
        pkgs[p] = importlib.util.find_spec(p) is not None

    env_info = {
        "python_version": sys.version.split()[0],
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if torch.cuda.is_available() else 0,
        "sqlite3_version": sqlite3.sqlite_version,
        "docker_running": check_cmd(["docker", "info"]),
        "gcloud_installed": shutil.which("gcloud") is not None,
        "packages": pkgs,
    }

    # 3. Inspect actual D_max and guard parameters inside cascade_onnx_engine.py
    eng_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_onnx_engine.py"
    eng_txt = eng_path.read_text(encoding="utf-8") if eng_path.exists() else ""
    dmax_matches = re.findall(r"(?:max_paren_depth|D_max|MAX_DEPTH|paren_depth)[^\n]{0,60}", eng_txt)

    # 4. Inspect dataset provenance & class-by-source distribution (Shortcut Risk Check B)
    ds_dir = ROOT / "01_datasets" / "processed"
    source_stats = {}
    for split_name in ("train", "val", "test", "test_imbalanced_100_1", "test_adversarial_obfuscated"):
        fp = ds_dir / f"{split_name}.csv"
        if fp.exists():
            df = pd.read_csv(fp, low_memory=False)
            cols = list(df.columns)
            by_src = {}
            if "source" in df.columns and "label" in df.columns:
                grp = df.groupby(["source", "label"]).size().unstack(fill_value=0)
                for src_idx, row in grp.iterrows():
                    by_src[str(src_idx)] = {str(k): int(v) for k, v in row.items()}
            source_stats[split_name] = {
                "rows": int(len(df)),
                "columns": cols,
                "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if "label" in df.columns else {},
                "source_by_label": by_src,
            }

    # 5. Inspect existing raw logs & manuscript contradictions (Category A & G)
    main_tex = (MANU_DIR / "main.tex").read_text(encoding="utf-8")
    bib_txt = (MANU_DIR / "references.bib").read_text(encoding="utf-8")
    tab1_txt = (TAB_V3_DIR / "tab1_v3_related_work.tex").read_text(encoding="utf-8") if (TAB_V3_DIR / "tab1_v3_related_work.tex").exists() else ""

    contradiction_scan = {
        "main_has_glyphtounicode": "glyphtounicode" in main_tex,
        "main_has_fontenc_T1": "fontenc" in main_tex,
        "main_uses_algorithm_env": "\\begin{algorithm}" in main_tex,
        "tab1_has_sub_msms_typo": "Sub-msms" in tab1_txt or "Sub-msms" in main_tex,
        "bib_has_saito": "saito" in bib_txt.lower(),
        "bib_has_efron_bootstrap": "efron" in bib_txt.lower(),
        "bib_has_csic": "csic" in bib_txt.lower(),
        "dmax_32_mentions_in_main": len(re.findall(r"\b32\b", main_tex)),
        "dmax_64_mentions_in_main": len(re.findall(r"\b64\b", main_tex)),
        "raw_log_files_present": sorted([p.name for p in LOGS_DIR.glob("*.json")]),
        "checkpoints_present": sorted([p.name for p in (ROOT / "02_models_colab").rglob("*.pt")]) + sorted([p.name for p in (ROOT / "02_models_colab").rglob("*.onnx")]),
    }

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workspace": str(ROOT),
        "git_branch": subprocess.check_output(["git", "-C", str(ROOT), "branch", "--show-current"], text=True).strip(),
        "frozen_baselines": {
            "v2_head": v2_head,
            "v2_zip_sha256": v2_zip_sha,
            "v1_head": v1_head,
            "v1_zip_sha256": v1_zip_sha,
        },
        "environment": env_info,
        "engine_guard_lines": dmax_matches[:12],
        "dataset_source_distribution": source_stats,
        "manuscript_and_artifact_scan": contradiction_scan,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()