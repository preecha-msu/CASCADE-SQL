"""
V11-T1 (v1.0.4-jisa): Read-Only Zero-Bias Forensic Audit of Manuscript/Supplementary
Split-Brain, C4 Ablation Hooks, SQL/JSON Benign FP Forensics, Concurrency Benchmarks,
and Local Docker DBMS Availability.
"""
import hashlib
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
LOGS = PAPER / "raw_logs"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_tex_metadata(tex_p: Path) -> dict:
    txt = tex_p.read_text(encoding="utf-8", errors="replace")
    lines = txt.splitlines()
    ver_hits, hash_hits, count_hits, conc_hits, dbms5_hits = [], [], [], [], []
    for i, ln in enumerate(lines, 1):
        clean = ln.split("%")[0]
        if re.search(r"v1\.0\.\d-jisa|v5\.0\.1|V9|V10", clean):
            ver_hits.append(f"L{i}: {clean.strip()[:115]}")
        if re.search(r"SSOTHash|2fc81f|5348ef|4e9ea1|ARTIFACT_SHA256", clean):
            hash_hits.append(f"L{i}: {clean.strip()[:115]}")
        if re.search(r"supplementary tables|main tables|main figures", clean, re.I):
            count_hits.append(f"L{i}: {clean.strip()[:120]}")
        if re.search(r"625\.7|787\.1|637\.7|2[,.]?824\.4|tabS1_synchronized|tab7_v5", clean):
            conc_hits.append(f"L{i}: {clean.strip()[:115]}")
        if re.search(r"five-DBMS|Five-DBMS|sql_mode|WAITFOR|tab_v6_groundtruth", clean, re.I):
            dbms5_hits.append(f"L{i}: {clean.strip()[:115]}")
    return {
        "lines": len(lines),
        "sha256_16": sha256_file(tex_p)[:16],
        "version_hits": ver_hits,
        "ssot_hash_hits": hash_hits,
        "table_fig_count_claims": count_hits,
        "concurrency_table_hits": conc_hits,
        "five_dbms_claim_hits": dbms5_hits,
    }


def main() -> None:
    main_scan = scan_tex_metadata(MANU / "main.tex")
    supp_scan = scan_tex_metadata(MANU / "supplementary.tex")

    v10_t2_scripts = sorted((ROOT / "04_evaluation").rglob("*t2*confirm*.py")) + sorted(
        (ROOT / "04_evaluation").rglob("*c4*.py")
    )
    t2_log_p = LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json"
    t2_log = json.loads(t2_log_p.read_text(encoding="utf-8"))
    conf_blk = t2_log.get("locked_independent_confirmation_400atk_1200ben", {})
    dev_blk = t2_log.get("development_set_evaluation_300atk_1000ben", {})

    pub_csvs = {
        p.name: {"rows": sum(1 for _ in p.open("rb")) - 1, "sha256_16": sha256_file(p)[:16]}
        for p in sorted(PUB.glob("*.csv"))
    }

    df_jdev = pd.read_csv(PUB / "v10_jsonb_5class_dev_200_pg17.csv")
    df_jconf = pd.read_csv(PUB / "v10_jsonb_5class_confirm_460_livedbms.csv")
    json_corpora = {
        "dev_200": {
            "|".join(map(str, gk)): int(gv)
            for gk, gv in df_jdev.groupby(["dialect", "pred_class", "label"]).size().to_dict().items()
        },
        "confirm_460": {
            "|".join(map(str, gk)): int(gv)
            for gk, gv in df_jconf.groupby(["dialect", "pred_class", "label"]).size().to_dict().items()
        },
    }

    supp_txt = (MANU / "supplementary.tex").read_text(encoding="utf-8", errors="replace")
    supp_inputs = re.findall(r"\\(?:input|InputVFiveTable)\{([^}]+)\}", supp_txt)
    tab_s1_p = PAPER / "tables_latex_v8" / "tabS1_synchronized_concurrency.tex"
    tab_v5_c_p = PAPER / "tables_latex_v5" / "tab7_v5_live_http_concurrency.tex"

    dk = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}} ({{.Size}})"],
        capture_output=True,
        text=True,
    )
    local_images = (
        [ln.strip() for ln in dk.stdout.splitlines() if ln.strip()]
        if dk.returncode == 0
        else ["DOCKER_OFFLINE"]
    )

    report = {
        "status": "V11_T1_FORENSIC_AUDIT_OK",
        "main_tex_scan": main_scan,
        "supp_tex_scan": supp_scan,
        "supp_input_files": supp_inputs,
        "v10_t2_scripts_found": [p.relative_to(ROOT).as_posix() for p in v10_t2_scripts],
        "t2_corpus_manifest": t2_log.get("corpus_sha256_manifest"),
        "t2_dev_keys": list(dev_blk.keys()),
        "t2_confirm_keys": list(conf_blk.keys()),
        "t2_confirm_detectors": conf_blk.get("detectors", conf_blk),
        "public_release_csvs": pub_csvs,
        "json_5class_corpora": json_corpora,
        "tabS1_v8_preview": tab_s1_p.read_text(encoding="utf-8").splitlines()[:20] if tab_s1_p.exists() else [],
        "tab7_v5_preview": tab_v5_c_p.read_text(encoding="utf-8").splitlines()[:20] if tab_v5_c_p.exists() else [],
        "local_docker_images": local_images,
    }
    out_p = LOGS / "v11_t1_forensic_splitbrain_and_code_audit.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
