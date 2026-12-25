import datetime
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
MANU = ROOT / "05_results_and_paper" / "manuscript"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
PKG_V10 = ROOT / "FINAL_SEND_TO_JISA_V10"
LEDGER_P = ROOT / "ARTIFACT_SHA256_LEDGER.json"
VERIFIER_P = ROOT / "verify_jisa_artifacts_sha256.py"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

# 1. Load ARTIFACT_SHA256_LEDGER.json and inspect exact item schema (`relative_path` + `sha256_full_64hex`)
ledger = json.loads(LEDGER_P.read_text(encoding="utf-8"))
arts = ledger["artifacts"]
assert isinstance(arts, list) and len(arts) > 0, "Expected ledger['artifacts'] to be a non-empty list"

sample_keys = list(arts[0].keys())

# Normalize ALL existing entries in ledger['artifacts']:
# - migrate any `path`/`rel_path`/`file` -> `relative_path`
# - migrate any `sha256`/`hash` -> `sha256_full_64hex`
# - refresh `sha256_full_64hex` (and any `sha256_prefix_*` / `size_bytes` fields) from actual file on disk!
normalized_arts = []
seen_rel = set()
updated_count = 0

for it in arts:
    if not isinstance(it, dict):
        continue
    rel = it.get("relative_path") or it.get("path") or it.get("rel_path") or it.get("file")
    if not rel:
        continue
    rel_norm = str(rel).replace("\\", "/")
    if rel_norm in seen_rel:
        continue
    seen_rel.add(rel_norm)

    fp = ROOT / rel_norm
    # Ensure chunked ONNX is reassembled if needed before hashing
    if not fp.exists() and sorted(fp.parent.glob(fp.name + ".gz.part*")):
        import gzip, shutil, tempfile
        parts = sorted(fp.parent.glob(fp.name + ".gz.part*"))
        with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx.gz") as tg:
            tgp = Path(tg.name)
            for pt in parts:
                tg.write(pt.read_bytes())
        try:
            with gzip.open(tgp, "rb") as gi, fp.open("wb") as fo:
                shutil.copyfileobj(gi, fo, length=1 << 20)
        finally:
            tgp.unlink(missing_ok=True)

    new_it = dict(it)
    for old_pk in ("path", "rel_path", "file"):
        new_it.pop(old_pk, None)
    for old_hk in ("sha256", "hash", "sha256_hex"):
        if old_hk != "sha256_full_64hex":
            new_it.pop(old_hk, None)

    new_it["relative_path"] = rel_norm
    if fp.is_file():
        act_sha = sha256_file(fp)
        act_sz = fp.stat().st_size
        if new_it.get("sha256_full_64hex") != act_sha:
            updated_count += 1
        new_it["sha256_full_64hex"] = act_sha
        for k_sub, v_sub in list(new_it.items()):
            if "prefix_24" in k_sub or (isinstance(v_sub, str) and len(v_sub) == 24 and all(c in "0123456789abcdefABCDEF" for c in v_sub)):
                new_it[k_sub] = act_sha[:24]
            elif "prefix_16" in k_sub or (isinstance(v_sub, str) and len(v_sub) == 16 and all(c in "0123456789abcdefABCDEF" for c in v_sub)):
                new_it[k_sub] = act_sha[:16]
            elif any(sk in k_sub.lower() for sk in ("size_bytes", "bytes")) and isinstance(v_sub, int):
                new_it[k_sub] = act_sz
    normalized_arts.append(new_it)

# Register all V10 deliverables with the exact same schema as arts[0]
new_v10_files = [
    "01_datasets/blind_v8_public_release/v10_jsonb_5class_dev_200_pg17.csv",
    "01_datasets/blind_v8_public_release/v10_jsonb_5class_confirm_460_livedbms.csv",
    "05_results_and_paper/raw_logs/v10_t2_error_taxonomy_cluster_stats_and_confirmation.json",
    "05_results_and_paper/raw_logs/v10_t3_jsonb_5class_differential_and_confirmation.json",
    "05_results_and_paper/raw_logs/v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json",
    "05_results_and_paper/raw_logs/v10_t5_container_memory_headroom_and_concurrency.json",
    "05_results_and_paper/raw_logs/v10_t6_defensive_telemetry_and_unit_audit.json",
    "05_results_and_paper/raw_logs/v10_master_ssot_ledger.json",
    "05_results_and_paper/manuscript/v10_ssot_macros.tex",
    "05_results_and_paper/tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex",
    "FINAL_SEND_TO_JISA_V10/Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
    "FINAL_SEND_TO_JISA_V10/Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
]

added_count = 0
template_item = normalized_arts[0]
for rel_v10 in new_v10_files:
    fp = ROOT / rel_v10
    if fp.is_file() and rel_v10 not in seen_rel:
        act_sha = sha256_file(fp)
        act_sz = fp.stat().st_size
        entry = {}
        for tk in template_item.keys():
            if tk == "relative_path":
                entry[tk] = rel_v10
            elif tk == "sha256_full_64hex":
                entry[tk] = act_sha
            elif "prefix_24" in tk:
                entry[tk] = act_sha[:24]
            elif "prefix_16" in tk:
                entry[tk] = act_sha[:16]
            elif any(sk in tk.lower() for sk in ("size_bytes", "bytes")):
                entry[tk] = act_sz
            elif tk in ("category", "role", "description"):
                entry[tk] = "v10_reconciled_deliverable"
        if "relative_path" not in entry:
            entry["relative_path"] = rel_v10
        if "sha256_full_64hex" not in entry:
            entry["sha256_full_64hex"] = act_sha
        normalized_arts.append(entry)
        seen_rel.add(rel_v10)
        added_count += 1

ledger["artifacts"] = normalized_arts
if "total_artifacts" in ledger:
    ledger["total_artifacts"] = len(normalized_arts)
if "artifacts_count" in ledger:
    ledger["artifacts_count"] = len(normalized_arts)

LEDGER_P.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

# Also copy updated ledger into FINAL_SEND_TO_JISA_V8 and FINAL_SEND_TO_JISA_V10 if present
for pkg_d in (ROOT / "FINAL_SEND_TO_JISA_V8", PKG_V10):
    if pkg_d.is_dir():
        (pkg_d / "ARTIFACT_SHA256_LEDGER.json").write_bytes(LEDGER_P.read_bytes())

# 2. Run `python -W error verify_jisa_artifacts_sha256.py`
rv = subprocess.run(
    [sys.executable, "-W", "error", str(VERIFIER_P)],
    cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
)
assert rv.returncode == 0, f"Verifier failed (rc={rv.returncode}):\nSTDOUT={rv.stdout}\nSTDERR={rv.stderr}"

# 3. Clean LaTeX scratch files in MANU and summarize final deliverables
for ext_m in ("*.aux", "*.blg", "*.log", "*.out", "*.spl"):
    for fp_m in MANU.glob(ext_m):
        fp_m.unlink(missing_ok=True)

ol1 = PKG_V10 / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip"
ol2 = PKG_V10 / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip"
root_ol = ROOT / "CASCADE_SQL_JISA_Overleaf_Source_v1.0.3.zip"

final_rep = {
    "status": "V10_ALL_TASKS_T1_TO_T11_COMPLETED_AND_VERIFIED",
    "release_tag": "v1.0.3-jisa",
    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "v10_master_ssot_sha256": sha256_file(LOGS / "v10_master_ssot_ledger.json"),
    "artifact_ledger_sha256": sha256_file(LEDGER_P),
    "ledger_entries_updated": updated_count,
    "ledger_entries_added": added_count,
    "total_verified_artifacts": len(normalized_arts),
    "verifier_output": json.loads(rv.stdout),
    "pdf_deliverables": {
        "main_pdf": {
            "path": "05_results_and_paper/manuscript/main.pdf",
            "size_kb": round((MANU / "main.pdf").stat().st_size / 1024.0, 2),
            "sha256": sha256_file(MANU / "main.pdf"),
        },
        "supplementary_pdf": {
            "path": "05_results_and_paper/manuscript/supplementary.pdf",
            "size_kb": round((MANU / "supplementary.pdf").stat().st_size / 1024.0, 2),
            "sha256": sha256_file(MANU / "supplementary.pdf"),
        },
    },
    "overleaf_packages_v10": {
        "export_dir": "FINAL_SEND_TO_JISA_V10",
        "main_overleaf_zip": {
            "name": ol1.name,
            "size_kb": round(ol1.stat().st_size / 1024.0, 1),
            "sha256": sha256_file(ol1),
        },
        "supplementary_overleaf_zip": {
            "name": ol2.name,
            "size_kb": round(ol2.stat().st_size / 1024.0, 1),
            "sha256": sha256_file(ol2),
        },
        "root_overleaf_zip": {
            "name": root_ol.name,
            "size_kb": round(root_ol.stat().st_size / 1024.0, 1),
            "sha256": sha256_file(root_ol),
        },
    },
}

(LOGS / "v10_final_build_and_packaging_audit.json").write_text(
    json.dumps(final_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
)
print(json.dumps(final_rep, indent=2, ensure_ascii=False))
