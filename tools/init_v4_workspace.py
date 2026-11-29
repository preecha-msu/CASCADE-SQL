import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
v3_head = sys.argv[2]
v3_zip_sha = sys.argv[3]
branch_name = sys.argv[4]

gi_path = ROOT / ".gitignore"
gi_lines = gi_path.read_text(encoding="utf-8").splitlines() if gi_path.exists() else []
required_ignores = [
    "CASCADE-SQL_V1.zip",
    "CASCADE-SQL_V2.zip",
    "CASCADE-SQL_V3.zip",
    "CASCADE-SQL_V4.zip",
    "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_fp32.onnx",
    "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx",
    "02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_fp32.onnx",
]
for item in required_ignores:
    if item not in gi_lines:
        gi_lines.append(item)
gi_path.write_text("\n".join(gi_lines) + "\n", encoding="utf-8", newline="\n")

manifest_v4 = {
    "version": "4.0.0-init",
    "release_tag": "CASCADE-SQL_V4",
    "branched_from_v3_commit": v3_head,
    "branched_from_v3_zip_sha256": v3_zip_sha,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "workspace_root": str(ROOT),
    "git_branch": branch_name,
    "isolation_policy": "Strict V4 Isolation — Read-Only Clone from V3; Zero Touch on V3 (v3-main), V2 (v2-main), and V1 (main)",
    "v4_planned_scope": [
        "Production-hardened Docker container & docker-compose (PostgreSQL 16 + MySQL 8.0 + Coraza CRS parity)",
        "Live Google Cloud Run (us-central1, 1 vCPU, 256 MiB) deployment, cold-start, memory & real billing telemetry",
        "Integrated canonical decoder + lexical micro-gate + apostrophe/JSONB false-positive mitigations",
        "Full real-world HTTP benchmark & zero-conflict V4 manuscript update"
    ],
    "v4_target_packages": {
        "full_archive": "CASCADE-SQL_V4.zip",
        "manuscript_archive": "05_results_and_paper/CASCADE-SQL_manuscript_V4.zip",
        "manifest": "05_results_and_paper/raw_logs/cascade_sql_v4_manifest.json"
    }
}

out_manifest = ROOT / "05_results_and_paper" / "raw_logs" / "cascade_sql_v4_manifest.json"
out_manifest.parent.mkdir(parents=True, exist_ok=True)
out_manifest.write_text(json.dumps(manifest_v4, indent=2) + "\n", encoding="utf-8", newline="\n")