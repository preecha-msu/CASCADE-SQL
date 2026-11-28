import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
v1_head = sys.argv[1]

# 1. ลบเฉพาะไฟล์สำเนา PDF ของ V1 ที่ติดมาในโฟลเดอร์ V2 เพื่อให้ V2 สะอาด 100%
for pdf_v1 in ROOT.glob("*__V1_.pdf"):
    pdf_v1.unlink()

# 2. อัปเดต .gitignore ใน V2 ให้รองรับ CASCADE-SQL_V2.zip
gi_path = ROOT / ".gitignore"
if gi_path.exists():
    gi_txt = gi_path.read_text(encoding="utf-8")
    if "CASCADE-SQL_V2.zip" not in gi_txt:
        gi_txt = gi_txt.replace("CASCADE-SQL_V1.zip", "CASCADE-SQL_V1.zip\nCASCADE-SQL_V2.zip")
        gi_path.write_text(gi_txt, encoding="utf-8", newline="\n")

# 3. สร้างไฟล์ทะเบียนเริ่มต้น cascade_sql_v2_manifest.json
manifest_v2 = {
    "version": "2.0.0-init",
    "release_tag": "CASCADE-SQL_V2",
    "branched_from_v1_commit": v1_head,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "workspace_root": str(ROOT),
    "git_branch": "v2-main",
    "isolation_policy": "Strict V2 Isolation — Zero Modification to V1 Files, main Branch, or v1.0.0 Tag",
    "v2_target_packages": {
        "full_archive": "CASCADE-SQL_V2.zip",
        "manuscript_archive": "05_results_and_paper/CASCADE-SQL_manuscript_V2.zip",
        "manifest": "05_results_and_paper/raw_logs/cascade_sql_v2_manifest.json"
    }
}
out_manifest = ROOT / "05_results_and_paper" / "raw_logs" / "cascade_sql_v2_manifest.json"
out_manifest.parent.mkdir(parents=True, exist_ok=True)
out_manifest.write_text(json.dumps(manifest_v2, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"status": "V2_MANIFEST_READY", "manifest_path": out_manifest.relative_to(ROOT).as_posix()}, indent=2))