import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

v2_root = Path(sys.argv[1]).resolve()
v3_root = Path(sys.argv[2]).resolve()
v1_head = sys.argv[3]
v2_head = sys.argv[4]
v2_zip_sha = sys.argv[5]

skip_exact = {
    "CASCADE-SQL_V1.zip",
    "CASCADE-SQL_V2.zip",
    "CASCADE-SQL_Manuscript_V2.pdf",
    "CASCADE-SQL_Response_to_Reviewers_V2.pdf",
    "05_results_and_paper/CASCADE-SQL_manuscript.zip",
    "05_results_and_paper/CASCADE-SQL_manuscript_V2.zip",
    "05_results_and_paper/raw_logs/cascade_sql_v1_manifest.json",
    "05_results_and_paper/raw_logs/cascade_sql_v2_manifest.json",
    "05_results_and_paper/raw_logs/sha256_manifest_v2.json",
    "work_CAPQ-Pareto.txt",
    "CASCADE-SQL-work.txt",
}

synced_files = 0
for src in v2_root.rglob("*"):
    if not src.is_file():
        continue
    rel = src.relative_to(v2_root).as_posix()
    if rel.startswith(".git/") or "__pycache__" in rel or rel.endswith((".pyc", ".pyo", ".bak", "~")):
        continue
    if rel in skip_exact or src.name.endswith("__V1_.pdf") or src.name.startswith("Gemini_Generated_Image_"):
        continue
    dst = v3_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    # คัดลอกทับในฝั่ง V3 เสมอเพื่อให้ได้ไฟล์ working tree ล่าสุดจาก V2 ครบ 100% แม้ยังไม่ได้ commit ใน V2
    shutil.copy2(src, dst)
    synced_files += 1

# ลบอาร์ติแฟกต์แพ็กเกจชื่อ V1/V2 ที่อาจติดมาจาก Git commit ก่อนหน้าในฝั่ง V3 เท่านั้น
for stale_rel in skip_exact:
    stale_path = v3_root / stale_rel
    if stale_path.exists() and stale_path.is_file():
        stale_path.unlink()
for pdf_v1 in v3_root.glob("*__V1_.pdf"):
    pdf_v1.unlink()

# สร้างชุดตั้งต้น V3 จาก V2 (tables_latex_v3, figures_pdf_v3, metrics_v3_macros.tex, response_to_reviewers_v3.tex)
res_dir = v3_root / "05_results_and_paper"
tab_v2, tab_v3 = res_dir / "tables_latex_v2", res_dir / "tables_latex_v3"
fig_v2, fig_v3 = res_dir / "figures_pdf_v2", res_dir / "figures_pdf_v3"
manu = res_dir / "manuscript"

if tab_v2.exists():
    tab_v3.mkdir(parents=True, exist_ok=True)
    for fp in sorted(tab_v2.glob("*.tex")):
        v3_name = fp.name.replace("_v2_", "_v3_")
        shutil.copy2(fp, tab_v3 / v3_name)

if fig_v2.exists():
    fig_v3.mkdir(parents=True, exist_ok=True)
    for fp in sorted(fig_v2.glob("*.pdf")):
        v3_name = fp.name.replace("_v2_", "_v3_")
        shutil.copy2(fp, fig_v3 / v3_name)

macros_v2 = manu / "metrics_v2_macros.tex"
if macros_v2.exists():
    shutil.copy2(macros_v2, manu / "metrics_v3_macros.tex")

resp_v2 = manu / "response_to_reviewers_v2.tex"
if resp_v2.exists():
    shutil.copy2(resp_v2, manu / "response_to_reviewers_v3.tex")

# อัปเดต .gitignore ใน V3 ให้รองรับ CASCADE-SQL_V3.zip
gi_path = v3_root / ".gitignore"
if gi_path.exists():
    gi_txt = gi_path.read_text(encoding="utf-8")
    for zname in ("CASCADE-SQL_V1.zip", "CASCADE-SQL_V2.zip", "CASCADE-SQL_V3.zip"):
        if zname not in gi_txt:
            gi_txt = gi_txt.rstrip() + f"\n{zname}\n"
    gi_path.write_text(gi_txt, encoding="utf-8", newline="\n")

# สร้างทะเบียนเริ่มต้น cascade_sql_v3_manifest.json
manifest_v3 = {
    "version": "3.0.0-init",
    "release_tag": "CASCADE-SQL_V3",
    "branched_from_v2_commit": v2_head,
    "source_v2_zip_sha256": v2_zip_sha,
    "frozen_v1_commit": v1_head,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "workspace_root": str(v3_root),
    "git_branch": "v3-main",
    "isolation_policy": "Strict V3 Isolation — Seeded 100% from V2 with Zero Modification to V2 or V1 Files, Branches, or Tags",
    "v3_target_packages": {
        "manuscript_pdf": "CASCADE-SQL_Manuscript_V3.pdf",
        "response_pdf": "CASCADE-SQL_Response_to_Reviewers_V3.pdf",
        "full_archive": "CASCADE-SQL_V3.zip",
        "manuscript_archive": "05_results_and_paper/CASCADE-SQL_manuscript_V3.zip",
        "manifest": "05_results_and_paper/raw_logs/cascade_sql_v3_manifest.json",
        "sha256_manifest": "05_results_and_paper/raw_logs/sha256_manifest_v3.json",
    },
}
out_manifest = res_dir / "raw_logs" / "cascade_sql_v3_manifest.json"
out_manifest.parent.mkdir(parents=True, exist_ok=True)
out_manifest.write_text(json.dumps(manifest_v3, indent=2) + "\n", encoding="utf-8", newline="\n")

print(json.dumps({
    "status": "V3_SEEDED_FROM_V2",
    "synced_files_from_v2": synced_files,
    "v3_tables_ready": len(list(tab_v3.glob("*.tex"))) if tab_v3.exists() else 0,
    "v3_figures_ready": len(list(fig_v3.glob("*.pdf"))) if fig_v3.exists() else 0,
    "manifest": out_manifest.relative_to(v3_root).as_posix(),
}, indent=2))