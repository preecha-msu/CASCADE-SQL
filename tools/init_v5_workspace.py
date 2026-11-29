import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

V4_ROOT = Path(sys.argv[1]).resolve()
V5_ROOT = Path(sys.argv[2]).resolve()
V4_HEAD = sys.argv[3]
V4_ZIP_SHA = sys.argv[4]
BRANCH_NAME = sys.argv[5]

skip_old_release_packages = {
    "CASCADE-SQL_V1.zip",
    "CASCADE-SQL_V2.zip",
    "CASCADE-SQL_V3.zip",
    "CASCADE-SQL_V4.zip",
    "CASCADE-SQL_Manuscript_V1.pdf",
    "CASCADE-SQL_Manuscript_V2.pdf",
    "CASCADE-SQL_Manuscript_V3.pdf",
    "CASCADE-SQL_Manuscript_V4.pdf",
    "CASCADE-SQL_Response_to_Reviewers_V2.pdf",
    "CASCADE-SQL_Response_to_Reviewers_V3.pdf",
    "CASCADE-SQL_Response_to_Reviewers_V4.pdf",
    "05_results_and_paper/CASCADE-SQL_manuscript.zip",
    "05_results_and_paper/CASCADE-SQL_manuscript_V2.zip",
    "05_results_and_paper/CASCADE-SQL_manuscript_V3.zip",
    "05_results_and_paper/CASCADE-SQL_manuscript_V4.zip",
}

# 2.1 คัดลอกไฟล์ทั้งหมดจาก V4 ที่ไม่ได้อยู่ใน Git (เช่น datasets, checkpoints, ONNX, wheels)
copied_extra = 0
for src in V4_ROOT.rglob("*"):
    if not src.is_file():
        continue
    rel = src.relative_to(V4_ROOT).as_posix()
    if rel.startswith(".git/") or "__pycache__" in rel or rel.endswith((".pyc", ".pyo", ".bak", "~", ".tar")):
        continue
    if rel in skip_old_release_packages:
        continue
    dst = V5_ROOT / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_extra += 1

# ถอดเฉพาะไฟล์แพ็กเกจสำเร็จรูปชื่อรุ่นเก่าที่ติดมาจาก Git ในฝั่ง V5 ออก
for rel_old in skip_old_release_packages:
    p_old = V5_ROOT / rel_old
    if p_old.exists():
        p_old.unlink()

# 2.2 สร้างสำเนาตั้งต้น tables_latex_v5/ (ครบ 14 ไฟล์) และ figures_pdf_v5/ (ครบ 10 รูป) จากชุด V4
tab_v4 = V5_ROOT / "05_results_and_paper" / "tables_latex_v4"
tab_v5 = V5_ROOT / "05_results_and_paper" / "tables_latex_v5"
fig_v4 = V5_ROOT / "05_results_and_paper" / "figures_pdf_v4"
fig_v5 = V5_ROOT / "05_results_and_paper" / "figures_pdf_v5"
manu   = V5_ROOT / "05_results_and_paper" / "manuscript"

tab_v5.mkdir(parents=True, exist_ok=True)
fig_v5.mkdir(parents=True, exist_ok=True)

tab_count = 0
if tab_v4.exists():
    for tf in sorted(tab_v4.glob("*.tex")):
        new_name = re.sub(r"_v4(?=[_.\b])", "_v5", tf.name)
        shutil.copy2(tf, tab_v5 / new_name)
        tab_count += 1

fig_count = 0
if fig_v4.exists():
    for ff in sorted(fig_v4.glob("*.pdf")):
        new_name = re.sub(r"_v4(?=[_.\b])", "_v5", ff.name)
        shutil.copy2(ff, fig_v5 / new_name)
        fig_count += 1

if (manu / "metrics_v4_macros.tex").exists():
    shutil.copy2(manu / "metrics_v4_macros.tex", manu / "metrics_v5_macros.tex")

if (manu / "response_to_reviewers_v4.tex").exists():
    shutil.copy2(manu / "response_to_reviewers_v4.tex", manu / "response_to_reviewers_v5.tex")

if (V5_ROOT / "reproduce_v4_all.py").exists():
    shutil.copy2(V5_ROOT / "reproduce_v4_all.py", V5_ROOT / "reproduce_v5_all.py")

# 2.3 อัปเดต .gitignore สำหรับ V5 และป้องกันไฟล์ขนาดเกิน 45 MiB ติดเข้า Git Index
gi_path = V5_ROOT / ".gitignore"
gi_lines = gi_path.read_text(encoding="utf-8").splitlines() if gi_path.exists() else []
required_ignores = [
    "CASCADE-SQL_V1.zip",
    "CASCADE-SQL_V2.zip",
    "CASCADE-SQL_V3.zip",
    "CASCADE-SQL_V4.zip",
    "CASCADE-SQL_V5.zip",
    "*.tar",
]
for fp in V5_ROOT.rglob("*"):
    if fp.is_file() and not fp.relative_to(V5_ROOT).as_posix().startswith(".git/"):
        if fp.stat().st_size > 45 * 1024 * 1024:
            required_ignores.append(fp.relative_to(V5_ROOT).as_posix())

for item in required_ignores:
    if item not in gi_lines:
        gi_lines.append(item)
gi_path.write_text("\n".join(gi_lines) + "\n", encoding="utf-8", newline="\n")

# 2.4 สร้างทะเบียนตั้งต้น cascade_sql_v5_manifest.json
manifest_v5 = {
    "version": "5.0.0-init",
    "release_tag": "CASCADE-SQL_V5",
    "branched_from_v4_commit": V4_HEAD,
    "branched_from_v4_zip_sha256": V4_ZIP_SHA,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "workspace_root": str(V5_ROOT),
    "git_branch": BRANCH_NAME,
    "seeded_v5_tables": tab_count,
    "seeded_v5_figures": fig_count,
    "isolation_policy": "Strict V5 Isolation — Read-Only Clone from V4; Zero Touch on V4 (v34-main), V3 (v3-main), V2 (v2-main), and V1 (main)",
    "v5_target_packages": {
        "manuscript_pdf": "CASCADE-SQL_Manuscript_V5.pdf",
        "response_pdf": "CASCADE-SQL_Response_to_Reviewers_V5.pdf",
        "manuscript_archive": "05_results_and_paper/CASCADE-SQL_manuscript_V5.zip",
        "full_archive": "CASCADE-SQL_V5.zip",
        "manifest": "05_results_and_paper/raw_logs/cascade_sql_v5_manifest.json",
    },
}
out_manifest = V5_ROOT / "05_results_and_paper" / "raw_logs" / "cascade_sql_v5_manifest.json"
out_manifest.parent.mkdir(parents=True, exist_ok=True)
out_manifest.write_text(json.dumps(manifest_v5, indent=2) + "\n", encoding="utf-8", newline="\n")

print(f"[+] Synced {copied_extra} git-ignored files; seeded {tab_count} V5 tables & {fig_count} V5 figures.")