import json
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"

t1 = json.loads((LOGS / "v11_t1_forensic_splitbrain_and_code_audit.json").read_text(encoding="utf-8"))
t2 = json.loads((LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json").read_text(encoding="utf-8"))

c4_scripts = []
for py_p in sorted(ROOT.rglob("*.py")):
    if ".git" in py_p.parts or "anaconda" in str(py_p).lower():
        continue
    txt = py_p.read_text(encoding="utf-8", errors="replace")
    if "C4_DevFrozen_DualContext" in txt or "v10_t2_error_taxonomy" in txt:
        c4_scripts.append(py_p.relative_to(ROOT).as_posix())

c4_code_anchors = []
if c4_scripts:
    lines = (ROOT / c4_scripts[0]).read_text(encoding="utf-8").splitlines()
    for i, ln in enumerate(lines, 1):
        if any(k in ln for k in ("def ", "class ", "DualContext", "C4_", "framed", "SELECT ", "broad")):
            c4_code_anchors.append(f"L{i}: {ln[:110]}")

out = {
    "status": "V11_T1B_TAIL_AND_C4_LOCATED",
    "c4_frozen_code_sha256_in_t2": t2.get("c4_frozen_code_sha256"),
    "c4_scripts_found": c4_scripts,
    "c4_code_anchors": c4_code_anchors[:60],
    "c4_8_numeric_raw_sql": t1["t2_confirm_detectors"]["C4_DevFrozen_DualContext_Semantic"]["by_family"]["8_Numeric_Raw_SQL"],
    "t2_confirm_sqli_sources": t2["locked_independent_confirmation_400atk_1200ben"].get("sqli_sources"),
    "t2_confirm_benign_sources": t2["locked_independent_confirmation_400atk_1200ben"].get("benign_sources"),
    "public_release_csvs": t1["public_release_csvs"],
    "local_docker_images": t1["local_docker_images"],
    "tab7_v5_preview": t1["tab7_v5_preview"][:12],
    "tabS1_v8_preview": t1["tabS1_v8_preview"][:12],
}
print(json.dumps(out, indent=2, ensure_ascii=False))
