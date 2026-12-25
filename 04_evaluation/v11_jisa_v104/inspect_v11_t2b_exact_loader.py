import json
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"

t2_v10 = json.loads((LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json").read_text(encoding="utf-8"))

scripts = []
for p in sorted((ROOT / "04_evaluation").rglob("*.py")):
    s = p.read_text(encoding="utf-8", errors="replace")
    if any(k in s for k in ("C3_PostDiag", "BROAD", "_HTTP_", "StridedWordPieceVerifier", "PureFrozen")):
        scripts.append(p.relative_to(ROOT).as_posix())

excerpts = {}
for sp in scripts:
    lines = (ROOT / sp).read_text(encoding="utf-8", errors="replace").splitlines()
    hits = []
    for i, ln in enumerate(lines, 1):
        if any(w in ln for w in ("re.compile", "CUE", "BROAD", "SELECT ", "def ", "class ", "C1_", "C2_", "C3_", "C4_", "tau")):
            hits.append(f"L{i}: {ln[:115]}")
    excerpts[sp] = hits[:45]

out = {
    "status": "V11_T2B_CUE_LOCATED",
    "v10_t2_orig_loader_prov": t2_v10.get("original_blind_loader_provenance"),
    "v10_t2_dev_detectors": {
        k: {sk: v[sk] for sk in ("tp", "fn", "fp", "tn", "recall_pct", "fpr_pct", "f1") if sk in v}
        for k, v in t2_v10["development_set_evaluation_300atk_1000ben"]["detectors"].items()
    },
    "v10_t2_conf_detectors": {
        k: {sk: v[sk] for sk in ("tp", "fn", "fp", "tn", "recall_pct", "fpr_pct", "f1") if sk in v}
        for k, v in t2_v10["locked_independent_confirmation_400atk_1200ben"]["detectors"].items()
    },
    "v10_t2_conf_paired_tests": t2_v10["locked_independent_confirmation_400atk_1200ben"].get("paired_cluster_tests"),
    "matching_scripts": scripts,
    "script_excerpts": excerpts,
}
print(json.dumps(out, indent=2, ensure_ascii=False))
