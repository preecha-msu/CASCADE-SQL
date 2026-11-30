import json, re
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
LOGS = RES / "raw_logs"

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
fin = master["host_unified_evaluation"]["cascade_configurations_and_ablations"]["final_cascade_sql"]
sota = master["host_unified_evaluation"]["sota_baselines_reconciled"]

# Known stale V3/V4 hardcoded numbers that MUST NOT appear as current CASCADE-SQL/baseline metrics in V5
stale_patterns = {
    "v3_v4_old_f1_09992_09990": r"\b0\.9992\b|\b0\.99919\b|\b0\.99902\b|\b0\.99862\b",
    "v3_v4_old_host_ms": r"\b0\.6544\b|\b0\.6772\b|\b0\.6974\b|\b0\.6983\b|\b0\.7265\b|\b0\.7278\b|\b0\.728\b",
    "v3_old_rho_269_or_608": r"\b2\.69\\%|\b6\.08\\%|\b0\.23\\%",
    "v3_tinybert_no_tok_ms": r"\b2\.66\d*\b|\b50\.57\d*\b",
    "v3_v4_old_csic_all717_only": r"\b69\.74\\?%|\b69\.735\b|\b0\.7937\b",
    "v4_old_nfkc_67_845": r"\b67\.0\\?%|\b84\.5\\?%",
    "v3_old_hotflip_10pct": r"\b10\.0\\?%\s*\(20/200\)|\b7\.00\\?%",
    "internal_version_tags": r"\b(?:V2|V3|V4|v3-main|v34-main)\b",
    "overclaim_eliminates": r"\beliminat(?:e|es|ed|ing)\b",
}

table_findings = {}
for tf in sorted(TAB5.glob("*.tex")):
    txt = tf.read_text(encoding="utf-8")
    hits = {}
    for name, pat in stale_patterns.items():
        matches = []
        for lineno, line in enumerate(txt.splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            for m in re.finditer(pat, line, flags=re.I):
                # Allow "eliminates" only if talking about event-loop queuing, not SQLi/padding
                matches.append(f"L{lineno}: {m.group(0)} -> {line.strip()[:95]}")
        if matches:
            hits[name] = matches
    has_footnote_patch = ("\\par\\vspace{3pt}\\noindent{\\footnotesize" in txt)
    table_findings[tf.name] = {
        "uses_footnote_append_instead_of_native_rows": has_footnote_patch,
        "stale_or_flagged_items": hits,
    }

# Scan main.tex & metrics_v5_macros.tex as well
main_txt = (MANU / "main.tex").read_text(encoding="utf-8")
mac_txt  = (MANU / "metrics_v5_macros.tex").read_text(encoding="utf-8")

main_hits = {}
for name, pat in stale_patterns.items():
    ms = [f"L{i}: {m.group(0)}" for i, ln in enumerate(main_txt.splitlines(), 1) if not ln.lstrip().startswith("%") for m in re.finditer(pat, ln, flags=re.I)]
    if ms:
        main_hits[name] = ms

mac_hits = {}
for name, pat in stale_patterns.items():
    ms = [ln.strip() for ln in mac_txt.splitlines() if not ln.lstrip().startswith("%") and re.search(pat, ln, flags=re.I)]
    if ms:
        mac_hits[name] = ms

report = {
    "audit_status": "V5_DEEP_SYNC_AUDIT_COMPLETE",
    "v5_ground_truth_targets": {
        "final_f1": round(fin["f1"], 4),
        "final_fpr_pct": round(fin["fpr_pct"], 2),
        "final_recall_pct": round(fin["recall_pct"], 2),
        "final_rho_pct": round(fin["escalation_rate_rho_pct"], 2),
        "final_host_mean_ms": round(fin["latency_ms"]["total_mean_ms"], 4),
        "tinybert_host_with_wordpiece_ms": round(sota["tinybert_4l_int8"]["latency_single_thread_ms"]["total_mean_ms"], 4),
        "distilbert_host_with_wordpiece_ms": round(sota["distilbert_6l_int8"]["latency_single_thread_ms"]["total_mean_ms"], 2),
    },
    "macros_file_stale_values": mac_hits,
    "main_tex_stale_or_flagged_hits": main_hits,
    "tables_audit": table_findings,
}

out_p = LOGS / "v5_deep_reviewer_checklist_sync_audit.json"
out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(report, indent=2, ensure_ascii=False))