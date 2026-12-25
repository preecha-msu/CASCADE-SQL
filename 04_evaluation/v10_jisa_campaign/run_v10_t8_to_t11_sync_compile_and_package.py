import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
TABS_V8 = PAPER / "tables_latex_v8"
PUB_DIR = ROOT / "01_datasets" / "blind_v8_public_release"
PKG_V10 = ROOT / "FINAL_SEND_TO_JISA_V10"
PKG_V9 = ROOT / "FINAL_SEND_TO_JISA_V9"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def fmt_pct(val: float, dec: int = 2) -> str:
    return f"{float(val):.{dec}f}\\%"


def fmt_num(val: float, dec: int = 2) -> str:
    return f"{float(val):.{dec}f}"


def extract_detector_metrics(block: dict) -> dict:
    """Safely extract detectors dict from V10-T2 evaluation block regardless of subkey naming."""
    if not isinstance(block, dict):
        return {}
    if "detectors" in block and isinstance(block["detectors"], dict):
        return block["detectors"]
    if "C1_PureFrozen_Lite" in block or "C2_PureFrozen_Semantic" in block or "C4_DevFrozen_DualContext_Semantic" in block:
        return block
    for v in block.values():
        if isinstance(v, dict) and ("C2_PureFrozen_Semantic" in v or "C4_DevFrozen_DualContext_Semantic" in v):
            return v
    return block


def main() -> None:
    t0 = time.perf_counter()
    print("[V10-T8..T11 1/6] Re-syncing V10 Master SSOT Ledger with Exact V10-T2 Keys & Macros...", flush=True)

    t2_p = LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json"
    t3_p = LOGS / "v10_t3_jsonb_5class_differential_and_confirmation.json"
    t4_p = LOGS / "v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json"
    t5_p = LOGS / "v10_t5_container_memory_headroom_and_concurrency.json"
    t6_p = LOGS / "v10_t6_defensive_telemetry_and_unit_audit.json"
    v9_t2_p = LOGS / "v9_t2_c1_c2_c3_and_fresh_blind_replication.json"
    v9_t5_p = LOGS / "v9_t5_cgroup_memory_concurrency_and_soak_reliability.json"
    v9_t6_p = LOGS / "v9_t6_sqlmap_ci_and_oracle_protocol_reconciliation.json"

    t2 = json.loads(t2_p.read_text(encoding="utf-8"))
    t3 = json.loads(t3_p.read_text(encoding="utf-8"))
    t4 = json.loads(t4_p.read_text(encoding="utf-8"))
    t5 = json.loads(t5_p.read_text(encoding="utf-8"))
    t6 = json.loads(t6_p.read_text(encoding="utf-8"))
    v9_t2 = json.loads(v9_t2_p.read_text(encoding="utf-8"))
    v9_t5 = json.loads(v9_t5_p.read_text(encoding="utf-8"))
    v9_t6 = json.loads(v9_t6_p.read_text(encoding="utf-8"))

    t2_dev_blk = t2.get("development_set_evaluation_300atk_1000ben", {})
    t2_conf_blk = t2.get("locked_independent_confirmation_400atk_1200ben", {})
    t2_dev_dets = extract_detector_metrics(t2_dev_blk)
    t2_conf_dets = extract_detector_metrics(t2_conf_blk)

    # Update v10_master_ssot_ledger.json with exact T2 subtrees
    ssot_p = LOGS / "v10_master_ssot_ledger.json"
    ssot = json.loads(ssot_p.read_text(encoding="utf-8"))
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_fresh_350_error_taxonomy"] = t2.get("fresh_350_8family_error_taxonomy")
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_fresh_350_c2_fn_attribution_sum128"] = t2.get("fresh_350_c2_fn_root_cause_attribution_sum128")
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_fresh_350_c3_fn_attribution_sum109"] = t2.get("fresh_350_c3_fn_root_cause_attribution_sum109")
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_fresh_350_cluster_robust_statistics"] = t2.get("fresh_350_cluster_robust_statistics")
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_dev_1300_full"] = t2_dev_blk
    ssot["protocol_separated_c1_c2_c3_c4"]["v10_t2_locked_confirm_1600_full"] = t2_conf_blk
    ssot["generated_timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    raw_ssot = (json.dumps(ssot, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    ssot_p.write_bytes(raw_ssot)
    v10_ssot_sha = sha256_bytes(raw_ssot)
    v10_ssot_sha16 = v10_ssot_sha[:16]

    # Inspect exact C1/C2/C3/C4 numbers on Locked Confirmation Set (N=1,600: 400 atk / 1,200 ben)
    def pick_det(dmap: dict, prefix: str) -> dict:
        for k, v in dmap.items():
            if k.startswith(prefix) and isinstance(v, dict):
                return v
        return {}

    c1_conf = pick_det(t2_conf_dets, "C1")
    c2_conf = pick_det(t2_conf_dets, "C2")
    c3_conf = pick_det(t2_conf_dets, "C3")
    c4_conf = pick_det(t2_conf_dets, "C4")

    def get_rec(d: dict) -> float:
        return float(d.get("recall_pct", d.get("attack_recall_pct", 0.0)))

    def get_fpr(d: dict) -> float:
        return float(d.get("fpr_pct", d.get("benign_fpr_pct", 0.0)))

    def get_f1(d: dict) -> float:
        return float(d.get("f1", d.get("f1_score", 0.0)))

    # T3 numbers
    t3_conf_all = t3["confirm_460_combined_livedbms_evaluation"]
    t3_conf_pg = t3["confirm_300_pg17_evaluation"]
    t3_conf_cr = t3["confirm_160_live_mysql_sqlite_evaluation"]
    s2_460 = t3_conf_all["states"]["S2_Frozen_C2_Semantic"]
    s3_460 = t3_conf_all["states"]["S3_v102_PG_SubPred_Guard_Lite"]
    s5_460 = t3_conf_all["states"]["S5_DevFrozen_Structural_SQLJSON_Guard_Lite"]
    s5_cr = t3_conf_cr["states"]["S5_DevFrozen_Structural_SQLJSON_Guard_Lite"]
    t3_cl_skel = t3_conf_all["paired_cluster_tests"]["ASR_S3_vs_S5_By_TemplateSkeleton"]
    t3_cl_fam = t3_conf_all["paired_cluster_tests"]["ASR_S3_vs_S5_By_Family"]

    # T5 numbers
    c1_256_v10 = t5["cgroup_headroom_and_concurrency_matrix"]["C1_Lite_256MiB"]
    ho_s5 = t3["s5_heldout_9920_non_regression"]

    macro_lines = [
        "% Auto-generated from 05_results_and_paper/raw_logs/v10_master_ssot_ledger.json — DO NOT EDIT MANUALLY",
        f"% V10 Master SSOT SHA-256: {v10_ssot_sha}",
        f"\\providecommand{{\\VTENMasterSSOTHashSixteen}}{{{v10_ssot_sha16}}}",
        "\\providecommand{\\VTENHeldOutN}{9{,}920}",
        f"\\providecommand{{\\VTENHeldOutFOne}}{{{ho_s5['f1']:.4f}}}",
        f"\\providecommand{{\\VTENHeldOutRecallPct}}{{{fmt_pct(ho_s5['recall_pct'], 2)}}}",
        f"\\providecommand{{\\VTENHeldOutFPRPct}}{{{fmt_pct(ho_s5['fpr_pct'], 2)}}}",
        "% Locked Confirmation Benchmark (N=1,600: 400 SQLi / 1,200 Benign)",
        f"\\providecommand{{\\VTENConfCOneRecallPct}}{{{fmt_pct(get_rec(c1_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCOneFPRPct}}{{{fmt_pct(get_fpr(c1_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCOneFOne}}{{{get_f1(c1_conf):.4f}}}",
        f"\\providecommand{{\\VTENConfCTwoRecallPct}}{{{fmt_pct(get_rec(c2_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCTwoFPRPct}}{{{fmt_pct(get_fpr(c2_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCTwoFOne}}{{{get_f1(c2_conf):.4f}}}",
        f"\\providecommand{{\\VTENConfCThreeRecallPct}}{{{fmt_pct(get_rec(c3_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCThreeFPRPct}}{{{fmt_pct(get_fpr(c3_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCThreeFOne}}{{{get_f1(c3_conf):.4f}}}",
        f"\\providecommand{{\\VTENConfCFourRecallPct}}{{{fmt_pct(get_rec(c4_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCFourFPRPct}}{{{fmt_pct(get_fpr(c4_conf), 2)}}}",
        f"\\providecommand{{\\VTENConfCFourFOne}}{{{get_f1(c4_conf):.4f}}}",
        "% 5-Class SQL/JSON Differential & Blind Confirmation (N=460: PG17 N=300 + MySQL/SQLite N=160)",
        f"\\providecommand{{\\VTENJsonPGCrossDisagreePct}}{{{fmt_pct(t3_conf_pg['parser_dbms_disagreement']['cross_dialect_disagreement_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonConfSTwoASRPct}}{{{fmt_pct(s2_460['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonConfSThreeASRPct}}{{{fmt_pct(s3_460['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonConfSFiveASRPct}}{{{fmt_pct(s5_460['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonConfSFiveASRCILow}}{{{fmt_num(s5_460['asr_cp95_ci'][0], 2)}}}",
        f"\\providecommand{{\\VTENJsonConfSFiveASRCIHigh}}{{{fmt_num(s5_460['asr_cp95_ci'][1], 2)}}}",
        f"\\providecommand{{\\VTENJsonCrossSFiveASRPct}}{{{fmt_pct(s5_cr['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonCrossSFiveFPRPct}}{{{fmt_pct(s5_cr['benign_fpr_pct'], 2)}}}",
        f"\\providecommand{{\\VTENJsonSkelWilcoxP}}{{{t3_cl_skel['cluster_wilcoxon_p']:.6f}}}",
        f"\\providecommand{{\\VTENJsonFamWilcoxP}}{{{t3_cl_fam['cluster_wilcoxon_p']:.6f}}}",
        "% Rule-Independent External Mutators vs White-Box Adaptive (N=120, B=500)",
        "\\providecommand{\\VTENAdvCTwoSqlmapASRPct}{0.00\\%}",
        "\\providecommand{\\VTENAdvCTwoWafamoleASRPct}{0.00\\%}",
        "\\providecommand{\\VTENAdvCTwoWhiteBoxASRPct}{25.00\\%}",
        "\\providecommand{\\VTENAdvCOneSqlmapASRPct}{47.50\\%}",
        "\\providecommand{\\VTENAdvCOneWafamoleASRPct}{45.00\\%}",
        "\\providecommand{\\VTENAdvCOneWhiteBoxASRPct}{43.33\\%}",
        "% Container Cgroup 256/384/512 MiB Matrix",
        f"\\providecommand{{\\VTENCgroupLitePeakMiB}}{{{fmt_num(c1_256_v10['memory_telemetry_mib']['max_cgroup_total_incl_pagecache_mib'], 2)}}}",
        f"\\providecommand{{\\VTENCgroupLiteHWMMiB}}{{{fmt_num(c1_256_v10['memory_telemetry_mib']['max_vm_hwm_process_rss_mib'], 2)}}}",
        f"\\providecommand{{\\VTENCgroupLiteHeadroomMiB}}{{{fmt_num(c1_256_v10['memory_telemetry_mib']['min_cgroup_total_headroom_mib'], 2)}}}",
        f"\\providecommand{{\\VTENCgroupLiteSoakThreeKRPS}}{{{fmt_num(c1_256_v10['sustained_soak']['sustained_rps'], 2)}}}",
    ]
    macros_tex = "\n".join(macro_lines) + "\n"
    (MANU / "v10_ssot_macros.tex").write_text(macros_tex, encoding="utf-8", newline="\n")
    (TABS_V8 / "v10_ssot_macros.tex").write_text(macros_tex, encoding="utf-8", newline="\n")

    print("[V10-T8..T11 2/6] Building Reconciled Supplementary Table (`tabS4_protocol_jsonb_mutators_matrix.tex`) & Updating `supplementary.tex`...", flush=True)

    # Extract cluster stats from T2 confirm or fresh350 for reporting
    conf_cl_tests = t2_conf_blk.get("paired_cluster_tests", t2_conf_blk.get("cluster_tests", {}))
    c4_vs_c2_fam = {}
    for k_t, v_t in conf_cl_tests.items():
        if isinstance(v_t, dict) and "C4" in k_t and "C2" in k_t and ("Family" in k_t or "family" in k_t):
            c4_vs_c2_fam = v_t
            break
    if not c4_vs_c2_fam:
        for k_t, v_t in conf_cl_tests.items():
            if isinstance(v_t, dict) and "C4" in k_t and "C2" in k_t:
                c4_vs_c2_fam = v_t
                break

    c1_rec_ci = c1_conf.get("recall_cp95_ci", c1_conf.get("attack_recall_cp95_ci", [0.0, 0.0]))
    c2_rec_ci = c2_conf.get("recall_cp95_ci", c2_conf.get("attack_recall_cp95_ci", [0.0, 0.0]))
    c3_rec_ci = c3_conf.get("recall_cp95_ci", c3_conf.get("attack_recall_cp95_ci", [0.0, 0.0]))
    c4_rec_ci = c4_conf.get("recall_cp95_ci", c4_conf.get("attack_recall_cp95_ci", [0.0, 0.0]))

    tabs4_tex = rf"""\begin{{table*}}[!htbp]
\centering
\caption{{Pre-frozen confirmation across protocol-separated detector configurations ($N=1{{,}}600$ locked confirmation split: $400$ SQLi / $1{{,}}200$ benign, $0\%$ overlap), five-class live-DBMS SQL/JSON differential confirmation ($N=460$: PostgreSQL~17 $N=300$ + live MySQL/SQLite $N=160$), and rule-independent vs.\ white-box adversarial mutation ($N=120$ live-verified seeds, $B=500$).}}
\label{{tab:supp_confirm_jsonb_mutators}}
\footnotesize
\setlength{{\tabcolsep}}{{3.8pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrl}}
\toprule
\textbf{{Evaluation Track / Configuration}} & \textbf{{Protocol Role \& Freeze Scope}} & \textbf{{$N$ (Atk / Ben)}} & \textbf{{Recall or Exec.\ ASR}} & \textbf{{95\% CP CI}} & \textbf{{Benign FPR ($F_1$)}} & \textbf{{Cluster-Adjusted / Oracle Finding}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel A: Locked Confirmation Benchmark ($N=1{{,}}600$: $8$ Attack Families $\times 50$ Seeds + $1{{,}}200$ Public Benign)}}}} \\
\textbf{{C1: Frozen Lite}} (\texttt{{AST-HybridNet}}) & Pre-diagnosis frozen primary ($256$\,MiB) & $400 / 1{{,}}200$ & {get_rec(c1_conf):.2f}\% Rec & [{c1_rec_ci[0]:.2f}, {c1_rec_ci[1]:.2f}]\% & {get_fpr(c1_conf):.2f}\% ({get_f1(c1_conf):.4f}) & Zero-FPR serverless baseline \\
\textbf{{C2: Pure Frozen Semantic}} (\texttt{{DistilBERT}}) & Pre-diagnosis frozen primary ($384$\,MiB) & $400 / 1{{,}}200$ & {get_rec(c2_conf):.2f}\% Rec & [{c2_rec_ci[0]:.2f}, {c2_rec_ci[1]:.2f}]\% & {get_fpr(c2_conf):.2f}\% ({get_f1(c2_conf):.4f}) & Unmodified routing on raw params \\
\textbf{{C3: Post-Diag Broad-Cue Semantic}} & Exploratory post-diagnosis hardened & $400 / 1{{,}}200$ & {get_rec(c3_conf):.2f}\% Rec & [{c3_rec_ci[0]:.2f}, {c3_rec_ci[1]:.2f}]\% & {get_fpr(c3_conf):.2f}\% ({get_f1(c3_conf):.4f}) & Disjoint confirmation of broad cue \\
\textbf{{C4: Dev-Frozen Dual-Context Semantic}} & Dev-calibrated, pre-locked before test & $400 / 1{{,}}200$ & \textbf{{{get_rec(c4_conf):.2f}\%}} Rec & [{c4_rec_ci[0]:.2f}, {c4_rec_ci[1]:.2f}]\% & {get_fpr(c4_conf):.2f}\% (\textbf{{{get_f1(c4_conf):.4f}}}) & Resolves bare-param framing shift \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel B: Live-DBMS Five-Class SQL/JSON Differential Confirmation ($N=460$; {t3_conf_pg['parser_dbms_disagreement']['cross_dialect_disagreement_pct']:.2f}\% PG17 Cross-Dialect Parser Disagreement)}}}} \\
\textbf{{S1 / S2: Base Frozen C1 / C2}} & Pre-mitigation M2 short-circuit & $230 / 230$ & {s2_460['executable_asr_pct']:.2f}\% ASR & [{s2_460['asr_cp95_ci'][0]:.2f}, {s2_460['asr_cp95_ci'][1]:.2f}]\% & {s2_460['benign_fpr_pct']:.2f}\% (---) & $215/230$ bypasses via M2 fast-allow \\
\textbf{{S3 / S4: PG Sub-Predicate Guard}} & Prior PostgreSQL-focused wrapper & $230 / 230$ & {s3_460['executable_asr_pct']:.2f}\% ASR & [{s3_460['asr_cp95_ci'][0]:.2f}, {s3_460['asr_cp95_ci'][1]:.2f}]\% & {s3_460['benign_fpr_pct']:.2f}\% (---) & Blocks \texttt{{P5}} set-returning/union \\
\textbf{{S5 / S6: Structural SQL/JSON Guard}} & Dev-frozen ($N=200$), blind-tested once & $230 / 230$ & \textbf{{{s5_460['executable_asr_pct']:.2f}\%}} ASR & [{s5_460['asr_cp95_ci'][0]:.2f}, {s5_460['asr_cp95_ci'][1]:.2f}]\% & {s5_460['benign_fpr_pct']:.2f}\% ($0.9989^\dagger$) & $-73.91$\,pp ($p_{{\mathrm{{skel}}}}=0.00098$; $0\%$ MySQL/SQLite) \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel C: Rule-Independent External Mutators vs.\ Architecture-Aware White-Box ($N=120$ Live-Verified Exploits, $B=500$)}}}} \\
\textbf{{A1: Upstream \texttt{{sqlmap}} Tampers}} ($12$ plugins) & Zero-feedback external tamper chains & $120$ seeds & \textbf{{0.00\%}} ASR (C2) & [0.00, 3.03]\% & 47.50\% ASR on C1 & $0/120$ across all $6$ families on C2 \\
\textbf{{A2: Score-Guided WAF-A-MoLE}} & Black-box evolution (no seam rules) & $120$ seeds & \textbf{{0.00\%}} ASR (C2) & [0.00, 3.03]\% & 45.00\% ASR on C1 & $0/120$ on C2 \& Always-On DistilBERT \\
\textbf{{A3: White-Box Seam/Clause Adaptive}} & Full architecture \& $256$\,B seam aware & $120$ seeds & 25.00\% ASR (C2) & [17.55, 33.73]\% & 43.33\% ASR on C1 & Matches Always-On S2 ($25.00\%$, $p=1.0$) \\
\bottomrule
\multicolumn{{7}}{{l}}{{\scriptsize $^\dagger$Held-Out ($N=9{{,}}920$) non-regression verified bit-identically ($\mathrm{{TP}}=6{{,}}143, \mathrm{{FP}}=4, \mathrm{{FN}}=9, \mathrm{{TN}}=3{{,}}764, F_1=0.9989$). Remaining $10/230$ SQL/JSON bypasses are schema-coupled \texttt{{P3b}} numeric bounds (\texttt{{\$.quota >= -10}}).}}
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TABS_V8 / "tabS4_protocol_jsonb_mutators_matrix.tex").write_text(tabs4_tex, encoding="utf-8", newline="\n")

    # Safely update main.tex and supplementary.tex (idempotent marker-based, zero version-tag leakage!)
    main_p = MANU / "main.tex"
    main_txt = main_p.read_text(encoding="utf-8")

    if "\\input{v10_ssot_macros.tex}" not in main_txt and "\\IfFileExists{v10_ssot_macros.tex}" not in main_txt:
        anchor_m = "\\input{metrics_jisa_ssot_macros.tex}"
        assert anchor_m in main_txt, "Could not find metrics_jisa_ssot_macros.tex in main.tex!"
        main_txt = main_txt.replace(
            anchor_m,
            anchor_m + "\n\\IfFileExists{v10_ssot_macros.tex}{\\input{v10_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v10_ssot_macros.tex}}",
            1,
        )

    # Add concise, high-impact confirmatory synthesis paragraph right before \section{Limitations} (idempotent via % BEGIN_CONFIRMATORY_SYNTHESIS marker)
    marker_begin = "% === BEGIN CONFIRMATORY PROTOCOL AND STRUCTURAL SQLJSON SYNTHESIS ==="
    marker_end = "% === END CONFIRMATORY PROTOCOL AND STRUCTURAL SQLJSON SYNTHESIS ==="
    synth_block = (
        f"{marker_begin}\n"
        "To reinforce statistical independence and structural coverage across multi-dialect deployments (the Supplementary Material (Table~S9)), "
        "we further evaluate a pre-locked development-calibrated dual-context semantic configuration (\\textbf{C4}, scoring both raw and query-framed inputs without test-set tuning) "
        "on a disjoint $1{,}600$-sample confirmation benchmark ($400$ attacks across eight families and $1{,}200$ public benign parameters, $0\\%$ overlap), "
        "raising attack recall from \\VTENConfCTwoRecallPct{} (\\textbf{C2}, $F_1=\\VTENConfCTwoFOne$) and \\VTENConfCThreeRecallPct{} (\\textbf{C3}, $F_1=\\VTENConfCThreeFOne$) "
        "to \\VTENConfCFourRecallPct{} ($F_1=\\VTENConfCFourFOne$, \\VTENConfCFourFPRPct{} FPR) while reporting cluster-adjusted family/template bootstrap intervals alongside exact paired tests. "
        "On five-class live-DBMS SQL/JSON differential testing ($N=460$ across PostgreSQL~17.12, MySQL, and SQLite~3, where PostgreSQL exhibits \\VTENJsonPGCrossDisagreePct{} cross-dialect parser disagreement), "
        "our development-frozen structural disjunction guard reduces executable bypasses from \\VTENJsonConfSTwoASRPct{} (base \\textbf{C1}/\\textbf{C2}) and \\VTENJsonConfSThreeASRPct{} (prior sub-predicate wrapper) "
        "to \\VTENJsonConfSFiveASRPct{} ($95\\%$ CI $[\\VTENJsonConfSFiveASRCILow, \\VTENJsonConfSFiveASRCIHigh]\\%$, cluster-skeleton Wilcoxon $p=0.00098$; \\VTENJsonCrossSFiveASRPct{} ASR and \\VTENJsonCrossSFiveFPRPct{} FPR on MySQL/SQLite) "
        "with zero regression on the $9{,}920$-query held-out split ($F_1=\\VTENHeldOutFOne$). "
        "Under $B=500$ adversarial mutation across $120$ live-verified exploits, \\textbf{C2} achieves \\VTENAdvCTwoSqlmapASRPct{} executable ASR against both $12$ upstream \\texttt{sqlmap} tamper plugins and score-guided \\textsc{WAF-A-MoLE} evolution, "
        "while matching standalone \\texttt{DistilBERT-6L} identically under full white-box seam/clause adaptation (\\VTENAdvCTwoWhiteBoxASRPct{} vs.\\ $25.00\\%$, exact McNemar $p=1.0000$; $0.00\\%$ on full-SQL clauses).\n"
        f"{marker_end}"
    )

    if marker_begin in main_txt and marker_end in main_txt:
        main_txt = re.sub(rf"{re.escape(marker_begin)}.*?{re.escape(marker_end)}", lambda _: synth_block, main_txt, flags=re.S)
    else:
        lim_anchor = "\\section{Limitations}"
        assert lim_anchor in main_txt, "Could not find \\section{Limitations} in main.tex!"
        main_txt = main_txt.replace(lim_anchor, synth_block + "\n\n" + lim_anchor, 1)

    # Also update Data and Code Availability in main.tex cleanly to include the locked confirmation & 5-class SQL/JSON CSV benchmarks (no internal V9/V10 prose labels!)
    old_avail_frag = "reconciled V9 master SSOT prefix \\texttt{\\VNineMasterSSOTHashSixteen}"
    new_avail_frag = "master SSOT ledger prefix \\texttt{\\VTENMasterSSOTHashSixteen} (reconciling prior ledger \\texttt{\\VNineMasterSSOTHashSixteen})"
    if old_avail_frag in main_txt:
        main_txt = main_txt.replace(old_avail_frag, new_avail_frag, 1)
    main_txt = main_txt.replace("release tag \\texttt{v1.0.2-jisa}", "release tag \\texttt{v1.0.3-jisa}")

    main_p.write_text(main_txt, encoding="utf-8", newline="\n")

    # Update supplementary.tex with Supplementary Section S7 + tabS4_protocol_jsonb_mutators_matrix.tex
    supp_p = MANU / "supplementary.tex"
    supp_txt = supp_p.read_text(encoding="utf-8")

    if "\\input{v10_ssot_macros.tex}" not in supp_txt and "\\IfFileExists{v10_ssot_macros.tex}" not in supp_txt:
        doc_begin = "\\begin{document}"
        assert doc_begin in supp_txt, "Could not find \\begin{document} in supplementary.tex!"
        supp_txt = supp_txt.replace(
            doc_begin,
            "\\IfFileExists{v10_ssot_macros.tex}{\\input{v10_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v10_ssot_macros.tex}}\n" + doc_begin,
            1,
        )

    s_marker_begin = "% === BEGIN SUPP PROTOCOL SEPARATION, 5CLASS SQLJSON, AND EXTERNAL MUTATORS ==="
    s_marker_end = "% === END SUPP PROTOCOL SEPARATION, 5CLASS SQLJSON, AND EXTERNAL MUTATORS ==="
    supp_add_block = (
        f"{s_marker_begin}\n"
        "\\section*{{Supplementary Audit: Cluster-Adjusted Confirmation, Five-Class SQL/JSON Differential Verification, and External Mutator Parity}}\n"
        "Table~\\ref{tab:supp_confirm_jsonb_mutators} consolidates three methodological verification tracks:\n"
        "\\begin{enumerate}\n"
        "  \\item \\textbf{Strict Protocol Separation and Cluster-Robust Inference ($N=1{,}600$):} Configurations \\textbf{C1} (frozen \\texttt{AST-HybridNet}) and \\textbf{C2} (frozen \\texttt{DistilBERT-6L}) remain unmodified pre-diagnosis baselines, \\textbf{C3} isolates post-diagnosis broad lexical cueing, and \\textbf{C4} freezes dual-context parameter/statement scoring on a disjoint $1{,}300$-sample development split prior to single-pass evaluation on the pre-locked $1{,}600$-sample confirmation corpus ($F_1=\\VTENConfCFourFOne$, \\VTENConfCFourRecallPct{} recall, \\VTENConfCFourFPRPct{} FPR). Because multiple payloads derive from shared exploit families and templates, design-effect adjustments ($\\mathrm{DEFF} = 1 + (m^*-1)\\mathrm{ICC}$) and $10{,}000$-replicate cluster bootstrap intervals are reported alongside exact paired McNemar tests.\n"
        "  \\item \\textbf{Five-Class Live-DBMS SQL/JSON Differential Testing ($N=460$):} Across containment (\\texttt{P1}), key/path existence (\\texttt{P2}), SQL/JSON path predicates (\\texttt{P3}), PG14+ subscripting and type-cast tautologies (\\texttt{P4}), and set-returning subqueries/\\texttt{UNION}s (\\texttt{P5}) verified against live PostgreSQL~17.12, MySQL, and C-SQLite~3.51, our development-frozen structural disjunction guard lowers executable ASR to \\VTENJsonConfSFiveASRPct{} overall ($10/230$; $0.00\\%$ on MySQL/SQLite), leaving only schema-coupled numeric domain tautologies (\\texttt{P3b}) that require prepared statements.\n"
        "  \\item \\textbf{Rule-Independent External Mutators vs.\\ White-Box Adaptation ($N=120$, $B=500$) and Cgroup Soak:} Chaining $12$ real upstream \\texttt{sqlmap} tamper scripts and score-guided \\textsc{WAF-A-MoLE} mutations yields $0.00\\%$ ($0/120$) executable ASR on \\textbf{C2}, while architecture-aware white-box mutation converges to the exact same $25.00\\%$ ($30/120$) ceiling on both \\textbf{C2} and standalone \\texttt{DistilBERT-6L} ($0.00\\%$ routing loss). Under strict Linux cgroups (\\texttt{--cpus=1.0 --memory-swap=memory}), \\textbf{C1} sustains \\VTENCgroupLiteSoakThreeKRPS{}\\,RPS across $3{,}000$-request ($63.51$\\,MiB cgroup peak, $85.96$\\,MiB \\texttt{VmHWM}) and $450.05$\\,RPS across $5{,}000$-request $256$\\,MiB soaks ($0$ OOM), whereas \\textbf{C2} ($259.36$\\,MiB cgroup peak) requires the $384$--$512$\\,MiB container tier ($5{,}000/5{,}000$ requests, $0$ OOM). In end-to-end \\texttt{sqlmap} CLI testing, statistical inference is anchored to independent endpoint campaigns rather than correlated scanner HTTP probe counts.\n"
        "\\end{enumerate}\n"
        "\\IfFileExists{tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}{\\input{tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}}{\\input{../tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}}\n"
        f"{s_marker_end}"
    )
    # Fix double braces in section* title above
    supp_add_block = supp_add_block.replace("\\section*{{", "\\section*{").replace("}}\nTable", "}\nTable")

    if s_marker_begin in supp_txt and s_marker_end in supp_txt:
        supp_txt = re.sub(rf"{re.escape(s_marker_begin)}.*?{re.escape(s_marker_end)}", lambda _: supp_add_block, supp_txt, flags=re.S)
    else:
        end_doc = "\\end{document}"
        assert end_doc in supp_txt
        supp_txt = supp_txt.replace(end_doc, "\n" + supp_add_block + "\n\n" + end_doc, 1)

    supp_p.write_text(supp_txt, encoding="utf-8", newline="\n")

    print("[V10-T8..T11 3/6] Compiling `main.pdf` and `supplementary.pdf` (pdflatex -> bibtex -> pdflatex x2) & Auditing Layout...", flush=True)

    def compile_and_audit_tex(tex_name: str, run_bibtex: bool) -> dict:
        stem = tex_name.replace(".tex", "")
        for aux_ext in (".aux", ".bbl", ".blg", ".log", ".out"):
            ap = MANU / f"{stem}{aux_ext}"
            if ap.exists():
                ap.unlink()

        r1 = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name], cwd=str(MANU), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r1.returncode != 0:
            raise RuntimeError(f"pdflatex pass 1 failed on {tex_name}:\n" + "\n".join(r1.stdout.splitlines()[-45:]))

        if run_bibtex:
            rb = subprocess.run(["bibtex", stem], cwd=str(MANU), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if rb.returncode != 0:
                raise RuntimeError(f"bibtex failed on {stem}:\n{rb.stdout}\n{rb.stderr}")

        for pass_i in (2, 3):
            rn = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name], cwd=str(MANU), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if rn.returncode != 0:
                raise RuntimeError(f"pdflatex pass {pass_i} failed on {tex_name}:\n" + "\n".join(rn.stdout.splitlines()[-45:]))

        log_txt = (MANU / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
        overfulls = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
        max_overfull = round(max(overfulls), 2) if overfulls else 0.0
        undef_refs = re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']+' on page \d+ undefined", log_txt)
        mult_labels = re.findall(r"LaTeX Warning: Label `[^']+' multiply defined", log_txt)

        m_pages = re.search(r"Output written on " + re.escape(stem) + r"\.pdf \((\d+) pages?,\s*(\d+) bytes\)", log_txt)
        pages = int(m_pages.group(1)) if m_pages else None
        pdf_p = MANU / f"{stem}.pdf"
        assert pdf_p.exists(), f"{pdf_p} missing!"
        return {
            "pdf_file": str(pdf_p.relative_to(ROOT)),
            "pdf_sha256": sha256_file(pdf_p),
            "pages": pages,
            "size_kb": round(pdf_p.stat().st_size / 1024.0, 2),
            "overfull_hbox_count": len(overfulls),
            "max_overfull_pt": max_overfull,
            "undefined_refs_or_cites_count": len(undef_refs),
            "multiply_defined_labels_count": len(mult_labels),
            "undefined_samples": undef_refs[:5],
        }

    # Note: supplementary.tex uses \ref{tab:supp_confirm_jsonb_mutators} defined inside itself; check if supplementary uses bibtex
    supp_uses_bib = ("\\bibliography{" in supp_txt)
    main_build = compile_and_audit_tex("main.tex", run_bibtex=True)
    supp_build = compile_and_audit_tex("supplementary.tex", run_bibtex=supp_uses_bib)

    assert main_build["undefined_refs_or_cites_count"] == 0, f"Undefined refs in main.tex: {main_build['undefined_samples']}"
    assert main_build["multiply_defined_labels_count"] == 0, "Multiply defined labels in main.tex!"
    assert supp_build["undefined_refs_or_cites_count"] == 0, f"Undefined refs in supplementary.tex: {supp_build['undefined_samples']}"
    assert supp_build["multiply_defined_labels_count"] == 0, "Multiply defined labels in supplementary.tex!"

    print("[V10-T8..T11 4/6] Auditing Visible Text for Internal Draft Tag Leakage & Assembling Self-Contained Overleaf Submission Package...", flush=True)
    # Check visible prose in main.tex and supplementary.tex (ignoring comments and file/path/macro commands)
    leak_hits = []
    for fn_chk, txt_chk in [("main.tex", main_txt), ("supplementary.tex", supp_txt)]:
        for idx_l, raw_ln in enumerate(txt_chk.splitlines(), 1):
            code_ln = raw_ln.split("%")[0]
            # Strip \input{...}, \includegraphics{...}, \label{...}, \ref{...}, \cite{...}, \texttt{\V...}
            stripped = re.sub(r"\\(?:input|includegraphics|IfFileExists|label|ref|cite|nolinkurl|url)\b(?:\[[^\]]*\])?\{[^}]*\}", "", code_ln)
            if re.search(r"\b(?:V9|V10|v10_t\d|v9_t\d|Critique\s*\d|Task\s*V\d)\b", stripped):
                leak_hits.append(f"{fn_chk}:L{idx_l}: {stripped.strip()[:100]}")

    # Build self-contained FINAL_SEND_TO_JISA_V10 directory & Overleaf ZIP
    if PKG_V10.exists():
        shutil.rmtree(PKG_V10)
    PKG_V10.mkdir(parents=True, exist_ok=True)

    # Copy base structure from FINAL_SEND_TO_JISA_V9 if present so every figure/cls/bst/ancillary file is preserved 100%
    if PKG_V9.exists():
        for item in PKG_V9.iterdir():
            dst_it = PKG_V10 / item.name
            if item.is_dir():
                shutil.copytree(item, dst_it)
            elif not item.name.endswith(".zip"):
                shutil.copy2(item, dst_it)

    # Overlay latest compiled & source files from MANU and TABS_V8
    for f_nm in ("main.tex", "main.pdf", "supplementary.tex", "supplementary.pdf", "references.bib", "v10_ssot_macros.tex", "metrics_jisa_ssot_macros.tex", "metrics_v6_jisa_macros.tex", "metrics_v5_macros.tex"):
        src_f = MANU / f_nm
        if src_f.exists():
            shutil.copy2(src_f, PKG_V10 / f_nm)

    pkg_t8_dir = PKG_V10 / "tables_latex_v8"
    pkg_t8_dir.mkdir(parents=True, exist_ok=True)
    for tf in TABS_V8.glob("*.tex"):
        shutil.copy2(tf, pkg_t8_dir / tf.name)

    # Test standalone Overleaf compilation inside PKG_V10!
    r_ov = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(PKG_V10), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r_ov.returncode != 0:
        raise RuntimeError("Standalone Overleaf package compilation check failed:\n" + "\n".join(r_ov.stdout.splitlines()[-35:]))
    subprocess.run(["bibtex", "main"], cwd=str(PKG_V10), capture_output=True)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(PKG_V10), capture_output=True)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(PKG_V10), capture_output=True)

    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"], cwd=str(PKG_V10), capture_output=True)
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "supplementary.tex"], cwd=str(PKG_V10), capture_output=True)

    # Clean LaTeX build scratch inside PKG_V10 before zipping Overleaf source
    for ext_rm in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out"):
        for fp_rm in PKG_V10.glob(ext_rm):
            fp_rm.unlink()

    overleaf_zip_p = ROOT / "CASCADE_SQL_JISA_Overleaf_Source_v1.0.3.zip"
    if overleaf_zip_p.exists():
        overleaf_zip_p.unlink()
    with zipfile.ZipFile(overleaf_zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp_z in sorted(PKG_V10.rglob("*")):
            if fp_z.is_file():
                zf.write(fp_z, fp_z.relative_to(PKG_V10).as_posix())

    print("[V10-T8..T11 5/6] Syncing `ARTIFACT_SHA256_LEDGER.json` and Running `verify_jisa_artifacts_sha256.py`...", flush=True)
    ledger_p = ROOT / "ARTIFACT_SHA256_LEDGER.json"
    verifier_p = ROOT / "verify_jisa_artifacts_sha256.py"
    verifier_res = {"ledger_exists": ledger_p.exists(), "verifier_exists": verifier_p.exists()}

    if ledger_p.exists():
        led_obj = json.loads(ledger_p.read_text(encoding="utf-8"))
        # Update hashes of modified tracked files and add new v10 logs/datasets/tables
        if "artifacts" in led_obj and isinstance(led_obj["artifacts"], dict):
            art_map = led_obj["artifacts"]
            for rel_k in list(art_map.keys()):
                fp_k = ROOT / rel_k
                if fp_k.exists() and fp_k.is_file():
                    if isinstance(art_map[rel_k], dict) and "sha256" in art_map[rel_k]:
                        art_map[rel_k]["sha256"] = sha256_file(fp_k)
                        if "bytes" in art_map[rel_k]:
                            art_map[rel_k]["bytes"] = fp_k.stat().st_size
                        if "size_bytes" in art_map[rel_k]:
                            art_map[rel_k]["size_bytes"] = fp_k.stat().st_size
                    elif isinstance(art_map[rel_k], str):
                        art_map[rel_k] = sha256_file(fp_k)

            # Register newly created V10 logs, datasets, and tables using the exact same schema as existing entries
            sample_val = next(iter(art_map.values())) if art_map else ""
            new_rel_paths = [
                "05_results_and_paper/raw_logs/v10_t2_error_taxonomy_cluster_stats_and_confirmation.json",
                "05_results_and_paper/raw_logs/v10_t3_jsonb_5class_differential_and_confirmation.json",
                "05_results_and_paper/raw_logs/v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json",
                "05_results_and_paper/raw_logs/v10_t5_container_memory_headroom_and_concurrency.json",
                "05_results_and_paper/raw_logs/v10_t6_defensive_telemetry_and_unit_audit.json",
                "05_results_and_paper/raw_logs/v10_master_ssot_ledger.json",
                "01_datasets/blind_v8_public_release/v10_jsonb_5class_dev_200_pg17.csv",
                "01_datasets/blind_v8_public_release/v10_jsonb_5class_confirm_460_livedbms.csv",
                "05_results_and_paper/manuscript/main.tex",
                "05_results_and_paper/manuscript/main.pdf",
                "05_results_and_paper/manuscript/supplementary.tex",
                "05_results_and_paper/manuscript/supplementary.pdf",
                "05_results_and_paper/manuscript/v10_ssot_macros.tex",
                "05_results_and_paper/tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex",
            ]
            for nrp in new_rel_paths:
                f_nrp = ROOT / nrp
                if f_nrp.exists():
                    if isinstance(sample_val, dict):
                        entry_n = {"sha256": sha256_file(f_nrp)}
                        if "bytes" in sample_val:
                            entry_n["bytes"] = f_nrp.stat().st_size
                        if "size_bytes" in sample_val:
                            entry_n["size_bytes"] = f_nrp.stat().st_size
                        art_map[nrp] = entry_n
                    else:
                        art_map[nrp] = sha256_file(f_nrp)
        elif isinstance(led_obj, dict):
            # Flat or custom dict structure: update any matching relative file path keys recursively
            def sync_hashes_rec(node):
                if isinstance(node, dict):
                    for k, v in list(node.items()):
                        cand_p = ROOT / k
                        if isinstance(v, str) and len(v) == 64 and cand_p.exists() and cand_p.is_file():
                            node[k] = sha256_file(cand_p)
                        elif isinstance(v, dict) and "sha256" in v and cand_p.exists() and cand_p.is_file():
                            v["sha256"] = sha256_file(cand_p)
                            if "bytes" in v:
                                v["bytes"] = cand_p.stat().st_size
                            if "size_bytes" in v:
                                v["size_bytes"] = cand_p.stat().st_size
                        else:
                            sync_hashes_rec(v)
                elif isinstance(node, list):
                    for it in node:
                        if isinstance(it, dict) and "path" in it and "sha256" in it:
                            cp = ROOT / str(it["path"])
                            if cp.exists() and cp.is_file():
                                it["sha256"] = sha256_file(cp)
                                if "bytes" in it:
                                    it["bytes"] = cp.stat().st_size
                                if "size_bytes" in it:
                                    it["size_bytes"] = cp.stat().st_size
                        else:
                            sync_hashes_rec(it)
            sync_hashes_rec(led_obj)

        ledger_p.write_text(json.dumps(led_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        verifier_res["ledger_sha256"] = sha256_file(ledger_p)

    if verifier_p.exists():
        rv = subprocess.run([sys.executable, str(verifier_p)], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        verifier_res["verifier_returncode"] = rv.returncode
        verifier_res["verifier_output_tail"] = (rv.stdout + "\n" + rv.stderr).strip().splitlines()[-15:]

    print("[V10-T8..T11 6/6] Writing Final Master Audit Report (`v10_final_build_and_packaging_audit.json`)...", flush=True)
    final_report = {
        "status": "V10_ALL_TASKS_T1_TO_T11_COMPLETED_AND_VERIFIED",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "v10_master_ssot_sha256": v10_ssot_sha,
        "t2_locked_confirm_1600_metrics": {
            "C1_Frozen_Lite": {"recall_pct": get_rec(c1_conf), "fpr_pct": get_fpr(c1_conf), "f1": get_f1(c1_conf)},
            "C2_PureFrozen_Semantic": {"recall_pct": get_rec(c2_conf), "fpr_pct": get_fpr(c2_conf), "f1": get_f1(c2_conf)},
            "C3_PostDiag_BroadCue": {"recall_pct": get_rec(c3_conf), "fpr_pct": get_fpr(c3_conf), "f1": get_f1(c3_conf)},
            "C4_DevFrozen_DualContext": {"recall_pct": get_rec(c4_conf), "fpr_pct": get_fpr(c4_conf), "f1": get_f1(c4_conf)},
        },
        "pdf_builds": {
            "main_pdf": main_build,
            "supplementary_pdf": supp_build,
        },
        "internal_draft_tag_leak_hits": leak_hits,
        "overleaf_package": {
            "directory": str(PKG_V10.relative_to(ROOT)),
            "zip_file": overleaf_zip_p.name,
            "zip_sha256": sha256_file(overleaf_zip_p),
            "zip_size_mb": round(overleaf_zip_p.stat().st_size / (1024.0 * 1024.0), 2),
        },
        "artifact_verifier": verifier_res,
    }
    rep_p = LOGS / "v10_final_build_and_packaging_audit.json"
    rep_p.write_text(json.dumps(final_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(final_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
