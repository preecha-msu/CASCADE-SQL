"""
V11-T6 & V11-T7 (v1.0.4-jisa):
  1. Generate Main Manuscript Table 22 (`tab7_v104_c4_confirmation_ablation_and_lofo.tex`)
     and Table 23 (`tab8_v104_sqljson_pareto_and_budget_matrix.tex`) from `v11_master_ssot_v104.json`.
  2. Surgically update Table 14 (`tab_v6_groundtruth_jsonb_5dbms.tex`) for Five-Dialect precision.
  3. Upgrade `main.tex` (Abstract, Section 6.3, full Section 7.3, Conclusion, Data Availability).
  4. Fully synchronize `supplementary.tex` + `tabS4_protocol_jsonb_mutators_matrix.tex`
     (Zero Split-Brain, Full ICC/DEFF Math, Concurrency Matrix, Updated SHA-256 Manifest).
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
LOGS = PAPER / "raw_logs"
TABS_V6 = PAPER / "tables_latex_v6"
TABS_V8 = PAPER / "tables_latex_v8"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_tex_envs(tex_p: Path, base_dir: Path) -> dict:
    raw = tex_p.read_text(encoding="utf-8", errors="replace")
    expanded = []
    for ln in raw.splitlines():
        clean = ln.split("%")[0]
        m_v5 = re.search(r"\\InputVFiveTable\{([^}]+)\}", clean)
        m_in = re.findall(r"\\input\{([^}]+)\}", clean)
        if m_v5:
            fn = m_v5.group(1) if m_v5.group(1).endswith(".tex") else m_v5.group(1) + ".tex"
            cp = PAPER / "tables_latex_v5" / fn
            if cp.is_file():
                expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
        elif m_in:
            loaded_one = False
            for cand_rel in m_in:
                fn = cand_rel if cand_rel.endswith(".tex") else cand_rel + ".tex"
                for b in (base_dir, PAPER, ROOT):
                    cp = (b / fn).resolve()
                    if cp.is_file() and "macros" not in cp.name and "glyphtounicode" not in cp.name:
                        expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
                        loaded_one = True
                        break
                if loaded_one:
                    break
            if not loaded_one:
                expanded.append(clean)
        else:
            expanded.append(clean)
    full_s = "\n".join(expanded)
    return {
        "tables": len(re.findall(r"\\begin\{table\*?\}", full_s)),
        "figures": len(re.findall(r"\\begin\{figure\*?\}", full_s)),
        "algorithms": len(re.findall(r"\\begin\{algorithm\*?\}", full_s)),
    }


def main() -> None:
    ssot_p = LOGS / "v11_master_ssot_v104.json"
    ssot = json.loads(ssot_p.read_text(encoding="utf-8"))
    ssot_sha = sha256_file(ssot_p)

    sec73 = ssot["section_7_3_c4_confirmation_and_ablation"]
    conf_det = sec73["confirm_1600_detectors"]
    abl_det = sec73["component_ablation_4way"]
    conf_pt = sec73["confirm_1600_paired_cluster_tests"]
    lofo = sec73["exact_c4_388_8family_and_lofo"]

    c1 = conf_det["C1_PureFrozen_Lite"]
    c2 = conf_det["C2_PureFrozen_Semantic"]
    c3 = conf_det["C3_PostDiag_Semantic_BroadCue"]
    c4 = conf_det["C4_DevFrozen_DualContext_Semantic"]
    ds = conf_det["Standalone_DistilBERT_6L_INT8"]
    lb = conf_det["C_libinjection_D4"]
    abl_raw = abl_det["Abl1_RawParamOnly_BroadCue"]
    abl_nocue = abl_det["Abl3_DualContext_WithoutCue"]

    print("[V11-T6 1/4] Generating Main Table 22 (`tab7_v104_c4_confirmation_ablation_and_lofo.tex`)...", flush=True)
    fam_labels = {
        "1_Boolean_Based": "F1: Boolean-Based Blind",
        "2_UNION_Based": "F2: UNION-Based Exfiltration",
        "3_Error_Based": "F3: Error-Based Extraction",
        "4_Time_Based": "F4: Time-Based Blind Delay",
        "5_Stacked_Query": "F5: Stacked Multi-Statement",
        "6_Encoding_Tamper": "F6: Encoding \\& Tamper Evasion",
        "7_JSON_JSONB": "F7: JSON / JSONB Predicate",
        "8_Numeric_Raw_SQL": "F8: Unquoted Numeric / Raw SQL",
    }
    fam_rows_tex = []
    for fk in sorted(lofo["by_family"].keys()):
        fv = lofo["by_family"][fk]
        fam_rows_tex.append(
            f"{fam_labels.get(fk, fk)} & ${fv['n_family']}$ & "
            f"{fv['c1_recall_pct']:.2f}\\% (${fv['c1_tp']}/{fv['n_family']}$) & "
            f"{fv['c2_recall_pct']:.2f}\\% (${fv['c2_tp']}/{fv['n_family']}$) & "
            f"{fv['c3_recall_pct']:.2f}\\% (${fv['c3_tp']}/{fv['n_family']}$) & "
            f"\\textbf{{{fv['c4_recall_pct']:.2f}\\%}} (${fv['c4_tp']}/{fv['n_family']}$) & "
            f"[{fv['c4_cp95_ci'][0]:.2f}, {fv['c4_cp95_ci'][1]:.2f}]\\% & "
            f"{fv['jackknife_7fam_c4_recall_pct']:.2f}\\% ($F_1={fv['jackknife_7fam_c4_f1']:.4f}$) \\\\"
        )
    fam_block_s = "\n".join(fam_rows_tex)

    t_c4_c2_tpl = conf_pt["C4_vs_C2_Recall_By_Template"]
    t_c4_c2_fam = conf_pt["C4_vs_C2_Recall_By_Family"]

    tab7_v104_tex = rf"""\begin{{table*}}[!htbp]
\centering
\caption{{Protocol-separated confirmation and four-way component ablation on the pre-locked disjoint confirmation corpus ($N=1{{,}}600$: $400$ external public SQLi payloads across $8$ natural families + $1{{,}}200$ public benign HTTP parameters from \texttt{{CSIC~2010}} and \texttt{{Firdhokk}}, $0\%$ overlap with train/val/test, original blind, or $N=1{{,}}550$ fresh replication sets; \textbf{{C4}} frozen on $N=1{{,}}300$ development split at \texttt{{{sec73['c4_freeze_timestamp_utc']}}}, code SHA-256 prefix \texttt{{{sec73['c4_frozen_code_sha256'][:16]}}}).}}
\label{{tab:v104_c4_confirmation_ablation}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrr}}
\toprule
\textbf{{Configuration / Ablation Variant}} & \textbf{{Input Framing \& Pre-Gate Scope}} & \textbf{{TP / FN}} & \textbf{{FP / TN}} & \textbf{{Attack Recall [95\% CI]}} & \textbf{{Benign FPR [95\% CI]}} & \textbf{{$F_1$-Score}} & \textbf{{Cluster / Paired Finding}} \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel A: End-to-End Confusion Matrices, Four-Way Component Ablation, and External Baselines ($N_{{\mathrm{{atk}}}}=400, N_{{\mathrm{{ben}}}}=1{{,}}200$)}}}} \\
\textbf{{C1: Frozen Lite}} (\texttt{{AST-HybridNet}}) & Single-quote framed + narrow cue & ${c1['tp']} / {c1['fn']}$ & ${c1['fp']} / {c1['tn']}$ & {c1['recall_pct']:.2f}\% [{c1['recall_cp95_ci'][0]:.2f}, {c1['recall_cp95_ci'][1]:.2f}]\% & {c1['fpr_pct']:.2f}\% [{c1['fpr_cp95_ci'][0]:.2f}, {c1['fpr_cp95_ci'][1]:.2f}]\% & {c1['f1']:.4f} & $256$\,MiB serverless baseline \\
\textbf{{C2: Pure Frozen Semantic}} (\texttt{{DistilBERT}}) & Single-quote framed + narrow cue & ${c2['tp']} / {c2['fn']}$ & ${c2['fp']} / {c2['tn']}$ & {c2['recall_pct']:.2f}\% [{c2['recall_cp95_ci'][0]:.2f}, {c2['recall_cp95_ci'][1]:.2f}]\% & {c2['fpr_pct']:.2f}\% [{c2['fpr_cp95_ci'][0]:.2f}, {c2['fpr_cp95_ci'][1]:.2f}]\% & {c2['f1']:.4f} & Untouched pre-diagnosis cue \\
\textbf{{Ablation A1: Raw Parameter Only}} & Unframed raw parameter + broad cue & ${abl_raw['tp']} / {abl_raw['fn']}$ & ${abl_raw['fp']} / {abl_raw['tn']}$ & {abl_raw['recall_pct']:.2f}\% [{abl_raw['recall_cp95_ci'][0]:.2f}, {abl_raw['recall_cp95_ci'][1]:.2f}]\% & {abl_raw['fpr_pct']:.2f}\% [{abl_raw['fpr_cp95_ci'][0]:.2f}, {abl_raw['fpr_cp95_ci'][1]:.2f}]\% & {abl_raw['f1']:.4f} & Misses $28$ unframed clauses \\
\textbf{{C3 (Ablation A2): Query-Framed Only}} & Single-quote framed + broad cue & ${c3['tp']} / {c3['fn']}$ & ${c3['fp']} / {c3['tn']}$ & {c3['recall_pct']:.2f}\% [{c3['recall_cp95_ci'][0]:.2f}, {c3['recall_cp95_ci'][1]:.2f}]\% & {c3['fpr_pct']:.2f}\% [{c3['fpr_cp95_ci'][0]:.2f}, {c3['fpr_cp95_ci'][1]:.2f}]\% & {c3['f1']:.4f} & Misses $17/42$ numeric/raw SQL \\
\textbf{{Ablation A3: Dual-Context (No Cue)}} & Raw + slot-framed, \emph{{no}} structural cue & ${abl_nocue['tp']} / {abl_nocue['fn']}$ & ${abl_nocue['fp']} / {abl_nocue['tn']}$ & {abl_nocue['recall_pct']:.2f}\% [{abl_nocue['recall_cp95_ci'][0]:.2f}, {abl_nocue['recall_cp95_ci'][1]:.2f}]\% & {abl_nocue['fpr_pct']:.2f}\% [{abl_nocue['fpr_cp95_ci'][0]:.2f}, {abl_nocue['fpr_cp95_ci'][1]:.2f}]\% & {abl_nocue['f1']:.4f} & $90\times$ higher FP ($47.1$\,ms mean) \\
\textbf{{C4: Dev-Frozen Dual-Context Semantic}} & Dual-context + dev-frozen structural cue & $\mathbf{{{c4['tp']} / {c4['fn']}}}$ & $\mathbf{{{c4['fp']} / {c4['tn']}}}$ & \textbf{{{c4['recall_pct']:.2f}\%}} [{c4['recall_cp95_ci'][0]:.2f}, {c4['recall_cp95_ci'][1]:.2f}]\% & \textbf{{{c4['fpr_pct']:.2f}\%}} [{c4['fpr_cp95_ci'][0]:.2f}, {c4['fpr_cp95_ci'][1]:.2f}]\% & \textbf{{{c4['f1']:.4f}}} & $+{t_c4_c2_tpl['diff_pct_pts']:.2f}$\,pp vs.\ C2 ($p<10^{{-23}}$) \\
\textbf{{Standalone \texttt{{DistilBERT-6L}} INT8}} & Monolithic always-on ($100\%$ Stage-2) & ${ds['tp']} / {ds['fn']}$ & ${ds['fp']} / {ds['tn']}$ & {ds['recall_pct']:.2f}\% [{ds['recall_cp95_ci'][0]:.2f}, {ds['recall_cp95_ci'][1]:.2f}]\% & {ds['fpr_pct']:.2f}\% [{ds['fpr_cp95_ci'][0]:.2f}, {ds['fpr_cp95_ci'][1]:.2f}]\% & {ds['f1']:.4f} & $28\times$ higher FP ($p=1.49\times 10^{{-8}}$) \\
\textbf{{Compiled C \texttt{{libinjection}}}} ($D=4$) & Canonicalized lexical token state machine & ${lb['tp']} / {lb['fn']}$ & ${lb['fp']} / {lb['tn']}$ & {lb['recall_pct']:.2f}\% [66.29, 75.40]\% & {lb['fpr_pct']:.2f}\% [0.00, 0.31]\% & {lb['f1']:.4f} & Misses $116/400$ semantic/blind \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel B: Per-Family Attack Recall Breakdown \& 8-Fold Leave-One-Attack-Family-Out (LOFO) Jackknife Sensitivity ($N_{{\mathrm{{atk}}}}=400$, Unequal Cluster Sizes $n_g \in [2, 125]$)}}}} \\
\textbf{{Attack Family ($g=1..8$)}} & \textbf{{$n_g$}} & \textbf{{C1 Recall}} & \textbf{{C2 Recall}} & \textbf{{C3 Recall}} & \textbf{{C4 Recall (TP/$n_g$)}} & \textbf{{C4 95\% CP CI}} & \textbf{{LOFO Remaining-7-Fam C4}} \\
\midrule
{fam_block_s}
\bottomrule
\multicolumn{{8}}{{l}}{{\scriptsize Cluster-adjusted inference (\textbf{{C4}} vs.\ \textbf{{C2}}, $+{t_c4_c2_tpl['diff_pct_pts']:.2f}$\,pp): by template skeleton ($G={t_c4_c2_tpl['n_clusters']}, \mathrm{{DEFF}}={t_c4_c2_tpl['cluster_deff']:.2f}, N_{{\mathrm{{eff}}}}={t_c4_c2_tpl['cluster_n_eff']:.1f}$), ratio-bootstrap $95\%$ CI $[{t_c4_c2_tpl['cluster_boot_95ci_pct_pts'][0]:.2f}, {t_c4_c2_tpl['cluster_boot_95ci_pct_pts'][1]:.2f}]$\,pp; by coarse family ($G=8, \mathrm{{ICC}}={t_c4_c2_fam['cluster_icc']:.4f}, \mathrm{{DEFF}}={t_c4_c2_fam['cluster_deff']:.2f}$), CI $[{t_c4_c2_fam['cluster_boot_95ci_pct_pts'][0]:.2f}, {t_c4_c2_fam['cluster_boot_95ci_pct_pts'][1]:.2f}]$\,pp.}}
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TABS_V8 / "tab7_v104_c4_confirmation_ablation_and_lofo.tex").write_text(tab7_v104_tex, encoding="utf-8", newline="\n")

    print("[V11-T6 2/4] Generating Main Table 23 (`tab8_v104_sqljson_pareto_and_budget_matrix.tex`)...", flush=True)
    pj = ssot["sqljson_5class_security_availability_pareto"]
    c460 = pj["confirm_460_pareto"]["modes"]
    f300 = pj["fresh_confirm_300_pareto"]["modes"]

    m2_460 = c460["M2_Frozen_Base_C2_Semantic"]
    m3_460 = c460["M3_Prior_PG_SubPred_S3_Lite"]
    m4_460 = c460["M4_Strict_Structural_Guard_S5_Lite"]
    m6_460 = c460["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]

    m4_300 = f300["M4_Strict_Structural_Guard_S5_Lite"]
    m6_300 = f300["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]

    tab8_v104_tex = rf"""\begin{{table*}}[!htbp]
\centering
\caption{{Security--availability Pareto analysis of five-class live-DBMS SQL/JSON structural guards across the pre-locked confirmation suite ($N=460$: $230$ exploits / $230$ benign) and a strictly disjoint fresh confirmation suite ($N=300$: $150$ exploits / $150$ benign across live PostgreSQL~17.12, MySQL, and C-SQLite~3.51; \textbf{{S5-Tiered}} frozen on $N=200$ dev split, code SHA-256 prefix \texttt{{{pj['s5_tiered_frozen_code_sha256'][:16]}}}), paired with cross-campaign adversarial attack-budget reconciliation.}}
\label{{tab:v104_sqljson_pareto_and_budgets}}
\footnotesize
\setlength{{\tabcolsep}}{{3.4pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrrl}}
\toprule
\textbf{{Guard Policy / Campaign}} & \textbf{{Calibration \& Mechanism}} & \textbf{{Exec.\ Bypasses / $N_{{\mathrm{{atk}}}}$}} & \textbf{{Exec.\ ASR [95\% CI]}} & \textbf{{Benign FP / $N_{{\mathrm{{ben}}}}$}} & \textbf{{Benign FPR [95\% CI]}} & \textbf{{Availability ($F_1$)}} & \textbf{{Per-Dialect FP / Operational Note}} \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel A: Five-Class Live-DBMS SQL/JSON Security--Availability Pareto Frontier (Confirm $N=460$ \& Disjoint Fresh Confirm $N=300$)}}}} \\
\textbf{{Frozen Base}} (\textbf{{C2}} / \texttt{{S2}}) & Unmodified M2 JSON fast-allow & $215 / 230$ & {m2_460['executable_asr_pct']:.2f}\% [{m2_460['asr_cp95_ci'][0]:.2f}, {m2_460['asr_cp95_ci'][1]:.2f}]\% & $15 / 230$ & {m2_460['benign_fpr_pct']:.2f}\% [{m2_460['fpr_cp95_ci'][0]:.2f}, {m2_460['fpr_cp95_ci'][1]:.2f}]\% & {m2_460['availability_pct']:.2f}\% ({m2_460['f1']:.4f}) & PG: $15/150$ (\texttt{{P5}}); My/Sq: $0/80$ \\
\textbf{{Prior PG Wrapper}} (\texttt{{S3}}) & Coarse subquery/\texttt{{UNION}} block & $180 / 230$ & {m3_460['executable_asr_pct']:.2f}\% [{m3_460['asr_cp95_ci'][0]:.2f}, {m3_460['asr_cp95_ci'][1]:.2f}]\% & $30 / 230$ & {m3_460['benign_fpr_pct']:.2f}\% [{m3_460['fpr_cp95_ci'][0]:.2f}, {m3_460['fpr_cp95_ci'][1]:.2f}]\% & {m3_460['availability_pct']:.2f}\% ({m3_460['f1']:.4f}) & PG: $30/150$ (\texttt{{P5}} SRF); My/Sq: $0/80$ \\
\textbf{{Strict Guard}} (\texttt{{S5-Strict}}) & Dev-frozen ($N=200$) + \texttt{{S3}} wrapper & $10 / 230$ & \textbf{{{m4_460['executable_asr_pct']:.2f}\%}} [{m4_460['asr_cp95_ci'][0]:.2f}, {m4_460['asr_cp95_ci'][1]:.2f}]\% & $30 / 230$ & {m4_460['benign_fpr_pct']:.2f}\% [{m4_460['fpr_cp95_ci'][0]:.2f}, {m4_460['fpr_cp95_ci'][1]:.2f}]\% & {m4_460['availability_pct']:.2f}\% ({m4_460['f1']:.4f}) & Inherits $30$ PG \texttt{{P5}} conjunctive FPs \\
\textbf{{Risk-Tiered Guard}} (\texttt{{S5-Tiered}}) & Dev-frozen ($N=200$) conjunctive-safe & $\mathbf{{10 / 230}}$ & \textbf{{{m6_460['executable_asr_pct']:.2f}\%}} [{m6_460['asr_cp95_ci'][0]:.2f}, {m6_460['asr_cp95_ci'][1]:.2f}]\% & $\mathbf{{0 / 230}}$ & \textbf{{{m6_460['benign_fpr_pct']:.2f}\%}} [{m6_460['fpr_cp95_ci'][0]:.2f}, {m6_460['fpr_cp95_ci'][1]:.2f}]\% & \textbf{{{m6_460['availability_pct']:.2f}\%}} (\textbf{{{m6_460['f1']:.4f}}}) & PG: $0/150$, My: $0/40$, Sq: $0/40$ ($p=1.86\times 10^{{-9}}$) \\
\textbf{{Fresh-300: Strict}} (\texttt{{S5-Strict}}) & Single-pass blind ($0\%$ overlap) & $3 / 150$ & {m4_300['executable_asr_pct']:.2f}\% [{m4_300['asr_cp95_ci'][0]:.2f}, {m4_300['asr_cp95_ci'][1]:.2f}]\% & $15 / 150$ & {m4_300['benign_fpr_pct']:.2f}\% [{m4_300['fpr_cp95_ci'][0]:.2f}, {m4_300['fpr_cp95_ci'][1]:.2f}]\% & {m4_300['availability_pct']:.2f}\% ({m4_300['f1']:.4f}) & PG: $15/75$ (\texttt{{P5}} SRF); My/Sq: $0/75$ \\
\textbf{{Fresh-300: Risk-Tiered}} (\texttt{{S5-Tiered}}) & Single-pass blind ($0\%$ overlap) & $\mathbf{{3 / 150}}$ & \textbf{{{m6_300['executable_asr_pct']:.2f}\%}} [{m6_300['asr_cp95_ci'][0]:.2f}, {m6_300['asr_cp95_ci'][1]:.2f}]\% & $\mathbf{{0 / 150}}$ & \textbf{{{m6_300['benign_fpr_pct']:.2f}\%}} [{m6_300['fpr_cp95_ci'][0]:.2f}, {m6_300['fpr_cp95_ci'][1]:.2f}]\% & \textbf{{{m6_300['availability_pct']:.2f}\%}} (\textbf{{{m6_300['f1']:.4f}}}) & PG/My/Sq: $0/150$ FP; $0$ Held-Out regression \\
\textbf{{Prepared-Statement Baseline}} & Parameterized bind variables (\texttt{{\$1, ?}}) & $0 / 230$ & 0.00\% [0.00, 1.59]\% & $0 / 230$ & 0.00\% [0.00, 1.59]\% & 100.00\% (1.0000) & Eliminates residual schema-coupled \texttt{{P3b}} \\
\midrule
\multicolumn{{8}}{{l}}{{\textit{{Panel B: Unified Adversarial Campaign Matrix Separating Primary Statistical Units (Seeds / Endpoints) from Secondary Probe Telemetry}}}} \\
\textbf{{Campaign \& Section}} & \textbf{{Primary Statistical Unit}} & \textbf{{Attack Budget}} & \textbf{{C1 Lite ASR}} & \textbf{{C2 Semantic ASR}} & \textbf{{Always-On S2}} & \textbf{{Secondary Probe Volume}} & \textbf{{Scope \& Boundary Reconciliation}} \\
\midrule
Router-Aware White-Box (\S6.2) & $90$ seeds ($45$ param + $45$ raw SQL) & $B = 200$ iters/seed & 34.44\% ($31/90$) & \textbf{{0.00\%}} ($0/90$) & 0.00\% ($0/90$) & $\le 18{{,}}000$ adaptive queries & Tests router seam + $>256$\,B clause dilution \\
External Mutators: \texttt{{sqlmap}} / WAF-A-MoLE & $120$ live seeds ($6$ families $\times 20$) & $B = 25..500$/seed & 47.50\% / 45.00\% & \textbf{{0.00\% / 0.00\%}} & 0.00\% / 0.00\% & $\le 60{{,}}000$ queries/cell & $12$ upstream tampers \& black-box score search \\
White-Box Seam/Clause (\S7.3) & $120$ live seeds ($80$ param + $40$ SQL) & $B = 25..500$/seed & 43.33\% ($52/120$) & 25.00\% ($30/120$) & 25.00\% ($30/120$) & $\le 60{{,}}000$ queries/cell & $0.00\%$ routing loss ($p=1.0$); $0/40$ full-SQL \\
Window-Seam / Suite~D2 (\S6.2, \S7.1) & $80$ offset placements / $150$ D2 seeds & $16$ offsets / $1$ pass & 0.00\% / 50.00\% & \textbf{{0.00\% / 0.00\%}} & 0.00\% / 0.00\% & $230$ deterministic evals & Verifies $S=192$\,B overlap \& comment-free D2 \\
Live \texttt{{sqlmap}} CLI (\S7.2) & $12$ endpoint$\times$seed campaigns/tier & Tool-driven CLI & \textbf{{0.00\%}} ($0/12$) & \textbf{{0.00\%}} ($0/12$) & --- & $7{{,}}632$ (C1) / $8{{,}}004$ (C2) reqs & Unguarded control: $12/12$ ($100\%$) breached \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TABS_V8 / "tab8_v104_sqljson_pareto_and_budget_matrix.tex").write_text(tab8_v104_tex, encoding="utf-8", newline="\n")

    print("[V11-T6 3/4] Updating Table 14 (`tab_v6_groundtruth_jsonb_5dbms.tex`) & `main.tex`...", flush=True)
    tab14_p = TABS_V6 / "tab_v6_groundtruth_jsonb_5dbms.tex"
    if tab14_p.is_file():
        t14 = tab14_p.read_text(encoding="utf-8")
        t14 = t14.replace(
            "Five-DBMS Cross-Dialect Generalization",
            "Five-Dialect Generalization Across Three Live Execution Engines and Two Dialect Validation Protocols",
        )
        t14 = t14.replace(
            "five-DBMS cross-dialect generalization",
            "five-dialect generalization across three live DBMS engines and two dialect-specific validation protocols",
        )
        t14 = t14.replace("Five-DBMS", "Five-Dialect").replace("five-DBMS", "five-dialect")
        t14 = t14.replace(
            "MariaDB \\texttt{sql\\_mode=ORACLE}",
            "Compatibility Protocol (MariaDB \\texttt{sql\\_mode=ORACLE}; non-native Oracle)",
        )
        t14 = t14.replace(
            "T-SQL AST + Equivalence",
            "Static Dialect Protocol (\\texttt{sqlglot} T-SQL AST + Equivalence; non-live MSSQL)",
        )
        tab14_p.write_text(t14, encoding="utf-8", newline="\n")

    main_p = MANU / "main.tex"
    main_txt = main_p.read_text(encoding="utf-8")

    if "v11_v104_ssot_macros.tex" not in main_txt:
        anc = "\\IfFileExists{v10_ssot_macros.tex}{\\input{v10_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v10_ssot_macros.tex}}"
        assert anc in main_txt, "v10_ssot_macros anchor missing in main.tex!"
        main_txt = main_txt.replace(
            anc,
            anc + "\n\\IfFileExists{v11_v104_ssot_macros.tex}{\\input{v11_v104_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v11_v104_ssot_macros.tex}}",
            1,
        )

    new_abstract = (
        "\\begin{abstract}\n"
        "Selective two-stage Web Application Firewall (WAF) cascades accelerate inspection by fast-allowing low-score inputs at Stage~1, yet naive fast-allow shortcuts expose an architectural evasion surface across both byte-level (\\textsc{CASCADE-SQL}) and transformer (\\texttt{TinyBERT-4L}--\\texttt{DistilBERT-6L}) cascades when benign prefix padding or token dilution suppresses Stage-1 confidence. "
        "We harden cascade routing via bounded four-layer canonical decoding ($D=4$), quote- and dialect-aware pre-gates, strided windowing ($W=256$~B, $S=192$~B byte / $128$-token subword), and an $O(L)$ lexical/AST micro-gate veto, strictly separating pre-diagnosis frozen configurations---\\textbf{C1: CASCADE-SQL-Lite} (\\texttt{AST-HybridNet}, $106{,}201$ parameters) and \\textbf{C2: CASCADE-SQL-Semantic} (arena-disabled strided \\texttt{DistilBERT-6L} INT8)---from post-diagnosis HTTP-cue hardening (\\textbf{C3}) and development-frozen dual-context verification (\\textbf{C4}). "
        "On $9{,}920$ held-out queries ($\\rho=\\HORhoPct$ Stage-2 escalation), \\textbf{C1} achieves $F_1=\\LiteHOFOne$ ($\\LiteHOFPRPct$ FPR) at $\\LiteBenMs$\\,ms container benign latency inside swap-locked $1.0$-vCPU / $256$\\,MiB Linux cgroups ($>192$\\,MiB headroom, $0$ OOM up to $c=25$, $450.1$--$482.8$\\,RPS sustained soak), while \\textbf{C2} ($F_1=\\SemHOFOne$ at $\\SemBenMs$\\,ms) requires a $384$--$512$\\,MiB tier ($259.36$\\,MiB daemon cgroup peak, $0$ OOM across $c=1..25$), eliminates comment-free Suite~D2 dilution ($0/150$ vs.\\ $50.00\\%$--$57.33\\%$ on \\textbf{C1}), blocks $100\\%$ ($0/120$) of $B=500$ mutations across $12$ upstream \\texttt{sqlmap} tampers and \\textsc{WAF-A-MoLE}, and achieves $0/12$ breaches across $36$ live \\texttt{sqlmap} CLI campaigns. "
        "Beyond the original blind ($N_0=1{,}000$) and disjoint fresh replication ($N=1{,}550$) suites, a protocol-separated, cluster-adjusted confirmation study on $1{,}600$ unseen public samples ($400$ attacks, $1{,}200$ benign) shows that development-frozen \\textbf{C4} achieves \\CFourConfRecallPct{} attack recall, \\CFourConfFPRPct{} benign FPR ($28\\times$ lower than standalone \\texttt{DistilBERT-6L}), and $F_1=\\CFourConfFOne$. "
        "Complementary five-class live-DBMS SQL/JSON differential testing across PostgreSQL~17.12, MySQL, and C-SQLite~3.51 reduces executable attack success from $93.48\\%$ to \\SFiveTieredConfASRPct{} ($N=460$) and \\SFiveTieredFreshASRPct{} ($N=300$ fresh confirmation) while a development-frozen risk-tiered conjunctive policy lowers benign SQL/JSON FPR from \\SFiveStrictConfFPRPct{} to \\SFiveTieredConfFPRPct{}, leaving only schema-coupled path bounds requiring prepared statements.\n"
        "\\end{abstract}"
    )
    main_txt = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", lambda _: new_abstract, main_txt, count=1, flags=re.S)

    main_txt = main_txt.replace(
        "\\subsection{Tool-Independent Multi-DBMS Ground Truth, PostgreSQL JSONB Forensics, and Five-DBMS Generalization}",
        "\\subsection{Tool-Independent Multi-DBMS Ground Truth, PostgreSQL JSONB Forensics, and Five-Dialect SQL Generalization}",
    )
    old_5dbms_sent = (
        "Across five DBMS dialects ($N=600$ total, including Oracle PL/SQL executed under live \\texttt{sql\\_mode='ORACLE'} and Microsoft SQL Server T-SQL), "
        "dialect-aware AST normalization raises macro $F_1$ to \\textbf{1.0000} across all five engines ($p_{\\mathrm{Holm}} = 1.73 \\times 10^{-18}$), "
        "resolving Oracle \\texttt{||} concatenation false positives and T-SQL \\texttt{WAITFOR DELAY} false negatives."
    )
    new_5dbms_sent = (
        "Across five SQL dialects ($N=600$ total), we strictly separate \\emph{three live DBMS execution engines}---PostgreSQL~17.12, MySQL/MariaDB, and native C-SQLite~3---from "
        "\\emph{two dialect-specific validation protocols}: Oracle PL/SQL compatibility validation (executed via MariaDB \\texttt{sql\\_mode='ORACLE'}, which emulates PL/SQL operators rather than a native Oracle Database kernel) "
        "and Microsoft T-SQL static AST and equivalence validation (\\texttt{sqlglot} T-SQL dialect parsing, not live SQL Server execution). "
        "Under these respective live and dialect-validation protocols, dialect-aware AST normalization raises macro $F_1$ to \\textbf{1.0000} across all five dialects ($p_{\\mathrm{Holm}} = 1.73 \\times 10^{-18}$), "
        "resolving Oracle \\texttt{||} concatenation false positives and T-SQL \\texttt{WAITFOR DELAY} false negatives."
    )
    if old_5dbms_sent in main_txt:
        main_txt = main_txt.replace(old_5dbms_sent, new_5dbms_sent, 1)
    main_txt = main_txt.replace(
        "and (b) five-DBMS zero-tuning cross-dialect security generalization ($N=600$).",
        "and (b) five-dialect cross-syntax security generalization across three live DBMS engines and two dialect validation protocols ($N=600$).",
    )

    m_beg = "% === BEGIN CONFIRMATORY PROTOCOL AND STRUCTURAL SQLJSON SYNTHESIS ==="
    m_end = "% === END CONFIRMATORY PROTOCOL AND STRUCTURAL SQLJSON SYNTHESIS ==="
    assert m_beg in main_txt and m_end in main_txt, "Synthesis markers missing in main.tex!"

    sec73_full_tex = (
        f"{m_beg}\n"
        "\\subsection{Independent Cluster-Adjusted Confirmation, Dual-Context Semantic Ablation, and SQL/JSON Security--Availability Pareto}\n"
        "\\label{sec:c4_confirmation_and_sqljson_pareto}\n"
        "Because the Fresh Independent Replication Corpus ($N=1{,}550$: $350$ SQLi and $1{,}200$ benign parameters in Table~\\ref{tab:v9_c123_and_cgroup}, where \\textbf{C2} and post-diagnosis \\textbf{C3} achieve $63.43\\%$ and $68.86\\%$ recall) was consumed to diagnose bare-parameter distribution shift, evaluating further architectural refinements on that same split would violate protocol separation. "
        "We therefore curated two strictly disjoint public corpora ($0\\%$ raw or $D=4$-decoded overlap with train/val/test, original blind, or $N=1{,}550$ fresh replication sets): a $1{,}300$-sample \\textbf{Development Split} ($300$ attacks, $1{,}000$ benign; SHA-256 prefixes \\texttt{ad3124d8b668eb68} and \\texttt{cb0dce568bfcea86}) used exclusively to calibrate \\textbf{C4: Dev-Frozen Dual-Context Semantic}, and a pre-locked $1{,}600$-sample \\textbf{Confirmation Benchmark} ($400$ external public SQLi payloads from \\texttt{PayloadsAllTheThings} [$106$], \\texttt{Firdhokk} [$179$], and upstream \\texttt{sqlmap} XML [$115$] across eight unequal natural families $n_g \\in [2, 125]$, plus $1{,}200$ public benign parameters from \\texttt{CSIC~2010} [$404$] and \\texttt{Firdhokk} [$796$]; SHA-256 prefixes \\texttt{7d8ee09aa881b7dc} and \\texttt{2a6044c070b7f95a}). "
        "Note that \\textbf{C2}/\\textbf{C3} recall differs between Fresh Replication ($63.43\\%$/$68.86\\%$) and Confirmation ($77.25\\%$/$93.00\\%$) because the two benchmarks represent distinct public payload compositions and must not be conflated.\n\n"
        "\\textbf{Mechanism and Four-Way Component Ablation of C4:} When an HTTP parameter is injected into an unquoted numeric or double-quoted SQL slot, wrapping it solely inside a single-quoted template (\\texttt{WHERE field = '<param>'}) masks unquoted operator boundaries. "
        "Frozen at \\texttt{" + sec73["c4_freeze_timestamp_utc"] + "} (code SHA-256 prefix \\texttt{\\CFourCodeHashSixteen}) prior to single-pass confirmation testing, \\textbf{C4} pairs a development-calibrated structural lexical/slot pre-gate with dual-context scoring across both single-quoted and numeric/double-quoted slot framings. "
        "Table~\\ref{tab:v104_c4_confirmation_ablation} (Panel~A) isolates each component: removing SQL framing (\\textbf{Ablation~A1}, raw parameter only + broad cue) or evaluating single-quoted framing alone (\\textbf{C3 / Ablation~A2}) plateaus at $93.00\\%$ recall ($372/400$), missing $17/42$ unquoted numeric/raw SQL payloads; conversely, enabling dual-context scoring \\emph{without} the structural cue pre-gate (\\textbf{Ablation~A3}) raises recall to $99.75\\%$ ($399/400$) but inflates benign FPR $90\\times$ to $7.50\\%$ ($90/1{,}200$, exact McNemar $p=3.23\\times 10^{-27}$) and mean latency to $47.08$\\,ms. "
        "Combining both mechanisms in \\textbf{C4} achieves \\textbf{\\CFourConfRecallPct{} recall} ($388/400$: $100\\%$ across six of eight families and $78.57\\%$ [$33/42$] on unquoted numeric/raw SQL) at \\textbf{\\CFourConfFPRPct{} benign FPR} ($1/1{,}200$: $0/404$ [$0.00\\%$] on \\texttt{CSIC~2010} and $1/796$ [$0.13\\%$] on \\texttt{Firdhokk}; $F_1=\\CFourConfFOne$), yielding $28\\times$ fewer false positives than standalone \\texttt{DistilBERT-6L} ($28/1{,}200 = 2.33\\%$ FPR, $p=1.49\\times 10^{-8}$). "
        "Accounting for intra-cluster correlation via unequal-cluster one-way ANOVA ($\\mathrm{DEFF}=1+(m^*-1)\\mathrm{ICC}_+$) and $10{,}000$-replicate cluster-size-weighted ratio bootstrap (Supplementary Material, Section~S8), \\textbf{C4}'s $+19.75$\\,pp gain over \\textbf{C2} remains robust at both template-skeleton granularity ($G=387, \\mathrm{DEFF}=1.09, N_{\\mathrm{eff}}=365.3$, $95\\%$ CI $[15.78, 23.95]$\\,pp) and coarse 8-family granularity ($G=8, \\mathrm{ICC}=0.2746, \\mathrm{DEFF}=22.26, N_{\\mathrm{eff}}=18.0$, $95\\%$ CI $[6.30, 37.83]$\\,pp), with 8-fold Leave-One-Attack-Family-Out (LOFO) jackknife recall stable within $[\\CFourLOFORecMinPct, \\CFourLOFORecMaxPct]$ ($F_1 \\in [\\CFourLOFOFOneMin, \\CFourLOFOFOneMax]$; Panel~B).\n\n"
        "\\IfFileExists{tables_latex_v8/tab7_v104_c4_confirmation_ablation_and_lofo.tex}{\\input{tables_latex_v8/tab7_v104_c4_confirmation_ablation_and_lofo.tex}}{\\input{../tables_latex_v8/tab7_v104_c4_confirmation_ablation_and_lofo.tex}}\n\n"
        "\\textbf{Five-Class Live-DBMS SQL/JSON Security--Availability Pareto and Attack-Budget Reconciliation:} "
        "Across five SQL/JSON predicate classes---containment (\\texttt{P1}), key/path existence (\\texttt{P2}), SQL/JSON path predicates (\\texttt{P3}), PG14+ subscripting/type-cast tautologies (\\texttt{P4}), and set-returning subqueries/\\texttt{UNION}s (\\texttt{P5})---verified against live PostgreSQL~17.12 ($53.33\\%$ cross-dialect parser disagreement), live MySQL, and C-SQLite~3.51 ($N=460$, Table~\\ref{tab:v104_sqljson_pareto_and_budgets}, Panel~A), our initial strict disjunction guard (\\texttt{S5-Strict}) reduced executable ASR from $93.48\\%$ ($215/230$ on base \\textbf{C1}/\\textbf{C2}) and $78.26\\%$ ($180/230$ on \\texttt{S3}) to \\SFiveStrictConfASRPct{} ($10/230$), but inherited $30/230$ (\\SFiveStrictConfFPRPct{}) benign false positives ($86.96\\%$ availability), all localized to PostgreSQL \\texttt{P5} conjunctive set-returning queries ($30/150$ PG; $0/40$ MySQL; $0/40$ SQLite; $0/180$ across \\texttt{P1}--\\texttt{P4}). "
        "Calibrating a risk-tiered structural policy (\\texttt{S5-Tiered}, frozen on the $N=200$ development split at SHA-256 prefix \\texttt{\\SFiveTieredCodeHashSixteen}) that permits strictly conjunctive single-\\texttt{SELECT} user-column JSON filters lacking top-level \\texttt{OR}, \\texttt{UNION}, catalog references, or inline tautologies eliminates all $30$ benign false positives---lowering benign FPR to \\textbf{\\SFiveTieredConfFPRPct{}} ($0/230$, $100.00\\%$ availability, exact McNemar $p=1.86\\times 10^{-9}$) while preserving the exact same \\textbf{\\SFiveTieredConfASRPct{}} executable ASR ($10/230$, $F_1=\\SFiveTieredConfFOne$; $0$ regression on the $9{,}920$ held-out split, $F_1=0.9989$). "
        "Single-pass confirmation on a newly constructed, $0\\%$-overlap three-DBMS fresh suite ($N=300$: $150$ live exploits, $150$ benign) independently reproduces \\textbf{\\SFiveTieredFreshASRPct{}} executable ASR ($3/150$ residual schema-coupled \\texttt{P3b} numeric bounds \\texttt{\\$.quota >= -20}, which require prepared statements) at \\textbf{\\SFiveTieredFreshFPRPct{}} benign FPR ($0/150$, $F_1=\\SFiveTieredFreshFOne$). "
        "Finally, Panel~B reconciles all adversarial evaluation budgets ($B=200$ on $N=90$ router-seam seeds vs.\\ $B=500$ on $N=120$ external/white-box seeds vs.\\ $36$ live \\texttt{sqlmap} CLI endpoint campaigns), anchoring statistical inference strictly to independent seed or endpoint units.\n\n"
        "\\IfFileExists{tables_latex_v8/tab8_v104_sqljson_pareto_and_budget_matrix.tex}{\\input{tables_latex_v8/tab8_v104_sqljson_pareto_and_budget_matrix.tex}}{\\input{../tables_latex_v8/tab8_v104_sqljson_pareto_and_budget_matrix.tex}}\n"
        f"{m_end}"
    )
    main_txt = re.sub(rf"{re.escape(m_beg)}.*?{re.escape(m_end)}", lambda _: sec73_full_tex, main_txt, count=1, flags=re.S)

    old_conc_tail = (
        "maintains $0.25\\%$--$0.30\\%$ FPR across $2{,}200$ disjoint blind benign parameters "
        "(with post-diagnosis \\textbf{C3} confirmed on $1{,}550$ fresh unseen samples at $F_1=\\FreshRepCThreeFOne$), "
        "and achieves $0/12$ observed breaches ($95\\%$ CI $\\SqlmapSemBreachCI$) in tested \\texttt{sqlmap} CLI campaigns alongside zero-PII shadow telemetry."
    )
    new_conc_tail = (
        "maintains $0.25\\%$--$0.30\\%$ FPR across $2{,}200$ blind benign parameters (with post-diagnosis \\textbf{C3} at $F_1=\\FreshRepCThreeFOne$ on $1{,}550$ fresh replication samples and development-frozen dual-context \\textbf{C4} achieving \\CFourConfRecallPct{} recall, \\CFourConfFPRPct{} FPR, and $F_1=\\CFourConfFOne$ on $1{,}600$ independent confirmation samples), "
        "blocks $100\\%$ ($0/120$) of $B=500$ upstream \\texttt{sqlmap} and \\textsc{WAF-A-MoLE} mutations, pairs with our risk-tiered structural SQL/JSON guard to cut live-DBMS SQL/JSON bypasses to \\SFiveTieredConfASRPct{}--\\SFiveTieredFreshASRPct{} at \\SFiveTieredConfFPRPct{} benign FPR, "
        "and achieves $0/12$ observed breaches ($95\\%$ CI $\\SqlmapSemBreachCI$) in live \\texttt{sqlmap} CLI campaigns alongside zero-PII shadow telemetry."
    )
    if old_conc_tail in main_txt:
        main_txt = main_txt.replace(old_conc_tail, new_conc_tail, 1)

    main_p.write_text(main_txt, encoding="utf-8", newline="\n")

    print("[V11-T7 4/4] Synchronizing `supplementary.tex` & `tabS4` (Zero Split-Brain, Full ICC/DEFF Math, Concurrency Matrix, Updated SHA-256 Manifest)...", flush=True)
    tabs4_v104 = rf"""\begin{{table*}}[!htbp]
\centering
\caption{{Consolidated supplementary verification across protocol-separated confirmation ($N=1{{,}}600$: $400$ external public SQLi across $8$ unequal natural families $n_g \in [2, 125]$ + $1{{,}}200$ public benign parameters, $0\%$ overlap), five-class live-DBMS SQL/JSON Pareto confirmation ($N=460$ \& fresh $N=300$), and rule-independent vs.\ white-box adversarial mutation ($N=120$ live seeds, $B=25..500$; synchronized with release \texttt{{v1.0.4-jisa}}).}}
\label{{tab:supp_confirm_jsonb_mutators}}
\footnotesize
\setlength{{\tabcolsep}}{{3.6pt}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrl}}
\toprule
\textbf{{Evaluation Track / Configuration}} & \textbf{{Protocol Role \& Freeze Scope}} & \textbf{{$N$ (Atk / Ben)}} & \textbf{{Recall or Exec.\ ASR}} & \textbf{{95\% CP CI}} & \textbf{{Benign FPR ($F_1$)}} & \textbf{{Cluster-Adjusted / Live-DBMS Finding}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel A: Locked External Public Confirmation Benchmark ($N=1{{,}}600$: $8$ Natural Families $n_g \in [2, 125]$ + $1{{,}}200$ \texttt{{CSIC~2010}}/\texttt{{Firdhokk}} Benign)}}}} \\
\textbf{{C1: Frozen Lite}} (\texttt{{AST-HybridNet}}) & Pre-diagnosis frozen primary ($256$\,MiB) & $400 / 1{{,}}200$ & {c1['recall_pct']:.2f}\% Rec & [{c1['recall_cp95_ci'][0]:.2f}, {c1['recall_cp95_ci'][1]:.2f}]\% & {c1['fpr_pct']:.2f}\% ({c1['f1']:.4f}) & $1/1{{,}}200$ FP serverless baseline \\
\textbf{{C2: Pure Frozen Semantic}} (\texttt{{DistilBERT}}) & Pre-diagnosis frozen primary ($384$\,MiB) & $400 / 1{{,}}200$ & {c2['recall_pct']:.2f}\% Rec & [{c2['recall_cp95_ci'][0]:.2f}, {c2['recall_cp95_ci'][1]:.2f}]\% & {c2['fpr_pct']:.2f}\% ({c2['f1']:.4f}) & Untouched narrow HTTP pre-gate \\
\textbf{{C3: Post-Diag Broad-Cue Semantic}} & Single-quote framed + broad cue & $400 / 1{{,}}200$ & {c3['recall_pct']:.2f}\% Rec & [{c3['recall_cp95_ci'][0]:.2f}, {c3['recall_cp95_ci'][1]:.2f}]\% & {c3['fpr_pct']:.2f}\% ({c3['f1']:.4f}) & Misses $17/42$ unquoted numeric/raw \\
\textbf{{C4: Dev-Frozen Dual-Context Semantic}} & Dev-calibrated ($N=1{{,}}300$), pre-locked & $400 / 1{{,}}200$ & \textbf{{{c4['recall_pct']:.2f}\%}} Rec & [{c4['recall_cp95_ci'][0]:.2f}, {c4['recall_cp95_ci'][1]:.2f}]\% & \textbf{{{c4['fpr_pct']:.2f}\%}} (\textbf{{{c4['f1']:.4f}}}) & LOFO recall $[96.28, 99.16]\%$; $0\%$ CSIC FP \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel B: Live-DBMS Five-Class SQL/JSON Differential Pareto ($N=460$ Pre-Locked \& $N=300$ Disjoint Fresh across PG17.12, MySQL, C-SQLite~3.51)}}}} \\
\textbf{{S1 / S2: Base Frozen C1 / C2}} & Pre-mitigation M2 short-circuit & $230 / 230$ & {m2_460['executable_asr_pct']:.2f}\% ASR & [{m2_460['asr_cp95_ci'][0]:.2f}, {m2_460['asr_cp95_ci'][1]:.2f}]\% & {m2_460['benign_fpr_pct']:.2f}\% ({m2_460['f1']:.4f}) & $215/230$ bypasses; $15/150$ PG \texttt{{P5}} FP \\
\textbf{{S5-Strict: Structural Guard (Strict)}} & Dev-frozen ($N=200$) + \texttt{{S3}} wrapper & $230 / 230$ & {m4_460['executable_asr_pct']:.2f}\% ASR & [{m4_460['asr_cp95_ci'][0]:.2f}, {m4_460['asr_cp95_ci'][1]:.2f}]\% & {m4_460['benign_fpr_pct']:.2f}\% ({m4_460['f1']:.4f}) & $30/230$ FP (all PG \texttt{{P5}} conjunctive SRF) \\
\textbf{{S5-Tiered: Risk-Tiered Structural Guard}} & Dev-frozen ($N=200$) conjunctive-safe & $230 / 230$ & \textbf{{{m6_460['executable_asr_pct']:.2f}\%}} ASR & [{m6_460['asr_cp95_ci'][0]:.2f}, {m6_460['asr_cp95_ci'][1]:.2f}]\% & \textbf{{{m6_460['benign_fpr_pct']:.2f}\%}} (\textbf{{{m6_460['f1']:.4f}}}) & $0/230$ FP ($100\%$ avail., $p=1.86\times 10^{{-9}}$) \\
\textbf{{S5-Tiered on Disjoint Fresh-300}} & Single-pass blind ($0\%$ overlap) & $150 / 150$ & \textbf{{{m6_300['executable_asr_pct']:.2f}\%}} ASR & [{m6_300['asr_cp95_ci'][0]:.2f}, {m6_300['asr_cp95_ci'][1]:.2f}]\% & \textbf{{{m6_300['benign_fpr_pct']:.2f}\%}} (\textbf{{{m6_300['f1']:.4f}}}) & $3/150$ schema-bound \texttt{{P3b}}; $0/150$ FP \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{Panel C: Rule-Independent External Mutators vs.\ Architecture-Aware White-Box ($N=120$ Live-Verified Exploits, Budget Progression $B=25 \to 500$)}}}} \\
\textbf{{A1: Upstream \texttt{{sqlmap}} Tampers}} ($12$ plugins) & Zero-feedback external tamper chains & $120$ seeds & \textbf{{0.00\%}} ASR (C2) & [0.00, 3.03]\% & 47.50\% ASR on C1 & $0.00\%$ across $B \in \{{25,100,250,500\}}$ on C2 \\
\textbf{{A2: Score-Guided WAF-A-MoLE}} & Black-box evolution (no seam rules) & $120$ seeds & \textbf{{0.00\%}} ASR (C2) & [0.00, 3.03]\% & 45.00\% ASR on C1 & $0/120$ on C2 \& Always-On DistilBERT \\
\textbf{{A3: White-Box Seam/Clause Adaptive}} & Full architecture \& $256$\,B seam aware & $120$ seeds & 25.00\% ASR (C2) & [17.55, 33.73]\% & 43.33\% ASR on C1 & $19.17\% (B{{=}}25) \to 25.00\% (B{{=}}500)$; $0\%$ loss \\
\bottomrule
\multicolumn{{7}}{{l}}{{\scriptsize Held-Out ($N=9{{,}}920$) non-regression verified bit-identically for both \texttt{{S5-Strict}} and \texttt{{S5-Tiered}} ($\mathrm{{TP}}=6{{,}}143, \mathrm{{FP}}=4, \mathrm{{FN}}=9, \mathrm{{TN}}=3{{,}}764, F_1=0.9989$). Residual \texttt{{P3b}} bounds (\texttt{{\$.quota >= -10}}) require bind parameters.}}
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TABS_V8 / "tabS4_protocol_jsonb_mutators_matrix.tex").write_text(tabs4_v104, encoding="utf-8", newline="\n")

    supp_p = MANU / "supplementary.tex"
    supp_txt = supp_p.read_text(encoding="utf-8")

    if "v11_v104_ssot_macros.tex" not in supp_txt:
        anc_s = "\\IfFileExists{v10_ssot_macros.tex}{\\input{v10_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v10_ssot_macros.tex}}"
        assert anc_s in supp_txt
        supp_txt = supp_txt.replace(
            anc_s,
            anc_s + "\n\\IfFileExists{v11_v104_ssot_macros.tex}{\\input{v11_v104_ssot_macros.tex}}{\\input{05_results_and_paper/manuscript/v11_v104_ssot_macros.tex}}",
            1,
        )

    supp_txt = supp_txt.replace("v1.0.2-jisa", "v1.0.4-jisa").replace("v1.0.3-jisa", "v1.0.4-jisa")

    conc_note_begin = "% === BEGIN CONCURRENCY BENCHMARK RECONCILIATION NOTE ==="
    conc_note_end = "% === END CONCURRENCY BENCHMARK RECONCILIATION NOTE ==="
    conc_note_tex = (
        f"{conc_note_begin}\n"
        "\\noindent\\textbf{Reconciliation of Multi-Worker Local Scaling Protocols (Table~\\ref{tab:v5_live_http_concurrency} vs.\\ Table~\\ref{tab:supp_concurrency}) and Serverless 1-vCPU Cgroups:} "
        "The two local host loopback multi-worker tables intentionally evaluate distinct HTTP transport regimes on the same workstation (\\texttt{ORT\\_NUM\\_THREADS=1} per Uvicorn worker) and are separated from single-vCPU Cloud Run container caps: "
        "(i) Table~\\ref{tab:v5_live_http_concurrency} (Section~S2) executes $800$ requests/tier through a full FastAPI reverse-proxy forwarding pipeline \\emph{without} persistent cross-burst HTTP Keep-Alive socket pooling, where per-request TCP/socket lifecycle overhead bounds 4-worker loopback throughput at $787.1$\\,RPS at $C=50$ ($625.7$\\,RPS on 1-worker); "
        "(ii) Table~\\ref{tab:supp_concurrency} and Figure~\\ref{fig:supp_concurrency} (above) use a pre-warmed persistent HTTP/1.1 Keep-Alive connection pool sized to concurrency ($\\text{pool}=C$; $300$ requests at $C \\in \\{1,10\\}$, $500$ requests at $C \\in \\{25,50,100\\}$) against the direct ASGI inspection endpoint, eliminating socket-setup contention so 4 stateless workers scale across host cores to $2{,}824.4$\\,RPS at $C=50$ while 1-worker remains single-core event-loop bound ($637.7$\\,RPS); and "
        "(iii) Main Manuscript Table~20 pins each container to a strict serverless \\texttt{--cpus=1.0} Linux cgroup v2 quota ($256$--$512$\\,MiB, swap disabled), sustaining $450.05$--$482.77$\\,RPS on \\textbf{C1} ($256$\\,MiB) and $263.71$\\,RPS on \\textbf{C2} ($384$\\,MiB) across $3{,}000$--$5{,}000$-request soaks ($0$ OOM).\n"
        f"{conc_note_end}"
    )
    if conc_note_begin in supp_txt and conc_note_end in supp_txt:
        supp_txt = re.sub(rf"{re.escape(conc_note_begin)}.*?{re.escape(conc_note_end)}", lambda _: conc_note_tex, supp_txt, flags=re.S)
    else:
        s1_anc = "\\IfFileExists{tables_latex_v8/tabS1_synchronized_concurrency.tex}{\\input{tables_latex_v8/tabS1_synchronized_concurrency.tex}}{\\input{../tables_latex_v8/tabS1_synchronized_concurrency.tex}}"
        if s1_anc in supp_txt:
            supp_txt = supp_txt.replace(s1_anc, s1_anc + "\n\n" + conc_note_tex, 1)

    c4_atk_p = PUB / "v10_confirm_disjoint_sqli_400.csv"
    c4_ben_p = PUB / "v10_confirm_disjoint_benign_1200.csv"
    j460_p = PUB / "v10_jsonb_5class_confirm_460_livedbms.csv"
    j300_p = PUB / "v11_jsonb_5class_fresh_confirm_300_livedbms.csv"

    manifest_extra_rows = (
        f"Pre-Locked Confirmation SQLi ($N=400$ CSV) & \\nolinkurl{{01_datasets/blind_v8_public_release/v10_confirm_disjoint_sqli_400.csv}} & {c4_atk_p.stat().st_size/1024.0:.1f}\\,KB & \\texttt{{{sha256_file(c4_atk_p)[:24]}...}} \\\\\n"
        f"Pre-Locked Confirmation Benign ($N=1{{,}}200$ CSV) & \\nolinkurl{{01_datasets/blind_v8_public_release/v10_confirm_disjoint_benign_1200.csv}} & {c4_ben_p.stat().st_size/1024.0:.1f}\\,KB & \\texttt{{{sha256_file(c4_ben_p)[:24]}...}} \\\\\n"
        f"Five-Class Live-DBMS SQL/JSON Confirm ($N=460$ CSV) & \\nolinkurl{{01_datasets/blind_v8_public_release/v10_jsonb_5class_confirm_460_livedbms.csv}} & {j460_p.stat().st_size/1024.0:.1f}\\,KB & \\texttt{{{sha256_file(j460_p)[:24]}...}} \\\\\n"
        f"Disjoint Fresh SQL/JSON Confirm ($N=300$ CSV) & \\nolinkurl{{01_datasets/blind_v8_public_release/v11_jsonb_5class_fresh_confirm_300_livedbms.csv}} & {j300_p.stat().st_size/1024.0:.1f}\\,KB & \\texttt{{{sha256_file(j300_p)[:24]}...}} \\\\\n"
        f"Unified Release \\texttt{{v1.0.4-jisa}} Master SSOT (JSON) & \\nolinkurl{{05_results_and_paper/raw_logs/v11_master_ssot_v104.json}} & {ssot_p.stat().st_size/1024.0:.1f}\\,KB & \\texttt{{\\VOneZeroFourSSOTHashTwentyFour...}} \\\\"
    )

    if "v11_master_ssot_v104.json" not in supp_txt:
        v9_row_m = re.search(r"(Reconciled V9 Master SSOT Ledger \(JSON\)[^\n]+\\\\)", supp_txt)
        if v9_row_m:
            old_v9_row = v9_row_m.group(1)
            renamed_prior = old_v9_row.replace("Reconciled V9 Master SSOT Ledger (JSON)", "Prior Lineage Archive Ledger (JSON)")
            supp_txt = supp_txt.replace(old_v9_row, renamed_prior + "\n" + manifest_extra_rows, 1)

    s_beg = "% === BEGIN SUPP PROTOCOL SEPARATION, 5CLASS SQLJSON, AND EXTERNAL MUTATORS ==="
    s_end = "% === END SUPP PROTOCOL SEPARATION, 5CLASS SQLJSON, AND EXTERNAL MUTATORS ==="
    assert s_beg in supp_txt and s_end in supp_txt

    supp_s8_full = (
        f"{s_beg}\n"
        "\\section*{Section S8: Unequal-Cluster ANOVA Design-Effect Formulation, Risk-Tiered SQL/JSON Pareto Forensics, and External Mutator Parity}\n"
        "Table~\\ref{tab:supp_confirm_jsonb_mutators} consolidates the supplementary statistical and security verification tracks synchronized with Main Manuscript Section~7.3 (\\texttt{v1.0.4-jisa}):\n"
        "\\begin{enumerate}\n"
        "  \\item \\textbf{Unequal-Cluster Intraclass Correlation ($\\mathrm{ICC}$), Design Effect ($\\mathrm{DEFF}$), and Size-Weighted Ratio Bootstrap:} Because empirical exploit payloads belong to $G$ unequal-sized attack families or template skeletons ($n_g$ observations in cluster $g$, $N = \\sum_{g=1}^G n_g$; for Confirmation $N_{\\mathrm{atk}}=400$, $G=8$ families with $n_g \\in [2, 125]$, median $48.0$, or $G=387$ unique canonicalized template skeletons), naive i.i.d.\\ binomial intervals can understate variance when intra-cluster correlation is positive. For paired binary outcomes $d_{gi} = y_{A,gi} - y_{B,gi}$, we compute one-way random-effects ANOVA mean squares $\\mathrm{MS}_B = \\frac{1}{G-1}\\sum_{g=1}^G n_g(\\bar{d}_g - \\bar{d})^2$ and $\\mathrm{MS}_W = \\frac{1}{N-G}\\sum_{g=1}^G \\sum_{i=1}^{n_g}(d_{gi} - \\bar{d}_g)^2$ with unequal-cluster scaling $n_0 = \\frac{1}{G-1}\\left(N - \\frac{1}{N}\\sum_{g=1}^G n_g^2\\right)$ and size-weighted cluster size $m^* = \\frac{1}{N}\\sum_{g=1}^G n_g^2$. The truncated intraclass correlation, design effect, and effective sample size are:\n"
        "  \\begin{equation*}\n"
        "    \\mathrm{ICC}_+ = \\max\\!\\left(0,\\, \\frac{\\mathrm{MS}_B - \\mathrm{MS}_W}{\\mathrm{MS}_B + (n_0 - 1)\\mathrm{MS}_W}\\right), \\qquad \\mathrm{DEFF} = 1 + (m^* - 1)\\mathrm{ICC}_+, \\qquad N_{\\mathrm{eff}} = \\frac{N}{\\mathrm{DEFF}}.\n"
        "  \\end{equation*}\n"
        "  To prevent unweighted cluster-mean bias under unequal $n_g$, each of $B_{\\mathrm{boot}}=10{,}000$ bootstrap replicates resamples $G$ clusters $g_1^*,\\dots,g_G^*$ with replacement (keeping all observations within each sampled cluster intact) and evaluates the size-weighted ratio estimator $\\hat{\\Delta}^{(b)} = \\left[\\sum_{k=1}^G (S_{A,g_k^*} - S_{B,g_k^*})\\right] / \\left[\\sum_{k=1}^G n_{g_k^*}\\right]$. When $G=8$ and $k_0$ families tie at $100\\%$ recall ($d_g=0$), only $G_{\\neq 0} = G - k_0$ non-zero cluster differences remain, imposing an exact discrete two-sided Wilcoxon support floor $p_{\\min} = 2 / 2^{G_{\\neq 0}}$ (e.g., $p_{\\min}=0.0625$ when $G_{\\neq 0}=5$); we therefore pair coarse family clustering with template-skeleton clustering ($G=387$) and 8-fold Leave-One-Family-Out (LOFO) jackknife sensitivity.\n"
        "  \\item \\textbf{SQL/JSON Benign False-Positive Attribution and Risk-Tiered Policy (\\texttt{S5-Tiered}):} Per-dialect and per-class decomposition of the $30/230$ ($13.04\\%$) benign false positives observed under \\texttt{S5-Strict} on Confirmation ($N=460$) reveals $0/40$ FPs on MySQL, $0/40$ FPs on C-SQLite~3, and $0/180$ FPs across classes \\texttt{P1}--\\texttt{P4}; all $30/230$ FPs occur in PostgreSQL class \\texttt{P5} ($30/150$ PG benign), comprising $20$ conjunctive user-column set-returning queries (\\texttt{WHERE sentinel = 1 AND EXISTS (SELECT 1 FROM jsonb\\_array\\_elements\\_text(...))}) blocked by \\texttt{S3}'s legacy subquery rule plus $10$ conjunctive \\texttt{@>} queries flagged by base Stage-2. Freezing \\texttt{S5-Tiered} on the $N=200$ development split eliminates all $30/230$ FPs ($0.00\\%$ FPR, $100.00\\%$ availability) without losing a single exploit block ($10/230 = 4.35\\%$ ASR), and replicates at $2.00\\%$ ASR ($3/150$) and $0.00\\%$ FPR ($0/150$) on the disjoint $N=300$ fresh three-DBMS suite.\n"
        "  \\item \\textbf{Rule-Independent External Mutators vs.\\ White-Box Adaptation ($N=120$, $B=25..500$):} Across $120$ live-verified exploits, \\textbf{C2} maintains $0.00\\%$ ($0/120$) executable ASR at every budget checkpoint $B \\in \\{25, 100, 250, 500\\}$ against both $12$ upstream \\texttt{sqlmap} tamper scripts and score-guided \\textsc{WAF-A-MoLE}, while converging to the exact same $25.00\\%$ ($30/120$) white-box ceiling as standalone \\texttt{DistilBERT-6L} ($0.00\\%$ routing loss).\n"
        "\\end{enumerate}\n"
        "\\IfFileExists{tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}{\\input{tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}}{\\input{../tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex}}\n"
        f"{s_end}"
    )
    supp_txt = re.sub(rf"{re.escape(s_beg)}.*?{re.escape(s_end)}", lambda _: supp_s8_full, supp_txt, count=1, flags=re.S)
    supp_p.write_text(supp_txt, encoding="utf-8", newline="\n")

    c_main_after = count_tex_envs(main_p, MANU)
    c_supp_after = count_tex_envs(supp_p, MANU)

    main_txt2 = main_p.read_text(encoding="utf-8")
    main_txt2 = re.sub(
        r"all \$\d+\$ main tables, \$\d+\$ supplementary tables, \$\d+\$ main figures, and \$\d+\$ supplementary figures",
        f"all ${c_main_after['tables']}$ main tables, ${c_supp_after['tables']}$ supplementary tables, ${c_main_after['figures']}$ main figures, and ${c_supp_after['figures']}$ supplementary figures",
        main_txt2,
    )
    main_txt2 = main_txt2.replace("release tag \\texttt{v1.0.3-jisa}", "release tag \\texttt{v1.0.4-jisa}")
    main_txt2 = main_txt2.replace("release tag \\texttt{v1.0.2-jisa}", "release tag \\texttt{v1.0.4-jisa}")
    main_txt2 = re.sub(
        r"master SSOT ledger prefix \\texttt\{\\VTENMasterSSOTHashSixteen\} \(reconciling prior ledger \\texttt\{\\VNineMasterSSOTHashSixteen\}\)",
        r"unified master SSOT ledger (\nolinkurl{v11_master_ssot_v104.json}, SHA-256 prefix \texttt{\VOneZeroFourSSOTHashSixteen})",
        main_txt2,
    )
    main_p.write_text(main_txt2, encoding="utf-8", newline="\n")

    report = {
        "status": "V11_T6_AND_T7_MANUSCRIPT_AND_SUPPLEMENTARY_SYNCHRONIZED",
        "v11_ssot_sha256": ssot_sha,
        "exact_counts_after_v104": {
            "main_manuscript": c_main_after,
            "supplementary_material": c_supp_after,
        },
        "files_updated": [
            "05_results_and_paper/tables_latex_v8/tab7_v104_c4_confirmation_ablation_and_lofo.tex",
            "05_results_and_paper/tables_latex_v8/tab8_v104_sqljson_pareto_and_budget_matrix.tex",
            "05_results_and_paper/tables_latex_v6/tab_v6_groundtruth_jsonb_5dbms.tex",
            "05_results_and_paper/tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex",
            "05_results_and_paper/manuscript/main.tex",
            "05_results_and_paper/manuscript/supplementary.tex",
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
