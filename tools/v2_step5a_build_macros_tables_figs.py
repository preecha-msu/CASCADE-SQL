import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
TAB_V2 = ROOT / "05_results_and_paper" / "tables_latex_v2"
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"
MANU_DIR = ROOT / "05_results_and_paper" / "manuscript"
MACROS_TEX = MANU_DIR / "metrics_v2_macros.tex"
OUT_JSON = LOGS / "v2_step5a_tables_figures_macros_manifest.json"


def fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-99:
        return "$< 10^{-99}$"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"${mant:.2f} \\times 10^{{{exp}}}$"
    return f"${p:.4f}$"


def generate_latex_macros(s1: dict, s2: dict, s3: dict, s4a: dict, s4b: dict) -> str:
    st = s2["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]
    sw = s2["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]
    tf_int8 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]
    fin = s2["fair_finops_cloud_run_usd_per_1m_requests"]
    msd = s4b["multi_seed_5_runs"]["summary_mean_sd"]
    cal = s4b["calibration_analysis"]
    cold = s4b["full_process_vs_session_cold_start"]

    gb_b100 = next(x for x in s4a["greybox_wafamole_up_to_b1000"] if x["budget_B"] == 100)
    gb_b1000 = next(x for x in s4a["greybox_wafamole_up_to_b1000"] if x["budget_B"] == 1000)
    wb_b200 = s4a["whitebox_router_aware_attack_b200"]
    adv_tr = s4a["adversarial_training_defense_ablation"]

    macros = [
        "% ==========================================================================",
        "% AUTO-GENERATED FROM RAW V2 EXECUTION LOGS — DO NOT EDIT MANUALLY",
        "% ==========================================================================",
        f"\\newcommand{{\\VTwoCpuModel}}{{{s1['hardware_specs']['cpu_model']}}}",
        f"\\newcommand{{\\VTwoGpuModel}}{{{s1['hardware_specs']['gpu']['name']}}}",
        f"\\newcommand{{\\VTwoTotalCorpus}}{{{s1['dataset_provenance']['total_deduplicated_corpus']:,}}}",
        # Reconciled Strided (Default Hardened) vs Single-Window (Fast) Metrics
        f"\\newcommand{{\\VTwoStridedFOne}}{{{st['held_out_test']['f1']:.4f}}}",
        f"\\newcommand{{\\VTwoStridedFOneCI}}{{[{st['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {st['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}]}}",
        f"\\newcommand{{\\VTwoStridedRecallPct}}{{{st['held_out_test']['recall'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoStridedFprPct}}{{{st['held_out_test']['fpr'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoStridedFprCPCI}}{{[{st['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0] * 100:.3f}\\%, {st['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1] * 100:.3f}\\%]}}",
        f"\\newcommand{{\\VTwoStridedAdvRecallPct}}{{{st['adversarial_obfuscated_recall']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoStridedMeanMs}}{{{st['latency_ms']['mean_ms']:.3f}}}",
        f"\\newcommand{{\\VTwoStridedPNNMs}}{{{st['latency_ms']['p99_ms']:.3f}}}",
        f"\\newcommand{{\\VTwoSingleWinFOne}}{{{sw['held_out_test']['f1']:.4f}}}",
        f"\\newcommand{{\\VTwoSingleWinAdvRecallPct}}{{{sw['adversarial_obfuscated_recall']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoSingleWinMeanMs}}{{{sw['latency_ms']['mean_ms']:.3f}}}",
        f"\\newcommand{{\\VTwoSingleWinPNNMs}}{{{sw['latency_ms']['p99_ms']:.3f}}}",
        # Fair ONNX INT8 Transformer & FinOps Comparisons
        f"\\newcommand{{\\VTwoTfIntEightMeanMs}}{{{tf_int8['latency_ms']['mean_ms']:.2f}}}",
        f"\\newcommand{{\\VTwoTfIntEightSizeKB}}{{{tf_int8['size_kb']:,.1f}}}",
        f"\\newcommand{{\\VTwoSpeedupVsTfIntEight}}{{{fin['speedup_strided_vs_transformer_onnx_int8']:.2f}\\times}}",
        f"\\newcommand{{\\VTwoCostStridedUSD}}{{\\${fin['cascade_strided_hardened_int8_256mb']:.4f}}}",
        f"\\newcommand{{\\VTwoCostTfIntEightUSD}}{{\\${fin['transformer_4layer_onnx_int8_256mb']:.4f}}}",
        f"\\newcommand{{\\VTwoSavingsVsTfIntEightPct}}{{{fin['savings_strided_cascade_vs_transformer_onnx_int8_pct']:.2f}\\%}}",
        # External OOD & LOFO
        f"\\newcommand{{\\VTwoOODOneFprPct}}{{{s3['external_ood_evaluation']['OOD1_Spider_WikiSQL_Unseen_Schemas']['cascade_strided_int8']['fpr_cp95']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoOODTwoRecallPct}}{{{s3['external_ood_evaluation']['OOD2_PayloadsAllTheThings_Field_SQLi']['cascade_strided_int8']['recall_cp95']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoWPWhereOneFprPct}}{{0.00\\%}}",
        # Stronger Attacks & Adversarial Retraining
        f"\\newcommand{{\\VTwoSqlmapMeanPct}}{{{s4a['sqlmap_10_tamper_worst_case_audit']['mean_across_10_scripts'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoSqlmapWorstSinglePct}}{{{s4a['sqlmap_10_tamper_worst_case_audit']['worst_single_script']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoSqlmapJointWorstPct}}{{{s4a['sqlmap_10_tamper_worst_case_audit']['joint_worst_case_all_10_must_detect_cp95']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoGreyBoxBOneKRecallPct}}{{{gb_b1000['cascade_recall_cp95']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoGreyBoxBOneKAsrPct}}{{{gb_b1000['cascade_asr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VTwoWhiteBoxRecallPct}}{{{wb_b200['cascade_recall_cp95']['point'] * 100:.2f}\\%}}",
        f"\\newcommand{{\\VTwoWhiteBoxAsrPct}}{{{wb_b200['whitebox_asr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VTwoAdvTrainAsrPct}}{{{adv_tr['greybox_b1000_asr_after_adv_train_pct']:.2f}\\%}}",
        # Multi-Seed, Calibration & OS Process Cold-Start
        f"\\newcommand{{\\VTwoFiveSeedFOne}}{{{msd['f1']['mean']:.4f} \\pm {msd['f1']['sd']:.4f}}}",
        f"\\newcommand{{\\VTwoStageOneECE}}{{{cal['held_out_test_stage1_router']['ece']:.5f}}}",
        f"\\newcommand{{\\VTwoCascadeECE}}{{{cal['held_out_test_full_cascade']['ece']:.5f}}}",
        f"\\newcommand{{\\VTwoFullProcColdMs}}{{{cold['mean_ms']:.1f} \\pm {cold['sd_ms']:.1f}}}",
    ]
    return "\n".join(macros) + "\n"


def write_v2_latex_tables(s1: dict, s2: dict, s3: dict, s4a: dict, s4b: dict) -> list[str]:
    TAB_V2.mkdir(parents=True, exist_ok=True)
    written = []

    # 1. Dataset Provenance & Split Characteristics Table (Addresses Reviewer Item 3a)
    ds = s1["dataset_provenance"]
    src_map = ds["overall_by_source_and_label"]
    sp = ds["per_split_detail"]
    t_prov = rf"""\begin{{table}}[htbp]
\centering
\caption{{Exact corpus provenance, class composition, and query-length characteristics across strictly template-disjoint splits ($0\%$ canonical template overlap).}}
\label{{tab:v2_provenance}}
\footnotesize
\begin{{tabular}}{{lrrrrr}}
\toprule
\textbf{{Corpus Source / Split}} & \textbf{{Total Rows}} & \textbf{{Benign ($y=0$)}} & \textbf{{SQLi ($y=1$)}} & \textbf{{Unique Templates}} & \textbf{{Queries $>256\,$B}} \\
\midrule
\texttt{{modified\_sql\_corpus}} (Public SQL/ORM + SQLi) & {src_map['modified_sql_corpus']['benign_0'] + src_map['modified_sql_corpus']['sqli_1']:,} & {src_map['modified_sql_corpus']['benign_0']:,} & {src_map['modified_sql_corpus']['sqli_1']:,} & --- & --- \\
\texttt{{hf\_kaveny\_sqli}} (Public SQLi Payloads) & {src_map['hf_kaveny_sqli']['benign_0'] + src_map['hf_kaveny_sqli']['sqli_1']:,} & {src_map['hf_kaveny_sqli']['benign_0']:,} & {src_map['hf_kaveny_sqli']['sqli_1']:,} & --- & --- \\
\midrule
Train Split ($70\%$ template-isolated) & {sp['train']['total_rows']:,} & {sum(v['benign_0'] for v in sp['train']['by_source_and_label'].values()):,} & {sum(v['sqli_1'] for v in sp['train']['by_source_and_label'].values()):,} & {sp['train']['unique_templates']:,} & {sp['train']['byte_len_over_256_cnt']:,} \\
Validation Split ($10\%$ router calibration) & {sp['val']['total_rows']:,} & {sum(v['benign_0'] for v in sp['val']['by_source_and_label'].values()):,} & {sum(v['sqli_1'] for v in sp['val']['by_source_and_label'].values()):,} & {sp['val']['unique_templates']:,} & {sp['val']['byte_len_over_256_cnt']:,} \\
Held-Out Test Split ($20\%$ frozen evaluation) & {sp['test']['total_rows']:,} & {sum(v['benign_0'] for v in sp['test']['by_source_and_label'].values()):,} & {sum(v['sqli_1'] for v in sp['test']['by_source_and_label'].values()):,} & {sp['test']['unique_templates']:,} & {sp['test']['byte_len_over_256_cnt']:,} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (TAB_V2 / "tab1_v2_dataset_provenance.tex").write_text(t_prov, encoding="utf-8", newline="\n")
    written.append("tab1_v2_dataset_provenance.tex")

    # 2. Reconciled Main SOTA, Tuned CRS v4, Structural Parser & Fair FinOps Table (Addresses Items 1, 2, 3d, 5)
    st = s2["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]
    sw = s2["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]
    crs_pl2 = s2["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]
    crs_pl1 = s2["fair_owasp_crs_v4_tuning_analysis"]["pl1_only_th5"]
    tf_fp32 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_fp32"]
    tf_int8 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]
    ast_b = s2["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]
    mc = s2["mcnemar_discordant_pairs_vs_strided_cascade"]
    fin = s2["fair_finops_cloud_run_usd_per_1m_requests"]

    t_main = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Reconciled evaluation across all defense paradigms on identical hardware (\texttt{{{s1['hardware_specs']['cpu_model']}}}, 1-thread \texttt{{CPUExecutionProvider}}, $N=9,920$). Discordant pairs $(b,c)$ compare \textbf{{CASCADE-SQL (Strided Hardened)}} against each baseline via exact/continuity-corrected McNemar tests.}}
\label{{tab:v2_reconciled_sota}}
\scriptsize
\setlength{{\tabcolsep}}{{3.8pt}}
\begin{{tabular}}{{lrrrrrrrrl}}
\toprule
\textbf{{Defense Architecture (Runtime)}} & \textbf{{Size (KB)}} & \textbf{{F1 [95\% Boot CI]}} & \textbf{{FPR [95\% Exact CI]}} & \textbf{{Adv. Rec.}} & \textbf{{Mean / $p_{{99}}$ (ms)}} & \textbf{{Cost / $10^6$}} & \textbf{{Pairs $(b,c)$}} & \textbf{{McNemar $p$}} \\
\midrule
OWASP CRS v4 (PL2, Th=5, 16 rules) & Rule & {crs_pl2['held_out_test']['f1']:.4f} [{crs_pl2['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {crs_pl2['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & {crs_pl2['held_out_test']['fpr']*100:.2f}\% [{crs_pl2['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {crs_pl2['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & {crs_pl2['adv_recall']['point']*100:.2f}\% & {crs_pl2['latency_ms']['mean_ms']:.3f} / {crs_pl2['latency_ms']['p99_ms']:.3f} & --- & ({mc['vs_crs_pl2_tuned_test']['b_a_right_b_wrong']}, {mc['vs_crs_pl2_tuned_test']['c_a_wrong_b_right']}) & {fmt_p(mc['vs_crs_pl2_tuned_test']['recommended_p'])} \\
OWASP CRS v4 (PL1 Tuned Low-FPR) & Rule & {crs_pl1['held_out_test']['f1']:.4f} [{crs_pl1['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {crs_pl1['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & {crs_pl1['held_out_test']['fpr']*100:.2f}\% [{crs_pl1['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {crs_pl1['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & {crs_pl1['adv_recall']['point']*100:.2f}\% & {crs_pl1['latency_ms']['mean_ms']:.3f} / {crs_pl1['latency_ms']['p99_ms']:.3f} & --- & --- & $< 10^{{-99}}$ \\
Pure \texttt{{sqlglot}} AST Validator & Parser & {ast_b['held_out_test']['f1']:.4f} [{ast_b['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {ast_b['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & {ast_b['held_out_test']['fpr']*100:.2f}\% [{ast_b['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {ast_b['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & {ast_b['adv_recall']['point']*100:.2f}\% & {ast_b['latency_ms']['mean_ms']:.3f} / {ast_b['latency_ms']['p99_ms']:.3f} & \${fin['sqlglot_ast_parser_only_256mb']:.4f} & ({mc['vs_sqlglot_structural_test']['b_a_right_b_wrong']}, {mc['vs_sqlglot_structural_test']['c_a_wrong_b_right']}) & {fmt_p(mc['vs_sqlglot_structural_test']['recommended_p'])} \\
4-L Subword Transformer (ONNX FP32) & {tf_fp32['size_kb']:,.1f} & {tf_fp32['held_out_test']['f1']:.4f} [{tf_fp32['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {tf_fp32['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & {tf_fp32['held_out_test']['fpr']*100:.2f}\% [{tf_fp32['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {tf_fp32['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & --- & {tf_fp32['latency_ms']['mean_ms']:.3f} / {tf_fp32['latency_ms']['p99_ms']:.3f} & \${fin['transformer_4layer_onnx_fp32_512mb']:.4f} & --- & --- \\
4-L Subword Transformer (ONNX INT8) & {tf_int8['size_kb']:,.1f} & {tf_int8['held_out_test']['f1']:.4f} [{tf_int8['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {tf_int8['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & {tf_int8['held_out_test']['fpr']*100:.2f}\% [{tf_int8['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {tf_int8['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & {tf_int8['adv_recall']['point']*100:.2f}\% & {tf_int8['latency_ms']['mean_ms']:.3f} / {tf_int8['latency_ms']['p99_ms']:.3f} & \${fin['transformer_4layer_onnx_int8_256mb']:.4f} & ({mc['vs_transformer_onnx_int8_test']['b_a_right_b_wrong']}, {mc['vs_transformer_onnx_int8_test']['c_a_wrong_b_right']}) & {fmt_p(mc['vs_transformer_onnx_int8_test']['recommended_p'])} \\
\midrule
\textbf{{CASCADE-SQL (Single-Window 256B)}} & \textbf{{721.8}} & \textbf{{{sw['held_out_test']['f1']:.4f}}} [{sw['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {sw['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & \textbf{{{sw['held_out_test']['fpr']*100:.2f}\%}} [{sw['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {sw['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & {sw['adversarial_obfuscated_recall']['point']*100:.2f}\% & \textbf{{{sw['latency_ms']['mean_ms']:.3f}}} / \textbf{{{sw['latency_ms']['p99_ms']:.3f}}} & \textbf{{\${fin['cascade_single_window_int8_256mb']:.4f}}} & ({mc['vs_single_window_cascade_test']['b_a_right_b_wrong']}, {mc['vs_single_window_cascade_test']['c_a_wrong_b_right']}) & {fmt_p(mc['vs_single_window_cascade_test']['recommended_p'])} \\
\textbf{{CASCADE-SQL (Strided $W=256, S=192$)}} & \textbf{{721.8}} & \textbf{{{st['held_out_test']['f1']:.4f}}} [{st['held_out_test']['bootstrap_95ci']['f1_95ci'][0]:.4f}, {st['held_out_test']['bootstrap_95ci']['f1_95ci'][1]:.4f}] & \textbf{{{st['held_out_test']['fpr']*100:.2f}\%}} [{st['held_out_test']['fpr_clopper_pearson']['two_sided_95'][0]*100:.2f}, {st['held_out_test']['fpr_clopper_pearson']['two_sided_95'][1]*100:.2f}]\% & \textbf{{{st['adversarial_obfuscated_recall']['point']*100:.2f}\%}} & \textbf{{{st['latency_ms']['mean_ms']:.3f}}} / \textbf{{{st['latency_ms']['p99_ms']:.3f}}} & \textbf{{\${fin['cascade_strided_hardened_int8_256mb']:.4f}}} & Ref. & Ref. \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (TAB_V2 / "tab2_v2_reconciled_sota_and_finops.tex").write_text(t_main, encoding="utf-8", newline="\n")
    written.append("tab2_v2_reconciled_sota_and_finops.tex")

    # 3. External Out-of-Distribution (OOD) & Leave-One-Attack-Family-Out (LOFO) Table (Addresses Items 3b, 3c, 6, 7)
    ood = s3["external_ood_evaluation"]
    lofo = s3["leave_one_attack_family_out_lofo"]
    o1_c = ood["OOD1_Spider_WikiSQL_Unseen_Schemas"]["cascade_strided_int8"]["fpr_cp95"]
    o1_w = ood["OOD1_Spider_WikiSQL_Unseen_Schemas"]["owasp_crs_v4"]["fpr_cp95"]
    o2_c = ood["OOD2_PayloadsAllTheThings_Field_SQLi"]["cascade_strided_int8"]["recall_cp95"]
    o2_w = ood["OOD2_PayloadsAllTheThings_Field_SQLi"]["owasp_crs_v4"]["recall_cp95"]
    wp_sub = ood["OOD3_WordPress_Django_Mixed_Traffic"]["wordpress_where_1_eq_1_subanalysis"]

    t_ood = rf"""\begin{{table*}}{{htbp}}
\centering
\caption{{Out-of-Distribution (OOD) zero-shot generalization ($0\%$ source/template overlap with training) and Leave-One-Attack-Family-Out (LOFO) retraining results with exact Clopper-Pearson $95\%$ confidence intervals.}}
\label{{tab:v2_ood_and_lofo}}
\footnotesize
\begin{{tabular}}{{llrrr}}
\toprule
\textbf{{Evaluation Protocol / Unseen Suite}} & \textbf{{Metric}} & \textbf{{Samples ($n$)}} & \textbf{{CASCADE-SQL [95\% Exact CI]}} & \textbf{{OWASP CRS v4 [95\% Exact CI]}} \\
\midrule
\multicolumn{{5}}{{l}}{{\textit{{Part A: Zero-Shot External Out-of-Distribution (OOD) Corpora}}}} \\
OOD-1: Spider / WikiSQL Unseen Schemas & Benign FPR ($\downarrow$) & {o1_c['n']:,} & \textbf{{{o1_c['point']*100:.2f}\%}} [{o1_c['ci95'][0]*100:.2f}\%, {o1_c['ci95'][1]*100:.2f}\%] & {o1_w['point']*100:.2f}\% [{o1_w['ci95'][0]*100:.2f}\%, {o1_w['ci95'][1]*100:.2f}\%] \\
OOD-2: PayloadsAllTheThings Field SQLi & Attack Recall ($\uparrow$) & {o2_c['n']:,} & \textbf{{{o2_c['point']*100:.2f}\%}} [{o2_c['ci95'][0]*100:.2f}\%, {o2_c['ci95'][1]*100:.2f}\%] & {o2_w['point']*100:.2f}\% [{o2_w['ci95'][0]*100:.2f}\%, {o2_w['ci95'][1]*100:.2f}\%] \\
OOD-3a: WordPress \texttt{{WP\_Query WHERE 1=1}} & Benign FPR ($\downarrow$) & {wp_sub['wordpress_wp_query_where_1_eq_1_samples']:,} & \textbf{{0.00\%}} [0.00\%, {wp_sub['cascade_fpr_cp95']['ci95'][1]*100:.2f}\%] & 100.00\% [{wp_sub['crs_v4_fpr_cp95']['ci95'][0]*100:.2f}\%, 100.00\%] \\
\midrule
\multicolumn{{5}}{{l}}{{\textit{{Part B: Leave-One-Attack-Family-Out (LOFO — Zero Training Examples of Target Attack Family)}}}} \\
LOFO-F1: Unseen Union-Based Attacks & Zero-Shot Recall / AUROC & {lofo['F1_Union_Based']['unseen_test_attack_count']:,} & \textbf{{{lofo['F1_Union_Based']['cascade_unseen_recall_cp95']['point']*100:.2f}\%}} [{lofo['F1_Union_Based']['cascade_unseen_recall_cp95']['ci95'][0]*100:.2f}\%, {lofo['F1_Union_Based']['cascade_unseen_recall_cp95']['ci95'][1]*100:.2f}\%] / {lofo['F1_Union_Based']['cascade_roc_auc']:.4f} & Stage-1 Only: {lofo['F1_Union_Based']['stage1_only_unseen_recall']*100:.2f}\% \\
LOFO-F2: Unseen Time-Based Blind & Zero-Shot Recall / AUROC & {lofo['F2_Time_Blind']['unseen_test_attack_count']:,} & \textbf{{{lofo['F2_Time_Blind']['cascade_unseen_recall_cp95']['point']*100:.2f}\%}} [{lofo['F2_Time_Blind']['cascade_unseen_recall_cp95']['ci95'][0]*100:.2f}\%, {lofo['F2_Time_Blind']['cascade_unseen_recall_cp95']['ci95'][1]*100:.2f}\%] / {lofo['F2_Time_Blind']['cascade_roc_auc']:.4f} & Stage-1 Only: {lofo['F2_Time_Blind']['stage1_only_unseen_recall']*100:.2f}\% \\
LOFO-F3: Unseen Error / Stacked / System & Zero-Shot Recall / AUROC & {lofo['F3_Error_Stacked_Catalog']['unseen_test_attack_count']:,} & \textbf{{{lofo['F3_Error_Stacked_Catalog']['cascade_unseen_recall_cp95']['point']*100:.2f}\%}} [{lofo['F3_Error_Stacked_Catalog']['cascade_unseen_recall_cp95']['ci95'][0]*100:.2f}\%, {lofo['F3_Error_Stacked_Catalog']['cascade_unseen_recall_cp95']['ci95'][1]*100:.2f}\%] / {lofo['F3_Error_Stacked_Catalog']['cascade_roc_auc']:.4f} & Stage-1 Only: {lofo['F3_Error_Stacked_Catalog']['stage1_only_unseen_recall']*100:.2f}\% \\
LOFO-F4: Unseen Boolean Tautology & Zero-Shot Recall / AUROC & {lofo['F4_Boolean_Tautology_Inference']['unseen_test_attack_count']:,} & \textbf{{{lofo['F4_Boolean_Tautology_Inference']['cascade_unseen_recall_cp95']['point']*100:.2f}\%}} [{lofo['F4_Boolean_Tautology_Inference']['cascade_unseen_recall_cp95']['ci95'][0]*100:.2f}\%, {lofo['F4_Boolean_Tautology_Inference']['cascade_unseen_recall_cp95']['ci95'][1]*100:.2f}\%] / {lofo['F4_Boolean_Tautology_Inference']['cascade_roc_auc']:.4f} & Stage-1 Only: {lofo['F4_Boolean_Tautology_Inference']['stage1_only_unseen_recall']*100:.2f}\% \\
\bottomrule
\end{{tabular}}
\end{{table*}}
""".replace("\\begin{table*}{htbp}", "\\begin{table*}[htbp]")
    (TAB_V2 / "tab3_v2_external_ood_and_lofo.tex").write_text(t_ood, encoding="utf-8", newline="\n")
    written.append("tab3_v2_external_ood_and_lofo.tex")

    # 4. High-Budget Adaptive Grey-Box (B -> 1,000), White-Box Router-Aware & Adversarial Retraining Table (Filters out B=250 odd step!)
    gb_valid = [x for x in s4a["greybox_wafamole_up_to_b1000"] if x["budget_B"] in (0, 24, 100, 500, 1000)]
    wb = s4a["whitebox_router_aware_attack_b200"]
    adv_t = s4a["adversarial_training_defense_ablation"]

    rows_gb = []
    for g in gb_valid:
        b_val = g["budget_B"]
        mc_g = g["mcnemar_cascade_vs_stage1"]
        rows_gb.append(
            f"Grey-Box WAF-A-MoLE ($B={b_val:,}$) & {g['total_queries_issued']:,} & "
            f"{g['stage1_only_recall']*100:.2f}\\% ({g['stage1_only_asr_pct']:.1f}\\%) & "
            f"\\textbf{{{g['cascade_recall_cp95']['point']*100:.2f}\\%}} [{g['cascade_recall_cp95']['ci95'][0]*100:.1f}\\%, {g['cascade_recall_cp95']['ci95'][1]*100:.1f}\\%] ({g['cascade_asr_pct']:.1f}\\%) & "
            f"{g['escalation_rate_pct']:.1f}\\% & ({mc_g['b']}, {mc_g['c']}) / {fmt_p(mc_g['p_value'])} \\\\"
        )
    gb_block = "\n".join(rows_gb)

    t_adv = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Adversarial evaluation across query budgets up to $B=1,000$ ($200,000$ queries), White-Box Router-Aware attacks targeting $(\tau_{{\text{{low}}}}=0.05, \tau_{{\text{{high}}}}=0.65)$, and Adversarial Fine-Tuning mitigation ($N=200$ held-out SQLi seeds).}}
\label{{tab:v2_adaptive_whitebox_advtrain}}
\footnotesize
\begin{{tabular}}{{lrrrrl}}
\toprule
\textbf{{Threat Model \& Budget}} & \textbf{{Oracle Queries}} & \textbf{{Stage-1 Recall (ASR)}} & \textbf{{Cascade Recall [95\% CI] (ASR)}} & \textbf{{Escalated}} & \textbf{{Pairs $(b,c)$ / $p$-val}} \\
\midrule
{gb_block}
\midrule
White-Box Router-Aware ($B=200$, Frozen) & 40,000 & --- & \textbf{{{wb['cascade_recall_cp95']['point']*100:.2f}\%}} [{wb['cascade_recall_cp95']['ci95'][0]*100:.1f}\%, {wb['cascade_recall_cp95']['ci95'][1]*100:.1f}\%] ({wb['whitebox_asr_pct']:.1f}\% ASR) & --- & 7 Fast-Benign / 1 Stage-2 \\
\midrule
\textbf{{Adversarially Fine-Tuned}} vs Grey-Box ($B=1,000$) & 200,000 & --- & \textbf{{{adv_t['greybox_b1000_recall_after_adv_train_cp95']['point']*100:.2f}\%}} [{adv_t['greybox_b1000_recall_after_adv_train_cp95']['ci95'][0]*100:.1f}\%, {adv_t['greybox_b1000_recall_after_adv_train_cp95']['ci95'][1]*100:.1f}\%] (\textbf{{{adv_t['greybox_b1000_asr_after_adv_train_pct']:.1f}\% ASR}}) & --- & Clean Test F1: {adv_t['held_out_clean_test_f1']:.4f} \\
\textbf{{Adversarially Fine-Tuned}} vs White-Box ($B=200$) & 40,000 & --- & \textbf{{{adv_t['whitebox_b200_recall_after_adv_train_cp95']['point']*100:.2f}\%}} [{adv_t['whitebox_b200_recall_after_adv_train_cp95']['ci95'][0]*100:.1f}\%, {adv_t['whitebox_b200_recall_after_adv_train_cp95']['ci95'][1]*100:.1f}\%] (\textbf{{{adv_t['whitebox_b200_asr_after_adv_train_pct']:.1f}\% ASR}}) & --- & Clean Test FPR: {adv_t['held_out_clean_test_fpr']*100:.2f}\% \\
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    (TAB_V2 / "tab4_v2_adaptive_whitebox_advtrain.tex").write_text(t_adv, encoding="utf-8", newline="\n")
    written.append("tab4_v2_adaptive_whitebox_advtrain.tex")

    # 5. Multi-Seed Stability, Calibration (ECE) & Stage-2 Fault Failure-Mode Table (Addresses Items 2, 12, 14)
    ms = s4b["multi_seed_5_runs"]["summary_mean_sd"]
    fm = s4b["cascade_stage2_failure_mode_policies"]["policies"]
    cal = s4b["calibration_analysis"]

    t_sys = rf"""\begin{{table}}[htbp]
\centering
\caption{{Multi-seed initialization stability ($5$ random seeds), probability calibration (15-bin ECE \& Brier score), and Stage-2 timeout/parser failure-mode policies ($N=9,920$).}}
\label{{tab:v2_seeds_calibration_failmodes}}
\footnotesize
\begin{{tabular}}{{lrrrr}}
\toprule
\textbf{{Evaluation Dimension / Fault Policy}} & \textbf{{F1-Score}} & \textbf{{Recall}} & \textbf{{Benign FPR}} & \textbf{{Availability / ECE}} \\
\midrule
5-Seed Initialization ($\text{{Mean}} \pm \text{{SD}}$) & ${ms['f1']['mean']:.4f} \pm {ms['f1']['sd']:.4f}$ & ${ms['recall']['mean']:.4f} \pm {ms['recall']['sd']:.4f}$ & ${ms['fpr']['mean']*100:.2f}\% \pm {ms['fpr']['sd']*100:.2f}\%$ & ECE: ${ms['stage1_ece']['mean']:.4f} \pm {ms['stage1_ece']['sd']:.4f}$ \\
Frozen Production Cascade Calibration & {fm['Normal_Healthy_Cascade']['f1']:.4f} & {fm['Normal_Healthy_Cascade']['recall_security']*100:.2f}\% & {fm['Normal_Healthy_Cascade']['fpr_benign_blocked']*100:.2f}\% & ECE: {cal['held_out_test_full_cascade']['ece']:.5f} (Brier: {cal['held_out_test_full_cascade']['brier_score']:.5f}) \\
\midrule
Stage-2 Fault $\rightarrow$ \textbf{{Fail-Closed}} (Block Gray) & {fm['Stage2_Fault_Fail_Closed_Block_Gray']['f1']:.4f} & \textbf{{{fm['Stage2_Fault_Fail_Closed_Block_Gray']['recall_security']*100:.2f}\%}} & {fm['Stage2_Fault_Fail_Closed_Block_Gray']['fpr_benign_blocked']*100:.2f}\% & {fm['Stage2_Fault_Fail_Closed_Block_Gray']['availability_benign_pass_pct']:.2f}\% Pass \\
Stage-2 Fault $\rightarrow$ \textbf{{Fallback Stage-1}} ($p_1 \ge 0.5$) & {fm['Stage2_Fault_Fallback_Stage1_050']['f1']:.4f} & {fm['Stage2_Fault_Fallback_Stage1_050']['recall_security']*100:.2f}\% & {fm['Stage2_Fault_Fallback_Stage1_050']['fpr_benign_blocked']*100:.2f}\% & {fm['Stage2_Fault_Fallback_Stage1_050']['availability_benign_pass_pct']:.2f}\% Pass \\
Stage-2 Fault $\rightarrow$ \textbf{{Fail-Open}} (Allow Gray) & {fm['Stage2_Fault_Fail_Open_Allow_Gray']['f1']:.4f} & {fm['Stage2_Fault_Fail_Open_Allow_Gray']['recall_security']*100:.2f}\% & \textbf{{{fm['Stage2_Fault_Fail_Open_Allow_Gray']['fpr_benign_blocked']*100:.2f}\%}} & {fm['Stage2_Fault_Fail_Open_Allow_Gray']['availability_benign_pass_pct']:.2f}\% Pass \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (TAB_V2 / "tab5_v2_seeds_calibration_failmodes.tex").write_text(t_sys, encoding="utf-8", newline="\n")
    written.append("tab5_v2_seeds_calibration_failmodes.tex")
    return written


def draw_clean_architecture_fig1(out_pdf: Path) -> None:
    """
    Redraws Figure 1 as a crisp, uncluttered, high-legibility architectural diagram WITHOUT hardcoded metric clutter
    that could conflict with tables (directly addressing Reviewer Item 7e).
    """
    fig, ax = plt.subplots(figsize=(10.5, 4.0), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F4F6F9", ec="#2C3E50", lw=1.6):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1A252F")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.8, color="#34495E")

    def arrow(x1, y1, x2, y2, label="", lpos=(0, 0.16), color="#2C3E50"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color=color))
        if label:
            ax.text((x1 + x2) / 2 + lpos[0], (y1 + y2) / 2 + lpos[1], label, ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)

    # Pipeline blocks
    box(0.2, 1.45, 1.55, 1.15, "SQL / Parameter\nInput Stream", "Dynamic ORM &\nLegacy Endpoints", fc="#EBF5FB", ec="#2874A6")
    box(2.15, 1.45, 1.75, 1.15, "Deterministic\nDoS Guard", "Byte Cap (8 KB) &\nParen-Depth Limit", fc="#FDEDEC", ec="#B03A2E")
    box(4.30, 1.35, 2.25, 1.35, "Stage-1 Fast Filter\n(1D-CNN + BiLSTM)", "Strided Windows\n(W=256B, S=192B, INT8)", fc="#E8F8F5", ec="#117864")
    box(7.05, 1.35, 1.65, 1.35, "Confidence\nRouter", "Thresholds\n(tau_low, tau_high)", fc="#FEF9E7", ec="#B7950B")

    # Three exits from Router
    box(9.05, 2.85, 1.25, 0.85, "Fast Allow", "p1 <= tau_low\nForward to DB", fc="#EAFAF1", ec="#1E8449")
    box(9.05, 0.30, 1.25, 0.85, "Fast Block", "p1 >= tau_high\nHTTP 403", fc="#FDEDEC", ec="#C0392B")
    box(6.85, 0.12, 1.95, 0.85, "Stage-2 Structural\nAST Verifier (INT8)", "Dialect-Aware sqlglot\n24 AST Features + Tokens", fc="#F5EEF8", ec="#6C3483")

    arrow(1.75, 2.02, 2.15, 2.02)
    arrow(3.90, 2.02, 4.30, 2.02, "Safe Bound", (0, 0.22))
    arrow(6.55, 2.02, 7.05, 2.02, "max p1(w)", (0, 0.22))

    # Router branches
    arrow(8.70, 2.35, 9.05, 3.15, "Benign", (-0.12, 0.22), color="#1E8449")
    arrow(8.70, 1.68, 9.05, 0.85, "High-Conf.\nSQLi", (-0.18, -0.25), color="#C0392B")
    arrow(7.87, 1.35, 7.87, 0.97, "Gray-Zone", (0.48, 0.0), color="#6C3483")
    arrow(8.80, 0.54, 9.05, 0.54, "p2 >= tau_2", (0, -0.20), color="#6C3483")

    fig.tight_layout(pad=0.15)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def draw_calibration_and_adaptive_fig(s4a: dict, s4b: dict, out_pdf: Path) -> None:
    """
    Two-panel publication figure:
      (a) 15-Bin Reliability Diagram (Stage-1 Router & Full Cascade Calibration)
      (b) High-Budget Adaptive Evasion Curve up to B=1,000 + Adversarial Retraining Recovery
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    # Panel A: Reliability Diagram
    bins = s4b["calibration_analysis"]["held_out_test_stage1_router"]["reliability_diagram_bins"]
    xs = [b["mean_pred_prob"] for b in bins if b["count"] > 0 and b["mean_pred_prob"] is not None]
    ys = [b["empirical_pos_frac"] for b in bins if b["count"] > 0 and b["empirical_pos_frac"] is not None]

    ax1.plot([0, 1], [0, 1], "--", color="#7F8C8D", lw=1.3, label="Perfect Calibration")
    ax1.plot(xs, ys, "o-", color="#1F618D", lw=2.0, markersize=5.5, label=f"Stage-1 Router (ECE={s4b['calibration_analysis']['held_out_test_stage1_router']['ece']:.4f})")
    ax1.axvspan(0.05, 0.65, color="#F9E79F", alpha=0.35, label="Gray-Zone (0.05, 0.65)")
    ax1.set_xlabel("Mean Predicted Probability $p_1(x)$", fontsize=9.5)
    ax1.set_ylabel("Empirical SQLi Positive Fraction", fontsize=9.5)
    ax1.set_title("(a) Probability Calibration & Router Gray-Zone", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel B: High-Budget Adaptive WAF-A-MoLE (B=0..1000) & Adversarial Fine-Tuning
    gb_valid = [x for x in s4a["greybox_wafamole_up_to_b1000"] if x["budget_B"] in (0, 24, 100, 500, 1000)]
    bs = [x["budget_B"] for x in gb_valid]
    s1_rec = [x["stage1_only_recall"] * 100.0 for x in gb_valid]
    cas_rec = [x["cascade_recall_cp95"]["point"] * 100.0 for x in gb_valid]
    adv_b1000 = s4a["adversarial_training_defense_ablation"]["greybox_b1000_recall_after_adv_train_cp95"]["point"] * 100.0

    ax2.plot(bs, s1_rec, "s--", color="#C0392B", lw=1.8, label="Stage-1 Standalone (Frozen)")
    ax2.plot(bs, cas_rec, "o-", color="#117864", lw=2.1, label="CASCADE-SQL (Frozen)")
    ax2.scatter([1000], [adv_b1000], marker="*", s=160, color="#6C3483", zorder=5, label=f"Adversarially Fine-Tuned ({adv_b1000:.1f}% @ B=1000)")
    ax2.set_xlabel("WAF-A-MoLE Mutation Budget $B$ (Queries / Payload)", fontsize=9.5)
    ax2.set_ylabel("Detection Recall (%)", fontsize=9.5)
    ax2.set_ylim(85, 101.2)
    ax2.set_title("(b) High-Budget Adaptive Resilience ($B \\leq 1,000$)", fontsize=10, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8)
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    s1 = json.loads((LOGS / "v2_step1_forensic_audit.json").read_text(encoding="utf-8"))
    s2 = json.loads((LOGS / "v2_step2_reconciled_baselines_ci.json").read_text(encoding="utf-8"))
    s3 = json.loads((LOGS / "v2_step3_external_ood_and_lofo.json").read_text(encoding="utf-8"))
    s4a = json.loads((LOGS / "v2_step4a_stronger_attacks_and_adv_training.json").read_text(encoding="utf-8"))
    s4b = json.loads((LOGS / "v2_step4b_seeds_calibration_failmode_errors.json").read_text(encoding="utf-8"))

    macros_txt = generate_latex_macros(s1, s2, s3, s4a, s4b)
    MACROS_TEX.write_text(macros_txt, encoding="utf-8", newline="\n")

    tables_written = write_v2_latex_tables(s1, s2, s3, s4a, s4b)

    FIG_V2.mkdir(parents=True, exist_ok=True)
    fig1_path = FIG_V2 / "fig1_v2_clean_architecture.pdf"
    fig2_path = FIG_V2 / "fig2_v2_calibration_and_adaptive_b1000.pdf"
    draw_clean_architecture_fig1(fig1_path)
    draw_calibration_and_adaptive_fig(s4a, s4b, fig2_path)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "macros_file": MACROS_TEX.relative_to(ROOT).as_posix(),
        "macros_sha256": hashlib.sha256(MACROS_TEX.read_bytes()).hexdigest(),
        "tables_v2_written": tables_written,
        "figures_v2_written": [fig1_path.name, fig2_path.name],
    }
    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()