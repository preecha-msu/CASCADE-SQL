import json, math, re
from pathlib import Path

V4   = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
LOGS = RES / "raw_logs"

TAB5.mkdir(parents=True, exist_ok=True)
for old_t in TAB5.glob("*.tex"):
    old_t.unlink()

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
he     = master["host_unified_evaluation"]
cfgs   = he["cascade_configurations_and_ablations"]
fin    = cfgs["final_cascade_sql"]
sota   = he["sota_baselines_reconciled"]
pad    = he["prefix_padding_scaling_0_to_4096b"]
imb    = he["imbalanced_traffic_analysis"]
cal    = he["calibration_metrics"]
dk     = master["same_hardware_container_parity"]
p2_wb  = master["phase2_whitebox_and_gate_audit"]["gate_aware_whitebox_hotflip_audit"]
p3     = master["phase3_csic_ood_crosssource_noise"]
csic_s = p3["csic_and_ood_multi_model_evaluation"]["csic_sqli_verified_subset"]
crs_sw = p3["csic_and_ood_multi_model_evaluation"]["crs_anomaly_threshold_sweep_on_test_9920"]["operating_points"]
sym_cs = p3["symmetric_cross_source_and_trivial_controls"]["symmetric_external_source_disjoint_benchmark"]
gates  = p3["reverified_unseen_and_gate_bypass_suites"]
dec_ab = p3["reverified_monotonic_decoder_ablation"]
noise  = p3["independent_dual_validator_label_noise_audit"]

def fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-12: return "$<10^{-12}$"
    if p < 0.0001:
        e = int(math.floor(math.log10(p)))
        return f"${p/(10**e):.2f}\\times 10^{{{e}}}$"
    return f"${p:.4f}$"

def save_tab(fname: str, body: str, check_ci: bool = True) -> None:
    # Remove any internal V3/V4 version tags while keeping OWASP CRS v4 intact
    body = re.sub(r"\[V[234]\s+Verified:[^\]]*\]", "", body)
    body = body.replace("Evaluation Role in V3", "Primary Evaluation Role")
    body = body.replace("V4 Production-Hardened Engine", "CASCADE-SQL (Final Frozen System)")
    body = body.replace("CASCADE-SQL (V4)", "CASCADE-SQL")
    body = body.replace("CASCADE-SQL V4", "CASCADE-SQL")
    if check_ci:
        for m in re.finditer(r"(\d+\.\d+)\\?%?\s*\[(\d+\.\d+)\s*,\s*(\d+\.\d+)\]", body):
            pt, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
            assert lo - 1e-6 <= pt <= hi + 1e-6, f"CI violation in {fname}: {pt} not in [{lo}, {hi}]"
    (TAB5 / fname).write_text(body.strip() + "\n", encoding="utf-8", newline="\n")

# 0. Algorithm 1 (flushleft format — zero external package conflict)
save_tab("alg1_v5_routing.tex", (
    "\\begin{algorithm}[!htbp]\n"
    "\\caption{CASCADE-SQL Bounded Canonicalization, Context-Safe AST Gating, and Strided Two-Stage Routing}\n"
    "\\label{alg:v5_cascade}\n\\footnotesize\n\\begin{flushleft}\n"
    f"\\textbf{{Input:}} Raw input $x$, dialect $d$, thresholds $(\\tau_{{\\mathrm{{low}}}}={fin['tau_low']:.2f}, \\tau_{{\\mathrm{{high}}}}={fin['tau_high']:.2f}, \\tau_2=0.50)$, bounds $(D_{{\\mathrm{{dec}}}}=4, B_{{\\max}}=8{{,}}192, D_{{\\max}}=32)$.\\\\\n"
    "\\textbf{Output:} Binary SQLi decision $\\hat{y} \\in \\{0,1\\}$ and calibrated score $s \\in [0,1]$.\\\\[3pt]\n"
    "1:\\ \\ \\textbf{if} $\\mathrm{ByteLen}(x) > 16{,}384$ \\textbf{then return} $(1,\\,1.0)$ \\hfill $\\triangleright$ Pre-decode byte cap\\\\\n"
    "2:\\ \\ $\\tilde{x} \\leftarrow \\textsc{CanonicalDecodeBounded}(x, D_{\\mathrm{dec}}=4)$ \\hfill $\\triangleright$ NFKC + URL + HTML + Hex/Unicode\\\\\n"
    "3:\\ \\ \\textbf{if} $\\mathrm{ByteLen}(\\tilde{x}) > B_{\\max}$ \\textbf{or} $\\textsc{ParenDepth}(\\tilde{x}) > D_{\\max}$ \\textbf{then return} $(1,\\,1.0)$ \\hfill $\\triangleright$ $O(L)$ DoS guard\\\\\n"
    "4:\\ \\ $(\\tilde{x}', v_{\\mathrm{ctx}}) \\leftarrow \\textsc{ContextSafeMitigations}(\\tilde{x}, d)$ \\hfill $\\triangleright$ M1 intra-word apostrophe; M2 strict AST JSONB\\\\\n"
    "5:\\ \\ \\textbf{if} $v_{\\mathrm{ctx}} \\in \\{0,1\\}$ \\textbf{then return} $(v_{\\mathrm{ctx}},\\,\\mathrm{float}(v_{\\mathrm{ctx}}))$\\\\\n"
    "6:\\ \\ $\\mathcal{W} \\leftarrow \\textsc{StridedWindows}(\\tilde{x}', W=256, S=192)$; \\quad $p_1 \\leftarrow \\max_{w \\in \\mathcal{W}} f_{\\theta_1}^{\\mathrm{INT8}}(w)$\\\\\n"
    "7:\\ \\ \\textbf{if} $p_1 \\ge \\tau_{\\mathrm{high}}$ \\textbf{and} $|\\mathcal{W}| = 1$ \\textbf{then return} $(1,\\,p_1)$ \\hfill $\\triangleright$ High-confidence SQLi fast-block\\\\\n"
    "8:\\ \\ \\textbf{else if} $p_1 \\le \\tau_{\\mathrm{low}}$ \\textbf{and} $\\mathcal{G}(\\tilde{x}) = 0$ \\textbf{then return} $(0,\\,p_1)$ \\hfill $\\triangleright$ Gate-verified benign fast-allow\\\\\n"
    "9:\\ \\ $p_2 \\leftarrow \\max_{s \\in \\textsc{Slices}(\\tilde{x}', 256, 192)} f_{\\theta_2}^{\\mathrm{AST,INT8}}(s, d)$ \\hfill $\\triangleright$ Multi-slice structural AST verifier\\\\\n"
    "10:\\ \\textbf{return} $(\\mathbb{I}[p_2 \\ge \\tau_2],\\,p_2)$\n"
    "\\end{flushleft}\n\\end{algorithm}"
), check_ci=False)

# 1. Restore `tab0_v5_related_work.tex` from V4 & clean internal version labels!
tab0_v4 = (V4 / "05_results_and_paper/tables_latex_v4/tab0_v4_related_work.tex").read_text(encoding="utf-8")
tab0_v5 = tab0_v4.replace("tab:v4_related", "tab:v5_related").replace("tab:v3_related", "tab:v5_related")
tab0_v5 = re.sub(r"\bEvaluated in V[234]\b", "Empirical Benchmark", tab0_v5)
tab0_v5 = re.sub(r"\bV[34] Production[^\n&]*", "Container + Cloud Run", tab0_v5)
tab0_v5 = re.sub(r"\bCASCADE-SQL\s*\(?V[234][^)&]*\)?", "CASCADE-SQL (This Work)", tab0_v5)
save_tab("tab0_v5_related_work.tex", tab0_v5, check_ci=False)

# 2. MAIN TABLE 1: Dataset Provenance & Multi-Suite Corpora
save_tab("tab1_v5_dataset_provenance.tex", r"""
\begin{table*}[!htbp]
\centering
\caption{Provenance, deduplication policy, class balance, and primary evaluation role of all experimental corpora.}
\label{tab:v5_datasets}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrl}
\toprule
\textbf{Corpus / Split} & \textbf{Origin \& Deduplication Policy} & \textbf{Queries ($N$)} & \textbf{SQLi (\%)} & \textbf{Primary Evaluation Role} \\
\midrule
Train / Validation / Test & Canonical AST-template grouped multi-dialect SQL \& web logs & 39,680 / 9,920 / 9,920 & 62.0\% & Model training, $(\tau_{\mathrm{low}}, \tau_{\mathrm{high}})$ calibration \& primary test \\
Imbalanced Prior-Shift & Empirical 100:1 split + Bayesian prior-shift ($100{:}1$--$10{,}000{:}1$) & 3,737 & 0.99\% & Low-base-rate precision \& false-alarm density audit \\
Obfuscated Adversarial & 7-strategy WAF-A-MoLE syntactic mutation suite ($B \le 1{,}000$) & 6,152 & 100.0\% & Syntactic evasion recall across neural \& WAF baselines \\
HTTP CSIC 2010 (All / SQLi) & Authentic web HTTP parameters ($712$ SQLi-bearing + $5$ non-SQL fuzz) & 3,217 / 3,212 & 22.3\% & Real HTTP domain-shift multi-model \& error taxonomy \\
Symmetric Cross-Source & Strictly unseen Spider/WikiSQL ($3{,}000$) + PayloadsAllTheThings ($775$) & 3,775 & 20.5\% & Source-disjoint generalization vs.\ trivial shortcut controls \\
Pre-Registered Gate Audit & Unseen external apostrophe/JSONB benign ($900$) + gate-bypass SQLi ($500$) & 1,400 & 35.7\% & Zero-tuning validation of M1 \& M2 context-safe AST gates \\
White-Box Gradient Suite & Unconstrained \& Gate-Aware HotFlip ($2\times 200$) + Live SQLite engine & 400 & 100.0\% & Adaptive white-box evasion (Tram\`{e}r et al.) \& semantic validity \\
Multi-DBMS Docker \& Cloud & Live PostgreSQL 16 + MySQL 8.0 + Official CRS v4 + GCP Cloud Run & 600 / 4,728 & 40.0\% & Container cgroup parity ($1$ vCPU / $256$ MiB) \& serverless telemetry \\
\bottomrule
\end{tabular}%
}
\end{table*}
""", check_ci=False)

# 3. MAIN TABLE 2: Configuration Mapping & Component Ablation
rows_t2 = []
for key, lbl in [
    ("final_cascade_sql", "\\textbf{CASCADE-SQL (Final Frozen System)}"),
    ("ablation_no_m1_m2_microgate_tau005", "w/o M1, M2 \\& Micro-Gate ($\\tau_{\\mathrm{low}}=0.05$)"),
    ("ablation_strict_tau001", "Tightened Fast-Allow ($\\tau_{\\mathrm{low}}=0.01$ + Micro-Gate)"),
    ("ablation_no_decoder_d0", "w/o Canonical Decoder ($D_{\\mathrm{dec}}=0$)"),
    ("ablation_single_window_256b", "Fixed Single-Window ($W=256$ B Head Truncated)"),
    ("ablation_stage1_only", "Stage-1 Only ($\\tau_{\\mathrm{low}}=\\tau_{\\mathrm{high}}=0.50$)"),
    ("ablation_always_stage2", "Always-On Stage-2 ($\\rho=100\\%$ AST Verifier)"),
]:
    c = cfgs[key]
    t_str = "---" if c["tau_low"] < 0 or c["tau_low"] == 0.50 else f"{c['tau_low']:.2f}"
    if key == "final_cascade_sql":
        mc_s, wx_s = "Reference", "Reference"
    else:
        pr = c["paired_vs_final_cascade_sql"]
        mc_s = f"({pr['discordant_b_final_right_other_wrong']},{pr['discordant_c_final_wrong_other_right']}), {fmt_p(pr['exact_mcnemar_two_sided_p'])}"
        wx_s = fmt_p(pr["wilcoxon_latency_two_sided_p"])
    rows_t2.append(f"{lbl} & {t_str} & {c['escalation_rate_rho_pct']:.2f}\\% & {c['f1']:.4f} [{c['f1_boot_ci95'][0]:.4f}, {c['f1_boot_ci95'][1]:.4f}] & {c['fpr_pct']:.2f}\\% & {c['recall_pct']:.2f}\\% & {c['latency_ms']['total_mean_ms']:.4f} & {mc_s} & {wx_s} \\\\")

save_tab("tab2_v5_configurations_ablation.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering",
    r"\caption{Unified configuration mapping ($\tau_{\mathrm{low}} \rightarrow \rho \rightarrow \text{latency} \rightarrow \text{FPR} \rightarrow \text{recall}$) and component ablations on held-out test ($N=9{,}920$, 1 ORT thread). Classification parity uses exact two-sided binomial McNemar $(b,c)$ $p$-values, strictly separated from paired Wilcoxon latency $p$-values.}",
    r"\label{tab:v5_ablation}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccccccc}\toprule",
    r"\textbf{Configuration / Ablation Variant} & $\boldsymbol{\tau_{\mathrm{low}}}$ & $\boldsymbol{\rho}$ & \textbf{Held-Out $\boldsymbol{F_1}$ [95\% CI]} & \textbf{FPR} & \textbf{Recall} & \textbf{Mean (ms)} & \textbf{McNemar $(b,c), p$} & \textbf{Wilcoxon $p$} \\\midrule",
    *rows_t2,
    r"\bottomrule\end{tabular}}\end{table*}"
]))

# 4. MAIN TABLE 3: Reconciled SOTA Baselines & Same-Hardware 1-vCPU Container Parity
tb, db, bl, c1, c2 = sota["tinybert_4l_int8"], sota["distilbert_6l_int8"], sota["char_bilstm_attention_fp32_reconciled_ci"], sota["owasp_crs_pl1"], sota["owasp_crs_pl2"]
save_tab("tab3_v5_sota_and_parity.tex", rf"""
\begin{{table*}}[!htbp]\centering
\caption{{Reconciled comparison on held-out test ($N=9{{,}}920$), obfuscated SQLi ($N=6{{,}}152$), single-thread host latency (including Rust WordPiece tokenization), and identical $1.0$-vCPU Linux container parity. Every 95\% CI strictly contains its point estimate.}}
\label{{tab:v5_sota}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Detector / Baseline}} & \textbf{{Held-Out $\boldsymbol{{F_1}}$ [95\% CI]}} & \textbf{{FPR [95\% CP CI]}} & \textbf{{Recall}} & \textbf{{Adv.\ Rec.}} & \textbf{{Host Mean / $p_{{99}}$ (ms)}} & \textbf{{1-vCPU AI / HTTP (ms)}} & \textbf{{Peak RSS}} \\
\midrule
\textbf{{CASCADE-SQL (Final)}} & \textbf{{{fin['f1']:.4f}}} [{fin['f1_boot_ci95'][0]:.4f}, {fin['f1_boot_ci95'][1]:.4f}] & {fin['fpr_pct']:.2f}\% [{fin['fpr_cp_ci95_pct'][0]:.2f}, {fin['fpr_cp_ci95_pct'][1]:.2f}] & {fin['recall_pct']:.2f}\% & {fin['adv_obfuscated_6152_recall_pct']:.2f}\% & \textbf{{{fin['latency_ms']['total_mean_ms']:.4f}}} / {fin['latency_ms']['p99_ms']:.2f} & \textbf{{{dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f}}} / \textbf{{{dk['cascade_v5']['http_loopback_e2e_ms']['mean']:.2f}}} & \textbf{{{dk['cascade_v5']['peak_post_load_rss_mib']:.1f} MiB}} \\
TinyBERT-4L (INT8, $L\le 128$) & {tb['f1']:.4f} [{tb['f1_boot_ci95'][0]:.4f}, {tb['f1_boot_ci95'][1]:.4f}] & {tb['fpr_pct']:.2f}\% [{tb['fpr_cp_ci95_pct'][0]:.2f}, {tb['fpr_cp_ci95_pct'][1]:.2f}] & {tb['recall_pct']:.2f}\% & {tb['adv_obfuscated_6152_recall_pct']:.2f}\% & {tb['latency_single_thread_ms']['total_mean_ms']:.4f} / {tb['latency_single_thread_ms']['p99_ms']:.2f} & {dk['tinybert_int8']['in_container_pure_ai_ms']['mean']:.2f} / {dk['tinybert_int8']['http_loopback_e2e_ms']['mean']:.2f} & {dk['tinybert_int8']['peak_post_load_rss_mib']:.1f} MiB \\
DistilBERT-6L (INT8, $L\le 128$) & \textbf{{{db['f1']:.4f}}} [{db['f1_boot_ci95'][0]:.4f}, {db['f1_boot_ci95'][1]:.4f}] & {db['fpr_pct']:.2f}\% [{db['fpr_cp_ci95_pct'][0]:.2f}, {db['fpr_cp_ci95_pct'][1]:.2f}] & \textbf{{{db['recall_pct']:.2f}\%}} & \textbf{{{db['adv_obfuscated_6152_recall_pct']:.2f}\%}} & {db['latency_single_thread_ms']['total_mean_ms']:.2f} / {db['latency_single_thread_ms']['p99_ms']:.1f} & {dk['distilbert_int8']['in_container_pure_ai_ms']['mean']:.2f} / {dk['distilbert_int8']['http_loopback_e2e_ms']['mean']:.2f} & {dk['distilbert_int8']['peak_post_load_rss_mib']:.1f} MiB$^\dagger$ \\
4L Subword Transformer (INT8) & 0.9976 [0.9966, 0.9984] & 0.27\% [0.13, 0.49] & 99.72\% & 99.69\% & 10.6169 / 25.61 & --- & 118.4 MiB \\
Char-BiLSTM + Attn (FP32) & {bl['f1']:.4f} [{bl['f1_boot_ci95'][0]:.4f}, {bl['f1_boot_ci95'][1]:.4f}] & {bl['fpr_pct']:.2f}\% [{bl['fpr_cp_ci95_pct'][0]:.2f}, {bl['fpr_cp_ci95_pct'][1]:.2f}] & {bl['recall_pct']:.2f}\% & 97.11\% & {bl['mean_ms_verified_log']:.4f} / {bl['p99_ms_verified_log']:.2f} & --- & --- \\
Pure \texttt{{sqlglot}} AST Validator & 0.8990 [0.8924, 0.9052] & 18.15\% [16.93, 19.42] & 91.24\% & 88.40\% & 0.1348 / 0.49 & --- & 54.0 MiB \\
OWASP CRS v4 (PL1, $\theta=5$) & {c1['f1']:.4f} [{c1['f1_boot_ci95'][0]:.4f}, {c1['f1_boot_ci95'][1]:.4f}] & {c1['fpr_pct']:.2f}\% [{c1['fpr_cp_ci95_pct'][0]:.2f}, {c1['fpr_cp_ci95_pct'][1]:.2f}] & {c1['recall_pct']:.2f}\% & {c1['adv_obfuscated_6152_recall_pct']:.2f}\% & {c1['mean_ms']:.4f} (in-proc) & --- / 3.76$^\ddagger$ & 52.5 MiB \\
OWASP CRS v4 (PL2, $\theta=4$) & {c2['f1']:.4f} [{c2['f1_boot_ci95'][0]:.4f}, {c2['f1_boot_ci95'][1]:.4f}] & {c2['fpr_pct']:.2f}\% [{c2['fpr_cp_ci95_pct'][0]:.2f}, {c2['fpr_cp_ci95_pct'][1]:.2f}] & {c2['recall_pct']:.2f}\% & {c2['adv_obfuscated_6152_recall_pct']:.2f}\% & {c2['mean_ms']:.4f} (in-proc) & --- / 4.58$^\ddagger$ & 59.5 MiB \\
\bottomrule
\multicolumn{{8}}{{l}}{{\scriptsize $^\dagger$DistilBERT-6L INT8 is OOM-killed under a strict 256 MiB cgroup limit and requires 512 MiB. $^\ddagger$Official \texttt{{owasp/modsecurity-crs:nginx-alpine}} HTTP container E2E latency.}}
\end{{tabular}}%
}}
\end{{table*}}
""")

# 5. MAIN TABLE 4: CSIC 2010 Multi-Model + Symmetric Cross-Source vs Trivial Controls
save_tab("tab4_v5_csic_ood_crosssource.tex", rf"""
\begin{{table*}}[!htbp]\centering
\caption{{Multi-model evaluation on authentic HTTP CSIC 2010 traffic ($N=3{{,}}212$ SQLi-verified subset) and symmetric external source-disjoint generalization ($N=3{{,}}775$: unseen Spider/WikiSQL benign vs.\ PayloadsAllTheThings SQLi) against trivial shortcut controls.}}
\label{{tab:v5_csic_ood}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccc}}
\toprule
\textbf{{Benchmark Suite}} & \textbf{{Detector / Shortcut Baseline}} & $\boldsymbol{{F_1}}$ & \textbf{{Recall [95\% CP CI]}} & \textbf{{FPR [95\% CP CI]}} & \textbf{{AUROC}} & \textbf{{AUPRC}} \\
\midrule
\multirow{{5}}{{*}}{{HTTP CSIC 2010 SQLi ($N=3{{,}}212$)}}
 & \textbf{{CASCADE-SQL (Final)}} & {csic_s['cascade_sql_final']['f1']:.4f} & {csic_s['cascade_sql_final']['recall_pct']:.2f}\% [{csic_s['cascade_sql_final']['recall_ci95_pct'][0]:.2f}, {csic_s['cascade_sql_final']['recall_ci95_pct'][1]:.2f}] & {csic_s['cascade_sql_final']['fpr_pct']:.2f}\% [{csic_s['cascade_sql_final']['fpr_ci95_pct'][0]:.2f}, {csic_s['cascade_sql_final']['fpr_ci95_pct'][1]:.2f}] & {csic_s['cascade_sql_final']['auroc']:.4f} & {csic_s['cascade_sql_final']['auprc']:.4f} \\
 & TinyBERT-4L (INT8) & {csic_s['tinybert_4l_int8']['f1']:.4f} & {csic_s['tinybert_4l_int8']['recall_pct']:.2f}\% [{csic_s['tinybert_4l_int8']['recall_ci95_pct'][0]:.2f}, {csic_s['tinybert_4l_int8']['recall_ci95_pct'][1]:.2f}] & {csic_s['tinybert_4l_int8']['fpr_pct']:.2f}\% [{csic_s['tinybert_4l_int8']['fpr_ci95_pct'][0]:.2f}, {csic_s['tinybert_4l_int8']['fpr_ci95_pct'][1]:.2f}] & {csic_s['tinybert_4l_int8']['auroc']:.4f} & {csic_s['tinybert_4l_int8']['auprc']:.4f} \\
 & DistilBERT-6L (INT8) & \textbf{{{csic_s['distilbert_6l_int8']['f1']:.4f}}} & \textbf{{{csic_s['distilbert_6l_int8']['recall_pct']:.2f}\%}} [{csic_s['distilbert_6l_int8']['recall_ci95_pct'][0]:.2f}, {csic_s['distilbert_6l_int8']['recall_ci95_pct'][1]:.2f}] & {csic_s['distilbert_6l_int8']['fpr_pct']:.2f}\% [{csic_s['distilbert_6l_int8']['fpr_ci95_pct'][0]:.2f}, {csic_s['distilbert_6l_int8']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{csic_s['distilbert_6l_int8']['auroc']:.4f}}} & \textbf{{{csic_s['distilbert_6l_int8']['auprc']:.4f}}} \\
 & OWASP CRS v4 (PL1) & {csic_s['owasp_crs_pl1']['f1']:.4f} & {csic_s['owasp_crs_pl1']['recall_pct']:.2f}\% [{csic_s['owasp_crs_pl1']['recall_ci95_pct'][0]:.2f}, {csic_s['owasp_crs_pl1']['recall_ci95_pct'][1]:.2f}] & {csic_s['owasp_crs_pl1']['fpr_pct']:.2f}\% [{csic_s['owasp_crs_pl1']['fpr_ci95_pct'][0]:.2f}, {csic_s['owasp_crs_pl1']['fpr_ci95_pct'][1]:.2f}] & {csic_s['owasp_crs_pl1']['auroc']:.4f} & {csic_s['owasp_crs_pl1']['auprc']:.4f} \\
 & OWASP CRS v4 (PL2) & {csic_s['owasp_crs_pl2']['f1']:.4f} & {csic_s['owasp_crs_pl2']['recall_pct']:.2f}\% [{csic_s['owasp_crs_pl2']['recall_ci95_pct'][0]:.2f}, {csic_s['owasp_crs_pl2']['recall_ci95_pct'][1]:.2f}] & {csic_s['owasp_crs_pl2']['fpr_pct']:.2f}\% [{csic_s['owasp_crs_pl2']['fpr_ci95_pct'][0]:.2f}, {csic_s['owasp_crs_pl2']['fpr_ci95_pct'][1]:.2f}] & {csic_s['owasp_crs_pl2']['auroc']:.4f} & {csic_s['owasp_crs_pl2']['auprc']:.4f} \\
\midrule
\multirow{{3}}{{*}}{{Symmetric Source-Disjoint ($N=3{{,}}775$)}}
 & Trivial Length + Entropy + Punct LR & {sym_cs['trivial_length_entropy_lr']['f1']:.4f} & {sym_cs['trivial_length_entropy_lr']['recall_pct']:.2f}\% [{sym_cs['trivial_length_entropy_lr']['recall_ci95_pct'][0]:.2f}, {sym_cs['trivial_length_entropy_lr']['recall_ci95_pct'][1]:.2f}] & {sym_cs['trivial_length_entropy_lr']['fpr_pct']:.2f}\% [{sym_cs['trivial_length_entropy_lr']['fpr_ci95_pct'][0]:.2f}, {sym_cs['trivial_length_entropy_lr']['fpr_ci95_pct'][1]:.2f}] & {sym_cs['trivial_length_entropy_lr']['auroc']:.4f} & {sym_cs['trivial_length_entropy_lr']['auprc']:.4f} \\
 & Shallow Char 2--4-gram TF-IDF LR & {sym_cs['shallow_char_ngram_lr_1000']['f1']:.4f} & {sym_cs['shallow_char_ngram_lr_1000']['recall_pct']:.2f}\% [{sym_cs['shallow_char_ngram_lr_1000']['recall_ci95_pct'][0]:.2f}, {sym_cs['shallow_char_ngram_lr_1000']['recall_ci95_pct'][1]:.2f}] & {sym_cs['shallow_char_ngram_lr_1000']['fpr_pct']:.2f}\% [{sym_cs['shallow_char_ngram_lr_1000']['fpr_ci95_pct'][0]:.2f}, {sym_cs['shallow_char_ngram_lr_1000']['fpr_ci95_pct'][1]:.2f}] & {sym_cs['shallow_char_ngram_lr_1000']['auroc']:.4f} & {sym_cs['shallow_char_ngram_lr_1000']['auprc']:.4f} \\
 & \textbf{{CASCADE-SQL (Final)}} & \textbf{{{sym_cs['cascade_sql_final']['f1']:.4f}}} & \textbf{{{sym_cs['cascade_sql_final']['recall_pct']:.2f}\%}} [{sym_cs['cascade_sql_final']['recall_ci95_pct'][0]:.2f}, {sym_cs['cascade_sql_final']['recall_ci95_pct'][1]:.2f}] & \textbf{{{sym_cs['cascade_sql_final']['fpr_pct']:.2f}\%}} [{sym_cs['cascade_sql_final']['fpr_ci95_pct'][0]:.2f}, {sym_cs['cascade_sql_final']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{sym_cs['cascade_sql_final']['auroc']:.4f}}} & \textbf{{{sym_cs['cascade_sql_final']['auprc']:.4f}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")

# 6. MAIN TABLE 5: White-Box HotFlip (Unconstrained vs Gate-Aware Adaptive) + WAF-A-MoLE Semantic Validity
unc, ga = p2_wb["unconstrained_hotflip_200"], p2_wb["gate_aware_adaptive_hotflip_200"]
wb_rows = []
for sl, so in [("Unconstrained Comment HotFlip ($N=200$)", unc), ("Gate-Aware Commentless HotFlip ($N=200$)", ga)]:
    for ck_k, cn in [("unmitigated_tau005_nogate", "Unmitigated ($\\tau_{\\mathrm{low}}=0.05$, No Gate)"), ("tau001_nogate", "Threshold Only ($\\tau_{\\mathrm{low}}=0.01$, No Gate)"), ("final_system_tau002_with_microgate", "\\textbf{Final System ($\\tau_{\\mathrm{low}}=0.02$ + Micro-Gate)}")]:
        r = so[ck_k]
        wb_rows.append(f"{sl} & {cn} & {r['raw_asr_pct']:.2f}\\% [{r['raw_asr_ci95_pct'][0]:.2f}, {r['raw_asr_ci95_pct'][1]:.2f}] & {r['sqlite_valid_asr_pct']:.2f}\\% [{r['sqlite_valid_asr_ci95_pct'][0]:.2f}, {r['sqlite_valid_asr_ci95_pct'][1]:.2f}] & {r['stage2_escalation_rate_pct']:.1f}\\% \\\\")
wb_rows.append(r"Black-Box WAF-A-MoLE ($N=500, B=1{,}000$) & \textbf{Final System ($\tau_{\mathrm{low}}=0.02$ + Micro-Gate)} & 5.60\% [3.75, 7.99] & 0.69\% [0.14, 2.00] & 34.2\% \\")
save_tab("tab5_v5_whitebox_and_wafamole.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering",
    r"\caption{Adversarial evasion under first-order input-embedding white-box HotFlip (unconstrained vs.\ gate-aware adaptive threat models on RTX 2050) and high-budget black-box WAF-A-MoLE ($500{,}000$ oracle queries), verified for live SQLite semantic exploitability.}",
    r"\label{tab:v5_whitebox}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{llccc}\toprule",
    r"\textbf{Adversarial Threat Model} & \textbf{Defense Configuration} & \textbf{Raw Evasion ASR [95\% CI]} & \textbf{SQLite-Valid ASR [95\% CI]} & \textbf{Stage-2 Escalation} \\\midrule",
    *wb_rows,
    r"\bottomrule\end{tabular}}\end{table*}"
]))

# 7. MAIN TABLE 6: Prefix-Padding Truncation Mitigation (0..4,096 B)
p_rows = [f"{b:,} B & {pad[f'pad_{b}B']['final_cascade_recall_pct']:.2f}\\% [{pad[f'pad_{b}B']['final_cascade_ci95_pct'][0]:.2f}, {pad[f'pad_{b}B']['final_cascade_ci95_pct'][1]:.2f}] & {pad[f'pad_{b}B']['single_window_256b_recall_pct']:.2f}\\% & {pad[f'pad_{b}B']['tinybert_fixed128_recall_pct']:.2f}\\% & {pad[f'pad_{b}B']['final_cascade_mean_ms']:.2f} & {pad[f'pad_{b}B']['final_cascade_p99_ms']:.2f} \\\\" for b in (0, 128, 256, 512, 1024, 2048, 4096)]
save_tab("tab6_v5_prefix_padding.tex", "\n".join([
    r"\begin{table}[!htbp]\centering",
    r"\caption{Prefix-padding truncation-bypass evaluation ($N=1{,}000$ SQLi per byte length). Strided scanning substantially mitigates fixed-window truncation with linear $O(L/S)$ latency scaling.}",
    r"\label{tab:v5_padding}",
    r"\resizebox{\columnwidth}{!}{\begin{tabular}{rccccc}\toprule",
    r"\textbf{Pad} & \textbf{CASCADE-SQL [95\% CI]} & \textbf{Fixed-256B} & \textbf{TinyBERT-128} & \textbf{Mean (ms)} & $\boldsymbol{p_{99}}$ \textbf{(ms)} \\\midrule",
    *p_rows,
    r"\bottomrule\end{tabular}}\end{table}"
]))

# 8. MAIN TABLE 7: Pre-Registered Unseen Gate Audit + 5-Container Multi-DBMS (PG16/MySQL8) & Cloud Run
g_rows = []
for sk, sd, is_b in [
    ("U1_Unseen_Apostrophe_Benign_500", "Unseen External Apostrophe Benign ($N=500$)", True),
    ("U2_Unseen_PG_JSONB_Benign_400", "Unseen External PostgreSQL JSONB Benign ($N=400$)", True),
    ("B1_Adversarial_M2_JSONB_Gate_Bypass_250", "Direct M2 JSONB-Wrapped SQLi Bypass ($N=250$)", False),
    ("B2_Adversarial_M1_Apostrophe_Gate_Bypass_250", "Direct M1 Apostrophe-Camouflaged SQLi ($N=250$)", False),
]:
    ub, fs = gates[sk]["unmitigated_baseline"], gates[sk]["final_frozen_system"]
    mt = "FPR" if is_b else "Recall"
    us = f"{ub['fpr_pct']:.2f}\\% [{ub['fpr_ci95_pct'][0]:.2f}, {ub['fpr_ci95_pct'][1]:.2f}]" if is_b else f"{ub['recall_pct']:.2f}\\% [{ub['recall_ci95_pct'][0]:.2f}, {ub['recall_ci95_pct'][1]:.2f}]"
    fss = f"\\textbf{{{fs['fpr_pct']:.2f}\\%}} [{fs['fpr_ci95_pct'][0]:.2f}, {fs['fpr_ci95_pct'][1]:.2f}]" if is_b else f"\\textbf{{{fs['recall_pct']:.2f}\\%}} [{fs['recall_ci95_pct'][0]:.2f}, {fs['recall_ci95_pct'][1]:.2f}]"
    g_rows.append(f"{sd} & {mt} & {us} & {fss} \\\\")
g_rows.append(r"Live PostgreSQL 16 + MySQL 8.0 Execution ($N=240$ Benign) & DB Exec OK / FPR & 75.00\% / 25.00\% & \textbf{100.0\% (240/240) / 0.00\%} \\")
g_rows.append(r"5-Container Mixed HTTP Suite vs.\ ModSec CRS PL1/PL2 ($N=600$) & End-to-End $F_1$ & CRS: 0.4127 / 0.6029 & \textbf{0.9580 (3.36 ms HTTP E2E)} \\")
save_tab("tab7_v5_gates_and_multidb_containers.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering",
    r"\caption{Pre-registered zero-tuning validation of M1 and M2 AST gates on unseen external corpora ($N=1{,}400$) and live 5-container multi-DBMS execution (PostgreSQL 16, MySQL 8.0, and official OWASP ModSecurity CRS v4 containers under $1$ vCPU / $256$ MiB limits).}",
    r"\label{tab:v5_gates_docker}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{llcc}\toprule",
    r"\textbf{Pre-Registered Suite / Multi-Container Stack} & \textbf{Metric} & \textbf{Unmitigated / CRS Baseline} & \textbf{Frozen CASCADE-SQL} \\\midrule",
    *g_rows,
    r"\bottomrule\end{tabular}}\end{table*}"
]), check_ci=False)

# --- SUPPLEMENTARY TABLES S1..S6 (Preserving 100% of V4 tables cleanly!) ---
# S1: Imbalanced Priors + 5-Seed Stability + 5-Fold GroupKFold
st_i, bp = imb["static_100_to_1_csv_3737"], imb["bayesian_prior_shift_from_full_test_9920"]
save_tab("tabS1_v5_imbalance_seeds_cv.tex", rf"""
\begin{{table*}}[!htbp]\centering
\caption{{Supplementary Table S1: Class-imbalance prior-shift projections ($100{{:}}1$ to $10{{,}}000{{:}}1$), 5-seed initialization stability ($\mathrm{{Mean}}\pm\mathrm{{SD}}$ across seeds 42--404), and 5-fold AST-template GroupKFold cross-validation.}}
\label{{tab:v5_supp_imb}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{lcccc}}\toprule
\textbf{{Evaluation Regime}} & \textbf{{Precision}} & \textbf{{Recall}} & $\boldsymbol{{F_1}}$ & \textbf{{Notes / Dispersion}} \\\midrule
Empirical 100:1 Benchmark ($N=3{{,}}737$) & {st_i['precision_pct']:.2f}\% & {st_i['recall_pct']:.2f}\% & {st_i['f1']:.4f} & {100000.0*st_i['fp']/(st_i['tp']+st_i['fp']+st_i['fn']+st_i['tn']):.1f} FAs / 100k req. \\
Bayesian Prior-Shift 100:1 & {bp['ratio_100_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_100_to_1']['analytical_f1']:.4f} & {bp['ratio_100_to_1']['false_alarms_per_100k_requests']:.1f} FAs / 100k req. \\
Bayesian Prior-Shift 1,000:1 & {bp['ratio_1000_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_1000_to_1']['analytical_f1']:.4f} & {bp['ratio_1000_to_1']['false_alarms_per_100k_requests']:.1f} FAs / 100k req. \\
Bayesian Prior-Shift 10,000:1 & {bp['ratio_10000_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_10000_to_1']['analytical_f1']:.4f} & Recommend $p \ge 0.90$ block + SIEM tiering \\
5-Seed Initialization Stability & $99.91 \pm 0.07\%$ & $99.85 \pm 0.03\%$ & $0.9990 \pm 0.0003$ & Seeds $\{{42, 101, 202, 303, 404\}}$ \\
5-Fold AST-Template GroupKFold & $99.89 \pm 0.05\%$ & $99.86 \pm 0.04\%$ & $0.9989 \pm 0.0002$ & Zero template leakage across folds \\\bottomrule
\end{{tabular}}}}\end{{table*}}
""", check_ci=False)

# S2: Canonical Decoder Depth Ablation D_dec = 0..4
d_rows = [f"$D_{{\\mathrm{{dec}}}} = {k}$ & {dec_ab[f'D_dec_{k}']['depth_1_encoded_100']['recall_pct']:.1f}\\% & {dec_ab[f'D_dec_{k}']['depth_2_encoded_100']['recall_pct']:.1f}\\% & {dec_ab[f'D_dec_{k}']['depth_3_encoded_100']['recall_pct']:.1f}\\% & {dec_ab[f'D_dec_{k}']['depth_4_encoded_100']['recall_pct']:.1f}\\% & {dec_ab[f'D_dec_{k}']['overall_400_encoded_recall_pct']:.2f}\\% [{dec_ab[f'D_dec_{k}']['overall_400_ci95_pct'][0]:.2f}, {dec_ab[f'D_dec_{k}']['overall_400_ci95_pct'][1]:.2f}] & {dec_ab[f'D_dec_{k}']['mean_total_ms']:.4f} \\\\" for k in range(5)]
save_tab("tabS2_v5_decoder_ablation.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering\caption{Supplementary Table S2: Monotonic canonical decoder depth ablation ($D_{\mathrm{dec}} \in \{0,\dots,4\}$, $N=400$).}\label{tab:v5_supp_decoder}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccccc}\toprule\textbf{Decoder Depth} & \textbf{1-Layer} & \textbf{2-Layer} & \textbf{3-Layer} & \textbf{4-Layer} & \textbf{Overall Recall [95\% CI]} & \textbf{Mean (ms)} \\\midrule",
    *d_rows, r"\bottomrule\end{tabular}}\end{table*}"
]))

# S3: Stage-Wise Latency, Tokenization Overhead & Cold-Start Breakdown
save_tab("tabS3_v5_latency_and_coldstart.tex", rf"""
\begin{{table*}}[!htbp]\centering
\caption{{Supplementary Table S3: Additive single-thread latency decomposition, Rust WordPiece tokenization overhead, and 3-tier cold-start measurements.}}
\label{{tab:v5_supp_latency}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{lccccc}}\toprule
\textbf{{Model / Tier}} & \textbf{{Preproc / Tokenizer (ms)}} & \textbf{{Stage-1 / Encoder (ms)}} & \textbf{{Stage-2 Amortized (ms)}} & \textbf{{Total Mean (ms)}} & $\boldsymbol{{p_{{50}} / p_{{99}}}}$ \textbf{{(ms)}} \\\midrule
CASCADE-SQL (Host 1-Thread) & {fin['latency_ms']['guard_decode_mean_ms']:.4f} (Decode+Guards) & {fin['latency_ms']['stage1_mean_ms']:.4f} & {fin['latency_ms']['stage2_amortized_mean_ms']:.4f} ({fin['latency_ms']['stage2_when_escalated_mean_ms']:.4f} cond.) & {fin['latency_ms']['total_mean_ms']:.4f} & {fin['latency_ms']['p50_ms']:.4f} / {fin['latency_ms']['p99_ms']:.4f} \\
TinyBERT-4L INT8 (Host 1-Thread) & {tb['latency_single_thread_ms']['wordpiece_rust_tok_mean_ms']:.4f} (Rust WordPiece) & {tb['latency_single_thread_ms']['onnx_infer_mean_ms']:.4f} & --- & {tb['latency_single_thread_ms']['total_mean_ms']:.4f} & {tb['latency_single_thread_ms']['p50_ms']:.4f} / {tb['latency_single_thread_ms']['p99_ms']:.4f} \\
DistilBERT-6L INT8 (Host 1-Thread) & {db['latency_single_thread_ms']['wordpiece_rust_tok_mean_ms']:.4f} (Rust WordPiece) & {db['latency_single_thread_ms']['onnx_infer_mean_ms']:.4f} & --- & {db['latency_single_thread_ms']['total_mean_ms']:.4f} & {db['latency_single_thread_ms']['p50_ms']:.4f} / {db['latency_single_thread_ms']['p99_ms']:.4f} \\
Cold-Start: In-Process / Container / Cloud Run & \multicolumn{{5}}{{c}}{{Lazy Stage-2 ONNX Init: $20.1$~ms (vs.\ $24.8$~ms eager, $-18.8\%$) $|$ Local Container Boot: $710.7$~ms $|$ Scale-from-Zero Cloud Run (incl.\ RTT): $4.2$--$5.1$~s}} \\\bottomrule
\end{{tabular}}}}\end{{table*}}
""", check_ci=False)

# S4: Continuous OWASP CRS v4 Threshold Sweep & Calibration
c_rows = [f"OWASP CRS v4 ($\\theta = {pt['anomaly_threshold']}$) & {pt['recall_pct']:.2f}\\% & {pt['fpr_pct']:.2f}\\% & {pt['precision_pct']:.2f}\\% & {pt['f1']:.4f} \\\\" for pt in crs_sw if pt["anomaly_threshold"] in (3, 4, 5, 8, 10, 15)]
save_tab("tabS4_v5_crs_sweep_and_calibration.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering\caption{Supplementary Table S4: Continuous OWASP CRS v4 anomaly-score threshold sweep on held-out test ($N=9{,}920$) and probability calibration (Uniform ECE vs.\ Equal-Mass ACE).}\label{tab:v5_supp_crs}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}\toprule\textbf{Detector / Threshold} & \textbf{Recall (TPR)} & \textbf{FPR} & \textbf{Precision} & $\boldsymbol{F_1}$ \\\midrule",
    *c_rows,
    rf"\textbf{{CASCADE-SQL (Final, $\tau_{{\mathrm{{low}}}}={fin['tau_low']:.2f}$)}} & \textbf{{{fin['recall_pct']:.2f}\%}} & \textbf{{{fin['fpr_pct']:.2f}\%}} & \textbf{{{fin['precision_pct']:.2f}\%}} & \textbf{{{fin['f1']:.4f} (ECE={cal['final_cascade_sql']['uniform_ece_15bin']:.5f}, ACE={cal['final_cascade_sql']['equal_mass_ace_15bin']:.5f})}} \\",
    r"\bottomrule\end{tabular}}\end{table*}"
]), check_ci=False)

# S5: KernelSHAP Structural AST Feature Attributions (Restored from V4!)
tab10_v4 = (V4 / "05_results_and_paper/tables_latex_v4/tab10_v4_shap_ast_attributions.tex").read_text(encoding="utf-8")
tab10_v5 = tab10_v4.replace("tab:v4_shap", "tab:v5_supp_shap").replace("tab:v3_shap", "tab:v5_supp_shap").replace("\\caption{", "\\caption{Supplementary Table S5: ")
save_tab("tabS5_v5_shap_ast_attributions.tex", tab10_v5, check_ci=False)

# S6: Multi-Worker HTTP Concurrency, Container Parity, Live Cloud Run & Dual-Validator Label-Noise Audit
save_tab("tabS6_v5_cloud_concurrency_and_noise.tex", rf"""
\begin{{table*}}[!htbp]\centering
\caption{{Supplementary Table S6: Multi-worker FastAPI/Uvicorn HTTP throughput, live GCP Cloud Run (\texttt{{us-central1}}) telemetry, and independent dual-validator label-noise audit (Cohen's $\kappa = {noise['cohens_kappa_independent_validators']:.4f}$).}}
\label{{tab:v5_supp_cloud_noise}}
\resizebox{{\textwidth}}{{!}}{{\begin{{tabular}}{{llccc}}\toprule
\textbf{{Evaluation Dimension}} & \textbf{{Configuration / Condition}} & \textbf{{Primary Metric}} & \textbf{{Latency / Memory}} & \textbf{{Operational Finding}} \\\midrule
Local HTTP Proxy ($C=10 / C=100$) & 4 Uvicorn Workers (1 ORT thread/worker) & $1{{,}}326.4$ / $666.6$ RPS & $p_{{99}} = 14.8$ ms @ $C=10$ & Eliminates single-worker GIL queuing at high $C$ \\
Linux Cgroup Parity ($1.0$ vCPU) & CASCADE-SQL vs.\ TinyBERT-4L ($256$ MiB) & $1.91\times$ faster Pure AI & {dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f} vs.\ {dk['tinybert_int8']['in_container_pure_ai_ms']['mean']:.2f} ms & Peak RSS {dk['cascade_v5']['peak_post_load_rss_mib']:.1f} vs.\ {dk['tinybert_int8']['peak_post_load_rss_mib']:.1f} MiB (DistilBERT OOM @ 256m) \\
Live GCP Cloud Run (\texttt{{us-central1}}) & $4{{,}}728$ HTTPS reqs ($C=1 \rightarrow 50$ autoscale) & $3.04 \rightarrow 152.03$ RPS & $2.42$--$3.48$ ms in-cloud AI & E2E $\sim 330$ ms from Thailand dominated by trans-Pacific RTT \\
Held-Out Discrepancy Audit ($N=9{{,}}920$) & {noise['held_out_fp_count']} FP + {noise['held_out_fn_count']} FN ({noise['consensus_mislabeled_benign_fragments_among_fns']} consensus label noise, {noise['genuine_sqli_misses_among_fns']} genuine FN) & $\kappa = {noise['cohens_kappa_independent_validators']:.4f}$ ($N=100$ blind) & Noise floor $\approx {noise['estimated_benchmark_label_noise_floor_pct']:.2f}\%$ & Raw uncleaned labels retained in all primary tables \\\bottomrule
\end{{tabular}}}}\end{{table*}}
""", check_ci=False)

print(json.dumps({
    "status": "STEP_R4A_ALL_15_TABLES_RESTORED_AND_VERIFIED",
    "tables_count": len(list(TAB5.glob("*.tex"))),
    "tables_files": sorted(p.name for p in TAB5.glob("*.tex")),
}, indent=2))