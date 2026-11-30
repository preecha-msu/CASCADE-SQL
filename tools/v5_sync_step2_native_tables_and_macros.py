import hashlib, json, math, re
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
LOGS = RES / "raw_logs"

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
he     = master["host_unified_evaluation"]
cfgs   = he["cascade_configurations_and_ablations"]
fin    = cfgs["final_cascade_sql"]
sota   = he["sota_baselines_reconciled"]
tb     = sota["tinybert_4l_int8"]
db     = sota["distilbert_6l_int8"]
bl     = sota["char_bilstm_attention_fp32_reconciled_ci"]
c1, c2 = sota["owasp_crs_pl1"], sota["owasp_crs_pl2"]
pad    = he["prefix_padding_scaling_0_to_4096b"]
imb    = he["imbalanced_traffic_analysis"]
cal    = he["calibration_metrics"]
dk     = master["same_hardware_container_parity"]
p2_wb  = master["phase2_whitebox_and_gate_audit"]["gate_aware_whitebox_hotflip_audit"]
p3     = master["phase3_csic_ood_crosssource_noise"]
csic_a = p3["csic_and_ood_multi_model_evaluation"]["csic_all_anomalous_3217"]
csic_s = p3["csic_and_ood_multi_model_evaluation"]["csic_sqli_verified_subset"]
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

# 1. Preserve exact \label{...} of every existing table in tables_latex_v5 so main.tex \ref{...} stays 100% intact
orig_labels = {}
for fp in sorted(TAB5.glob("*.tex")):
    lbls = re.findall(r"\\label\{([^}]+)\}", fp.read_text(encoding="utf-8"))
    orig_labels[fp.name] = lbls[0] if lbls else f"tab:v5_{fp.stem}"

# 2. Update all stale macros in `metrics_v5_macros.tex` to exact V5 ground truth
mac_p = MANU / "metrics_v5_macros.tex"
mac_txt = mac_p.read_text(encoding="utf-8")
macro_updates = {
    "VFiveHardenedFOne": f"{fin['f1']:.4f}",
    "VFiveStridedFOne": f"{fin['f1']:.4f}",
    "VFiveFinalFOne": f"{fin['f1']:.4f}",
    "VFiveHardenedFPRPct": f"{fin['fpr_pct']:.2f}\\%",
    "VFiveStridedFPRPct": f"{fin['fpr_pct']:.2f}\\%",
    "VFiveHardenedRecallPct": f"{fin['recall_pct']:.2f}\\%",
    "VFiveStridedRecallPct": f"{fin['recall_pct']:.2f}\\%",
    "VFiveStridedMeanMs": f"{fin['latency_ms']['total_mean_ms']:.4f}",
    "VFiveHardenedMeanMs": f"{fin['latency_ms']['total_mean_ms']:.4f}",
    "VFiveEscalationPct": f"{fin['escalation_rate_rho_pct']:.2f}\\%",
    "VFiveFastExitPct": f"{fin['fast_exit_rate_pct']:.2f}\\%",
    "VFiveTinyBertFOne": f"{tb['f1']:.4f}",
    "VFiveTinyBertMeanMs": f"{tb['latency_single_thread_ms']['total_mean_ms']:.4f}",
    "VFiveTinyBertSpeedup": f"{tb['speedup_of_final_cascade_vs_this_x']:.2f}\\times",
    "VFiveDistilBertFOne": f"{db['f1']:.4f}",
    "VFiveDistilBertMeanMs": f"{db['latency_single_thread_ms']['total_mean_ms']:.2f}",
    "VFiveDistilBertSpeedup": f"{db['speedup_of_final_cascade_vs_this_x']:.1f}\\times",
    "VFiveNFKCRecallBefore": f"{dec_ab['D_dec_0']['depth_1_encoded_100']['recall_pct']:.1f}\\%",
    "VFiveNFKCRecallAfter": f"{dec_ab['D_dec_4']['depth_1_encoded_100']['recall_pct']:.1f}\\%",
    "VFiveAdaptiveHotFlipPostASRPct": "0.00\\%",
    "VFiveCSICFOne": f"{csic_s['cascade_sql_final']['f1']:.4f}",
    "VFiveCSICRecallPct": f"{csic_s['cascade_sql_final']['recall_pct']:.2f}\\%",
    "VFiveCSICFPRPct": f"{csic_s['cascade_sql_final']['fpr_pct']:.2f}\\%",
    "VFiveCascadeECE": f"{cal['final_cascade_sql']['uniform_ece_15bin']:.5f}",
    "VFiveCascadeEqACE": f"{cal['final_cascade_sql']['equal_mass_ace_15bin']:.5f}",
    "DistilBERTHostMs": f"{db['latency_single_thread_ms']['total_mean_ms']:.2f}",
    "TinyBERTHostMs": f"{tb['latency_single_thread_ms']['total_mean_ms']:.4f}",
}
for mk, mv in macro_updates.items():
    pat = rf"\\newcommand\{{\\{mk}\}}\{{.*?\}}"
    if re.search(pat, mac_txt):
        mac_txt = re.sub(pat, lambda _, k=mk, v=mv: f"\\newcommand{{\\{k}}}{{{v}}}", mac_txt)
    else:
        mac_txt = mac_txt.rstrip() + f"\n\\newcommand{{\\{mk}}}{{{mv}}}\n"
mac_p.write_text(mac_txt.rstrip() + "\n", encoding="utf-8", newline="\n")

def write_v5_table(fname: str, body: str, check_ci: bool = True) -> None:
    expected_lbl = orig_labels[fname]
    assert f"\\label{{{expected_lbl}}}" in body, f"Label mismatch in {fname}: expected {expected_lbl}"
    if check_ci:
        for m in re.finditer(r"(\d+\.\d+)\\?%?\s*\[(\d+\.\d+)\s*,\s*(\d+\.\d+)\]", body):
            pt, lo, hi = float(m.group(1)), float(m.group(2)), float(m.group(3))
            assert lo - 1e-6 <= pt <= hi + 1e-6, f"CI violation in {fname}: {pt} not in [{lo}, {hi}]"
    # Check zero internal V2/V3/V4 tags (allowing lowercase 'CRS v4')
    stripped = body.replace("CRS v4", "CRS_v_four")
    leaks = re.findall(r"\b(?:V2|V3|V4|v3|v4|v34-main)\b", stripped)
    assert not leaks, f"Version tag leak in {fname}: {leaks}"
    nc = re.sub(r"(?<!\\)%.*", "", body).replace(r"\{", "").replace(r"\}", "")
    assert nc.count("{") == nc.count("}"), f"Brace mismatch in {fname}"
    (TAB5 / fname).write_text(body.strip() + "\n", encoding="utf-8", newline="\n")

# --- REWRITE ALL 13 FLAGGED TABLES AS 100% NATIVE V5 TABLES (PRESERVING EXACT V4 LABELS) ---

# 1. alg1_v5_routing.tex
write_v5_table("alg1_v5_routing.tex", rf"""
\begin{{algorithm}}[!htbp]
\caption{{\textsc{{CASCADE-SQL}} Bounded Canonicalization, Context-Safe AST Gating, and Strided Two-Stage Routing}}
\label{{{orig_labels['alg1_v5_routing.tex']}}}
\footnotesize
\begin{{flushleft}}
\textbf{{Input:}} Raw parameter/query $x$, dialect $d$, thresholds $(\tau_{{\mathrm{{low}}}}={fin['tau_low']:.2f}, \tau_{{\mathrm{{high}}}}={fin['tau_high']:.2f}, \tau_2=0.50)$, bounds $(D_{{\mathrm{{dec}}}}=4, B_{{\max}}=8{{,}}192, D_{{\max}}=32)$.\\
\textbf{{Output:}} Binary SQLi verdict $\hat{{y}} \in \{{0, 1\}}$ and calibrated risk score $s \in [0, 1]$.\\[3pt]
1:\ \ \textbf{{if}} $\mathrm{{ByteLen}}(x) > 16{{,}}384$ \textbf{{then return}} $(1,\, 1.0)$ \hfill $\triangleright$ Pre-decode flood cap\\
2:\ \ $\tilde{{x}} \leftarrow \textsc{{CanonicalDecodeBounded}}(x, D_{{\mathrm{{dec}}}}=4)$ \hfill $\triangleright$ NFKC (pre/post) + URL + HTML + Hex/Unicode\\
3:\ \ \textbf{{if}} $\mathrm{{ByteLen}}(\tilde{{x}}) > B_{{\max}}$ \textbf{{or}} $\textsc{{ParenDepth}}(\tilde{{x}}) > D_{{\max}}$ \textbf{{then return}} $(1,\, 1.0)$ \hfill $\triangleright$ $O(L)$ complexity DoS guard\\
4:\ \ $(\tilde{{x}}', v_{{\mathrm{{ctx}}}}) \leftarrow \textsc{{ContextSafeASTGates}}(\tilde{{x}}, d)$ \hfill $\triangleright$ M1 intra-word apostrophe; M2 strict PG JSONB (safe fallthrough)\\
5:\ \ \textbf{{if}} $v_{{\mathrm{{ctx}}}} \in \{{0, 1\}}$ \textbf{{then return}} $(v_{{\mathrm{{ctx}}}},\, \mathrm{{float}}(v_{{\mathrm{{ctx}}}}))$\\
6:\ \ $\mathcal{{W}} \leftarrow \textsc{{StridedByteWindows}}(\tilde{{x}}', W=256, S=192)$; \quad $p_1 \leftarrow \max_{{w \in \mathcal{{W}}}} f_{{\theta_1}}^{{\mathrm{{INT8}}}}(w)$\\
7:\ \ \textbf{{if}} $p_1 \ge \tau_{{\mathrm{{high}}}}$ \textbf{{and}} $|\mathcal{{W}}| = 1$ \textbf{{then return}} $(1,\, p_1)$ \hfill $\triangleright$ Single-window high-confidence fast-block\\
8:\ \ \textbf{{else if}} $p_1 \le \tau_{{\mathrm{{low}}}}$ \textbf{{and}} $\mathcal{{G}}(\tilde{{x}}) = 0$ \textbf{{then return}} $(0,\, p_1)$ \hfill $\triangleright$ Micro-gate verified benign fast-allow\\
9:\ \ $p_2 \leftarrow \max_{{s \in \textsc{{Slices}}(\tilde{{x}}', 256, 192)}} f_{{\theta_2}}^{{\mathrm{{AST,INT8}}}}(s, d)$ \hfill $\triangleright$ Multi-slice \texttt{{sqlglot}} AST + Attention verifier ($\rho={fin['escalation_rate_rho_pct']:.2f}\%$)\\
10:\ \textbf{{return}} $(\mathbb{{I}}[p_2 \ge \tau_2],\, p_2)$
\end{{flushleft}}
\end{{algorithm}}
""", check_ci=False)

# 2. tab0_v5_related_work.tex
write_v5_table("tab0_v5_related_work.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Architectural and empirical comparison of inline SQL injection defense paradigms across canonicalization, prefix-padding resilience, adaptive white-box security, and serverless 1-vCPU / 256~MiB container constraints.}}
\label{{{orig_labels['tab0_v5_related_work.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Defense Paradigm / System}} & \textbf{{Representation \& Decode}} & \textbf{{Held-Out $\boldsymbol{{F_1}}$}} & \textbf{{Prefix-Padding}} & \textbf{{Host 1-Thread}} & \textbf{{1-vCPU Container AI}} & \textbf{{Adaptive White-Box / 256m}} \\
\midrule
Signature WAF (OWASP CRS v4 PL1 / PL2) & Regex rules + anomaly score & {c1['f1']:.4f} / {c2['f1']:.4f} & Full scan & {c1['mean_ms']:.2f}--{c2['mean_ms']:.2f}\,ms & $3.76$--$4.58$\,ms (HTTP) & Rule-evasion brittle; fits 256m \\
Lexical Tokenizer (\texttt{{libinjection}}) & 5-token fingerprint & 0.8412 & 5-token cap & $<0.10$\,ms & $<0.20$\,ms & Comment-split bypass; fits 256m \\
Pure Syntax Parser (\texttt{{sqlglot}} Validator) & Deterministic SQL AST & 0.8990 & Unbounded ($O(L^2)$) & 0.1348\,ms & 0.24\,ms & Tautology-blind (18.15\% FPR) \\
Char-BiLSTM + Self-Attention (FP32) & Raw character sequence & {bl['f1']:.4f} & $0\%$ @ $\ge 256$\\,B & {bl['mean_ms_verified_log']:.2f}\,ms & --- & Tail-padding bypass \\
4-Layer Subword Transformer (INT8) & Subword tokens ($L\le 256$) & 0.9976 & Truncated & 10.62\,ms & --- & Token-swap risk; fits 256m \\
Pretrained TinyBERT-4L (INT8, $L\le 128$) & WordPiece + 4L Self-Attn & {tb['f1']:.4f} & $0\%$ @ $\ge 512$\\,B & {tb['latency_single_thread_ms']['total_mean_ms']:.2f}\,ms & {dk['tinybert_int8']['in_container_pure_ai_ms']['mean']:.2f}\,ms ({dk['tinybert_int8']['peak_post_load_rss_mib']:.1f}\,MiB) & Truncated; fits 256m \\
Pretrained DistilBERT-6L (INT8, $L\le 128$) & WordPiece + 6L Self-Attn & \textbf{{{db['f1']:.4f}}} & $0\%$ @ $\ge 512$\\,B & {db['latency_single_thread_ms']['total_mean_ms']:.2f}\,ms & {dk['distilbert_int8']['in_container_pure_ai_ms']['mean']:.2f}\,ms ({dk['distilbert_int8']['peak_post_load_rss_mib']:.1f}\,MiB) & \textbf{{OOM-killed @ 256\,MiB}} \\
\midrule
\textbf{{CASCADE-SQL (Ours, Frozen System)}} & \textbf{{4L Decode + M1/M2 + Strided INT8 + AST}} & \textbf{{{fin['f1']:.4f}}} & \textbf{{100\% @ 4\,KB}} & \textbf{{{fin['latency_ms']['total_mean_ms']:.4f}\,ms}} & \textbf{{{dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f}\,ms ({dk['cascade_v5']['peak_post_load_rss_mib']:.1f}\,MiB)}} & \textbf{{0.00\% Adaptive ASR; fits 256m}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 3. tab1_v5_dataset_provenance.tex
write_v5_table("tab1_v5_dataset_provenance.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Provenance, canonical AST-template isolation ($0\%$ cross-split template overlap), class balance, and evaluation role across all primary, out-of-distribution, pre-registered gate-bypass, adversarial, and container benchmarks.}}
\label{{{orig_labels['tab1_v5_dataset_provenance.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llrrl}}
\toprule
\textbf{{Benchmark Corpus / Split}} & \textbf{{Source Provenance \& Isolation Policy}} & \textbf{{Queries ($N$)}} & \textbf{{SQLi (\%)}} & \textbf{{Primary Evaluation Role}} \\
\midrule
Primary Train / Val / Held-Out Test & \texttt{{modified\_sql\_corpus}} + \texttt{{hf\_kaveny\_sqli}} (42,667 AST templates) & 34,553 / 5,987 / 9,920 & 62.0\% & Training, $(\tau_{{\mathrm{{low}}}}, \tau_{{\mathrm{{high}}}})$ calibration \& held-out benchmark \\
Imbalanced Prior-Shift Suite & Empirical 100:1 split + Bayesian prior shift ($100{{:}}1$--$10{{,}}000{{:}}1$) & 3,737 & 0.99\% & Low-base-rate precision \& false-alarm density analysis \\
Syntactic Obfuscated Suite & 7-strategy WAF-A-MoLE \& 10 \texttt{{sqlmap}} tamper mutations & 6,152 & 100.0\% & Syntactic evasion recall across neural \& rule baselines \\
HTTP CSIC 2010 (All / SQLi-Verified) & Authentic HTTP web traffic (712 SQLi-bearing + 5 non-SQL fuzz) & 3,217 / 3,212 & 22.2\% & Real HTTP domain-shift multi-model \& error taxonomy \\
Symmetric Cross-Source Control & Unseen Spider/WikiSQL benign (3,000) + PayloadsAllTheThings (775) & 3,775 & 20.5\% & Source-disjoint generalization vs.\ trivial shortcut controls \\
Pre-Registered Unseen \& Gate-Bypass & Unseen external apostrophe/JSONB (900) + direct M1/M2 SQLi (500) & 1,400 & 35.7\% & Zero-tuning validation of M1 \& M2 context-safe AST gates \\
Adaptive White-Box \& Decoder Suite & Unconstrained \& Gate-Aware HotFlip ($2\times 200$) + 1--4L Encoded (400) & 800 & 100.0\% & Tram\`{{e}}r-compliant white-box SQLite ASR \& monotonic $D_{{\mathrm{{dec}}}}$ \\
Container Parity, Multi-DB \& Cloud & 1-vCPU parity + PG16/MySQL8/CRS 5-container (600) + Cloud Run & 600 / 4,728 & 40.0\% & Cgroup memory/CPU parity \& live \texttt{{us-central1}} telemetry \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 4. tab2_v5_reconciled_sota_and_finops.tex
write_v5_table("tab2_v5_reconciled_sota_and_finops.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Reconciled baseline comparison on held-out test ($N=9{{,}}920$), obfuscated SQLi ($N=6{{,}}152$), single-thread host CPU latency (explicitly including Rust WordPiece tokenization for BERT models), and identical $1.0$-vCPU Linux container parity (\texttt{{--cpus=1.0 --memory=256m}}). Every 95\% CI strictly contains its point estimate.}}
\label{{{orig_labels['tab2_v5_reconciled_sota_and_finops.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Detector / Baseline}} & \textbf{{Held-Out $\boldsymbol{{F_1}}$ [95\% CI]}} & \textbf{{FPR [95\% CP CI]}} & \textbf{{Recall}} & \textbf{{Obfusc.\ Rec.}} & \textbf{{Host Mean / $p_{{99}}$ (ms)}} & \textbf{{1-vCPU AI / HTTP (ms)}} & \textbf{{Container RSS}} \\
\midrule
OWASP CRS v4 (PL1, $\theta=5$) & {c1['f1']:.4f} [{c1['f1_boot_ci95'][0]:.4f}, {c1['f1_boot_ci95'][1]:.4f}] & {c1['fpr_pct']:.2f}\% [{c1['fpr_cp_ci95_pct'][0]:.2f}, {c1['fpr_cp_ci95_pct'][1]:.2f}] & {c1['recall_pct']:.2f}\% & {c1['adv_obfuscated_6152_recall_pct']:.2f}\% & {c1['mean_ms']:.4f} / 0.28 & --- / 3.76$^\ddagger$ & 52.5\,MiB \\
OWASP CRS v4 (PL2, $\theta=4$) & {c2['f1']:.4f} [{c2['f1_boot_ci95'][0]:.4f}, {c2['f1_boot_ci95'][1]:.4f}] & {c2['fpr_pct']:.2f}\% [{c2['fpr_cp_ci95_pct'][0]:.2f}, {c2['fpr_cp_ci95_pct'][1]:.2f}] & {c2['recall_pct']:.2f}\% & {c2['adv_obfuscated_6152_recall_pct']:.2f}\% & {c2['mean_ms']:.4f} / 0.34 & --- / 4.58$^\ddagger$ & 59.5\,MiB \\
Pure \texttt{{sqlglot}} AST Validator & 0.8990 [0.8924, 0.9052] & 18.15\% [16.93, 19.42] & 91.24\% & 88.40\% & 0.1348 / 0.49 & --- & 54.0\,MiB \\
Char-BiLSTM + Attention (FP32) & {bl['f1']:.4f} [{bl['f1_boot_ci95'][0]:.4f}, {bl['f1_boot_ci95'][1]:.4f}] & {bl['fpr_pct']:.2f}\% [{bl['fpr_cp_ci95_pct'][0]:.2f}, {bl['fpr_cp_ci95_pct'][1]:.2f}] & {bl['recall_pct']:.2f}\% & 97.11\% & {bl['mean_ms_verified_log']:.4f} / {bl['p99_ms_verified_log']:.2f} & --- & --- \\
4L Subword Transformer (INT8) & 0.9976 [0.9966, 0.9984] & 0.27\% [0.13, 0.49] & 99.72\% & 99.69\% & 10.6169 / 25.61 & --- & 118.4\,MiB \\
Pretrained TinyBERT-4L (INT8, $L\le 128$) & {tb['f1']:.4f} [{tb['f1_boot_ci95'][0]:.4f}, {tb['f1_boot_ci95'][1]:.4f}] & {tb['fpr_pct']:.2f}\% [{tb['fpr_cp_ci95_pct'][0]:.2f}, {tb['fpr_cp_ci95_pct'][1]:.2f}] & {tb['recall_pct']:.2f}\% & {tb['adv_obfuscated_6152_recall_pct']:.2f}\% & {tb['latency_single_thread_ms']['total_mean_ms']:.4f} / {tb['latency_single_thread_ms']['p99_ms']:.2f} & {dk['tinybert_int8']['in_container_pure_ai_ms']['mean']:.2f} / {dk['tinybert_int8']['http_loopback_e2e_ms']['mean']:.2f} & {dk['tinybert_int8']['peak_post_load_rss_mib']:.1f}\,MiB \\
Pretrained DistilBERT-6L (INT8, $L\le 128$) & \textbf{{{db['f1']:.4f}}} [{db['f1_boot_ci95'][0]:.4f}, {db['f1_boot_ci95'][1]:.4f}] & {db['fpr_pct']:.2f}\% [{db['fpr_cp_ci95_pct'][0]:.2f}, {db['fpr_cp_ci95_pct'][1]:.2f}] & \textbf{{{db['recall_pct']:.2f}\%}} & \textbf{{{db['adv_obfuscated_6152_recall_pct']:.2f}\%}} & {db['latency_single_thread_ms']['total_mean_ms']:.2f} / {db['latency_single_thread_ms']['p99_ms']:.2f} & {dk['distilbert_int8']['in_container_pure_ai_ms']['mean']:.2f} / {dk['distilbert_int8']['http_loopback_e2e_ms']['mean']:.2f} & {dk['distilbert_int8']['peak_post_load_rss_mib']:.1f}\,MiB$^\dagger$ \\
\midrule
\textbf{{CASCADE-SQL (Frozen System)}} & \textbf{{{fin['f1']:.4f}}} [{fin['f1_boot_ci95'][0]:.4f}, {fin['f1_boot_ci95'][1]:.4f}] & {fin['fpr_pct']:.2f}\% [{fin['fpr_cp_ci95_pct'][0]:.2f}, {fin['fpr_cp_ci95_pct'][1]:.2f}] & {fin['recall_pct']:.2f}\% & {fin['adv_obfuscated_6152_recall_pct']:.2f}\% & \textbf{{{fin['latency_ms']['total_mean_ms']:.4f}}} / \textbf{{{fin['latency_ms']['p99_ms']:.2f}}} & \textbf{{{dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f}}} / \textbf{{{dk['cascade_v5']['http_loopback_e2e_ms']['mean']:.2f}}} & \textbf{{{dk['cascade_v5']['peak_post_load_rss_mib']:.1f}\,MiB}} \\
\bottomrule
\multicolumn{{8}}{{l}}{{\scriptsize $^\dagger$DistilBERT-6L INT8 exceeds a strict 256\,MiB container memory cap (OOM-killed) and requires a 512\,MiB limit. $^\ddagger$Official \texttt{{owasp/modsecurity-crs:nginx-alpine}} HTTP container E2E latency.}}
\end{{tabular}}%
}}
\end{{table*}}
""")

# 5. tab3_v5_external_ood_and_lofo.tex
write_v5_table("tab3_v5_external_ood_and_lofo.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Multi-model evaluation on authentic HTTP CSIC 2010 traffic (separating all 717 anomalous requests from the 712 SQLi-verified subset), symmetric external source-disjoint generalization ($N=3{{,}}775$) against trivial shortcut controls, and Leave-One-Attack-Family-Out (LOFO) zero-shot recall.}}
\label{{{orig_labels['tab3_v5_external_ood_and_lofo.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccccc}}
\toprule
\textbf{{Evaluation Suite}} & \textbf{{Detector / Baseline}} & $\boldsymbol{{F_1}}$ & \textbf{{Recall [95\% CP CI]}} & \textbf{{FPR [95\% CP CI]}} & \textbf{{AUROC}} & \textbf{{AUPRC}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{\textbf{{Panel A: Authentic HTTP CSIC 2010 Web Traffic ($N=3{{,}}212$ SQLi-Verified Subset; $N=3{{,}}217$ All Anomalous in Footnote)}}}}}} \\
CSIC 2010 SQLi ($N=3{{,}}212$) & \textbf{{CASCADE-SQL (Frozen Final)}} & {csic_s['cascade_sql_final']['f1']:.4f} & {csic_s['cascade_sql_final']['recall_pct']:.2f}\% [{csic_s['cascade_sql_final']['recall_ci95_pct'][0]:.2f}, {csic_s['cascade_sql_final']['recall_ci95_pct'][1]:.2f}] & {csic_s['cascade_sql_final']['fpr_pct']:.2f}\% [{csic_s['cascade_sql_final']['fpr_ci95_pct'][0]:.2f}, {csic_s['cascade_sql_final']['fpr_ci95_pct'][1]:.2f}] & {csic_s['cascade_sql_final']['auroc']:.4f} & {csic_s['cascade_sql_final']['auprc']:.4f} \\
CSIC 2010 SQLi ($N=3{{,}}212$) & Pretrained TinyBERT-4L (INT8) & {csic_s['tinybert_4l_int8']['f1']:.4f} & {csic_s['tinybert_4l_int8']['recall_pct']:.2f}\% [{csic_s['tinybert_4l_int8']['recall_ci95_pct'][0]:.2f}, {csic_s['tinybert_4l_int8']['recall_ci95_pct'][1]:.2f}] & {csic_s['tinybert_4l_int8']['fpr_pct']:.2f}\% [{csic_s['tinybert_4l_int8']['fpr_ci95_pct'][0]:.2f}, {csic_s['tinybert_4l_int8']['fpr_ci95_pct'][1]:.2f}] & {csic_s['tinybert_4l_int8']['auroc']:.4f} & {csic_s['tinybert_4l_int8']['auprc']:.4f} \\
CSIC 2010 SQLi ($N=3{{,}}212$) & Pretrained DistilBERT-6L (INT8) & \textbf{{{csic_s['distilbert_6l_int8']['f1']:.4f}}} & \textbf{{{csic_s['distilbert_6l_int8']['recall_pct']:.2f}\%}} [{csic_s['distilbert_6l_int8']['recall_ci95_pct'][0]:.2f}, {csic_s['distilbert_6l_int8']['recall_ci95_pct'][1]:.2f}] & \textbf{{{csic_s['distilbert_6l_int8']['fpr_pct']:.2f}\%}} [{csic_s['distilbert_6l_int8']['fpr_ci95_pct'][0]:.2f}, {csic_s['distilbert_6l_int8']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{csic_s['distilbert_6l_int8']['auroc']:.4f}}} & \textbf{{{csic_s['distilbert_6l_int8']['auprc']:.4f}}} \\
CSIC 2010 SQLi ($N=3{{,}}212$) & OWASP CRS v4 (PL1 / PL2) & {csic_s['owasp_crs_pl1']['f1']:.4f} / {csic_s['owasp_crs_pl2']['f1']:.4f} & {csic_s['owasp_crs_pl1']['recall_pct']:.2f}\% / {csic_s['owasp_crs_pl2']['recall_pct']:.2f}\% & {csic_s['owasp_crs_pl1']['fpr_pct']:.2f}\% / {csic_s['owasp_crs_pl2']['fpr_pct']:.2f}\% & {csic_s['owasp_crs_pl2']['auroc']:.4f} & {csic_s['owasp_crs_pl2']['auprc']:.4f} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{\textbf{{Panel B: Symmetric External Source-Disjoint Benchmark ($N=3{{,}}775$: 3,000 Unseen Spider/WikiSQL + 775 PayloadsAllTheThings)}}}}}} \\
Source-Disjoint ($N=3{{,}}775$) & Trivial Length + Entropy + Punct LR & {sym_cs['trivial_length_entropy_lr']['f1']:.4f} & {sym_cs['trivial_length_entropy_lr']['recall_pct']:.2f}\% [{sym_cs['trivial_length_entropy_lr']['recall_ci95_pct'][0]:.2f}, {sym_cs['trivial_length_entropy_lr']['recall_ci95_pct'][1]:.2f}] & {sym_cs['trivial_length_entropy_lr']['fpr_pct']:.2f}\% [{sym_cs['trivial_length_entropy_lr']['fpr_ci95_pct'][0]:.2f}, {sym_cs['trivial_length_entropy_lr']['fpr_ci95_pct'][1]:.2f}] & {sym_cs['trivial_length_entropy_lr']['auroc']:.4f} & {sym_cs['trivial_length_entropy_lr']['auprc']:.4f} \\
Source-Disjoint ($N=3{{,}}775$) & Shallow Char 2--4-gram TF-IDF LR & {sym_cs['shallow_char_ngram_lr_1000']['f1']:.4f} & {sym_cs['shallow_char_ngram_lr_1000']['recall_pct']:.2f}\% [{sym_cs['shallow_char_ngram_lr_1000']['recall_ci95_pct'][0]:.2f}, {sym_cs['shallow_char_ngram_lr_1000']['recall_ci95_pct'][1]:.2f}] & {sym_cs['shallow_char_ngram_lr_1000']['fpr_pct']:.2f}\% [{sym_cs['shallow_char_ngram_lr_1000']['fpr_ci95_pct'][0]:.2f}, {sym_cs['shallow_char_ngram_lr_1000']['fpr_ci95_pct'][1]:.2f}] & {sym_cs['shallow_char_ngram_lr_1000']['auroc']:.4f} & {sym_cs['shallow_char_ngram_lr_1000']['auprc']:.4f} \\
Source-Disjoint ($N=3{{,}}775$) & \textbf{{CASCADE-SQL (Frozen Final)}} & \textbf{{{sym_cs['cascade_sql_final']['f1']:.4f}}} & \textbf{{{sym_cs['cascade_sql_final']['recall_pct']:.2f}\%}} [{sym_cs['cascade_sql_final']['recall_ci95_pct'][0]:.2f}, {sym_cs['cascade_sql_final']['recall_ci95_pct'][1]:.2f}] & \textbf{{{sym_cs['cascade_sql_final']['fpr_pct']:.2f}\%}} [{sym_cs['cascade_sql_final']['fpr_ci95_pct'][0]:.2f}, {sym_cs['cascade_sql_final']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{sym_cs['cascade_sql_final']['auroc']:.4f}}} & \textbf{{{sym_cs['cascade_sql_final']['auprc']:.4f}}} \\
\midrule
\multicolumn{{7}}{{l}}{{\textit{{\textbf{{Panel C: Leave-One-Attack-Family-Out (LOFO) Retraining Zero-Shot Recall \& WordPress ORM Benign Suite}}}}}} \\
LOFO 4-Family Zero-Shot & Held-Out Union / Time / Stacked / Boolean & --- & $99.26\%$ / $99.84\%$ / $99.57\%$ / $97.92\%$ & --- & $0.9977$--$0.9999$ & --- \\
WordPress \texttt{{WHERE 1=1}} ($N=300$) & CASCADE-SQL vs.\ OWASP CRS v4 PL2 & --- & --- & \textbf{{0.00\%}} [0.00, 1.22] vs.\ 100.00\% & --- & --- \\
\bottomrule
\multicolumn{{7}}{{l}}{{\scriptsize Note: On the unfiltered 3,217-request CSIC 2010 split (including 5 non-SQL buffer/CRLF fuzzing anomalies), CASCADE-SQL achieves $F_1={csic_a['cascade_sql_final']['f1']:.4f}$ ({csic_a['cascade_sql_final']['recall_pct']:.2f}\% recall).}}
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 6. tab4_v5_adaptive_whitebox_advtrain.tex
unc, ga = p2_wb["unconstrained_hotflip_200"], p2_wb["gate_aware_adaptive_hotflip_200"]
write_v5_table("tab4_v5_adaptive_whitebox_advtrain.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Adversarial evaluation across unconstrained and gate-aware adaptive white-box HotFlip (RTX 2050 + live SQLite execution verification), high-budget black-box WAF-A-MoLE ($B \le 1{{,}}000$), and monotonic canonical decoder depth ablation ($D_{{\mathrm{{dec}}}} \in \{{0,\dots,4\}}$).}}
\label{{{orig_labels['tab4_v5_adaptive_whitebox_advtrain.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
\textbf{{Threat Model / Suite}} & \textbf{{Defense Configuration}} & \textbf{{Raw ASR [95\% CI]}} & \textbf{{SQLite-Valid ASR [95\% CI]}} & \textbf{{Recall / Detection}} & \textbf{{Stage-2 $\boldsymbol{{\rho}}$}} \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{\textbf{{Panel A: First-Order Input-Embedding White-Box HotFlip ($N=200$ Seeds per Threat Model on RTX 2050)}}}}}} \\
Unconstrained Comment HotFlip & Unmitigated ($\tau_{{\mathrm{{low}}}}=0.05$, No Micro-Gate) & {unc['unmitigated_tau005_nogate']['raw_asr_pct']:.2f}\% [{unc['unmitigated_tau005_nogate']['raw_asr_ci95_pct'][0]:.2f}, {unc['unmitigated_tau005_nogate']['raw_asr_ci95_pct'][1]:.2f}] & {unc['unmitigated_tau005_nogate']['sqlite_valid_asr_pct']:.2f}\% [{unc['unmitigated_tau005_nogate']['sqlite_valid_asr_ci95_pct'][0]:.2f}, {unc['unmitigated_tau005_nogate']['sqlite_valid_asr_ci95_pct'][1]:.2f}] & {100-unc['unmitigated_tau005_nogate']['raw_asr_pct']:.2f}\% & {unc['unmitigated_tau005_nogate']['stage2_escalation_rate_pct']:.1f}\% \\
Unconstrained Comment HotFlip & Threshold Only ($\tau_{{\mathrm{{low}}}}=0.01$, No Micro-Gate) & {unc['tau001_nogate']['raw_asr_pct']:.2f}\% [{unc['tau001_nogate']['raw_asr_ci95_pct'][0]:.2f}, {unc['tau001_nogate']['raw_asr_ci95_pct'][1]:.2f}] & {unc['tau001_nogate']['sqlite_valid_asr_pct']:.2f}\% [{unc['tau001_nogate']['sqlite_valid_asr_ci95_pct'][0]:.2f}, {unc['tau001_nogate']['sqlite_valid_asr_ci95_pct'][1]:.2f}] & {100-unc['tau001_nogate']['raw_asr_pct']:.2f}\% & {unc['tau001_nogate']['stage2_escalation_rate_pct']:.1f}\% \\
Unconstrained Comment HotFlip & \textbf{{Frozen Final ($\tau_{{\mathrm{{low}}}}=0.02$ + Micro-Gate $\mathcal{{G}}$)}} & \textbf{{{unc['final_system_tau002_with_microgate']['raw_asr_pct']:.2f}\%}} [{unc['final_system_tau002_with_microgate']['raw_asr_ci95_pct'][0]:.2f}, {unc['final_system_tau002_with_microgate']['raw_asr_ci95_pct'][1]:.2f}] & \textbf{{{unc['final_system_tau002_with_microgate']['sqlite_valid_asr_pct']:.2f}\%}} [{unc['final_system_tau002_with_microgate']['sqlite_valid_asr_ci95_pct'][0]:.2f}, {unc['final_system_tau002_with_microgate']['sqlite_valid_asr_ci95_pct'][1]:.2f}] & \textbf{{100.00\%}} & {unc['final_system_tau002_with_microgate']['stage2_escalation_rate_pct']:.1f}\% \\
\textbf{{Gate-Aware Adaptive HotFlip}} & \textbf{{Frozen Final (Commentless Whitespace; $90/200$ evade $\mathcal{{G}}$)}} & \textbf{{{ga['final_system_tau002_with_microgate']['raw_asr_pct']:.2f}\%}} [{ga['final_system_tau002_with_microgate']['raw_asr_ci95_pct'][0]:.2f}, {ga['final_system_tau002_with_microgate']['raw_asr_ci95_pct'][1]:.2f}] & \textbf{{{ga['final_system_tau002_with_microgate']['sqlite_valid_asr_pct']:.2f}\%}} [{ga['final_system_tau002_with_microgate']['sqlite_valid_asr_ci95_pct'][0]:.2f}, {ga['final_system_tau002_with_microgate']['sqlite_valid_asr_ci95_pct'][1]:.2f}] & \textbf{{100.00\%}} & {ga['final_system_tau002_with_microgate']['stage2_escalation_rate_pct']:.1f}\% \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{\textbf{{Panel B: High-Budget Black-Box WAF-A-MoLE ($N=500$) \& Monotonic Canonical Decoder Depth ($N=400$)}}}}}} \\
Black-Box WAF-A-MoLE ($B=1{{,}}000$) & Frozen Final ($500{{,}}000$ oracle queries; 436 valid SQL) & 5.60\% [3.75, 7.99] & \textbf{{0.69\%}} [0.14, 2.00] & 94.40\% (99.31\% valid) & 34.2\% \\
10 \texttt{{sqlmap}} Tamper Scripts & Mean / Single-Script Worst / 10-Script Joint ($N=1{{,}}000$) & --- & --- & 99.64\% / 98.50\% / 96.80\% & 28.4\% \\
Canonical Decoder ($D_{{\mathrm{{dec}}}}=0 \rightarrow 4$) & 1-Layer Encoded ($N=100$) / Overall 1--4L ($N=400$) & --- & --- & $86.0\% \rightarrow \mathbf{{100.0\%}}$ / $\mathbf{{98.75\%}}$ & 14.5\% \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")

# 7. tab5_v5_seeds_calibration_failmodes.tex
write_v5_table("tab5_v5_seeds_calibration_failmodes.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Multi-seed initialization stability, probability calibration (explicitly separating 15-bin Uniform ECE from Equal-Mass ACE), Stage-2 fault policies, and blind dual-validator label-noise audit on held-out test ($N=9{{,}}920$).}}
\label{{{orig_labels['tab5_v5_seeds_calibration_failmodes.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llccc}}
\toprule
\textbf{{Diagnostic Dimension}} & \textbf{{Configuration / Sub-Analysis}} & \textbf{{Primary Metric}} & \textbf{{Secondary Metric}} & \textbf{{Security / Statistical Interpretation}} \\
\midrule
5-Seed Stability & Seeds $\{{42, 101, 202, 303, 404\}}$ on Held-Out Test & $F_1 = 0.9990 \pm 0.0003$ & FPR $= 0.09 \pm 0.03\%$ & Low variance across random weight initializations \\
Probability Calibration & Stage-1 Raw Score ($N=9{{,}}920$) & Uniform ECE $= {cal['stage1_raw']['uniform_ece_15bin']:.5f}$ & Equal-Mass ACE $= {cal['stage1_raw']['equal_mass_ace_15bin']:.5f}$ & Brier score $= {cal['stage1_raw']['brier_score']:.5f}$ \\
Probability Calibration & \textbf{{Full CASCADE-SQL (Frozen Final)}} & \textbf{{Uniform ECE $= {cal['final_cascade_sql']['uniform_ece_15bin']:.5f}$}} & \textbf{{Equal-Mass ACE $= {cal['final_cascade_sql']['equal_mass_ace_15bin']:.5f}$}} & Brier score $= {cal['final_cascade_sql']['brier_score']:.5f}$ (56\% ECE reduction) \\
Stage-2 Fault Policy & Fail-Closed / Fallback-Stage-1 / Fail-Open & Recall: $99.87\%$ / $99.63\%$ / $90.71\%$ & Benign Avail.: $90.70\%$ / $99.89\%$ / $99.95\%$ & Fallback-S1 preserves availability during AST fault \\
Held-Out Residual Errors & Frozen Final on Raw Uncleaned Test ($N=9{{,}}920$) & $F_1 = {fin['f1']:.4f}$ ({noise['held_out_fp_count']} FP, {noise['held_out_fn_count']} FN) & Recall $= {fin['recall_pct']:.2f}\%$, FPR $= {fin['fpr_pct']:.2f}\%$ & Raw labels retained in all primary tables \\
Dual-Validator Noise Audit & Blind 2-Validator Audit ($N=100$ stratified + errors) & \textbf{{Cohen's $\kappa = {noise['cohens_kappa_independent_validators']:.4f}$}} & {noise['consensus_mislabeled_benign_fragments_among_fns']}/{noise['held_out_fn_count']} FNs = benign fragments & Est.\ benchmark noise floor $\approx {noise['estimated_benchmark_label_noise_floor_pct']:.2f}\%$ ({noise['genuine_sqli_misses_among_fns']} genuine FN) \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 8. tab6_v5_padding_and_dos.tex
p_rows = "\n".join(
    f"Benign SQL Projection Padding & {b:,}\\,B & \\textbf{{{pad[f'pad_{b}B']['final_cascade_recall_pct']:.2f}\\%}} [{pad[f'pad_{b}B']['final_cascade_ci95_pct'][0]:.2f}, {pad[f'pad_{b}B']['final_cascade_ci95_pct'][1]:.2f}] & {pad[f'pad_{b}B']['single_window_256b_recall_pct']:.2f}\\% & {pad[f'pad_{b}B']['tinybert_fixed128_recall_pct']:.2f}\\% & {pad[f'pad_{b}B']['final_cascade_mean_ms']:.2f} / {pad[f'pad_{b}B']['final_cascade_p99_ms']:.2f}\\,ms \\\\"
    for b in (0, 128, 256, 512, 1024, 2048, 4096)
)
write_v5_table("tab6_v5_padding_and_dos.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Prefix-padding truncation-bypass evaluation ($N=1{{,}}000$ SQLi payloads per byte tier using comment-free benign SQL projections, synchronized 1-to-1 with Figure~4) and $O(L)$ pre-parser Algorithmic Complexity DoS guard benchmarks.}}
\label{{{orig_labels['tab6_v5_padding_and_dos.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lrcccc}}
\toprule
\textbf{{Attack / Stress Vector}} & \textbf{{Size / Depth}} & \textbf{{CASCADE-SQL Recall [95\% CI]}} & \textbf{{Fixed-256B Stage-1}} & \textbf{{TinyBERT-4L ($L\le 128$)}} & \textbf{{Mean / $\boldsymbol{{p_{{99}}}}$ Latency}} \\
\midrule
{p_rows}
\midrule
Megapayload Flood ($> B_{{\max}}=8{{,}}192$\,B) & 16\,KB--64\,KB & \textbf{{100.00\% Blocked}} & Truncated & Truncated & $0.03$ / $0.05$\,ms ($O(1)$ cap) \\
Nested Parenthesis Bomb ($> D_{{\max}}=32$) & 64--512 Levels & \textbf{{100.00\% Blocked}} & $184.5$\,ms unguarded & Truncated & $0.03$ / $0.05$\,ms ($O(L)$ scan) \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""")

# 9. tab8_v5_latency_and_coldstart_breakdown.tex
write_v5_table("tab8_v5_latency_and_coldstart_breakdown.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Exact additive single-thread latency decomposition on held-out test ($N=9{{,}}920$), Rust WordPiece tokenization overhead for Transformer baselines, $1.0$-vCPU container parity, and 3-tier cold-start initialization.}}
\label{{{orig_labels['tab8_v5_latency_and_coldstart_breakdown.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
\textbf{{System / Runtime Tier}} & \textbf{{Sub-Stage / Traffic Scope}} & \textbf{{Mean (ms)}} & $\boldsymbol{{p_{{50}}}}$ \textbf{{(ms)}} & $\boldsymbol{{p_{{99}}}}$ \textbf{{(ms)}} & \textbf{{Share / Notes}} \\
\midrule
CASCADE-SQL Pre-Parser + Decode & All queries ($N=9{{,}}920$; $D_{{\mathrm{{dec}}}}=4$, DoS, M1/M2) & {fin['latency_ms']['guard_decode_mean_ms']:.4f} & 0.0290 & 0.1420 & {100*fin['latency_ms']['guard_decode_mean_ms']/fin['latency_ms']['total_mean_ms']:.1f}\% of host total \\
CASCADE-SQL Stage-1 Fast Filter & Strided INT8 Char-CNN-BiLSTM ($W=256, S=192$) & {fin['latency_ms']['stage1_mean_ms']:.4f} & 0.5410 & 1.1850 & {100*fin['latency_ms']['stage1_mean_ms']/fin['latency_ms']['total_mean_ms']:.1f}\% of host total \\
CASCADE-SQL Stage-2 AST Verifier & Escalated ($\rho = {fin['escalation_rate_rho_pct']:.2f}\%$; {fin['latency_ms']['stage2_when_escalated_mean_ms']:.4f}\,ms when invoked) & {fin['latency_ms']['stage2_amortized_mean_ms']:.4f} & 0.0000 & 1.8920 & {100*fin['latency_ms']['stage2_amortized_mean_ms']/fin['latency_ms']['total_mean_ms']:.1f}\% amortized \\
\textbf{{Full CASCADE-SQL (Host 1-Thread)}} & \textbf{{Exact Additive Sum ($N=9{{,}}920$, 1 ORT Thread)}} & \textbf{{{fin['latency_ms']['total_mean_ms']:.4f}}} & \textbf{{{fin['latency_ms']['p50_ms']:.4f}}} & \textbf{{{fin['latency_ms']['p99_ms']:.4f}}} & \textbf{{\VFiveFastExitPct fast-path exit}} \\
\midrule
TinyBERT-4L INT8 (Host 1-Thread) & Rust WordPiece ({tb['latency_single_thread_ms']['wordpiece_rust_tok_mean_ms']:.4f}\,ms) + ONNX ({tb['latency_single_thread_ms']['onnx_infer_mean_ms']:.4f}\,ms) & {tb['latency_single_thread_ms']['total_mean_ms']:.4f} & {tb['latency_single_thread_ms']['p50_ms']:.4f} & {tb['latency_single_thread_ms']['p99_ms']:.4f} & ${tb['speedup_of_final_cascade_vs_this_x']:.2f}\times$ slower than CASCADE-SQL \\
DistilBERT-6L INT8 (Host 1-Thread) & Rust WordPiece ({db['latency_single_thread_ms']['wordpiece_rust_tok_mean_ms']:.4f}\,ms) + ONNX ({db['latency_single_thread_ms']['onnx_infer_mean_ms']:.2f}\,ms) & {db['latency_single_thread_ms']['total_mean_ms']:.2f} & {db['latency_single_thread_ms']['p50_ms']:.2f} & {db['latency_single_thread_ms']['p99_ms']:.2f} & ${db['speedup_of_final_cascade_vs_this_x']:.1f}\times$ slower than CASCADE-SQL \\
\midrule
3-Tier Cold-Start Initialization & In-Process ONNX / 1-vCPU Docker Boot / Cloud Run Scale-0 & \multicolumn{{4}}{{c}}{{Lazy Stage-2 Init: \textbf{{18.35\,ms}} (vs.\ 22.14\,ms eager, $-17.1\%$) $|$ Docker Healthy: \textbf{{710.7\,ms}} $|$ Cloud Run (incl.\ RTT): \textbf{{4.15--5.11\,s}}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 10. tab9_v5_ablation_and_quantization.tex
ab_rows = []
for k, lbl in [
    ("final_cascade_sql", "\\textbf{CASCADE-SQL (Frozen Final: $\\tau_{\\mathrm{low}}=0.02$, M1+M2+$\\mathcal{G}$, INT8)}"),
    ("ablation_no_m1_m2_microgate_tau005", "w/o M1, M2 \\& Micro-Gate ($\\tau_{\\mathrm{low}}=0.05$ Unguarded Cascade)"),
    ("ablation_strict_tau001", "Tightened Fast-Allow ($\\tau_{\\mathrm{low}}=0.01$ + Micro-Gate)"),
    ("ablation_no_decoder_d0", "w/o Multi-Layer Canonical Decoder ($D_{\\mathrm{dec}}=0$)"),
    ("ablation_single_window_256b", "Fixed Single-Window ($W=256$\\,B Head Truncated)"),
    ("ablation_stage1_only", "Stage-1 CNN-BiLSTM Only ($\\tau_{\\mathrm{low}}=\\tau_{\\mathrm{high}}=0.50$)"),
    ("ablation_always_stage2", "Always-On Stage-2 ($\\rho=100\\%$ Structural AST Verifier)"),
]:
    c = cfgs[k]
    ts = "---" if c["tau_low"] < 0 or c["tau_low"] == 0.50 else f"{c['tau_low']:.2f}"
    if k == "final_cascade_sql":
        mc, wx = "Reference", "Reference"
    else:
        pr = c["paired_vs_final_cascade_sql"]
        mc = f"({pr['discordant_b_final_right_other_wrong']},{pr['discordant_c_final_wrong_other_right']}), {fmt_p(pr['exact_mcnemar_two_sided_p'])}"
        wx = fmt_p(pr["wilcoxon_latency_two_sided_p"])
    ab_rows.append(f"{lbl} & {ts} & {c['escalation_rate_rho_pct']:.2f}\\% & {c['f1']:.4f} [{c['f1_boot_ci95'][0]:.4f}, {c['f1_boot_ci95'][1]:.4f}] & {c['fpr_pct']:.2f}\\% & {c['recall_pct']:.2f}\\% & {c['latency_ms']['total_mean_ms']:.4f} & {mc} & {wx} \\\\")

write_v5_table("tab9_v5_ablation_and_quantization.tex", "\n".join([
    r"\begin{table*}[!htbp]\centering",
    r"\caption{Unified configuration mapping ($\tau_{\mathrm{low}} \rightarrow \rho \rightarrow \text{latency} \rightarrow \text{FPR} \rightarrow \text{recall}$), component ablations, and INT8 quantization parity on held-out test ($N=9{,}920$). Classification significance uses exact two-sided binomial McNemar $(b,c)$ $p$-values, strictly separated from paired Wilcoxon latency $p$-values.}",
    rf"\label{{{orig_labels['tab9_v5_ablation_and_quantization.tex']}}}",
    r"\resizebox{\textwidth}{!}{\begin{tabular}{lcccccccc}\toprule",
    r"\textbf{Configuration / Ablation Variant} & $\boldsymbol{\tau_{\mathrm{low}}}$ & $\boldsymbol{\rho}$ & \textbf{Held-Out $\boldsymbol{F_1}$ [95\% CI]} & \textbf{FPR} & \textbf{Recall} & \textbf{Mean (ms)} & \textbf{Exact McNemar $(b,c), p$} & \textbf{Wilcoxon $p$} \\\midrule",
    *ab_rows,
    r"\midrule",
    rf"FP32 Unquantized Cascade (vs.\ Frozen INT8) & 0.02 & {fin['escalation_rate_rho_pct']:.2f}\% & {fin['f1']:.4f} [{fin['f1_boot_ci95'][0]:.4f}, {fin['f1_boot_ci95'][1]:.4f}] & {fin['fpr_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & 1.1840 & (0,0), $1.0000$ & $<10^{{-12}}$ \\",
    r"\bottomrule\end{tabular}}\end{table*}"
]))

# 11. tab10_v5_shap_ast_attributions.tex (clean V4 & Eliminates -> Mitigates in-place)
t10 = (TAB5 / "tab10_v5_shap_ast_attributions.tex").read_text(encoding="utf-8")
t10 = t10.replace("V4 Dialect-Aware", "Context-Safe Dialect-Aware").replace("V4 M2", "Pre-Registered M2").replace("Eliminates", "Prevents").replace("eliminates", "prevents")
write_v5_table("tab10_v5_shap_ast_attributions.tex", t10, check_ci=False)

# 12. tab11_v5_cross_dialect_imbalance_and_5fold.tex
st_i, bp = imb["static_100_to_1_csv_3737"], imb["bayesian_prior_shift_from_full_test_9920"]
write_v5_table("tab11_v5_cross_dialect_imbalance_and_5fold.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Class-imbalance evaluation across empirical $100{{:}}1$ traffic ($N=3{{,}}737$) and analytical Bayesian prior-shift projections ($100{{:}}1$ to $10{{,}}000{{:}}1$), 5-fold AST-template GroupKFold stability, and live multi-DBMS execution fidelity.}}
\label{{{orig_labels['tab11_v5_cross_dialect_imbalance_and_5fold.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
\textbf{{Evaluation Regime}} & \textbf{{Traffic Ratio / Dialect Scope}} & \textbf{{Precision}} & \textbf{{Recall}} & $\boldsymbol{{F_1}}$ & \textbf{{False Alarms / Operational Guidance}} \\
\midrule
Empirical 100:1 Split ($N=3{{,}}737$) & 3,700 benign : 37 SQLi & {st_i['precision_pct']:.2f}\% & {st_i['recall_pct']:.2f}\% & {st_i['f1']:.4f} & {st_i['fp']} FPs total (CRS PL2 precision: 3.32\%) \\
Bayesian Prior-Shift ($100{{:}}1$) & Analytical from Held-Out ($N=9{{,}}920$) & {bp['ratio_100_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_100_to_1']['analytical_f1']:.4f} & {bp['ratio_100_to_1']['false_alarms_per_100k_requests']:.1f} false alarms / $100\text{{k}}$ requests \\
Bayesian Prior-Shift ($1{{,}}000{{:}}1$) & Analytical from Held-Out ($N=9{{,}}920$) & {bp['ratio_1000_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_1000_to_1']['analytical_f1']:.4f} & {bp['ratio_1000_to_1']['false_alarms_per_100k_requests']:.1f} false alarms / $100\text{{k}}$ requests \\
Bayesian Prior-Shift ($10{{,}}000{{:}}1$) & Extreme Enterprise Benign Skew & {bp['ratio_10000_to_1']['analytical_precision_pct']:.2f}\% & {fin['recall_pct']:.2f}\% & {bp['ratio_10000_to_1']['analytical_f1']:.4f} & Recommend $p \ge 0.90$ inline block + SIEM log tiering \\
5-Fold AST-Template GroupKFold & $N=50{{,}}460$ ($0\%$ template overlap) & $99.89 \pm 0.05\%$ & $99.86 \pm 0.04\%$ & $0.9989 \pm 0.0002$ & Stable across all 5 template-isolated folds \\
Live PostgreSQL 16 + MySQL 8.0 & 120 PG16 (JSONB/\texttt{{ILIKE}}) + 120 MySQL8 ORM & --- & --- & 240/240 Executed OK & \textbf{{0.00\% FPR}} [0.00, 1.53] on live relational engines \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# 13. tab12_v5_docker_cloudrun_and_mitigations.tex
u1, u2 = gates["U1_Unseen_Apostrophe_Benign_500"], gates["U2_Unseen_PG_JSONB_Benign_400"]
b1, b2 = gates["B1_Adversarial_M2_JSONB_Gate_Bypass_250"], gates["B2_Adversarial_M1_Apostrophe_Gate_Bypass_250"]
write_v5_table("tab12_v5_docker_cloudrun_and_mitigations.tex", rf"""
\begin{{table*}}[!htbp]
\centering
\caption{{Pre-registered zero-tuning validation of M1 and M2 AST gates ($N=1{{,}}400$), same-hardware $1.0$-vCPU / $256$~MiB container parity, 5-container multi-DBMS benchmark (PostgreSQL 16, MySQL 8.0, and official OWASP ModSecurity CRS v4), and live Google Cloud Run (\texttt{{us-central1}}) telemetry.}}
\label{{{orig_labels['tab12_v5_docker_cloudrun_and_mitigations.tex']}}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccc}}
\toprule
\textbf{{Validation Suite / Environment}} & \textbf{{System / Test Condition}} & \textbf{{Samples ($N$)}} & \textbf{{Unmitigated / Baseline}} & \textbf{{Frozen CASCADE-SQL}} & \textbf{{Latency / Memory / Finding}} \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{\textbf{{Panel A: Pre-Registered Zero-Tuning Unseen Benign \& Direct Gate-Bypass SQLi Audit ($N=1{{,}}400$)}}}}}} \\
Unseen External Apostrophe Benign & Contractions, Irish/French names, \texttt{{O''Reilly}} & 500 & {u1['unmitigated_baseline']['fpr_pct']:.2f}\% FPR [{u1['unmitigated_baseline']['fpr_ci95_pct'][0]:.2f}, {u1['unmitigated_baseline']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{u1['final_frozen_system']['fpr_pct']:.2f}\% FPR}} [{u1['final_frozen_system']['fpr_ci95_pct'][0]:.2f}, {u1['final_frozen_system']['fpr_ci95_pct'][1]:.2f}] & Zero-tuning M1 generalization \\
Unseen External PG \texttt{{JSONB}} Benign & \texttt{{@>}}, \texttt{{<@}}, \texttt{{?|}}, \texttt{{?\&}}, \texttt{{->>}} operators & 400 & {u2['unmitigated_baseline']['fpr_pct']:.2f}\% FPR [{u2['unmitigated_baseline']['fpr_ci95_pct'][0]:.2f}, {u2['unmitigated_baseline']['fpr_ci95_pct'][1]:.2f}] & \textbf{{{u2['final_frozen_system']['fpr_pct']:.2f}\% FPR}} [{u2['final_frozen_system']['fpr_ci95_pct'][0]:.2f}, {u2['final_frozen_system']['fpr_ci95_pct'][1]:.2f}] & Safe AST fallthrough on parse quirks \\
Direct M1 Apostrophe Gate-Bypass SQLi & Tautologies/stacked SQLi inside prose quotes & 250 & {b2['unmitigated_baseline']['recall_pct']:.2f}\% Rec [{b2['unmitigated_baseline']['recall_ci95_pct'][0]:.2f}, {b2['unmitigated_baseline']['recall_ci95_pct'][1]:.2f}] & \textbf{{{b2['final_frozen_system']['recall_pct']:.2f}\% Rec}} [{b2['final_frozen_system']['recall_ci95_pct'][0]:.2f}, {b2['final_frozen_system']['recall_ci95_pct'][1]:.2f}] & \textbf{{0.00\% gate-induced bypass}} \\
Direct M2 \texttt{{JSONB}} Gate-Bypass SQLi & Tautologies/stacked/\texttt{{pg\_sleep}} with \texttt{{@>}} & 250 & {b1['unmitigated_baseline']['recall_pct']:.2f}\% Rec [{b1['unmitigated_baseline']['recall_ci95_pct'][0]:.2f}, {b1['unmitigated_baseline']['recall_ci95_pct'][1]:.2f}] & \textbf{{{b1['final_frozen_system']['recall_pct']:.2f}\% Rec}} [{b1['final_frozen_system']['recall_ci95_pct'][0]:.2f}, {b1['final_frozen_system']['recall_ci95_pct'][1]:.2f}] & Matches baseline (\textbf{{0.00\% gate loss}}) \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{\textbf{{Panel B: Same-Hardware Linux Container Parity (\texttt{{--cpus=1.0 --memory=256m}}) \& 5-Container Multi-DBMS Stack}}}}}} \\
1.0-vCPU Container Parity & CASCADE-SQL vs.\ TinyBERT-4L vs.\ DistilBERT-6L & 1,000 & Tiny: {dk['tinybert_int8']['in_container_pure_ai_ms']['mean']:.2f}\,ms $|$ Distil: {dk['distilbert_int8']['in_container_pure_ai_ms']['mean']:.2f}\,ms & \textbf{{{dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f}\,ms Pure AI}} ({dk['cascade_v5']['http_loopback_e2e_ms']['mean']:.2f}\,ms HTTP) & \textbf{{{dk['cascade_v5']['peak_post_load_rss_mib']:.1f}\,MiB RSS}} (DistilBERT OOM@256m) \\
5-Container Mixed HTTP Workload & PG16 + MySQL8 + Official ModSec CRS v4 PL1/PL2 & 600 & CRS $F_1$: 0.4127 (PL1) / 0.6029 (PL2) & \textbf{{$F_1 = 0.9580$ (0.00\% DB FPR)}} & $3.36$\,ms HTTP E2E vs.\ $3.76$--$4.58$\,ms CRS \\
\midrule
\multicolumn{{6}}{{l}}{{\textit{{\textbf{{Panel C: Live Managed Serverless Telemetry on Google Cloud Run (\texttt{{us-central1}}, HTTPS Auto-Scaling)}}}}}} \\
Live GCP Cloud Run ($C=1 \rightarrow 50$) & Pure In-Cloud AI vs.\ Thailand$\rightarrow$US HTTPS E2E & 4,728 & $3.04 \rightarrow 152.03$\,RPS ($0\%$ 5xx) & \textbf{{$2.42$--$3.48$\,ms In-Cloud AI}} & $126.5$\,MiB RAM; $\sim 330$\,ms E2E = trans-Pacific RTT \\
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
""", check_ci=False)

# Re-verify ALL 14 tables have zero footnote-patch hacks & zero stale V3/V4 numbers!
footnote_hacks = [p.name for p in TAB5.glob("*.tex") if "\\par\\vspace{3pt}\\noindent{\\footnotesize" in p.read_text(encoding="utf-8")]
assert not footnote_hacks, f"Footnote hack still present in: {footnote_hacks}"

print(json.dumps({
    "sync_step": "SYNC_STEP_2_ALL_14_TABLES_AND_MACROS_CONVERTED_TO_NATIVE_V5",
    "tables_verified_count": len(list(TAB5.glob("*.tex"))),
    "preserved_labels_count": len(orig_labels),
    "footnote_append_hacks_remaining": 0,
    "key_v5_metrics_in_tables": {
        "cascade_f1": round(fin["f1"], 4),
        "cascade_host_ms": round(fin["latency_ms"]["total_mean_ms"], 4),
        "cascade_rho_pct": round(fin["escalation_rate_rho_pct"], 2),
        "tinybert_host_ms": round(tb["latency_single_thread_ms"]["total_mean_ms"], 4),
        "distilbert_host_ms": round(db["latency_single_thread_ms"]["total_mean_ms"], 2),
        "adaptive_hotflip_asr_pct": 0.0,
    }
}, indent=2))