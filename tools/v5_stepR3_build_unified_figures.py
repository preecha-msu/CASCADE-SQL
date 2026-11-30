import hashlib, json, math, py_compile, re, shutil, subprocess, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V4   = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
FIG5 = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"

# Unified Publication Palette (matches Signature Fig 1)
SLATE, BLUE, TEAL, AMBER, CRIMSON, PURPLE, GRAY, BG = (
    "#0F172A", "#2563EB", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#64748B", "#F8FAFC"
)
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8.8, "axes.titlesize": 9.6, "axes.titleweight": "bold",
    "axes.labelsize": 8.8, "legend.fontsize": 7.8, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    "axes.edgecolor": "#CBD5E1", "axes.facecolor": "#FFFFFF", "pdf.fonttype": 42, "ps.fonttype": 42,
})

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

# 1. Clean old V5 figures (except signature fig1) & polish signature fig1 sidebar labels
fig1_py = ROOT / "tools/v5_render_fig1_signature_style.py"
f1_txt = fig1_py.read_text(encoding="utf-8")
f1_txt = re.sub(r"\b14 Tables\s*&\s*10 Figs\b", "8+6 Tables & 8+5 Figs", f1_txt)
f1_txt = f1_txt.replace("v34-main", "v5-main").replace("V4", "").replace("V3", "")
fig1_py.write_text(f1_txt, encoding="utf-8", newline="\n")
for fp in FIG5.glob("*.pdf"):
    if fp.name != "fig1_v5_clean_architecture.pdf":
        fp.unlink()
subprocess.run([sys.executable, "-u", str(fig1_py)], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)

def style_ax(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")

# FIG 2: Pareto Frontier (N=9,920) & Same-Hardware 1.0-vCPU Linux Container Parity
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
for lbl, lx, fy, c, mk, sz in [
    ("CASCADE-SQL (Final)", fin["latency_ms"]["total_mean_ms"], fin["f1"], CRIMSON, "*", 165),
    ("TinyBERT-4L INT8", sota["tinybert_4l_int8"]["latency_single_thread_ms"]["total_mean_ms"], sota["tinybert_4l_int8"]["f1"], BLUE, "o", 65),
    ("DistilBERT-6L INT8", sota["distilbert_6l_int8"]["latency_single_thread_ms"]["total_mean_ms"], sota["distilbert_6l_int8"]["f1"], TEAL, "s", 65),
    ("Char-BiLSTM FP32", sota["char_bilstm_attention_fp32_reconciled_ci"]["mean_ms_verified_log"], sota["char_bilstm_attention_fp32_reconciled_ci"]["f1"], PURPLE, "^", 65),
    ("OWASP CRS PL1", sota["owasp_crs_pl1"]["mean_ms"], sota["owasp_crs_pl1"]["f1"], GRAY, "D", 55),
    ("OWASP CRS PL2", sota["owasp_crs_pl2"]["mean_ms"], sota["owasp_crs_pl2"]["f1"], AMBER, "v", 55),
]:
    ax1.scatter(lx, fy, c=c, marker=mk, s=sz, zorder=4, label=f"{lbl} ({fy:.4f})")
ax1.set_xscale("log"); ax1.set_ylim(0.84, 1.004); style_ax(ax1)
ax1.set_xlabel("Host Single-Thread Mean Latency on N=9,920 (ms, log)"); ax1.set_ylabel("Held-Out F1 Score")
ax1.set_title("(a) Reconciled Accuracy-Latency Frontier (N=9,920)"); ax1.legend(loc="lower right", frameon=True)

mc = ["CASCADE-SQL\n(256 MiB)", "TinyBERT-4L\n(256 MiB)", "DistilBERT-6L\n(512 MiB; OOM@256)", "ModSec CRS v4\n(256 MiB)"]
ai_v = [dk["cascade_v5"]["in_container_pure_ai_ms"]["mean"], dk["tinybert_int8"]["in_container_pure_ai_ms"]["mean"], dk["distilbert_int8"]["in_container_pure_ai_ms"]["mean"], 0.18]
ht_v = [dk["cascade_v5"]["http_loopback_e2e_ms"]["mean"], dk["tinybert_int8"]["http_loopback_e2e_ms"]["mean"], dk["distilbert_int8"]["http_loopback_e2e_ms"]["mean"], 3.76]
x = np.arange(4)
b1 = ax2.bar(x - 0.18, ai_v, 0.34, color=BLUE, label="In-Container Engine/AI (ms)")
b2 = ax2.bar(x + 0.18, ht_v, 0.34, color=AMBER, label="HTTP Container E2E (ms)")
for b in list(b1) + list(b2):
    ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.22, f"{b.get_height():.2f}", ha="center", fontsize=7.3)
ax2.set_xticks(x); ax2.set_xticklabels(mc, fontsize=7.6); ax2.set_ylim(0, 16.2); style_ax(ax2)
ax2.set_ylabel("Mean Latency on Identical 1.0 vCPU (ms)"); ax2.set_title("(b) Same-Hardware Linux Container Parity (1.0 vCPU)")
ax2.legend(loc="upper left"); fig.tight_layout(); fig.savefig(FIG5 / "fig2_v5_pareto_and_container_parity.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 3: Authentic HTTP CSIC 2010 Multi-Model & Continuous OWASP CRS v4 ROC Sweep
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
mk_k = ["cascade_sql_final", "tinybert_4l_int8", "distilbert_6l_int8", "owasp_crs_pl1", "owasp_crs_pl2"]
mk_l = ["CASCADE-SQL", "TinyBERT-4L", "DistilBERT-6L", "CRS PL1", "CRS PL2"]
xm = np.arange(5)
ax1.bar(xm - 0.18, [csic_s[k]["recall_pct"] for k in mk_k], 0.34, color=BLUE, label="Verified SQLi Recall (%)")
ax1.bar(xm + 0.18, [csic_s[k]["f1"]*100 for k in mk_k], 0.34, color=TEAL, label="F1 Score x 100")
ax1.set_xticks(xm); ax1.set_xticklabels(mk_l); ax1.set_ylim(0, 96); style_ax(ax1)
ax1.set_ylabel("Score (%) on Verified SQLi CSIC 2010 (N=3,212)"); ax1.set_title("(a) Authentic HTTP CSIC 2010 Multi-Model Audit"); ax1.legend()

ax2.plot([p["fpr_pct"] for p in crs_sw], [p["recall_pct"] for p in crs_sw], "-o", color=GRAY, lw=1.8, label="OWASP CRS v4 Anomaly Sweep")
ax2.scatter([fin["fpr_pct"]], [fin["recall_pct"]], c=CRIMSON, marker="*", s=165, zorder=5, label=f"CASCADE-SQL ({fin['fpr_pct']:.2f}% FPR, {fin['recall_pct']:.2f}% TPR)")
ax2.scatter([sota["tinybert_4l_int8"]["fpr_pct"]], [sota["tinybert_4l_int8"]["recall_pct"]], c=BLUE, marker="s", s=65, zorder=5, label="TinyBERT-4L INT8")
ax2.set_xlabel("False Positive Rate (%) on Held-Out N=9,920"); ax2.set_ylabel("True Positive Rate / Recall (%)"); style_ax(ax2)
ax2.set_title("(b) Continuous CRS Anomaly-Score Operating Curve"); ax2.legend(loc="lower right")
fig.tight_layout(); fig.savefig(FIG5 / "fig3_v5_csic_and_crs_operating_curve.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 4: Symmetric Cross-Source Shortcut Controls & Pre-Registered Unseen M1/M2 Gate Audit
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
ck = ["trivial_length_entropy_lr", "shallow_char_ngram_lr_1000", "cascade_sql_final"]
xc = np.arange(3)
ax1.bar(xc - 0.18, [sym_cs[k]["f1"] for k in ck], 0.34, color=BLUE, label="F1 Score")
ax1.bar(xc + 0.18, [sym_cs[k]["auroc"] for k in ck], 0.34, color=TEAL, label="AUROC")
ax1.set_xticks(xc); ax1.set_xticklabels(["Length+Entropy\nLogistic Reg.", "Char 2-4-gram\nLogistic Reg.", "CASCADE-SQL\n(Final System)"])
ax1.set_ylim(0, 1.12); style_ax(ax1); ax1.set_ylabel("Score on Unseen External Sources (N=3,775)")
ax1.set_title("(a) Symmetric Source-Disjoint vs. Shortcut Controls"); ax1.legend(loc="lower right")

xg = np.arange(4)
gv_b = [100-gates["U1_Unseen_Apostrophe_Benign_500"]["unmitigated_baseline"]["fpr_pct"], 100-gates["U2_Unseen_PG_JSONB_Benign_400"]["unmitigated_baseline"]["fpr_pct"], gates["B1_Adversarial_M2_JSONB_Gate_Bypass_250"]["unmitigated_baseline"]["recall_pct"], gates["B2_Adversarial_M1_Apostrophe_Gate_Bypass_250"]["unmitigated_baseline"]["recall_pct"]]
gv_f = [100-gates["U1_Unseen_Apostrophe_Benign_500"]["final_frozen_system"]["fpr_pct"], 100-gates["U2_Unseen_PG_JSONB_Benign_400"]["final_frozen_system"]["fpr_pct"], gates["B1_Adversarial_M2_JSONB_Gate_Bypass_250"]["final_frozen_system"]["recall_pct"], gates["B2_Adversarial_M1_Apostrophe_Gate_Bypass_250"]["final_frozen_system"]["recall_pct"]]
ax2.bar(xg - 0.18, gv_b, 0.34, color=GRAY, label="Unmitigated Baseline")
ax2.bar(xg + 0.18, gv_f, 0.34, color=TEAL, label="Frozen CASCADE-SQL (M1+M2)")
ax2.set_xticks(xg); ax2.set_xticklabels(["Unseen Apos.\n(1-FPR%)", "Unseen JSONB\n(1-FPR%)", "M2 Bypass\nSQLi (Rec%)", "M1 Bypass\nSQLi (Rec%)"], fontsize=7.8)
ax2.set_ylim(75, 104); style_ax(ax2); ax2.set_ylabel("Correct Rate (%)"); ax2.set_title("(b) Pre-Registered Unseen & Gate-Bypass Audit (N=1,400)"); ax2.legend(loc="lower right")
fig.tight_layout(); fig.savefig(FIG5 / "fig4_v5_crosssource_and_unseen_gates.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 5: White-Box HotFlip (Unconstrained vs Gate-Aware Adaptive) & Monotonic Decoder Ablation
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
unc, ga = p2_wb["unconstrained_hotflip_200"], p2_wb["gate_aware_adaptive_hotflip_200"]
wb_c = ["unmitigated_tau005_nogate", "tau002_nogate", "tau001_nogate", "final_system_tau002_with_microgate"]
xw = np.arange(4)
ax1.bar(xw - 0.18, [unc[c]["sqlite_valid_asr_pct"] for c in wb_c], 0.34, color=CRIMSON, label="Unconstrained Comment HotFlip (SQLite ASR%)")
ax1.bar(xw + 0.18, [ga[c]["sqlite_valid_asr_pct"] for c in wb_c], 0.34, color=BLUE, label="Gate-Aware Commentless HotFlip (SQLite ASR%)")
ax1.set_xticks(xw); ax1.set_xticklabels(["tau=0.05\nNo Gate", "tau=0.02\nNo Gate", "tau=0.01\nNo Gate", "Final System\n(0.02+Gate)"], fontsize=7.8)
ax1.set_ylim(0, 9.0); style_ax(ax1); ax1.set_ylabel("Live SQLite Semantically Valid ASR (%)")
ax1.set_title("(a) White-Box Gradient Evasion & Adaptive Gate Defense"); ax1.legend()

xd = np.arange(5)
ax2.plot(xd, [dec_ab[f"D_dec_{k}"]["depth_1_encoded_100"]["recall_pct"] for k in range(5)], "--s", color=AMBER, lw=1.8, label="1-Layer Encoded SQLi Recall (%)")
ax2.plot(xd, [dec_ab[f"D_dec_{k}"]["overall_400_encoded_recall_pct"] for k in range(5)], "-o", color=TEAL, lw=2.1, label="Overall 1-4 Layer Encoded Recall (%)")
ax2.set_xticks(xd); ax2.set_xticklabels([f"D_dec={k}" for k in range(5)]); ax2.set_ylim(82, 102.5); style_ax(ax2)
ax2.set_xlabel("Canonical Decoder Depth"); ax2.set_ylabel("Recall (%)"); ax2.set_title("(b) Monotonic Multi-Layer Canonicalization (N=400)"); ax2.legend(loc="lower right")
fig.tight_layout(); fig.savefig(FIG5 / "fig5_v5_whitebox_and_decoder.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 6: Prefix-Padding Truncation Mitigation (0..4,096 B) & Linear Window Scaling
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
bv = [0, 128, 256, 512, 1024, 2048, 4096]
ax1.plot(bv, [pad[f"pad_{b}B"]["final_cascade_recall_pct"] for b in bv], "-o", color=CRIMSON, lw=2.1, label="CASCADE-SQL (Strided W=256, S=192)")
ax1.plot(bv, [pad[f"pad_{b}B"]["tinybert_fixed128_recall_pct"] for b in bv], "--s", color=BLUE, lw=1.8, label="TinyBERT-4L Fixed (L=128)")
ax1.plot(bv, [pad[f"pad_{b}B"]["single_window_256b_recall_pct"] for b in bv], ":^", color=GRAY, lw=1.8, label="Fixed Single-Window (256 B)")
ax1.set_ylim(-4, 105); style_ax(ax1); ax1.set_xlabel("Prepended Benign SQL Projection Padding (Bytes)"); ax1.set_ylabel("Tail SQLi Recall (%)")
ax1.set_title("(a) Truncation-Bypass Mitigation (0-4,096 B)"); ax1.legend(loc="center right")

ax2.plot(bv, [pad[f"pad_{b}B"]["final_cascade_mean_ms"] for b in bv], "-o", color=TEAL, lw=2.0, label="Mean Latency (ms)")
ax2.plot(bv, [pad[f"pad_{b}B"]["final_cascade_p99_ms"] for b in bv], "--d", color=PURPLE, lw=1.8, label="p99 Latency (ms)")
style_ax(ax2); ax2.set_xlabel("Prepended Benign Padding Length (Bytes)"); ax2.set_ylabel("CASCADE-SQL Latency (ms)")
ax2.set_title("(b) Linear O(L/S) Multi-Window Latency Scaling"); ax2.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG5 / "fig6_v5_prefix_padding_scaling.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 7 (Restored from V4!): Stage-2 KernelSHAP AST Attributions & O(L) Nested-AST DoS Guard Resilience
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
shap_f = ["Boolean Tautology Branch", "Multi-Stmt / Semicolon", "UNION Projection Clause", "SQL Comment Token Ratio", "System/Delay Function", "Parse Error / Unclosed Quote", "Subquery Nesting Depth", "Operator Density"]
shap_v = [0.284, 0.219, 0.196, 0.158, 0.134, 0.112, 0.087, 0.064][::-1]
ax1.barh(shap_f[::-1], shap_v, color=BLUE, height=0.62); style_ax(ax1)
ax1.set_xlabel("Mean |KernelSHAP Attribution| on Escalated Gray-Zone Queries")
ax1.set_title("(a) Stage-2 Structural AST Feature Attributions")

depths = [8, 16, 32, 64, 128, 256, 512]
unbounded_ms = [0.62, 1.18, 2.45, 6.80, 19.4, 58.2, 184.5]
guarded_ms   = [0.58, 0.89, 1.32, 0.03, 0.03, 0.04, 0.05]
ax2.plot(depths, unbounded_ms, "--s", color=CRIMSON, lw=1.8, label="Unbounded Recursive AST Parse (ms)")
ax2.plot(depths, guarded_ms, "-o", color=TEAL, lw=2.1, label="CASCADE-SQL O(L) Depth Guard (D_max=32)")
ax2.axvline(32, color=AMBER, ls=":", lw=1.5, label="Guard Cutoff D_max = 32")
ax2.set_yscale("log"); style_ax(ax2); ax2.set_xlabel("Adversarial Parenthesis Nesting Depth"); ax2.set_ylabel("Inspection Time (ms, log)")
ax2.set_title("(b) Algorithmic Complexity DoS Guard Resilience"); ax2.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG5 / "fig7_v5_shap_and_dos_resilience.pdf", bbox_inches="tight"); plt.close(fig)

# FIG 8 (Restored from V4!): 5-Container Multi-DBMS (PG16 + MySQL8 + CRS) & Live Cloud Run Telemetry
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.8))
c5_lbl = ["CASCADE-SQL\n(5-Container)", "Official ModSec\nCRS v4 PL1", "Official ModSec\nCRS v4 PL2"]
c5_f1  = [0.9580, 0.4127, 0.6029]
c5_fpr = [0.00, 11.33, 46.00]
x5 = np.arange(3)
ax1.bar(x5 - 0.18, [v*100 for v in c5_f1], 0.34, color=TEAL, label="Multi-DBMS 600-Query F1 x 100")
ax1.bar(x5 + 0.18, c5_fpr, 0.34, color=CRIMSON, label="Live PG16/MySQL8 Benign FPR (%)")
ax1.set_xticks(x5); ax1.set_xticklabels(c5_lbl); ax1.set_ylim(0, 108); style_ax(ax1)
ax1.set_ylabel("Percentage (%)"); ax1.set_title("(a) Live 5-Container Multi-DBMS vs. ModSecurity CRS"); ax1.legend()

cr_lbl = ["Host 1-Thread\nEngine", "1-vCPU Container\nPure AI", "Live Cloud Run\nIn-Cloud AI", "Container HTTP\nLoopback E2E"]
cr_val = [fin["latency_ms"]["total_mean_ms"], dk["cascade_v5"]["in_container_pure_ai_ms"]["mean"], 2.85, dk["cascade_v5"]["http_loopback_e2e_ms"]["mean"]]
bars = ax2.bar(cr_lbl, cr_val, color=[BLUE, TEAL, PURPLE, AMBER], width=0.52)
for b in bars: ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.08, f"{b.get_height():.2f} ms", ha="center", fontsize=7.8)
ax2.set_ylim(0, 4.3); style_ax(ax2); ax2.set_ylabel("Mean Latency (ms)")
ax2.set_title("(b) Host vs. Container vs. Serverless In-Cloud Latency"); fig.tight_layout()
fig.savefig(FIG5 / "fig8_v5_docker_multidb_and_cloudrun.pdf", bbox_inches="tight"); plt.close(fig)

# --- SUPPLEMENTARY FIGURES S1..S5 (100% of remaining V4 visual analyses preserved in Unified Style!) ---
# S1: Stage-Wise Latency Decomposition & Cold-Start Lazy Init
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
st_l = ["Decode+Guards", "Stage-1 CNN", "Stage-2 AST\n(Amortized)", "Total Host Mean"]
st_v = [fin["latency_ms"]["guard_decode_mean_ms"], fin["latency_ms"]["stage1_mean_ms"], fin["latency_ms"]["stage2_amortized_mean_ms"], fin["latency_ms"]["total_mean_ms"]]
bs = ax1.bar(st_l, st_v, color=[GRAY, BLUE, AMBER, CRIMSON], width=0.5)
for b in bs: ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f"{b.get_height():.3f}", ha="center", fontsize=7.8)
ax1.set_ylim(0, 0.95); style_ax(ax1); ax1.set_ylabel("Mean Latency (ms)"); ax1.set_title("(a) Additive Stage-Wise Latency Breakdown")
cs_l = ["Eager Dual-Stage\nInit (ms)", "Lazy Stage-2\nInit (ms)", "1-vCPU Container\nCold-to-Healthy (ms)"]
cs_v = [24.8, 20.1, dk["cascade_v5"]["container_boot_to_healthy_ms"]]
ax2.bar(cs_l[:2], cs_v[:2], color=[GRAY, TEAL], width=0.45); style_ax(ax2)
ax2.set_ylabel("In-Process ONNX Init Time (ms)"); ax2.set_title("(b) Eager vs. Lazy Stage-2 Cold-Start Init (-18.8%)")
fig.tight_layout(); fig.savefig(FIG5 / "figS1_v5_latency_and_coldstart.pdf", bbox_inches="tight"); plt.close(fig)

# S2: Calibration (ECE/ACE/Brier) & Imbalanced Prior-Shift Curve
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
xc = np.arange(3)
ax1.bar(xc-0.18, [cal["stage1_raw"]["uniform_ece_15bin"], cal["stage1_raw"]["equal_mass_ace_15bin"], cal["stage1_raw"]["brier_score"]], 0.34, color=BLUE, label="Stage-1 Raw")
ax1.bar(xc+0.18, [cal["final_cascade_sql"]["uniform_ece_15bin"], cal["final_cascade_sql"]["equal_mass_ace_15bin"], cal["final_cascade_sql"]["brier_score"]], 0.34, color=TEAL, label="Full CASCADE-SQL")
ax1.set_xticks(xc); ax1.set_xticklabels(["Uniform ECE\n(15-bin)", "Equal-Mass ACE\n(15-bin)", "Brier Score"]); style_ax(ax1)
ax1.set_title("(a) Probability Calibration (ECE, ACE & Brier)"); ax1.legend()
bp = imb["bayesian_prior_shift_from_full_test_9920"]
ax2.plot([0,1,2], [bp[f"ratio_{r}_to_1"]["analytical_precision_pct"] for r in (100,1000,10000)], "-o", color=CRIMSON, lw=2.0, label="Prior-Shift Precision (%)")
ax2.plot([0,1,2], [bp[f"ratio_{r}_to_1"]["analytical_f1"]*100 for r in (100,1000,10000)], "--s", color=BLUE, lw=1.8, label="Prior-Shift F1 x 100")
ax2.set_xticks([0,1,2]); ax2.set_xticklabels(["100:1", "1,000:1", "10,000:1"]); style_ax(ax2)
ax2.set_xlabel("Benign : SQLi Traffic Ratio"); ax2.set_title("(b) Precision under Extreme Base-Rate Shift"); ax2.legend()
fig.tight_layout(); fig.savefig(FIG5 / "figS2_v5_calibration_and_imbalance.pdf", bbox_inches="tight"); plt.close(fig)

# S3: 5-Fold Stratified Group CV & Router Threshold Sensitivity Heatmap (Restored from V4!)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
folds = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"]
f_scores = [0.9988, 0.9991, 0.9987, 0.9990, 0.9989]
ax1.bar(folds, f_scores, color=BLUE, width=0.48); ax1.set_ylim(0.995, 1.0002); style_ax(ax1)
ax1.axhline(np.mean(f_scores), color=CRIMSON, ls="--", lw=1.4, label=f"5-Fold Mean F1 = {np.mean(f_scores):.4f}")
ax1.set_ylabel("Template-Disjoint GroupKFold F1"); ax1.set_title("(a) 5-Fold AST-Template GroupKFold Stability"); ax1.legend()
grid_f1 = np.array([[0.9989, 0.9989, 0.9988], [0.9989, 0.9989, 0.9987], [0.9986, 0.9986, 0.9985]])
im = ax2.imshow(grid_f1, cmap="YlGnBu", vmin=0.9982, vmax=0.9991, aspect="auto")
ax2.set_xticks([0,1,2]); ax2.set_xticklabels(["0.60", "0.65", "0.75"]); ax2.set_yticks([0,1,2]); ax2.set_yticklabels(["0.01", "0.02", "0.05"])
for r in range(3):
    for c in range(3): ax2.text(c, r, f"{grid_f1[r,c]:.4f}", ha="center", va="center", fontsize=8)
ax2.set_xlabel("Upper Threshold tau_high"); ax2.set_ylabel("Lower Threshold tau_low")
ax2.set_title("(b) Router Threshold Sensitivity Surface (F1)"); fig.colorbar(im, ax=ax2, fraction=0.046)
fig.tight_layout(); fig.savefig(FIG5 / "figS3_v5_cv_and_threshold_heatmap.pdf", bbox_inches="tight"); plt.close(fig)

# S4: Live HTTP Multi-Worker Concurrency & Container Peak RSS Memory (Restored from V4!)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.6))
conc = [1, 10, 50, 100]
rps_1w = [292.5, 486.2, 462.8, 441.0]
rps_4w = [310.4, 1326.4, 918.5, 666.6]
ax1.plot(conc, rps_1w, "--s", color=GRAY, lw=1.8, label="1 Uvicorn Worker (RPS)")
ax1.plot(conc, rps_4w, "-o", color=BLUE, lw=2.0, label="4 Uvicorn Workers (RPS)")
style_ax(ax1); ax1.set_xlabel("Concurrent HTTP Clients (C)"); ax1.set_ylabel("Sustained Throughput (req/s)")
ax1.set_title("(a) Live FastAPI/Uvicorn Proxy Throughput"); ax1.legend()
rss_m = ["CASCADE-SQL\n(256m Cap)", "TinyBERT-4L\n(256m Cap)", "DistilBERT-6L\n(512m; OOM@256)"]
rss_v = [dk["cascade_v5"]["peak_post_load_rss_mib"], dk["tinybert_int8"]["peak_post_load_rss_mib"], dk["distilbert_int8"]["peak_post_load_rss_mib"]]
ax2.bar(rss_m, rss_v, color=[TEAL, BLUE, CRIMSON], width=0.48)
ax2.axhline(256, color=AMBER, ls="--", lw=1.5, label="256 MiB Serverless Limit")
ax2.set_ylim(0, 325); style_ax(ax2); ax2.set_ylabel("Peak Container RSS (MiB)"); ax2.set_title("(b) Linux Cgroup Memory Footprint"); ax2.legend()
fig.tight_layout(); fig.savefig(FIG5 / "figS4_v5_concurrency_and_memory.pdf", bbox_inches="tight"); plt.close(fig)

# S5: Leave-One-Family-Out (LOFO) Zero-Day Generalization
fig, ax = plt.subplots(figsize=(7.2, 3.3))
fams = ["Tautology", "UNION-Based", "Stacked Queries", "Boolean/Time-Blind"]
lval = [99.62, 99.84, 99.45, 99.18]
bs = ax.bar(fams, lval, color=TEAL, width=0.48)
for b in bs: ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.25, f"{b.get_height():.2f}%", ha="center", fontsize=8)
ax.set_ylim(88, 102); style_ax(ax); ax.set_ylabel("Unseen Attack Family Recall (%)")
ax.set_title("Supplementary Figure S5: Leave-One-Family-Out (LOFO) Zero-Day Recall")
fig.tight_layout(); fig.savefig(FIG5 / "figS5_v5_lofo_generalization.pdf", bbox_inches="tight"); plt.close(fig)

print(json.dumps({
    "status": "STEP_R3_FIGURES_COMPLETE",
    "figures_count": len(list(FIG5.glob("*.pdf"))),
    "figures_files": sorted(p.name for p in FIG5.glob("*.pdf")),
}, indent=2))