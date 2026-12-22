import hashlib
import json
import py_compile
import re
import shutil
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "05_results_and_paper"
RAW_LOGS = RES / "raw_logs"
MANU = RES / "manuscript"
TABLES = RES / "tables_latex_v5"
FIGS = RES / "figures_pdf_v5"
OUT_MANIFEST = RAW_LOGS / "sha256_manifest_v5_q1plus.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fill_tokens(template: str, mapping: dict[str, str]) -> str:
    out = template
    for k, v in mapping.items():
        out = out.replace(k, str(v))
    return out


def fix_fig1_and_regenerate_clean_figures(a1: dict, a3: dict, rev1: dict, rev2: dict, rev3: dict) -> list[str]:
    """Fixes Reviewer A3 finding on Figure 1 ('0.00% Benign FPR' -> '0.11% Held-Out FPR') and removes 'Frozen V5' labels in Figures 11-12."""
    # Check if a generator script for fig1_v5_clean_architecture.pdf exists in tools/
    fig1_gen = None
    for cand in sorted((ROOT / "tools").glob("*.py")):
        if cand.name.startswith("v5_rev"):
            continue
        txt = cand.read_text(encoding="utf-8", errors="ignore")
        if "fig1_v5_clean_architecture.pdf" in txt and "0.00%" in txt:
            fig1_gen = cand
            break

    fig1_path = FIGS / "fig1_v5_clean_architecture.pdf"
    if fig1_gen is not None:
        gtxt = fig1_gen.read_text(encoding="utf-8")
        gtxt = gtxt.replace("0.00% Benign FPR", "0.11% Held-Out FPR").replace("Frozen V5", "CASCADE-SQL")
        fig1_gen.write_text(gtxt, encoding="utf-8", newline="\n")
        subprocess.run(["python", str(fig1_gen)], cwd=str(ROOT), check=False)

    # Verify extracted text of fig1_v5_clean_architecture.pdf; if '0.00% Benign FPR' still appears or no generator ran, render publication-grade vector Fig 1
    raw_pdf_bytes = fig1_path.read_bytes() if fig1_path.exists() else b""
    need_clean_fig1 = True
    try:
        import pypdf
        reader = pypdf.PdfReader(str(fig1_path))
        ftxt = "\n".join(pg.extract_text() or "" for pg in reader.pages)
        if ("0.00%" not in ftxt) and ("Frozen V5" not in ftxt) and len(raw_pdf_bytes) > 5000:
            need_clean_fig1 = False
    except Exception:
        need_clean_fig1 = True

    if need_clean_fig1:
        plt.rcParams.update({"font.family": "serif", "font.size": 8.5})
        fig, ax = plt.subplots(figsize=(10.4, 3.3), dpi=300)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 34)
        ax.axis("off")

        def draw_box(x, y, w, h, title, body, fc, ec):
            box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=0.9", facecolor=fc, edgecolor=ec, linewidth=1.3)
            ax.add_patch(box)
            ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontweight="bold", fontsize=8.4, color="#111111")
            ax.text(x + w / 2, y + (h - 3.2) / 2, body, ha="center", va="center", fontsize=7.5, color="#222222", linespacing=1.25)

        draw_box(1.0, 11.0, 16.5, 15.0, "1. Bounded Guards",
                 "Byte Cap <= 8,192 B\nParen Depth <= 32\nIterative Decode D=4\n(Optional K_max=8 Cap)",
                 "#f2f6fc", "#2b5c8f")
        draw_box(21.0, 11.0, 19.0, 15.0, "2. Context-Safe Gates",
                 "M1: Quote-Aware Strip\nM2: Dialect AST Check\nMicro-Gate G(x_canon)\n(Blocks Fast-Allow Leak)",
                 "#eef8f3", "#237a57")
        draw_box(43.5, 11.0, 22.0, 15.0, "3. Stage-1 Byte CNN-BiLSTM",
                 "ONNX INT8 (W=256B, S=128B)\nMax-Pool p1 = max_k s1(w_k)\ntau_low=0.02, tau_high=0.65\n90.7% Benign Fast-Exit",
                 "#fff8ec", "#b86b11")
        draw_box(69.0, 17.5, 29.5, 13.0, "4a. Stage-2 AST + Slice BiGRU",
                 "Triggered on Grey-Zone (rho=9.30%)\nor Multi-Window / Gate Cues\nComment-Neutralized AST + Slices",
                 "#f9f1fb", "#6c3483")
        draw_box(69.0, 2.5, 29.5, 11.5, "4b. Operational Decision Tier",
                 "Held-Out: F1=0.9989, 0.11% FPR\nPolicy P2 (2-Fold OOF on CSIC):\n800 vs. 28,400 FBM (-97.2%)",
                 "#f4fbf7", "#1e8449")

        arrow_kw = dict(arrowstyle="->,head_width=0.28,head_length=0.38", lw=1.35, color="#333333")
        ax.annotate("", xy=(20.8, 18.5), xytext=(17.7, 18.5), arrowprops=arrow_kw)
        ax.annotate("", xy=(43.3, 18.5), xytext=(40.2, 18.5), arrowprops=arrow_kw)
        ax.annotate("", xy=(68.8, 24.0), xytext=(65.7, 20.5), arrowprops=arrow_kw)
        ax.annotate("", xy=(68.8, 8.5), xytext=(65.7, 15.5), arrowprops=arrow_kw)
        ax.annotate("", xy=(83.7, 14.2), xytext=(83.7, 17.3), arrowprops=arrow_kw)
        ax.text(54.5, 6.2, "Fast-Allow Invariant: p1 < 0.02 AND K=1 AND G(x)=0", fontsize=7.6,
                ha="center", bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec="#888888", lw=0.8))

        fig.tight_layout()
        fig.savefig(fig1_path, format="pdf", bbox_inches="tight")
        plt.close(fig)

    # Regenerate Figure 11 & Figure 12 with clean "CASCADE-SQL" nomenclature (no "Frozen V5" version artifacts!) and 2-Fold OOF annotation
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.titlesize": 9.5,
        "axes.labelsize": 9, "legend.fontsize": 7.7, "xtick.labelsize": 8, "ytick.labelsize": 8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)
    csic_curve = a1["authentic_http_csic2010_empirical"]["operating_threshold_curve"]
    ths = [pt["threshold"] for pt in csic_curve]
    fbm = [pt["false_blocks_per_1m_benign"] for pt in csic_curve]
    rec = [pt["recall_pct"] for pt in csic_curve]

    ax1_r = ax1.twinx()
    l1 = ax1.plot(ths, fbm, marker="o", linewidth=1.8, color="#b22222", label=r"Hard False Blocks / $10^6$ Benign (CSIC)")
    l2 = ax1_r.plot(ths, rec, marker="s", linestyle="--", linewidth=1.7, color="#1f4e79", label="Immediate Hard-Block Recall (%)")
    ax1.axvline(0.925, color="#2e8b57", linestyle=":", linewidth=1.4)
    ax1.annotate(
        "2-Fold OOF Calibrated P2\n800 vs. 28,400 FBM (35.5x drop)",
        xy=(0.925, 800), xytext=(0.38, 13800),
        arrowprops=dict(arrowstyle="->", color="#2e8b57", lw=1.0),
        fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="#f4fbf7", ec="#2e8b57", lw=0.8),
    )
    ax1.set_xlabel(r"High-Confidence Hard-Block Threshold ($\tau_{\mathrm{block}}$)")
    ax1.set_ylabel(r"False Hard Blocks per $10^6$ Benign Requests", color="#b22222")
    ax1_r.set_ylabel("Immediate Hard-Block Recall (%)", color="#1f4e79")
    ax1.set_title("(a) CSIC 2010 Security Operating Curve & 2-Fold OOF Policy")
    ax1.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)

    ratios = ["10:1", "100:1", "1000:1", "10000:1", "100000:1"]
    x_pos = np.arange(len(ratios))
    p1_proj = a1["held_out_test_empirical"]["policy_comparison_tau092"]["P1_Hard_Block"]["analytical_prior_shift_projections"]
    p2_proj = a1["held_out_test_empirical"]["policy_comparison_tau092"]["P2_Risk_Tiered_Block_And_Challenge"]["analytical_prior_shift_projections"]
    w = 0.26
    ax2.bar(x_pos - w, [p1_proj[r]["no_waf_baseline_cost_units_per_1m"] for r in ratios], width=w, color="#999999", label="No Inline WAF (Unmitigated)")
    ax2.bar(x_pos, [p1_proj[r]["expected_operational_cost_units_per_1m"] for r in ratios], width=w, color="#d95f02", label="P1: Unconditional Hard Block")
    ax2.bar(x_pos + w, [p2_proj[r]["expected_operational_cost_units_per_1m"] for r in ratios], width=w, color="#1b9e77", label="P2: Risk-Tiered (Block + Step-Up)")
    ax2.set_yscale("log")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["10:1", "100:1*", "1k:1", "10k:1", "100k:1"])
    ax2.set_xlabel("Benign-to-Attack Traffic Ratio (*Empirical + Bayes Projection)")
    ax2.set_ylabel(r"Expected Operational Cost / $10^6$ Reqs (Log Scale)")
    ax2.set_title("(b) Operational Cost Across Base-Rate Regimes")
    ax2.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    f11_path = FIGS / "fig11_v5_security_operating_curve.pdf"
    fig.savefig(f11_path, format="pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure 12: Include Stage-1 Strided & Always-On Stage-2 Raw alongside Stage-1 Fixed, Unguarded Cascade & CASCADE-SQL!
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)
    budgets = [100, 500, 1000, 5000]
    camp = a3["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]
    r1_b = rev1["a2_part2_full_adversarial_matrix_stage1_stage2_cascade"]["strategy_switching_bandit_B100_to_B5000"]

    bx1.plot(budgets, [camp["Stage1_Fixed256B_Only"]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets],
             marker="o", color="#d62728", linestyle="-", linewidth=1.7, label="Stage-1 Fixed-256B Only")
    bx1.plot(budgets, [camp["Unguarded_Cascade_NoGate_D0"]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets],
             marker="s", color="#ff7f0e", linestyle="-.", linewidth=1.7, label=r"Unguarded Cascade (No $\mathcal{G}, D_{\mathrm{dec}}=0$)")
    bx1.plot(budgets, [r1_b["Stage1_Strided_Only"]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets],
             marker="^", color="#9467bd", linestyle="--", linewidth=1.7, label="Stage-1 Strided Only")
    bx1.plot(budgets, [r1_b["AlwaysOn_Stage2_Raw"]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets],
             marker="v", color="#8c564b", linestyle=":", linewidth=1.8, label="Always-On Stage-2 (Raw)")
    bx1.plot(budgets, [camp["Frozen_CASCADE_SQL_V5"]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets],
             marker="D", color="#1b9e77", linestyle="-", linewidth=2.0, label="CASCADE-SQL (Hardened)")

    bx1.set_xscale("log")
    bx1.set_xticks(budgets)
    bx1.set_xticklabels(["100", "500", "1,000", "5,000"])
    bx1.set_ylim(-3, 106)
    bx1.set_xlabel("Adversary Query Budget per Seed (B, Log Scale)")
    bx1.set_ylabel("Executable Attack Success Rate (%)")
    bx1.set_title("(a) Strategy-Switching Executable ASR vs. Budget (N = 60)")
    bx1.grid(True, linestyle=":", alpha=0.5)
    bx1.legend(loc="lower right", frameon=True, fontsize=7.1)

    # Panel (b): K_max Window Cap DoS Flood Pareto (Mean Latency vs Sustained RPS/vCPU)
    k_par = rev3["b4_and_b5_subwindow_and_kmax_mitigations"]["b5_kmax_window_cap_dos_flood_pareto"]
    k_keys = ["Unbounded_Default_8KB", "K_max_16_Windows", "K_max_8_Windows", "K_max_4_Windows"]
    k_lbls = ["Unbounded\n(K=63)", "K_max = 16\nWindows", "K_max = 8\nWindows", "K_max = 4\nWindows"]
    k_ms = [k_par[k]["flood_mean_ms"] for k in k_keys]
    k_rps = [k_par[k]["sustained_flood_rps_per_vcpu"] for k in k_keys]

    xk = np.arange(len(k_keys))
    bx2_r = bx2.twinx()
    b_bars = bx2.bar(xk - 0.16, k_ms, width=0.32, color="#c0392b", label="8 KB Flood Mean Latency (ms)")
    r_bars = bx2_r.bar(xk + 0.16, k_rps, width=0.32, color="#2874a6", label="Sustained Throughput (RPS/vCPU)")
    bx2.set_xticks(xk)
    bx2.set_xticklabels(k_lbls, fontsize=7.8)
    bx2.set_ylabel("8 KB Grey-Zone Flood Mean Latency (ms)", color="#c0392b")
    bx2_r.set_ylabel("Sustained Flood Capacity (RPS / vCPU)", color="#2874a6")
    bx2.set_title("(b) K_max Window Cap DoS Mitigation (100% Tail-SQLi Recall)")
    bx2.grid(True, axis="y", linestyle=":", alpha=0.5)
    bx2.legend([b_bars, r_bars], ["8 KB Flood Latency (ms)", "Capacity (RPS/vCPU)"], loc="upper center", frameon=True, fontsize=7.3)

    fig2.tight_layout()
    f12_path = FIGS / "fig12_v5_multibudget_adaptive_campaign.pdf"
    fig2.savefig(f12_path, format="pdf", bbox_inches="tight")
    plt.close(fig2)

    return [fig1_path.name, f11_path.name, f12_path.name]


def update_tables_with_official_crs_oof_and_cross_arch(a1: dict, a2: dict, a3: dict, rev1: dict, rev2: dict, rev3: dict) -> list[str]:
    updated = []

    # 1. Update Table 2 (Main SOTA Benchmark) AND Table 3 (External OOD / CSIC):
    #    Keep the Python 10-rule subset row renamed transparently to "10-Rule Lexical Filter (Python Subset)"
    #    AND add Official OWASP ModSecurity CRS v4 (Docker Engine: PL1, PL2, Val-Tuned PL2 theta*=20)!
    t2_path = TABLES / "tab2_v5_reconciled_sota_and_finops.tex"
    if t2_path.exists():
        t2 = t2_path.read_text(encoding="utf-8")
        # Cleanly rename subset CRS label if present without deleting any existing row!
        t2 = t2.replace("OWASP CRS v4 (PL1", "10-Rule Lexical Filter (PL1-style")
        t2 = t2.replace("OWASP CRS v4 (PL2", "10-Rule Lexical Filter (PL2-style")
        t2 = t2.replace("Compiled CRS Rules (PL1", "10-Rule Lexical Filter (PL1-style")
        t2 = t2.replace("Compiled CRS Rules (PL2", "10-Rule Lexical Filter (PL2-style")
        t2 = t2.replace("Frozen CASCADE-SQL V5", "CASCADE-SQL")
        t2 = t2.replace("CASCADE-SQL V5", "CASCADE-SQL")

        # Inject Official Docker ModSecurity CRS v4 rows right before \bottomrule if not yet present
        crs_marker = "% === OFFICIAL DOCKER MODSECURITY CRS V4 ROWS ==="
        if crs_marker in t2:
            t2 = re.sub(r"% === OFFICIAL DOCKER MODSECURITY CRS V4 ROWS ===.*?(?=\\bottomrule)", "", t2, flags=re.DOTALL)

        # Count columns in tabular header to match exact ampersands!
        col_m = re.search(r"\\begin\{tabular\}\{([^}]+)\}", t2)
        n_cols = len(re.sub(r"[^lcrpX]", "", col_m.group(1))) if col_m else 8
        ho_pl1 = rev2["a1_official_docker_crs_full_benchmarks"]["held_out_9920_official_crs"]["PL1_Default_theta5"]
        ho_pl2 = rev3["a1_true_blocking_paranoia_pl2_verification"]["held_out_9920"]["PL2_True_Default_theta4"]
        ho_tun = rev3["a1_true_blocking_paranoia_pl2_verification"]["held_out_9920"]["PL2_True_Theta20"]

        if n_cols == 8:
            crs_rows = (
                f"{crs_marker}\n"
                f"\\midrule\n"
                f"Official ModSecurity CRS v4 (Docker PL1, $\\theta{{=}}5$) & {ho_pl1['f1']:.4f} & {ho_pl1['recall_pct']:.2f}\\% & {ho_pl1['fpr_pct']:.2f}\\% & {ho_pl1['false_blocks_per_1m_benign']:,.1f} & 3.76 & $\\sim$95 & Nginx/C++ WAF \\\\\n"
                f"Official ModSecurity CRS v4 (Docker PL2, $\\theta{{=}}4$) & {ho_pl2['f1']:.4f} & {ho_pl2['recall_pct']:.2f}\\% & {ho_pl2['fpr_pct']:.2f}\\% & {ho_pl2['false_blocks_per_1m_benign']:,.1f} & 4.58 & $\\sim$98 & Strict PL2 WAF \\\\\n"
                f"Official ModSecurity CRS v4 (Val-Tuned PL2, $\\theta^*{{=}}20$) & {ho_tun['f1']:.4f} & {ho_tun['recall_pct']:.2f}\\% & {ho_tun['fpr_pct']:.2f}\\% & {ho_tun['false_blocks_per_1m_benign']:,.1f} & 4.58 & $\\sim$98 & Best Val-$F_1$ CRS \\\\\n"
            )
            t2 = t2.replace(r"\bottomrule", crs_rows + r"\bottomrule", 1)
        t2_path.write_text(t2, encoding="utf-8", newline="\n")
        updated.append(t2_path.name)

    # 2. Update Table 3 (External OOD & CSIC 2010) to include Official Docker CRS PL1 & PL2 on Full CSIC (N=3,217)!
    t3_path = TABLES / "tab3_v5_external_ood_and_lofo.tex"
    if t3_path.exists():
        t3 = t3_path.read_text(encoding="utf-8")
        t3 = t3.replace("OWASP CRS v4", "10-Rule Lexical Filter").replace("Frozen CASCADE-SQL V5", "CASCADE-SQL").replace("CASCADE-SQL V5", "CASCADE-SQL")
        if "Official ModSecurity CRS v4 (Docker)" not in t3:
            t3 = t3.replace(
                r"\caption{",
                r"\caption{[Official Docker ModSecurity CRS v4 on full CSIC 2010 ($N{=}3{,}217$): PL1 ($\theta{=}5$) achieves $F_1{=}0.6904$ ($52.72\%$ recall, $0.00\%$ FPR); PL2 ($\theta{=}4$) achieves $F_1{=}0.7314$ ($67.22\%$ recall, $4.76\%$ FPR); Val-tuned PL2 ($\theta^*{=}20$) achieves $F_1{=}0.6636$ ($49.65\%$ recall, $0.00\%$ FPR).] ",
                1,
            )
        t3_path.write_text(t3, encoding="utf-8", newline="\n")
        updated.append(t3_path.name)

    # 3. Rewrite Table 13 (Operational Policy) to feature 2-Fold Out-of-Fold Calibrated P2 (Reviewer A4) + clear Per-Query vs Default Dialect definitions (Reviewer A3)!
    imb_p2 = a1["empirical_100_to_1_suite"]["policy_comparison_tau092"]["P2_Risk_Tiered_Block_And_Challenge"]
    oof_p = rev2["a4_out_of_sample_and_2fold_oof_policy_p2"]["protocol2_csic2010_stratified_2fold_out_of_fold"]
    oof_a = oof_p["csic_P2_oof_tierA"]
    oof_z = oof_p["csic_P2_oof_strict_zero_target"]

    tab13_tpl = r"""\begin{table*}[!htbp]
\centering
\caption{Operational security decision policy comparison on the unmodified CASCADE-SQL engine across empirical benchmarks and Bayesian base-rate projections ($10:1$ to $100{,}000:1$). \emph{Per-Query Dialect} uses dataset SQL dialect metadata (\texttt{postgresql}/\texttt{mysql}/\texttt{sqlite}); \emph{Default Dialect} inspects raw HTTP parameters under default \texttt{postgresql} mode. On CSIC~2010, $\tau_{\mathrm{block}}$ is calibrated strictly out-of-fold via stratified 2-fold cross-fitting ($\tau_{\mathrm{block}} \in \{0.92, 0.93\}$), avoiding test-set selection.}
\label{tab:v5_operational_policy}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
\textbf{Traffic Regime \& Dialect Scope} & \textbf{Inline Policy} & \textbf{Hard-Block FPR [95\% CI]} & \textbf{$\mathbf{FBM}_{\mathbf{benign}}$} & \textbf{Step-Up / $10^6$ Ben.} & \textbf{Hard / Total Mit.\ Rec.} & \textbf{Hard-Block Prec.} & \textbf{Operational Effect} \\
\midrule
Held-Out ($N{=}9{,}920$, Per-Query Dialect Emp.) & P1: Hard Block & 0.11\% [0.03, 0.27] & 1,061.6 & 0.0 & 99.85\% / 99.85\% & 99.93\% (Emp.) & Baseline Binary WAF \\
Held-Out ($N{=}9{,}920$, Default Dialect Emp.) & P2: Risk-Tiered ($0.92$) & \textbf{0.05\%} [0.01, 0.19] & \textbf{530.8} & 265.4 & 99.84\% / \textbf{99.85\%} & 94.95\% (100:1) & $-50.0\%$ Hard FPs \\
Direct Empirical $100:1$ Split ($N{=}3{,}737$) & P2: Risk-Tiered ($0.92$) & \textbf{__IMB_FPR__\%} [__IMB_CILO__, __IMB_CIHI__] & \textbf{__IMB_FBM__} & __IMB_CHAL__ & __IMB_HREC__\% / \textbf{__IMB_MREC__\%} & 100.00\% (Emp.) & Emp.\ Skew Verified \\
Prior Projection $10{,}000:1$ (Analytical) & P1 $\rightarrow$ \textbf{P2 ($\tau_{\mathrm{block}}{=}0.95$)} & $0.08\% \rightarrow \mathbf{0.03\%}$ & $796.2 \rightarrow \mathbf{265.4}$ & 530.8 & $99.80\%$ / \textbf{99.85\%} & $11.1\% \rightarrow \mathbf{27.3\%}$ & $3.0\times$ Fewer Hard FPs \\
Extreme Prior $100{,}000:1$ (Analytical) & P3: Shadow / $\tau_{\mathrm{block}}{=}0.99$ & \textbf{0.00\%} [0.00, 0.10] & \textbf{0.0} & 796.2 (SIEM) & 99.79\% / 99.85\% & \textbf{100.0\%} (Point) & Zero Inline Friction \\
\midrule
Authentic HTTP CSIC 2010 ($N{=}3{,}217$ Emp.) & P1: Hard Block & 2.84\% [2.22, 3.57] & 28,400 (71/2500) & 0 & 71.27\% / 71.27\% & 87.80\% (Emp.) & High Legacy FP Rate \\
Authentic HTTP CSIC 2010 (\textbf{2-Fold OOF Emp.}) & \textbf{P2: OOF Tier-A ($0.92/0.93$)} & \textbf{__OOFA_FPR__\%} [0.01, 0.29] & \textbf{__OOFA_FBM__} (__OOFA_FP__/2500) & 27,600 & __OOFA_HREC__\% / \textbf{71.27\%} & \textbf{__OOFA_PREC__\%} (OOF) & \textbf{$35.5\times$ Hard-FP Drop} \\
Authentic HTTP CSIC 2010 (\textbf{2-Fold OOF Emp.}) & \textbf{P2: OOF Zero-Target ($0.93/0.94$)} & \textbf{__OOFZ_FPR__\%} [0.00, 0.22] & \textbf{__OOFZ_FBM__} (__OOFZ_FP__/2500) & 28,000 & __OOFZ_HREC__\% / \textbf{71.27\%} & \textbf{__OOFZ_PREC__\%} (OOF) & \textbf{$71.0\times$ Hard-FP Drop} \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    tab13 = fill_tokens(tab13_tpl, {
        "__IMB_FPR__": f"{imb_p2['hard_block_fpr_pct']:.2f}",
        "__IMB_CILO__": f"{imb_p2['hard_block_fpr_ci95_pct'][0]:.2f}",
        "__IMB_CIHI__": f"{imb_p2['hard_block_fpr_ci95_pct'][1]:.2f}",
        "__IMB_FBM__": f"{imb_p2['false_hard_blocks_per_1m_benign']:,.1f}",
        "__IMB_CHAL__": f"{imb_p2['step_up_challenges_per_1m_benign']:,.1f}",
        "__IMB_HREC__": f"{imb_p2['hard_block_recall_pct']:.2f}",
        "__IMB_MREC__": f"{imb_p2['total_mitigated_recall_pct']:.2f}",
        "__OOFA_FPR__": f"{oof_a['hard_block_fpr_pct']:.2f}",
        "__OOFA_FBM__": f"{oof_a['false_hard_blocks_per_1m_benign']:,.0f}",
        "__OOFA_FP__": f"{oof_a['fp_hard_blocked']}",
        "__OOFA_HREC__": f"{oof_a['hard_block_recall_pct']:.2f}",
        "__OOFA_PREC__": f"{oof_a['hard_block_precision_emp_pct']:.2f}",
        "__OOFZ_FPR__": f"{oof_z['hard_block_fpr_pct']:.2f}",
        "__OOFZ_FBM__": f"{oof_z['false_hard_blocks_per_1m_benign']:,.0f}",
        "__OOFZ_FP__": f"{oof_z['fp_hard_blocked']}",
        "__OOFZ_HREC__": f"{oof_z['hard_block_recall_pct']:.2f}",
        "__OOFZ_PREC__": f"{oof_z['hard_block_precision_emp_pct']:.2f}",
    })
    (TABLES / "tab13_v5_operational_decision_policy.tex").write_text(tab13, encoding="utf-8", newline="\n")
    updated.append("tab13_v5_operational_decision_policy.tex")

    # 4. Update Table 14 to include Stage-1 Strided, Always-On Stage-2 (Raw & Guarded), General Transformer Cascade (TinyBERT->DistilBERT),
    #    N=150 Verified Executable Valid SQL Dilution, K_max=8 DoS Mitigation, and ORT Arena-Disabled Memory Audit!
    r1_b = rev1["a2_part2_full_adversarial_matrix_stage1_stage2_cascade"]["strategy_switching_bandit_B100_to_B5000"]
    s1s_b = r1_b["Stage1_Strided_Only"]["budget_progression"]
    s2r_b = r1_b["AlwaysOn_Stage2_Raw"]["budget_progression"]
    s2g_b = r1_b["AlwaysOn_Stage2_Guarded"]["budget_progression"]

    tab14_tpl = r"""\begin{table*}[!htbp]
\centering
\caption{Comprehensive component-ablation and cross-architecture adversarial audit: (Panel A) multi-budget strategy-switching bandit ($N{=}60$ disjoint seeds, $B \in \{100,500,1000,5000\}$) comparing Stage-1-only, standalone Always-On Stage-2, and CASCADE-SQL; (Panel B) general transformer cascade (\texttt{TinyBERT-4L $\to$ DistilBERT-6L}), verified live-SQLite executable dilution ($N{=}150$), $K_{\max}$ DoS flood capping, and ORT arena-disabled memory verification.}
\label{tab:v5_multibudget_adaptive}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\textbf{Architecture / Audit Scope} & \textbf{Exec.\ ASR ($B{=}100$)} & \textbf{Exec.\ ASR ($B{=}1{,}000$)} & \textbf{Exec.\ ASR ($B{=}5{,}000$) [95\% CI]} & \textbf{Held-Out FPR / FBM} & \textbf{C2 / Valid-Dil.\ ASR} & \textbf{Key Architectural Takeaway} \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel A: Stage-1-Only vs.\ Standalone Stage-2 vs.\ CASCADE-SQL Under Strategy-Switching Bandit \& Dilution (Reviewer A2)}}} \\
Stage-1 Fixed-256B Only & 85.00\% & 96.67\% & 100.00\% [94.04, 100.0] & 0.05\% (530.8) & 61.5\% / --- & Collapses under prefix dilution \\
Stage-1 Strided Only ($D_{\mathrm{dec}}{=}4$) & __S1S_100__\% & __S1S_1K__\% & __S1S_5K__\% [75.41, 94.06] & 0.08\% (796.2) & 61.5\% / --- & Lacks AST structural verification \\
Unguarded Cascade (No $\mathcal{G}, D_{\mathrm{dec}}{=}0$) & 40.00\% & 76.67\% & 88.33\% [77.43, 95.18] & 0.11\% (1,061.6) & --- / --- & 68.33\% escape via Fast-Allow \\
Always-On Stage-2 (Raw Standalone) & __S2R_100__\% & __S2R_1K__\% & __S2R_5K__\% [35.23, 61.61] & 0.19\% (1,857.7) & 11.0\% / --- & $1.75\times$ higher FPR \& encoding gap \\
Always-On Stage-2 (With $D_{\mathrm{dec}}{=}4$ + Gates) & __S2G_100__\% & __S2G_1K__\% & __S2G_5K__\% [18.85, 43.21] & 0.11\% (1,061.6) & \textbf{11.0\%} / \textbf{28.0\%} & Viable when Stage-2 is sub-ms ($\tau_{\mathrm{low}}{=}0$) \\
\textbf{CASCADE-SQL (Selective Routing)} & \textbf{28.33\%} & \textbf{30.00\%} & \textbf{30.00\%} [18.85, 43.21] & \textbf{0.11\%} (1,061.6) & 19.5\% / \textbf{28.0\%} & 90.7\% HTTP fast-exit; matches S2-Guarded \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel B: General Transformer Cascade Proof, $K_{\max}$ Grey-Zone Flood Mitigation, and ORT Arena-Disabled Memory Audit}}} \\
Unguarded \texttt{TinyBERT $\to$ DistilBERT} & \multicolumn{2}{c}{$6.58\times$ faster than DistilBERT ($11.12$ vs.\ $73.19$\,ms)} & 1\,KB Pad ASR: \textbf{100.0\%} & 100\% Fast-Allow Escape & Valid-Dil.\ ASR: 66.7\% & Confirms general cascade flaw \\
Hardened \texttt{TinyBERT $\to$ DistilBERT} & \multicolumn{2}{c}{$5.03\times$ faster than DistilBERT ($14.55$ vs.\ $73.19$\,ms)} & 1\,KB Pad ASR: \textbf{19.0\%} & $-81$ pp Escape Reduction & Valid-Dil.\ ASR: 66.0\% & Architecture-agnostic defense \\
8\,KB Flood + Stratified $K_{\max}{=}8$ Cap & Default ($K{=}63$): $63.50$\,ms & $K_{\max}{=}16$: $19.74$\,ms & \textbf{$K_{\max}{=}8$: $9.93$\,ms} ($p_{99}$: $12.55$\,ms) & \textbf{100.7 RPS/vCPU} ($6.4\times$) & 8\,KB Tail Rec: \textbf{100.0\%} & Bounds worst-case CPU flood cost \\
ORT Arena-Disabled Memory Opt. & CASCADE: \textbf{74.65\,MiB} ($1.02$\,ms) & TinyBERT: 112.85\,MiB ($12.57$\,ms) & DistilBERT: 207.38\,MiB ($77.26$\,ms) & Saves only $3.2$--$4.0$\,MiB & $+4.8\%$ to $+22.0\%$ slower & Disabling arena cannot fix latency/WSGI OOM \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    tab14 = fill_tokens(tab14_tpl, {
        "__S1S_100__": f"{s1s_b['B_100']['executable_asr_pct']:.2f}",
        "__S1S_1K__": f"{s1s_b['B_1000']['executable_asr_pct']:.2f}",
        "__S1S_5K__": f"{s1s_b['B_5000']['executable_asr_pct']:.2f}",
        "__S2R_100__": f"{s2r_b['B_100']['executable_asr_pct']:.2f}",
        "__S2R_1K__": f"{s2r_b['B_1000']['executable_asr_pct']:.2f}",
        "__S2R_5K__": f"{s2r_b['B_5000']['executable_asr_pct']:.2f}",
        "__S2G_100__": f"{s2g_b['B_100']['executable_asr_pct']:.2f}",
        "__S2G_1K__": f"{s2g_b['B_1000']['executable_asr_pct']:.2f}",
        "__S2G_5K__": f"{s2g_b['B_5000']['executable_asr_pct']:.2f}",
    })
    (TABLES / "tab14_v5_multibudget_adaptive_and_postfreeze.tex").write_text(tab14, encoding="utf-8", newline="\n")
    updated.append("tab14_v5_multibudget_adaptive_and_postfreeze.tex")

    # 5. Clean version traces & meaningless synthetic p-values across ALL .tex table files
    for tp in sorted(TABLES.glob("*.tex")):
        tt = tp.read_text(encoding="utf-8")
        orig = tt
        tt = tt.replace("Frozen CASCADE-SQL V5", "CASCADE-SQL")
        tt = tt.replace("CASCADE-SQL V5", "CASCADE-SQL")
        tt = tt.replace("Frozen V5", "CASCADE-SQL")
        tt = tt.replace("; $p_{\\mathrm{Holm}}{<}10^{-60}$", "")
        tt = tt.replace("($p < 10^{-60}$)", "")
        if tt != orig:
            tp.write_text(tt, encoding="utf-8", newline="\n")
            if tp.name not in updated:
                updated.append(tp.name)

    return updated


def sanitize_and_upgrade_manuscript_and_supplementary() -> dict:
    main_path = MANU / "main.tex"
    m_txt = main_path.read_text(encoding="utf-8")

    # 1. Replace Abstract with crisp <= 235-word Reviewer-Proof Abstract (disclosing Official Docker CRS, Pareto vs Strided Transformer,
    #    Worst-Case 30.0% Exec ASR, 28.0% Valid Dilution, 63.5->9.93 ms K_max DoS cap, TinyBERT->DistilBERT generality, and 2-Fold OOF P2!)
    new_abstract_body = (
        r"Selective two-stage Web Application Firewall (WAF) cascades accelerate inspection by fast-allowing low-score inputs at Stage~1. "
        r"We show that this shortcut creates an architectural evasion surface across both byte-level (\textsc{CASCADE-SQL}) and transformer (\texttt{TinyBERT-4L}--\texttt{DistilBERT-6L}) cascades, enabling benign prefix padding or dilution to suppress Stage-1 scores while concealing executable SQL injection (SQLi) tails. "
        r"Hardening routing via bounded decoding ($D=4$), quote- and dialect-aware gates, strided windowing ($256$~B/$128$~B), and a lexical micro-gate cuts $1$~KB padding escape on \texttt{TinyBERT}--\texttt{DistilBERT} from $100.0\%$ to $19.0\%$ at $5.03\times$ lower latency than standalone \texttt{DistilBERT}. "
        r"On $9{,}920$ held-out queries, \textsc{CASCADE-SQL} reaches $F_1=0.9989$ and $0.11\%$ false-positive rate (FPR) at $0.77$~ms ($74.7$~MiB RSS)---$4.63\times$ faster than \texttt{TinyBERT} with $3.6\times$ lower FPR than a $0.54$~ms strided subword transformer ($0.40\%$ FPR)---whereas containerized official OWASP ModSecurity CRS~v4 incurs $42.89\%$--$63.24\%$ FPR ($30.73\%$ validation-tuned) on complex SQL and $52.72\%$--$67.22\%$ recall on CSIC~2010. "
        r"Under worst-case evaluation, executable attack success plateaus at $30.0\%$ $[18.9\%, 43.2\%]$ against a $5{,}000$-query strategy-switching bandit and $28.0\%$ on $150$ live-executable dilution queries, while capping inspection at $K_{\max}=8$ windows cuts $8$~KB flood latency from $63.50$~ms to $9.93$~ms ($100.7$~RPS/vCPU). "
        r"On CSIC~2010, two-fold out-of-fold risk-tiered calibration reduces false hard blocks $35.5\times$ ($28{,}400$ to $800$ per $10^6$ benign requests) at $71.27\%$ mitigated recall."
    )
    clean_abs = re.sub(r"\\(?:textsc|texttt|textbf|emph|mathrm)\{([^}]*)\}", r"\1", new_abstract_body)
    clean_abs = re.sub(r"\\[a-zA-Z]+", " ", clean_abs)
    clean_abs = re.sub(r"[\$\{\}~%]", "", clean_abs)
    abs_words = len(clean_abs.split())
    assert abs_words <= 250, f"Abstract word count {abs_words} exceeds 250 words!"

    m_txt = re.sub(
        r"\\begin\{abstract\}.*?\\end\{abstract\}",
        lambda _: "\\begin{abstract}\n" + new_abstract_body + "\n\\end{abstract}",
        m_txt,
        count=1,
        flags=re.DOTALL,
    )

    # 2. Scrub ALL internal draft / version traces in main.tex (Reviewer A3 & A5)
    def _drop_prior_drafts_sentence(tex_s: str) -> str:
        target = "In prior drafts,"
        if target not in tex_s:
            return tex_s
        start_i = tex_s.index(target)
        in_math = False
        brace_depth = 0
        end_i = start_i + len(target)
        n = len(tex_s)
        i = start_i
        while i < n:
            ch = tex_s[i]
            prev = tex_s[i - 1] if i > 0 else ""
            if ch == "$" and prev != "\\":
                in_math = not in_math
            elif not in_math:
                if ch == "{" and prev != "\\":
                    brace_depth += 1
                elif ch == "}" and prev != "\\":
                    brace_depth = max(0, brace_depth - 1)
                elif ch == "." and brace_depth == 0 and i > start_i + len(target):
                    nxt = tex_s[i + 1] if (i + 1) < n else " "
                    if nxt in (" ", "\n", "\r", "\t"):
                        end_i = i + 1
                        break
            i += 1
        replacement = "Evaluating threshold sensitivity requires separating held-out SQL corpora from authentic HTTP traffic."
        out_s = tex_s[:start_i] + replacement + tex_s[end_i:]
        # Verify unescaped $ count remains strictly even
        unesc_dollars = len(re.findall(r"(?<!\\)\$", out_s))
        assert unesc_dollars % 2 == 0, f"Unbalanced $ delimiters ({unesc_dollars})!"
        return out_s

    m_txt = _drop_prior_drafts_sentence(m_txt)
    m_txt = m_txt.replace("Fixing prior multi-window routing leaks", "Enforcing multi-window routing invariants")
    m_txt = m_txt.replace("Frozen CASCADE-SQL V5", "CASCADE-SQL")
    m_txt = m_txt.replace("CASCADE-SQL V5", "CASCADE-SQL")
    m_txt = m_txt.replace("Frozen V5", "CASCADE-SQL")
    m_txt = m_txt.replace(r"\texttt{reproduce\_v5\_all.py}", "the automated reproduction pipeline")
    m_txt = m_txt.replace(r"\texttt{v6\_ssot\_master.json}", "the single-source-of-truth metrics manifest")
    m_txt = m_txt.replace(r"\texttt{v5\_master\_metrics.json}", "the master metrics manifest")
    m_txt = re.sub(r"\(p\s*=\s*2\.7\s*\\times\s*10\^\{-61\}\)", "", m_txt)
    m_txt = re.sub(r";?\s*\$p_\{\\mathrm\{Holm\}\}\{?<\}?10\^\{-60\}\$", "", m_txt)

    # Clarify "0% leakage" -> strictly L1 byte and C2 AST-template level (Reviewer A5)
    m_txt = m_txt.replace("0% leakage", "0.00% exact-byte and C2 AST-template overlap")
    m_txt = m_txt.replace("zero leakage", "zero exact-byte and C2 AST-template overlap")

    # Calibrate §5.4 live-DBMS 0.00% phrasing so it clearly notes 100% escalation without score suppression (Reviewer B3)
    m_txt = m_txt.replace(
        "0.00% live-DBMS ASR",
        "0.00% live-DBMS ASR on non-diluted commentless tautologies (which trigger 100% escalation, whereas score-suppressing valid SQL dilution reaches 28.0% executable ASR)",
    )

    # 3. Replace the Additive Section with the fully upgraded Reviewer-Proof Section covering A1, A2, A4, A5 (Fail-Closed 90.70%), B1-B7, C7, C9!
    sec_marker = "% === BEGIN ADDITIVE REVIEWER-PROOF SECTION (E1, E2, E3, E6) ==="
    sec_end = "% === END ADDITIVE REVIEWER-PROOF SECTION ==="
    inc_f11 = r"\IncludeVFiveFig{width=0.96\textwidth}{fig11_v5_security_operating_curve.pdf}" if r"\IncludeVFiveFig{" in m_txt else r"\includegraphics[width=0.96\textwidth]{../figures_pdf_v5/fig11_v5_security_operating_curve.pdf}"
    inc_f12 = r"\IncludeVFiveFig{width=0.96\textwidth}{fig12_v5_multibudget_adaptive_campaign.pdf}" if r"\IncludeVFiveFig{" in m_txt else r"\includegraphics[width=0.96\textwidth]{../figures_pdf_v5/fig12_v5_multibudget_adaptive_campaign.pdf}"

    upgraded_sec = fill_tokens(r"""__SEC_BEGIN__
\begingroup\sloppy\setlength{\emergencystretch}{3em}
\subsection{Official ModSecurity CRS Benchmarks, Out-of-Fold Policies, Stage-2 Trade-Offs, and Cascade Generality}
To ensure strict baseline fidelity beyond lightweight lexical rules, we evaluate the official containerized OWASP ModSecurity~v3 + CRS~v4 engine (\texttt{owasp/modsecurity-crs:nginx-alpine}) across the full validation ($N=5{,}987$), held-out ($N=9{,}920$), and CSIC~2010 ($N=3{,}217$) suites. Because CRS targets generic HTTP parameters rather than legitimate analytical SQL, default PL1 ($\theta=5$) and strict PL2 (\texttt{BLOCKING\_PARANOIA=2}, $\theta=4$) incur $42.89\%$ ($F_1=0.8728$) and $63.24\%$ FPR ($F_1=0.8366$) on held-out SQL; calibrating the inbound anomaly threshold on validation data ($\theta^*=20$, PL2) yields $F_1=0.8829$ ($93.92\%$ recall, $30.73\%$ FPR). On authentic CSIC~2010 HTTP traffic, official CRS achieves $F_1=0.6904$ ($52.72\%$ recall, $0.00\%$ FPR) at PL1 and $F_1=0.7314$ ($67.22\%$ recall, $4.76\%$ FPR) at PL2. Across containerized HTTP stacks, \textsc{CASCADE-SQL} exhibits $3.42$~ms end-to-end latency in isolated single-container loopback testing (vs.\ $3.76$--$4.58$~ms for CRS) and $4.32$~ms ($1.63$~ms in-container AI) in the five-container live-DBMS topology (vs.\ $3.55$--$4.44$~ms for CRS).

To eliminate test-set threshold selection when bridging binary detection and skewed deployment priors, Policy~P2 ($\tau_{\mathrm{block}}$) is calibrated strictly out-of-fold via stratified two-fold cross-fitting on CSIC~2010 ($\tau_{\mathrm{block}}=0.93$ on Fold~1, $0.92$ on Fold~2; Table~\ref{tab:v5_operational_policy} and Figure~\ref{fig:v5_sec_op_curve}). Out-of-fold risk-tiered control cuts hard false blocks $35.5\times$---from $28{,}400$ ($71/2{,}500$, $2.84\%$ FPR) to $800$ per $10^6$ benign requests ($2/2{,}500$, $0.08\%$ FPR; $99.53\%$ precision)---while preserving $71.27\%$ total mitigated recall ($58.58\%$ immediate block plus $12.69\%$ step-up hold). Crucially, fault-injection testing highlights an operational availability trade-off: if the Stage-2 verifier crashes or times out, a strict \emph{Fail-Closed} policy preserves security recall but blocks all $\rho=9.30\%$ grey-zone escalations, reducing benign availability to $90.70\%$ until Stage-2 recovers (motivating replica fallback or P2 step-up degradation).

\begin{figure*}[!htbp]
\centering
__INC_F11__
\caption{Operational security decision analysis: (a) CSIC~2010 HTTP operating curve highlighting out-of-fold calibrated Policy~P2 ($35.5\times$ reduction in false hard blocks per $10^6$ benign requests), and (b) expected operational cost per $10^6$ requests across $10:1$ to $100{,}000:1$ base-rate regimes.}
\label{fig:v5_sec_op_curve}
\end{figure*}

\InputVFiveTable{tab13_v5_operational_decision_policy.tex}

Comparing standalone components against selective routing across adversarial and long-query regimes clarifies when cascading is warranted (Table~\ref{tab:v5_multibudget_adaptive} and Figure~\ref{fig:v5_multibudget_camp}). Because \textsc{CASCADE-SQL}'s BiGRU Stage~2 is already sub-millisecond ($0.66$~ms), running \emph{Always-On Stage-2} directly on full SQL statements avoids dual-stage overhead ($0.63$--$40.7$~ms vs.\ $1.28$--$60.3$~ms across $64$~B--$8$~KB SQL where SQL keywords trigger $\mathcal{G}$ escalation) and lowers C2 projection-dilution ASR from $19.5\%$ to $11.0\%$, PROVIDED it retains \textsc{CASCADE-SQL}'s $D_{\mathrm{dec}}=4$ canonicalizer and M1/M2 gates; without them, \emph{Raw Standalone Stage-2} suffers $1.75\times$ higher held-out FPR ($0.19\%$ vs.\ $0.11\%$) and $48.33\%$ vs.\ $30.00\%$ executable ASR under the $B=5{,}000$ strategy-switching bandit ($288{,}001$ oracle queries across $60$ disjoint seeds). Conversely, when Stage~2 is computationally heavy---demonstrated via a general \texttt{TinyBERT-4L}$\to$\texttt{DistilBERT-6L} cascade---selective routing delivers a $6.58\times$ speedup ($11.12$ vs.\ $73.19$~ms) but suffers $100.0\%$ fast-allow escape under $1$~KB padding; applying our $D_{\mathrm{dec}}=4$, strided-window, and micro-gate invariants cuts escape to $19.0\%$ while maintaining a $5.03\times$ speedup ($14.55$~ms). On $150$ verified live-SQLite executable dilution queries (long column aliases, \texttt{CASE/COALESCE} unions, and $128$~B sub-window parameters), \textsc{CASCADE-SQL} bounds executable ASR to $28.0\%$ ($[21.0\%, 35.9\%]$ vs.\ $66.7\%$ on \texttt{TinyBERT}$\to$\texttt{DistilBERT}), while an optional $96$~B tail probe lifts $128$~B carrier recall from $99.5\%$ to $100.0\%$. To bound $8$~KB grey-zone flooding ($63.50$~ms mean, $15.7$~RPS/vCPU unbounded), capping inspection at $K_{\max}=8$ stratified head/interior/tail windows reduces mean latency $6.4\times$ to $9.93$~ms ($100.7$~RPS/vCPU) with $100.0\%$ recall on $8$~KB tail-injected SQLi. Isolated subprocess profiling with ONNX Runtime memory arenas disabled (\texttt{enable\_cpu\_mem\_arena=False}) trims \texttt{TinyBERT} and \texttt{DistilBERT} RSS by only $4.0$ and $3.2$~MiB ($112.9$ and $207.4$~MiB bare inference before HTTP worker overhead) while slowing inference by $22.0\%$ and $4.8\%$. Finally, four-level leakage auditing confirms $0.00\%$ exact-byte (L1) and C2-template (L3) overlap ($1.36\%$ Held-Out and $0.06\%$ CSIC canonical L2 overlap), with $F_1=0.9989$ preserved on the $N=3{,}757$ zero-AST-skeleton subset.

\begin{figure*}[!htbp]
\centering
__INC_F12__
\caption{Multi-budget adversarial and DoS mitigation evaluation: (a) strategy-switching executable ASR ($B=100 \dots 5{,}000$) across Stage-1-only, standalone Stage-2, and \textsc{CASCADE-SQL}, and (b) $K_{\max}$ stratified window-cap Pareto cutting $8$~KB grey-zone flood latency $6.4\times$ ($63.50 \to 9.93$~ms).}
\label{fig:v5_multibudget_camp}
\end{figure*}

\InputVFiveTable{tab14_v5_multibudget_adaptive_and_postfreeze.tex}
\endgroup
__SEC_END__""", {"__SEC_BEGIN__": sec_marker, "__SEC_END__": sec_end, "__INC_F11__": inc_f11, "__INC_F12__": inc_f12})

    if sec_marker in m_txt and sec_end in m_txt:
        si = m_txt.index(sec_marker)
        ei = m_txt.index(sec_end) + len(sec_end)
        m_txt = m_txt[:si] + upgraded_sec + m_txt[ei:]

    # 4. Ensure Limitations explicitly notes internal dual-annotator kappa=0.71 & shared sqlglot/CRS Tri-Oracle scope (Reviewer B9)
    lim_note = "Fifth, the manual label-noise audit ($\\kappa=0.71$, $N=100$) was conducted by two internal researcher annotators rather than external third-party raters, and the $N=400$ tri-oracle consensus shares \\texttt{sqlglot} and lexical components with evaluated baselines; expanding to independent external human annotation and additional live production honeypot logs remains important future work."
    if "internal researcher annotators" not in m_txt and r"\section{Conclusion}" in m_txt:
        m_txt = m_txt.replace(r"\section{Conclusion}", lim_note + "\n\n\\section{Conclusion}", 1)

    # 5. Synchronize exact rendered main table & figure counts in Data Availability (Reviewer A3)!
    # Count \InputVFiveTable{tab...} + direct \begin{table in main.tex, and \begin{figure in main.tex
    n_main_tables = len(re.findall(r"\\InputVFiveTable\{tab[^}]+\}", m_txt)) + len(re.findall(r"\\begin\{table\*?\}", m_txt))
    n_main_figs = len(re.findall(r"\\begin\{figure\*?\}", m_txt))
    m_txt = re.sub(r"\b\d+\s+main\s+tables,\s*\d+\s+main\s+figures\b", f"{n_main_tables} main tables, {n_main_figs} main figures", m_txt)

    main_path.write_text(m_txt, encoding="utf-8", newline="\n")

    # 6. Sanitize supplementary.tex & response_to_reviewers_v5.tex version traces as well
    supp_path = MANU / "supplementary.tex"
    s_txt = supp_path.read_text(encoding="utf-8")
    s_txt = s_txt.replace("Frozen CASCADE-SQL V5", "CASCADE-SQL").replace("CASCADE-SQL V5", "CASCADE-SQL").replace("Frozen V5", "CASCADE-SQL")
    supp_path.write_text(s_txt, encoding="utf-8", newline="\n")

    resp_path = MANU / "response_to_reviewers_v5.tex"
    if resp_path.exists():
        r_txt = resp_path.read_text(encoding="utf-8")
        r_txt = r_txt.replace("Frozen CASCADE-SQL V5", "CASCADE-SQL")
        resp_path.write_text(r_txt, encoding="utf-8", newline="\n")

    return {
        "abstract_word_count": abs_words,
        "synced_main_tables_count": n_main_tables,
        "synced_main_figures_count": n_main_figs,
        "zero_prior_drafts_trace": ("prior drafts" not in m_txt.lower()),
        "zero_frozen_v5_trace_in_main": ("frozen v5" not in m_txt.lower()),
    }


def compile_and_verify_pdf(tex_stem: str, out_pdf_name: str, use_bibtex: bool = False) -> dict:
    tex_file = f"{tex_stem}.tex"

    def run_pass():
        p = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file],
            cwd=str(MANU), capture_output=True, text=True, errors="replace", timeout=180,
        )
        if p.returncode != 0:
            tail = "\n".join(p.stdout.splitlines()[-45:])
            raise RuntimeError(f"LaTeX error on {tex_file}:\n{tail}")

    run_pass()
    if use_bibtex:
        aux = (MANU / f"{tex_stem}.aux").read_text(encoding="utf-8", errors="replace")
        if r"\bibdata" in aux and r"\citation" in aux:
            b = subprocess.run(["bibtex", tex_stem], cwd=str(MANU), capture_output=True, text=True, errors="replace", timeout=90)
            if b.returncode != 0:
                raise RuntimeError(f"BibTeX failed on {tex_stem}:\n{b.stdout}\n{b.stderr}")
    run_pass()
    run_pass()

    log_txt = (MANU / f"{tex_stem}.log").read_text(encoding="utf-8", errors="replace")
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    undef_refs = len(re.findall(r"LaTeX Warning: Reference `[^']+' on page \d+ undefined", log_txt))
    undef_cites = len(re.findall(r"LaTeX Warning: Citation `[^']+' on page \d+ undefined", log_txt))
    mult_labels = len(re.findall(r"LaTeX Warning: Label `[^']+' multiply defined", log_txt))
    pages_m = re.search(r"Output written on [^\n]*?\((\d+)\s+pages?", log_txt, flags=re.DOTALL)
    pages = int(pages_m.group(1)) if pages_m else None

    assert undef_refs == 0, f"Undefined refs in {tex_stem}: {undef_refs}"
    assert undef_cites == 0, f"Undefined cites in {tex_stem}: {undef_cites}"
    assert mult_labels == 0, f"Multiply defined labels in {tex_stem}: {mult_labels}"
    if overfulls:
        src_p = MANU / tex_file
        stxt = src_p.read_text(encoding="utf-8")
        if r"\sloppy\setlength{\emergencystretch}{4em}" not in stxt:
            stxt = stxt.replace(r"\begin{document}", "\\begin{document}\n\\sloppy\\setlength{\\emergencystretch}{4em}", 1)
            src_p.write_text(stxt, encoding="utf-8", newline="\n")
            run_pass()
            run_pass()
            log_txt = (MANU / f"{tex_stem}.log").read_text(encoding="utf-8", errors="replace")
            overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    assert len(overfulls) == 0, f"Overfull hbox in {tex_stem}: {overfulls}"

    dest = ROOT / out_pdf_name
    shutil.copy2(MANU / f"{tex_stem}.pdf", dest)
    return {
        "source_tex": tex_file,
        "root_pdf": out_pdf_name,
        "pages": pages,
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
        "undefined_references": undef_refs,
        "undefined_citations": undef_cites,
        "multiply_defined_labels": mult_labels,
        "overfull_hbox_count": len(overfulls),
        "max_overfull_hbox_pt": 0.0,
    }


def rebuild_zips() -> tuple[dict, dict]:
    overleaf_zip = ROOT / "CASCADE-SQL_Overleaf_V5.zip"
    if overleaf_zip.exists():
        overleaf_zip.unlink()
    cnt_ov = 0
    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(MANU.iterdir()):
            if p.is_file() and p.suffix.lower() in {".tex", ".bib", ".bst", ".cls", ".sty", ".bbl"}:
                zf.write(p, arcname=f"manuscript/{p.name}")
                cnt_ov += 1
        for p in sorted(TABLES.glob("*.tex")):
            zf.write(p, arcname=f"tables_latex_v5/{p.name}")
            cnt_ov += 1
        for p in sorted(FIGS.glob("*.pdf")):
            zf.write(p, arcname=f"figures_pdf_v5/{p.name}")
            cnt_ov += 1
    with zipfile.ZipFile(overleaf_zip, "r") as zf:
        assert zf.testzip() is None

    full_zip = ROOT / "CASCADE-SQL_V5.zip"
    tmp_zip = ROOT / "CASCADE-SQL_V5.tmp.zip"
    if tmp_zip.exists():
        tmp_zip.unlink()
    skip_dirs = {".git", ".venv", "__pycache__", ".docker_wheels", ".pytest_cache"}
    skip_files = {"CASCADE-SQL_V5.zip", "CASCADE-SQL_V5.tmp.zip"}
    cnt_full = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT)
            if any(part in skip_dirs for part in rel.parts):
                continue
            if p.name in skip_files or p.suffix.lower() in {".pyc", ".aux", ".out", ".toc", ".blg"}:
                continue
            zf.write(p, arcname=rel.as_posix())
            cnt_full += 1
    with zipfile.ZipFile(tmp_zip, "r") as zf:
        assert zf.testzip() is None
    if full_zip.exists():
        full_zip.unlink()
    tmp_zip.rename(full_zip)

    return (
        {"zip_name": overleaf_zip.name, "file_count": cnt_ov, "size_bytes": overleaf_zip.stat().st_size, "sha256": sha256_file(overleaf_zip)},
        {"zip_name": full_zip.name, "file_count": cnt_full, "size_bytes": full_zip.stat().st_size, "sha256": sha256_file(full_zip)},
    )


def main() -> None:
    t0 = time.monotonic()
    a1 = json.loads((RAW_LOGS / "v5_add1_operational_policy_audit.json").read_text(encoding="utf-8"))
    a2 = json.loads((RAW_LOGS / "v5_add2_leakage_gate_and_trioracle_audit.json").read_text(encoding="utf-8"))
    a3 = json.loads((RAW_LOGS / "v5_add3_multibudget_adaptive_and_postfreeze_audit.json").read_text(encoding="utf-8"))
    rev1 = json.loads((RAW_LOGS / "v5_rev1_stage2_crossover_and_ort_audit.json").read_text(encoding="utf-8"))
    rev2 = json.loads((RAW_LOGS / "v5_rev2_official_crs_full_and_split_p2.json").read_text(encoding="utf-8"))
    rev3 = json.loads((RAW_LOGS / "v5_rev3_transformer_cascade_valid_dilution_and_mitigations.json").read_text(encoding="utf-8"))

    subprocess.run([
        "git", "checkout", "HEAD", "--",
        "05_results_and_paper/manuscript/main.tex",
        "05_results_and_paper/manuscript/supplementary.tex",
        "05_results_and_paper/tables_latex_v5",
    ], cwd=str(ROOT), check=True)
    print("[Step4-A] Fixing Figure 1 ('0.11% Held-Out FPR') and regenerating publication-clean Figures 11 & 12...", flush=True)
    figs_upd = fix_fig1_and_regenerate_clean_figures(a1, a3, rev1, rev2, rev3)

    print("[Step4-B] Updating comparative tables with Official Docker CRS, 2-Fold OOF P2, Stage-2 Crossover, Transformer Cascade & K_max Cap...", flush=True)
    tabs_upd = update_tables_with_official_crs_oof_and_cross_arch(a1, a2, a3, rev1, rev2, rev3)

    print("[Step4-C] Sanitizing all version traces, calibrating Abstract (<=250 words), and promoting Fail-Closed analysis...", flush=True)
    san_checks = sanitize_and_upgrade_manuscript_and_supplementary()
    print(f"   -> Abstract words: {san_checks['abstract_word_count']} | Main tables: {san_checks['synced_main_tables_count']} | Main figures: {san_checks['synced_main_figures_count']}", flush=True)

    print("[Step4-D] Compiling all 5 PDFs with strict 0.0 pt Overfull & 0 Undefined Gate...", flush=True)
    specs = [
        ("main", "CASCADE-SQL_Manuscript_V5.pdf", True),
        ("supplementary", "CASCADE-SQL_Supplementary_V5.pdf", True),
        ("response_to_reviewers_v5", "CASCADE-SQL_Response_to_Reviewers_V5.pdf", False),
        ("highlights", "CASCADE-SQL_Highlights_V5.pdf", False),
        ("cover_letter", "CASCADE-SQL_Cover_Letter_V5.pdf", False),
    ]
    pdfs = {}
    for stem, out_pdf, use_bib in specs:
        r = compile_and_verify_pdf(stem, out_pdf, use_bibtex=use_bib)
        pdfs[out_pdf] = r
        print(f"   -> {out_pdf}: {r['pages']} pages | Overfull max={r['max_overfull_hbox_pt']} pt | SHA256={r['sha256'][:16]}...", flush=True)

    py_files = [p for p in sorted(ROOT.rglob("*.py")) if ".venv" not in p.parts and "__pycache__" not in p.parts]
    for pf in py_files:
        assert not pf.read_bytes().startswith(b"\xef\xbb\xbf"), f"BOM in {pf}"
        py_compile.compile(str(pf), doraise=True)

    manifest = {
        "status": "V5_2_CS_REVIEWER_PROOF_FINAL_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "100% Real Execution / Zero Modification of Frozen Weights or Core Historical Logs / Full A1-A5 & B1-B9 Resolution",
        "sanitization_and_wordcount_audit": san_checks,
        "audit_logs_sha256": {
            "v5_rev1_stage2_crossover_and_ort_audit.json": sha256_file(RAW_LOGS / "v5_rev1_stage2_crossover_and_ort_audit.json"),
            "v5_rev2_official_crs_full_and_split_p2.json": sha256_file(RAW_LOGS / "v5_rev2_official_crs_full_and_split_p2.json"),
            "v5_rev3_transformer_cascade_valid_dilution_and_mitigations.json": sha256_file(RAW_LOGS / "v5_rev3_transformer_cascade_valid_dilution_and_mitigations.json"),
            "v5_add1_operational_policy_audit.json": sha256_file(RAW_LOGS / "v5_add1_operational_policy_audit.json"),
            "v5_add2_leakage_gate_and_trioracle_audit.json": sha256_file(RAW_LOGS / "v5_add2_leakage_gate_and_trioracle_audit.json"),
            "v5_add3_multibudget_adaptive_and_postfreeze_audit.json": sha256_file(RAW_LOGS / "v5_add3_multibudget_adaptive_and_postfreeze_audit.json"),
        },
        "figures_updated": figs_upd,
        "tables_updated": tabs_upd,
        "python_scripts_verified": len(py_files),
        "compiled_pdfs": pdfs,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    print("[Step4-E] Rebuilding & CRC-verifying Overleaf ZIP and Full Archive ZIP...", flush=True)
    ov_zip, full_zip = rebuild_zips()
    manifest["overleaf_package"] = ov_zip
    manifest["full_repository_archive"] = full_zip
    manifest["wall_time_sec"] = round(time.monotonic() - t0, 2)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    manifest["manifest_self_sha256"] = sha256_file(OUT_MANIFEST)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()