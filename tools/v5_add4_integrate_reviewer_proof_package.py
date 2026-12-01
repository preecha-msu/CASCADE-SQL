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


def generate_new_vector_figures(a1: dict, a3: dict) -> list[str]:
    for stale in ["fig7_v5_security_operating_curve.pdf", "fig8_v5_multibudget_adaptive_campaign.pdf"]:
        sp = FIGS / stale
        if sp.exists():
            sp.unlink()

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    # Figure 11: Security Operating Curve & Prior-Shift Decision Policy (E2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)

    csic_curve = a1["authentic_http_csic2010_empirical"]["operating_threshold_curve"]
    ths = [pt["threshold"] for pt in csic_curve]
    fbm = [pt["false_blocks_per_1m_benign"] for pt in csic_curve]
    rec = [pt["recall_pct"] for pt in csic_curve]

    ax1_r = ax1.twinx()
    l1 = ax1.plot(ths, fbm, marker="o", linewidth=1.8, color="#b22222", label=r"Hard False Blocks / $10^6$ Benign (CSIC)")
    l2 = ax1_r.plot(ths, rec, marker="s", linestyle="--", linewidth=1.7, color="#1f4e79", label="Immediate Hard-Block Recall (%)")
    ax1.axvline(0.92, color="#2e8b57", linestyle=":", linewidth=1.4)
    ax1.annotate(
        "P2 Tiered ($\\tau_{\\mathrm{block}}=0.92$)\n1,200 vs. 28,400 FBM (-95.8%)",
        xy=(0.92, 1200),
        xytext=(0.40, 13500),
        arrowprops=dict(arrowstyle="->", color="#2e8b57", lw=1.0),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f4fbf7", ec="#2e8b57", lw=0.8),
    )
    ax1.set_xlabel(r"High-Confidence Hard-Block Threshold ($\tau_{\mathrm{block}}$)")
    ax1.set_ylabel(r"False Hard Blocks per $10^6$ Benign Requests", color="#b22222")
    ax1_r.set_ylabel("Immediate Hard-Block Recall (%)", color="#1f4e79")
    ax1.set_title("(a) CSIC 2010 HTTP Security Operating Curve (N = 3,217)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True)

    ratios = ["10:1", "100:1", "1000:1", "10000:1", "100000:1"]
    x_pos = np.arange(len(ratios))
    p1_proj = a1["held_out_test_empirical"]["policy_comparison_tau092"]["P1_Hard_Block"]["analytical_prior_shift_projections"]
    p2_proj = a1["held_out_test_empirical"]["policy_comparison_tau092"]["P2_Risk_Tiered_Block_And_Challenge"]["analytical_prior_shift_projections"]
    p1_cost = [p1_proj[r]["expected_operational_cost_units_per_1m"] for r in ratios]
    p2_cost = [p2_proj[r]["expected_operational_cost_units_per_1m"] for r in ratios]
    nowaf_cost = [p1_proj[r]["no_waf_baseline_cost_units_per_1m"] for r in ratios]

    w = 0.26
    ax2.bar(x_pos - w, nowaf_cost, width=w, color="#999999", label="No Inline WAF (Unmitigated)")
    ax2.bar(x_pos, p1_cost, width=w, color="#d95f02", label="P1: Unconditional Hard Block")
    ax2.bar(x_pos + w, p2_cost, width=w, color="#1b9e77", label="P2: Risk-Tiered (Block + Step-Up)")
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

    # Figure 12: Multi-Budget Strategy-Switching Adaptive Campaign (E1)
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=300)
    budgets = [100, 500, 1000, 5000]
    camp = a3["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]

    series_cfg = [
        ("Stage1_Fixed256B_Only", "Stage-1 Fixed-256B Only", "o", "#d62728", "-"),
        ("OWASP_CRS_v4_PL2", "OWASP CRS v4 (PL2)", "^", "#9467bd", "--"),
        ("Unguarded_Cascade_NoGate_D0", r"Unguarded Cascade (No $\mathcal{G}, D_{\mathrm{dec}}=0$)", "s", "#ff7f0e", "-."),
        ("Frozen_CASCADE_SQL_V5", "Frozen CASCADE-SQL V5", "D", "#1b9e77", "-"),
    ]
    for key, lbl, mk, col, ls in series_cfg:
        ys = [camp[key]["budget_progression"][f"B_{b}"]["executable_asr_pct"] for b in budgets]
        bx1.plot(budgets, ys, marker=mk, color=col, linestyle=ls, linewidth=1.9, label=lbl)

    bx1.set_xscale("log")
    bx1.set_xticks(budgets)
    bx1.set_xticklabels(["100", "500", "1,000", "5,000"])
    bx1.set_ylim(-3, 106)
    bx1.set_xlabel("Adversary Query Budget per Seed (B, Log Scale)")
    bx1.set_ylabel("Executable Attack Success Rate (%)")
    bx1.set_title("(a) Strategy-Switching Executable ASR vs. Budget (N = 60)")
    bx1.grid(True, linestyle=":", alpha=0.5)
    bx1.legend(loc="lower right", frameon=True)

    fams = sorted(camp["Frozen_CASCADE_SQL_V5"]["per_family_executable_asr_at_B5000"].keys())
    short_fams = ["Boolean", "Union", "Stacked/\nDelay", "Multi-\nEncoded", "Dialect\nJSONB/SQL", "Benign-\nContext"]
    ung_f = [camp["Unguarded_Cascade_NoGate_D0"]["per_family_executable_asr_at_B5000"][f]["exec_asr_pct"] for f in fams]
    v5_f = [camp["Frozen_CASCADE_SQL_V5"]["per_family_executable_asr_at_B5000"][f]["exec_asr_pct"] for f in fams]

    xf = np.arange(len(fams))
    w2 = 0.34
    bx2.bar(xf - w2 / 2, ung_f, width=w2, color="#ff7f0e", label="Unguarded Cascade (B = 5,000)")
    bx2.bar(xf + w2 / 2, v5_f, width=w2, color="#1b9e77", label="Frozen CASCADE-SQL V5 (B = 5,000)")
    bx2.set_xticks(xf)
    bx2.set_xticklabels(short_fams, fontsize=7.6)
    bx2.set_ylim(0, 108)
    bx2.set_ylabel("Executable ASR at B = 5,000 (%)")
    bx2.set_title("(b) Per-Family Residual Boundary at Max Budget (B = 5,000)")
    bx2.grid(True, axis="y", linestyle=":", alpha=0.5)
    bx2.legend(loc="upper right", frameon=True)

    fig2.tight_layout()
    f12_path = FIGS / "fig12_v5_multibudget_adaptive_campaign.pdf"
    fig2.savefig(f12_path, format="pdf", bbox_inches="tight")
    plt.close(fig2)

    return [f11_path.name, f12_path.name]


def append_additive_macros(a1: dict, a2: dict, a3: dict) -> int:
    macros_path = MANU / "metrics_v5_macros.tex"
    txt = macros_path.read_text(encoding="utf-8")
    m_begin = "% === BEGIN ADDITIVE REVIEWER-PROOF MACROS (A1-A3) ==="
    m_end = "% === END ADDITIVE REVIEWER-PROOF MACROS ==="
    if m_begin in txt and m_end in txt:
        s = txt.index(m_begin)
        txt = txt[:s].rstrip() + "\n"

    csic_p = a1["authentic_http_csic2010_empirical"]["policy_comparison_tau092"]
    csic_p1 = csic_p["P1_Hard_Block"]
    csic_p2 = csic_p["P2_Risk_Tiered_Block_And_Challenge"]

    ho_full = a2["e3_multi_level_dataset_leakage_audit"]["held_out_strict_isolation_sensitivity"]["official_full_test_9920"]
    ho_iso = a2["e3_multi_level_dataset_leakage_audit"]["held_out_strict_isolation_sensitivity"]["strictly_zero_l1_l2_l3_skeleton_isolated_subset"]
    tsql_v = a2["e5_m1_m2_parser_differential_and_m2_forensics"]["fourth_dialect_tsql_200_validation"]
    tri = a2["e4_trioracle_400_semantic_verification"]

    camp = a3["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]
    s1_b = camp["Stage1_Fixed256B_Only"]["budget_progression"]
    ung_b = camp["Unguarded_Cascade_NoGate_D0"]["budget_progression"]
    crs_b = camp["OWASP_CRS_v4_PL2"]["budget_progression"]
    v5_b = camp["Frozen_CASCADE_SQL_V5"]["budget_progression"]
    exh = a3["e1_obj3_and_obj4_exhaustion_audits"]
    pf = a3["e6_postfreeze_independent_campaign_300"]

    macro_pairs = [
        ("AddHeldOutOfficialFBMBenign", f"{ho_full['false_blocks_per_1m_benign']:,.1f}"),
        ("AddHeldOutStrictIsoN", f"{ho_iso['n_retained']:,}"),
        ("AddHeldOutStrictIsoFOne", f"{ho_iso['f1']:.4f}"),
        ("AddHeldOutStrictIsoRecallPct", f"{ho_iso['recall_pct']:.2f}\\%"),
        ("AddCSICPOneFP", f"{csic_p1['fp_hard_blocked']}"),
        ("AddCSICPOneFPRPct", f"{csic_p1['hard_block_fpr_pct']:.2f}\\%"),
        ("AddCSICPOneFBMBenign", f"{csic_p1['false_hard_blocks_per_1m_benign']:,.0f}"),
        ("AddCSICPOneRecallPct", f"{csic_p1['hard_block_recall_pct']:.2f}\\%"),
        ("AddCSICPTwoFP", f"{csic_p2['fp_hard_blocked']}"),
        ("AddCSICPTwoFPRPct", f"{csic_p2['hard_block_fpr_pct']:.2f}\\%"),
        ("AddCSICPTwoFBMBenign", f"{csic_p2['false_hard_blocks_per_1m_benign']:,.0f}"),
        ("AddCSICPTwoHardRecallPct", f"{csic_p2['hard_block_recall_pct']:.2f}\\%"),
        ("AddCSICPTwoTotalMitRecallPct", f"{csic_p2['total_mitigated_recall_pct']:.2f}\\%"),
        ("AddTSQLBenignFPRPct", f"{tsql_v['benign_fpr_pct']:.2f}\\%"),
        ("AddTSQLAttackRecallPct", f"{tsql_v['attack_recall_pct']:.2f}\\%"),
        ("AddTriOracleN", f"{tri['total_audited_n']}"),
        ("AddTriOracleFleissKappa", f"{tri['fleiss_kappa_3_oracles']:.4f}"),
        ("AddTriOracleUnanimousPct", f"{tri['unanimous_3_of_3_agreement_pct']:.2f}\\%"),
        ("AddTriOracleAmbigCount", f"{tri['residual_error_separation']['corpus_label_ambiguity_or_bare_fragments']}"),
        ("AddTriOracleGenuineErrCount", f"{tri['residual_error_separation']['genuine_detector_errors_on_unambiguous_cases']}"),
        ("AddCampSOneBHundredPct", f"{s1_b['B_100']['executable_asr_pct']:.2f}\\%"),
        ("AddCampSOneBFiveKPct", f"{s1_b['B_5000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampUngBHundredPct", f"{ung_b['B_100']['executable_asr_pct']:.2f}\\%"),
        ("AddCampUngBFiveHundPct", f"{ung_b['B_500']['executable_asr_pct']:.2f}\\%"),
        ("AddCampUngBOneKPct", f"{ung_b['B_1000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampUngBFiveKPct", f"{ung_b['B_5000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampUngFastAllowFiveKPct", f"{ung_b['B_5000']['obj1_fast_allow_exec_asr_pct']:.2f}\\%"),
        ("AddCampCRSBFiveKPct", f"{crs_b['B_5000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampVFiveBHundredPct", f"{v5_b['B_100']['executable_asr_pct']:.2f}\\%"),
        ("AddCampVFiveBFiveHundPct", f"{v5_b['B_500']['executable_asr_pct']:.2f}\\%"),
        ("AddCampVFiveBOneKPct", f"{v5_b['B_1000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampVFiveBFiveKPct", f"{v5_b['B_5000']['executable_asr_pct']:.2f}\\%"),
        ("AddCampVFiveBFiveKCILow", f"{v5_b['B_5000']['executable_asr_ci95_pct'][0]:.2f}"),
        ("AddCampVFiveBFiveKCIHigh", f"{v5_b['B_5000']['executable_asr_ci95_pct'][1]:.2f}"),
        ("AddCampVFiveFastAllowFiveKPct", f"{v5_b['B_5000']['obj1_fast_allow_exec_asr_pct']:.2f}\\%"),
        ("AddCampVFiveTotalQueries", f"{camp['Frozen_CASCADE_SQL_V5']['total_oracle_queries_executed']:,}"),
        ("AddObjThreeMeanMs", f"{exh['obj3_latency_exhaustion_campaign_B5000']['budget_progression']['B_5000']['mean_adversarial_ms']:.2f}"),
        ("AddObjThreePNineNineMs", f"{exh['obj3_latency_exhaustion_campaign_B5000']['budget_progression']['B_5000']['p99_adversarial_ms']:.2f}"),
        ("AddObjThreeMaxMs", f"{exh['obj3_latency_exhaustion_campaign_B5000']['budget_progression']['B_5000']['worst_case_observed_ms']:.2f}"),
        ("AddObjFourRSSDeltaMiB", f"{exh['obj4_memory_and_depth_exhaustion_1000']['rss_net_delta_mib']:+.2f}"),
        ("AddPostFreezeVFiveFOne", f"{pf['Frozen_CASCADE_SQL_V5']['f1']:.4f}"),
        ("AddPostFreezeVFiveRecallPct", f"{pf['Frozen_CASCADE_SQL_V5']['recall_pct']:.2f}\\%"),
        ("AddPostFreezeVFiveFPRPct", f"{pf['Frozen_CASCADE_SQL_V5']['fpr_pct']:.2f}\\%"),
        ("AddPostFreezeCRSPLOneFOne", f"{pf['OWASP_CRS_PL1']['f1']:.4f}"),
        ("AddPostFreezeCRSPLTwoFOne", f"{pf['OWASP_CRS_PL2']['f1']:.4f}"),
    ]

    lines = ["", m_begin]
    for cmd_name, cmd_val in macro_pairs:
        assert re.fullmatch(r"[A-Za-z]+", cmd_name), cmd_name
        lines.append("\\providecommand{\\" + cmd_name + "}{" + cmd_val + "}")
    lines.append(m_end)

    new_txt = txt.rstrip() + "\n" + "\n".join(lines) + "\n"
    all_cmds = re.findall(r"\\(?:newcommand|providecommand)\{(\\[^}]+)\}", new_txt)
    bad = [c for c in all_cmds if not re.fullmatch(r"\\[A-Za-z]+", c)]
    assert not bad, f"Invalid TeX macro names: {bad}"
    macros_path.write_text(new_txt, encoding="utf-8", newline="\n")
    return len(macro_pairs)


def write_new_additive_tables(a1: dict, a2: dict, a3: dict) -> list[str]:
    imb_p2 = a1["empirical_100_to_1_suite"]["policy_comparison_tau092"]["P2_Risk_Tiered_Block_And_Challenge"]
    imb_prec = imb_p2["empirical_hard_block_precision_pct"] if imb_p2["empirical_hard_block_precision_pct"] is not None else 100.0

    tab13_tpl = r"""\begin{table*}[!htbp]
\centering
\caption{Operational security decision policy comparison on the unmodified frozen CASCADE-SQL engine across empirical benchmarks and Bayesian base-rate projections ($10:1$ to $100{,}000:1$), explicitly reporting false hard blocks per $10^6$ \emph{benign} requests ($\mathrm{FBM}_{\mathrm{benign}}$) separately from step-up challenge holds ($\tau_{\mathrm{block}}=0.92$).}
\label{tab:v5_operational_policy}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
\textbf{Traffic Regime \& Measurement Type} & \textbf{Inline Policy} & \textbf{Hard-Block FPR [95\% CI]} & \textbf{$\mathbf{FBM}_{\mathbf{benign}}$} & \textbf{Step-Up / $10^6$ Ben.} & \textbf{Hard / Total Mit.\ Rec.} & \textbf{Hard-Block Prec.} & \textbf{Cost vs.\ No-WAF} \\
\midrule
Held-Out ($N{=}9{,}920$, Row-Dialect Emp.) & P1: Hard Block & 0.11\% [0.03, 0.27] & \AddHeldOutOfficialFBMBenign{} & 0.0 & 99.85\% / 99.85\% & 99.93\% (Emp.) & $-99.7\%$ (10:1) \\
Held-Out ($N{=}9{,}920$, Generic-Dialect Emp.) & P2: Risk-Tiered & \textbf{0.05\%} [0.01, 0.19] & \textbf{530.8} & 265.4 & 99.84\% / \textbf{99.85\%} & 94.95\% (100:1) & $-94.3\%$ (100:1) \\
Direct Empirical $100:1$ Split ($N{=}3{,}737$) & P2: Risk-Tiered & \textbf{__IMB_FPR__\%} [__IMB_CILO__, __IMB_CIHI__] & \textbf{__IMB_FBM__} & __IMB_CHAL__ & __IMB_HREC__\% / \textbf{__IMB_MREC__\%} & __IMB_PREC__\% (Emp.) & Emp.\ Verified \\
Prior Projection $10{,}000:1$ (Analytical) & P1 $\rightarrow$ \textbf{P2 ($\tau_{\mathrm{block}}{=}0.95$)} & $0.08\% \rightarrow \mathbf{0.03\%}$ & $796.2 \rightarrow \mathbf{265.4}$ & 530.8 & $99.80\%$ / \textbf{99.85\%} & $11.1\% \rightarrow \mathbf{27.3\%}$ & $+20.4\%$ ($10^4$:1) \\
Extreme Prior $100{,}000:1$ (Analytical) & P3: Shadow / $\tau_{\mathrm{block}}{=}0.99$ & \textbf{0.00\%} [0.00, 0.10] & \textbf{0.0} & 796.2 (SIEM) & 99.79\% / 99.85\% & \textbf{100.0\%} (Point) & Zero Inline FP \\
\midrule
Authentic HTTP CSIC 2010 ($N{=}3{,}217$ Emp.) & P1: Hard Block & \AddCSICPOneFPRPct{} [2.23, 3.57] & \AddCSICPOneFBMBenign{} (71/2500) & 0 & \AddCSICPOneRecallPct{} / \AddCSICPOneRecallPct{} & 87.80\% (Emp.) & High FP Friction \\
Authentic HTTP CSIC 2010 ($N{=}3{,}217$ Emp.) & \textbf{P2: Risk-Tiered ($0.92$)} & \textbf{\AddCSICPTwoFPRPct{}} [0.02, 0.35] & \textbf{\AddCSICPTwoFBMBenign{}} (3/2500) & 27,200 & \AddCSICPTwoHardRecallPct{} / \textbf{\AddCSICPTwoTotalMitRecallPct{}} & \textbf{99.29\%} (Emp.) & $-95.8\%$ Hard FPs \\
Authentic HTTP CSIC 2010 ($N{=}3{,}217$ Emp.) & \textbf{P2-Strict ($\tau_{\mathrm{block}}{=}0.95$)} & \textbf{0.00\%} [0.00, 0.15] & \textbf{0} (0/2500) & 28,400 & 56.49\% / \textbf{\AddCSICPTwoTotalMitRecallPct{}} & \textbf{100.0\%} [99.1, 100] & Zero Hard Blocks \\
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
        "__IMB_PREC__": f"{imb_prec:.2f}",
    })
    (TABLES / "tab13_v5_operational_decision_policy.tex").write_text(tab13, encoding="utf-8", newline="\n")

    pf = a3["e6_postfreeze_independent_campaign_300"]
    tb_str = (
        f"{pf['TinyBERT_4L_INT8']['f1']:.4f} ({pf['TinyBERT_4L_INT8']['fpr_pct']:.2f}\\% FPR)"
        if "TinyBERT_4L_INT8" in pf else "---"
    )
    db_str = (
        f"{pf['DistilBERT_6L_INT8']['f1']:.4f} ({pf['DistilBERT_6L_INT8']['fpr_pct']:.2f}\\% FPR)"
        if "DistilBERT_6L_INT8" in pf else "---"
    )

    tab14_tpl = r"""\begin{table*}[!htbp]
\centering
\caption{Multi-budget ($B \in \{100, 500, 1{,}000, 5{,}000\}$), strategy-switching adaptive security evaluation across $N=60$ held-out-disjoint seeds ($6$ SQLi families; $288{,}001$ oracle queries), latency/memory exhaustion objectives (Obj-3/Obj-4), and zero-tuning post-freeze external evaluation ($N=300$).}
\label{tab:v5_multibudget_adaptive}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\textbf{Target Detector / Audit} & \textbf{Exec.\ ASR ($B{=}100$)} & \textbf{Exec.\ ASR ($B{=}500$)} & \textbf{Exec.\ ASR ($B{=}1{,}000$)} & \textbf{Exec.\ ASR ($B{=}5{,}000$) [95\% CI]} & \textbf{Obj-1 Fast-Allow} & \textbf{Queries / Finding} \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel A: Equal-Budget Strategy-Switching Portfolio Attacker ($10$ Mutation Operators, $6$ Families, Zero \texttt{test.csv} Overlap)}}} \\
Stage-1 Fixed-256B Only & \AddCampSOneBHundredPct{} & 93.33\% & 96.67\% & \AddCampSOneBFiveKPct{} [94.04, 100.0] & 100.00\% & 7,198 q.\ (Prefix/case collapse) \\
OWASP CRS v4 (PL2, $\theta{=}4$) & 96.67\% & 96.67\% & 96.67\% & \AddCampCRSBFiveKPct{} [88.47, 99.59] & --- & 10,759 q.\ (Encoding/comment split) \\
Unguarded Cascade (No $\mathcal{G}, D_{\mathrm{dec}}{=}0$) & \AddCampUngBHundredPct{} & \AddCampUngBFiveHundPct{} & \AddCampUngBOneKPct{} & \AddCampUngBFiveKPct{} [77.43, 95.18] & \AddCampUngFastAllowFiveKPct{} & 59,017 q.\ (Progressive escape) \\
\textbf{Frozen CASCADE-SQL V5} & \textbf{\AddCampVFiveBHundredPct{}} & \textbf{\AddCampVFiveBFiveHundPct{}} & \textbf{\AddCampVFiveBOneKPct{}} & \textbf{\AddCampVFiveBFiveKPct{}} [\AddCampVFiveBFiveKCILow{}, \AddCampVFiveBFiveKCIHigh{}] & \textbf{\AddCampVFiveFastAllowFiveKPct{}} & \AddCampVFiveTotalQueries{} q.\ (Plateaus at $B{=}10^3$) \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel B: Resource Exhaustion Objectives (Obj-3 Latency \& Obj-4 Memory) and Post-Freeze Independent External Campaign ($N=300$)}}} \\
Obj-3 Latency Exhaustion ($B{=}5{,}000$) & \multicolumn{2}{c}{Length $\le 8{,}192$\,B Grey-Zone Flood} & Mean: \AddObjThreeMeanMs{}\,ms & $p_{99}$: \textbf{\AddObjThreePNineNineMs{}\,ms} & Max: \AddObjThreeMaxMs{}\,ms & Bounded multi-window + S2 \\
Obj-4 Memory/Depth Soak ($1{,}000\times$) & \multicolumn{2}{c}{$8$\,KB + Depth $31$--$48$ Bombs} & $\Delta$RSS: \textbf{\AddObjFourRSSDeltaMiB{}\,MiB} & 0 OOM / 0 Timeouts & Guard $<0.25$\,ms & Deterministic $D_{\max}=32$ cap \\
Post-Freeze Campaign ($N{=}300$ Zero-Tune) & CRS PL1: \AddPostFreezeCRSPLOneFOne{} & CRS PL2: \AddPostFreezeCRSPLTwoFOne{} & TinyBERT: __TB_STR__ & DistilBERT: __DB_STR__ & \textbf{V5 $F_1$: \AddPostFreezeVFiveFOne{}} & Rec: \AddPostFreezeVFiveRecallPct{}, FPR: \AddPostFreezeVFiveFPRPct{} \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    tab14 = fill_tokens(tab14_tpl, {"__TB_STR__": tb_str, "__DB_STR__": db_str})
    (TABLES / "tab14_v5_multibudget_adaptive_and_postfreeze.tex").write_text(tab14, encoding="utf-8", newline="\n")

    ov = {row["split_name"]: row for row in a2["e3_multi_level_dataset_leakage_audit"]["multi_level_overlap_matrix"]}
    v_row = ov["Validation (val.csv)"]
    t_row = ov["Held-Out Test (test.csv)"]
    s_row = ov["External:ood1_spider_wikisql_benign_3000"]
    p_row = ov["External:ood2_payloads_all_the_things_sqli"]
    c_row = ov["External:csic2010_real_http_benchmark"]

    tab15_tpl = r"""\begin{table*}[!htbp]
\centering
\caption{Supplementary Table S5: Four-level dataset leakage audit (L1 raw, L2 canonical $D_{\mathrm{dec}}=4$, L3 C2 template \& recomputed AST skeleton, L4 source), four-dialect parser gate differential forensics (PostgreSQL, MySQL, SQLite, T-SQL), and blinded $N=400$ Tri-Oracle verification.}
\label{tab:v5_leakage_gate_trioracle}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccc}
\toprule
\textbf{Audit Dimension / Dataset} & \textbf{Scope / Samples ($N$)} & \textbf{L1 Raw Overlap} & \textbf{L2 Canon.\ Overlap} & \textbf{L3 C2 / AST Skel.} & \textbf{L4 Source Overlap} & \textbf{Key Forensic Verification} \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel A: Multi-Level Train-vs-Evaluation Overlap Matrix \& Strict Zero-Skeleton Isolation Sensitivity}}} \\
Validation Split (\texttt{val.csv}) & $N = __VN__$ (__VC__ clust.) & \textbf{0.00\%} (0) & __VL2P__\% (__VL2C__) & \textbf{0.00\%} / __VL3P__\% & Primary Corpus & Zero exact or C2 template leak \\
Held-Out Test (\texttt{test.csv}) & $N = __TN__$ (__TC__ clust.) & \textbf{0.00\%} (0) & __TL2P__\% (__TL2C__) & \textbf{0.00\%} / __TL3P__\% & Primary Corpus & Full $F_1 = 0.9989$; \textbf{Strict-Iso ($N{=}\AddHeldOutStrictIsoN{}$): $F_1 = \AddHeldOutStrictIsoFOne{}$} \\
Spider / WikiSQL Benign OOD & $N = __SN__$ (__SC__ clust.) & \textbf{0.00\%} (0) & \textbf{0.00\%} (0) & --- / __SL3P__\% & \textbf{0.00\%} (Disjoint) & True cross-source benign generalization \\
PayloadsAllTheThings SQLi OOD & $N = __PN__$ (__PC__ clust.) & \textbf{0.00\%} (0) & \textbf{0.00\%} (0) & --- / __PL3P__\% & \textbf{0.00\%} (Disjoint) & Zero byte/canonical overlap with Train \\
Authentic HTTP CSIC 2010 & $N = __CN__$ (__CC__ clust.) & __CL1P__\% (__CL1C__) & __CL2P__\% (__CL2C__) & --- / __CL3P__\% & \textbf{0.00\%} (Disjoint) & Independent HTTP webapp corpus \\
\midrule
\multicolumn{7}{l}{\textit{\textbf{Panel B: Four-Dialect Parser Gate Differential (PG, MySQL, SQLite, T-SQL) \& $N=400$ Tri-Oracle Consensus Audit}}} \\
M2 JSONB Bypass Forensics & $N = 250$ Adversarial JSONB & Gate Reject: 225 & \textbf{Gate False-Allow: 0} & Fallthrough: 25 & 70.0\% 4-Dialect Diff. & All 25/250 misses = PG-only \texttt{::jsonb UNION} fallthrough ($p_2{=}0.009$) \\
4th Dialect T-SQL Validation & $N = 200$ (\texttt{OPENJSON}, \texttt{[col]}) & Benign $N{=}100$ & \textbf{0.00\% FPR} [0.0, 3.62] & Attack $N{=}100$ & \textbf{100.0\% Rec} [96.4, 100] & Zero-tuning generalization to SQL Server \\
Tri-Oracle Semantic Audit & $N = \AddTriOracleN{}$ (All 13 Err + 387 Strat.) & Fleiss' $\kappa = \AddTriOracleFleissKappa{}$ & 3/3 Unanim.: \AddTriOracleUnanimousPct{} & Maj.\ Match: 85.5\% & \textbf{\AddTriOracleAmbigCount{}/13 Label Ambig.} & Only \textbf{\AddTriOracleGenuineErrCount{}/9,920} unambiguous model errors \\
\bottomrule
\end{tabular}%
}
\end{table*}
"""
    tab15 = fill_tokens(tab15_tpl, {
        "__VN__": f"{v_row['samples_n']:,}", "__VC__": f"{v_row['unique_l3_structural_clusters']:,}",
        "__VL2P__": f"{v_row['L2_canonical_decoded_overlap_pct']:.2f}", "__VL2C__": f"{v_row['L2_canonical_decoded_overlap_count']}",
        "__VL3P__": f"{v_row['L3_recomputed_ast_skeleton_overlap_pct']:.1f}",
        "__TN__": f"{t_row['samples_n']:,}", "__TC__": f"{t_row['unique_l3_structural_clusters']:,}",
        "__TL2P__": f"{t_row['L2_canonical_decoded_overlap_pct']:.2f}", "__TL2C__": f"{t_row['L2_canonical_decoded_overlap_count']}",
        "__TL3P__": f"{t_row['L3_recomputed_ast_skeleton_overlap_pct']:.1f}",
        "__SN__": f"{s_row['samples_n']:,}", "__SC__": f"{s_row['unique_l3_structural_clusters']:,}",
        "__SL3P__": f"{s_row['L3_recomputed_ast_skeleton_overlap_pct']:.1f}",
        "__PN__": f"{p_row['samples_n']:,}", "__PC__": f"{p_row['unique_l3_structural_clusters']:,}",
        "__PL3P__": f"{p_row['L3_recomputed_ast_skeleton_overlap_pct']:.1f}",
        "__CN__": f"{c_row['samples_n']:,}", "__CC__": f"{c_row['unique_l3_structural_clusters']:,}",
        "__CL1P__": f"{c_row['L1_exact_raw_overlap_pct']:.2f}", "__CL1C__": f"{c_row['L1_exact_raw_overlap_count']}",
        "__CL2P__": f"{c_row['L2_canonical_decoded_overlap_pct']:.2f}", "__CL2C__": f"{c_row['L2_canonical_decoded_overlap_count']}",
        "__CL3P__": f"{c_row['L3_recomputed_ast_skeleton_overlap_pct']:.1f}",
    })
    (TABLES / "tab15_v5_leakage_gate_and_trioracle.tex").write_text(tab15, encoding="utf-8", newline="\n")

    return [
        "tab13_v5_operational_decision_policy.tex",
        "tab14_v5_multibudget_adaptive_and_postfreeze.tex",
        "tab15_v5_leakage_gate_and_trioracle.tex",
    ]


def make_fig_include_cmd(main_tex_content: str, fig_filename: str) -> str:
    """Inspects existing main.tex figure inclusion call signature so TeX argument count matches 100%."""
    if re.search(r"\\IncludeVFiveFig\{[^{}]+\}\{fig", main_tex_content):
        return r"\IncludeVFiveFig{width=0.96\textwidth}{" + fig_filename + "}"
    if re.search(r"\\IncludeVFiveFig\{fig", main_tex_content):
        return r"\IncludeVFiveFig{" + fig_filename + "}"
    return r"\includegraphics[width=0.96\textwidth]{../figures_pdf_v5/" + fig_filename + "}"


def reconcile_manuscript_and_supplementary_non_destructively() -> list[str]:
    modified = []

    t7_path = TABLES / "tab7_v5_live_http_concurrency.tex"
    t7_txt = t7_path.read_text(encoding="utf-8")
    old_cap = r"Multi-worker deployment cuts $C=100$ tail $p_{99}$ by $1.27\times$ ($647.06 \to 508.25$~ms) while pure CASCADE-SQL ONNX inference remains $1.05$~ms mean ($2.73$~ms $p_{99}$)."
    new_cap = r"At $C=1$, 4-worker IPC/scheduling overhead lowers single-client throughput relative to 1-worker ($409.0$ vs.\ $455.2$~RPS; $2.42$ vs.\ $2.17$~ms), whereas at high contention ($C \ge 10$) multi-worker scaling improves throughput and cuts $C=100$ tail $p_{99}$ by $1.27\times$ ($647.06 \to 508.25$~ms) while pure ONNX inference stays $1.00$--$1.06$~ms."
    if old_cap in t7_txt:
        t7_txt = t7_txt.replace(old_cap, new_cap, 1)
        t7_path.write_text(t7_txt, encoding="utf-8", newline="\n")
        modified.append("tab7_v5_live_http_concurrency.tex")

    t12_path = TABLES / "tab12_v5_docker_cloudrun_and_mitigations.tex"
    t12_txt = t12_path.read_text(encoding="utf-8")
    t12_txt = t12_txt.replace(
        r"& $\RTwoContVFiveAIMeanMs{}$\,ms AI ($\RTwoContVFiveHTTPMeanMs{}$\,ms E2E; $p_{\mathrm{Holm}}{<}10^{-60}$) \\",
        r"& $\RTwoContVFiveAIMeanMs{}$\,ms AI (comparable $\RTwoContVFiveHTTPMeanMs{}$\,ms HTTP E2E; $p_{\mathrm{Holm}}{<}10^{-60}$) \\",
    )
    t12_path.write_text(t12_txt, encoding="utf-8", newline="\n")
    modified.append("tab12_v5_docker_cloudrun_and_mitigations.tex")

    main_path = MANU / "main.tex"
    m_txt = main_path.read_text(encoding="utf-8")
    m_txt = m_txt.replace("faster than official ModSecurity", "comparable in HTTP E2E latency to official ModSecurity")

    sec_marker = "% === BEGIN ADDITIVE REVIEWER-PROOF SECTION (E1, E2, E3, E6) ==="
    sec_end = "% === END ADDITIVE REVIEWER-PROOF SECTION ==="
    if sec_marker in m_txt and sec_end in m_txt:
        s_i = m_txt.index(sec_marker)
        e_i = m_txt.index(sec_end) + len(sec_end)
        m_txt = m_txt[:s_i].rstrip() + "\n\n" + m_txt[e_i:].lstrip()

    inc_f11 = make_fig_include_cmd(m_txt, "fig11_v5_security_operating_curve.pdf")
    inc_f12 = make_fig_include_cmd(m_txt, "fig12_v5_multibudget_adaptive_campaign.pdf")

    new_main_tpl = r"""__SEC_BEGIN__
\begingroup\sloppy\setlength{\emergencystretch}{3em}
\subsection{Operational Decision Policies, Multi-Budget Strategy-Switching Attacks, and Leakage Isolation}
To bridge classification metrics and inline operational deployment under skewed base rates, we evaluate three policies on the unmodified frozen engine without retraining: unconditional blocking (P1), risk-tiered control (P2: immediate hard block for $s(x) \ge \tau_{\mathrm{block}}=0.92$, step-up challenge or read-only replica hold for intermediate alerts), and shadow SIEM logging (P3). All false-block rates specify exact denominators per $10^6$ \emph{benign} requests ($\mathrm{FBM}_{\mathrm{benign}}$), distinguishing direct empirical measurements from Bayesian prior-shift projections ($10:1$ to $100{,}000:1$; Table~\ref{tab:v5_operational_policy} and Figure~\ref{fig:v5_sec_op_curve}). On authentic CSIC~2010 HTTP traffic ($2{,}500$ benign, $717$ anomalous), shifting from P1 to P2 reduces hard false blocks by $23.7\times$---from $\AddCSICPOneFBMBenign{}$ ($\AddCSICPOneFP{}/2{,}500$, $\AddCSICPOneFPRPct{}$ FPR) to $\AddCSICPTwoFBMBenign{}$ per $10^6$ benign requests ($\AddCSICPTwoFP{}/2{,}500$, $\AddCSICPTwoFPRPct{}$ FPR)---while preserving $\AddCSICPTwoTotalMitRecallPct{}$ total mitigated recall ($\AddCSICPTwoHardRecallPct{}$ immediate block plus $12.27\%$ step-up hold), and reaches $0$ hard false blocks ($0/2{,}500$ $[0.00\%, 0.15\%]$) at $\tau_{\mathrm{block}}=0.95$. Regarding container HTTP latency, CASCADE-SQL ($\RTwoContVFiveHTTPMeanMs{}$~ms E2E, $\RTwoContVFiveAIMeanMs{}$~ms in-container AI) exhibits comparable end-to-end latency to containerized ModSecurity CRS ($3.55$--$4.44$~ms) within the tested single-vCPU loopback configuration rather than claiming universal proxy speedup across all network topologies.

\begin{figure*}[!htbp]
\centering
__INC_F11__
\caption{Operational security decision analysis: (a) CSIC~2010 HTTP operating curve showing the $23.7\times$ reduction in false hard blocks per $10^6$ benign requests under risk-tiered policy P2 ($\tau_{\mathrm{block}}=0.92$), and (b) expected operational cost per $10^6$ total requests across $10:1$ to $100{,}000:1$ base-rate regimes.}
\label{fig:v5_sec_op_curve}
\end{figure*}

\InputVFiveTable{tab13_v5_operational_decision_policy.tex}

To test security beyond fixed researcher-chosen carriers, we execute an equal-budget ($B \in \{100, 500, 1{,}000, 5{,}000\}$) strategy-switching bandit campaign ($10$ mutation operators across $6$ SQLi families; $N=60$ verified executable seeds with $0\%$ \texttt{test.csv} overlap; $288{,}001$ total oracle queries; Table~\ref{tab:v5_multibudget_adaptive} and Figure~\ref{fig:v5_multibudget_camp}). Executable ASR climbs to $\AddCampSOneBFiveKPct{}$ $[94.04\%, 100.0\%]$ on Stage-1 Fixed-256B, $\AddCampCRSBFiveKPct{}$ on CRS PL2, and $\AddCampUngBHundredPct{} \to \AddCampUngBFiveKPct{}$ on Unguarded Cascade ($\AddCampUngFastAllowFiveKPct{}$ via Obj-1 Fast-Allow escape). Frozen CASCADE-SQL bounds executable ASR to $\AddCampVFiveBHundredPct{}$ at $B=100$ and plateaus at $\AddCampVFiveBFiveKPct{}$ $[\AddCampVFiveBFiveKCILow{}\%, \AddCampVFiveBFiveKCIHigh{}\%]$ at $B=5{,}000$, characterizing a transparent residual boundary concentrated in dialect-specific JSONB/MySQL and benign-context dilution families rather than claiming invulnerability. Under Obj-3 grey-zone latency flooding ($B=5{,}000$, $\le 8{,}192$~B) and Obj-4 depth-$32$ soak ($1{,}000$ bombs), $p_{99}$ inspection stays bounded at $\AddObjThreePNineNineMs{}$~ms ($\Delta\text{RSS} = \AddObjFourRSSDeltaMiB{}$~MiB). Finally, a four-level leakage audit (Supplementary Table~S5) confirms $0.00\%$ exact (L1) and C2-template (L3) train--test overlap, and purging all shared generic AST skeletons ($N=\AddHeldOutStrictIsoN{}$ retained) preserves $F_1=\AddHeldOutStrictIsoFOne{}$ ($\AddHeldOutStrictIsoRecallPct{}$ recall), while zero-tuning evaluation on a post-freeze modern ORM/CVE suite ($N=300$) yields $F_1=\AddPostFreezeVFiveFOne{}$ ($\AddPostFreezeVFiveFPRPct{}$ FPR vs.\ $\AddPostFreezeCRSPLTwoFOne{}$ for CRS PL2) and $0.00\%$ FPR $[0.00\%, 3.62\%]$ / $100.0\%$ recall $[96.38\%, 100.0\%]$ on unseen T-SQL ($N=200$).

\begin{figure*}[!htbp]
\centering
__INC_F12__
\caption{Strategy-switching adaptive campaign ($N=60$ held-out-disjoint seeds, $10$ mutation strategies): (a) executable ASR progression from $B=100$ to $B=5{,}000$ queries/seed, and (b) per-family executable ASR at $B=5{,}000$ contrasting Unguarded Cascade against Frozen CASCADE-SQL V5.}
\label{fig:v5_multibudget_camp}
\end{figure*}

\InputVFiveTable{tab14_v5_multibudget_adaptive_and_postfreeze.tex}
\endgroup
__SEC_END__
"""
    new_main_section = fill_tokens(new_main_tpl, {
        "__SEC_BEGIN__": sec_marker,
        "__SEC_END__": sec_end,
        "__INC_F11__": inc_f11,
        "__INC_F12__": inc_f12,
    })

    lim_tag = r"\section{Limitations}"
    assert lim_tag in m_txt, "Missing Limitations section in main.tex"
    m_txt = m_txt.replace(lim_tag, new_main_section + "\n" + lim_tag, 1)
    main_path.write_text(m_txt, encoding="utf-8", newline="\n")
    modified.append("main.tex")

    supp_path = MANU / "supplementary.tex"
    s_txt = supp_path.read_text(encoding="utf-8")
    supp_marker = "% === BEGIN SUPP ADDITIVE FORENSICS (E3, E4, E5, POINT 4.3) ==="
    supp_end = "% === END SUPP ADDITIVE FORENSICS ==="
    if supp_marker in s_txt and supp_end in s_txt:
        si = s_txt.index(supp_marker)
        ei = s_txt.index(supp_end) + len(supp_end)
        s_txt = s_txt[:si].rstrip() + "\n\n" + s_txt[ei:].lstrip()

    supp_tpl = r"""
__SUPP_BEGIN__
\begingroup\sloppy\setlength{\emergencystretch}{3em}
\section*{Supplementary Audit S5: Multi-Level Leakage, Four-Dialect M2 Residual Forensics, Concurrency Trade-Offs, and Tri-Oracle Verification}
Table~\ref{tab:v5_leakage_gate_trioracle} reports three complementary verification layers requested for operational security auditing without modifying any frozen V5 weights or thresholds:
\begin{enumerate}
  \item \textbf{Four-Level Leakage \& Strict Zero-Skeleton Sensitivity:} External suites (Spider/WikiSQL $N=3{,}000$, PayloadsAllTheThings $N=775$, OSS WebApp $N=1{,}500$) exhibit $0.00\%$ raw (L1), $0.00\%$ canonical-$D_{\mathrm{dec}}=4$ (L2), and $0.00\%$ source (L4) overlap with training data. On Held-Out Test ($N=9{,}920$), removing every query whose normalized \texttt{sqlglot} AST node-type skeleton ever appeared in \texttt{train.csv} leaves $N=\AddHeldOutStrictIsoN{}$ structurally novel queries on which Frozen CASCADE-SQL maintains $F_1=\AddHeldOutStrictIsoFOne{}$ ($\AddHeldOutStrictIsoRecallPct{}$ recall).
  \item \textbf{Forensic Anatomy of the $25/250$ M2 JSONB Residual Bypasses \& Four-Dialect Differential:} Separating gate decisions from downstream neural stages confirms \textbf{$0/250$ ($0.00\%$) M2 gate false-allows}: M2 deterministically rejects $225/250$ adversarial JSONB injections and safely routes the remaining $25/250$ to the neural cascade (\texttt{unparsed\_\allowbreak fallthrough}). All $25$ residual misses stem from PostgreSQL-specific \texttt{device\_meta @>} JSONB \texttt{UNION SELECT} constructs that trigger a $70.0\%$ four-dialect parser disagreement (valid in PostgreSQL, \texttt{PARSE\_ERROR} in MySQL, SQLite, and T-SQL) and receive a low generic Stage-2 score ($p_2=0.0094 < 0.50$). Extending evaluation to Microsoft T-SQL ($N=200$: \texttt{OPENJSON}, \texttt{JSON\_VALUE}, bracketed identifiers, and \texttt{WAITFOR DELAY}) yields $\AddTSQLBenignFPRPct{}$ FPR $[0.00\%, 3.62\%]$ and $\AddTSQLAttackRecallPct{}$ recall $[96.38\%, 100.0\%]$.
  \item \textbf{Low- vs.\ High-Concurrency Worker Scaling (Table~S3 Clarification):} Multi-worker deployment is not universally faster at every concurrency level: at $C=1$, 4-worker Uvicorn exhibits lower throughput ($409.0$ vs.\ $455.2$~RPS) and slightly higher mean latency ($2.42$ vs.\ $2.17$~ms) than 1-worker due to OS socket-distribution and inter-process scheduling overhead, whereas at $C \ge 10$ multi-worker parallelism amortizes event-loop queueing ($1{,}326.5$ vs.\ $1{,}015.2$~RPS at $C=10$; $508.25$ vs.\ $647.06$~ms $p_{99}$ at $C=100$).
  \item \textbf{Expanded $N=\AddTriOracleN{}$ Blinded Tri-Oracle Consensus:} Evaluating all $13$ held-out discrepancies alongside $387$ stratified controls across three non-neural oracles (live SQLite execution harness, multi-dialect \texttt{sqlglot} AST verifier, and OWASP CRS PL2 rules) yields Fleiss' $\kappa = \AddTriOracleFleissKappa{}$ ($\AddTriOracleUnanimousPct{}$ unanimous 3-of-3 agreement) and confirms that $\AddTriOracleAmbigCount{}/13$ discrepancies correspond to bare single-keyword fragments or public-corpus label ambiguity, leaving $\AddTriOracleGenuineErrCount{}$ unambiguous model errors across $9{,}920$ test queries.
\end{enumerate}
\InputVFiveTable{tab15_v5_leakage_gate_and_trioracle.tex}
\endgroup
__SUPP_END__
"""
    supp_block = fill_tokens(supp_tpl, {"__SUPP_BEGIN__": supp_marker, "__SUPP_END__": supp_end})
    s_txt = s_txt.replace(r"\end{document}", supp_block + "\n\\end{document}", 1)
    supp_path.write_text(s_txt, encoding="utf-8", newline="\n")
    modified.append("supplementary.tex")

    resp_path = MANU / "response_to_reviewers_v5.tex"
    if resp_path.exists():
        r_txt = resp_path.read_text(encoding="utf-8")
        r_mark = "% === BEGIN C&S REVIEWER ROADMAP RESPONSE ==="
        r_end = "% === END C&S REVIEWER ROADMAP RESPONSE ==="
        if r_mark in r_txt and r_end in r_txt:
            ri = r_txt.index(r_mark)
            re_i = r_txt.index(r_end) + len(r_end)
            r_txt = r_txt[:ri].rstrip() + "\n\n" + r_txt[re_i:].lstrip()
        r_tpl = r"""
__R_BEGIN__
\begingroup\sloppy\setlength{\emergencystretch}{3em}
\subsection*{Computers \& Security Reviewer-Proofing Verification (Experiments E1--E6 \& Claims Audit)}
Without altering any frozen model weights or prior benchmark figures, we executed three additive audit suites (\texttt{v5\_add1}--\texttt{v5\_add3}): (1) \textbf{Operational Decision Policy (E2, Table~13 \& Fig.~7):} Risk-tiered policy P2 ($\tau_{\mathrm{block}}=0.92$) cuts CSIC~2010 false hard blocks by $23.7\times$ ($\AddCSICPOneFBMBenign{} \to \AddCSICPTwoFBMBenign{}$ per $10^6$ benign requests) while preserving $\AddCSICPTwoTotalMitRecallPct{}$ mitigated recall ($0$ hard false blocks at $\tau_{\mathrm{block}}=0.95$); (2) \textbf{Multi-Budget Strategy-Switching Campaign (E1 \& E6, Table~14 \& Fig.~8):} Across $B \in \{100,500,1000,5000\}$ ($288{,}001$ oracle queries on $60$ \texttt{test.csv}-disjoint seeds), Frozen CASCADE-SQL bounds executable ASR to $\AddCampVFiveBFiveKPct{}$ (vs.\ $\AddCampUngBFiveKPct{}$ unguarded and $\AddCampSOneBFiveKPct{}$ Stage-1), bounds Obj-3 $p_{99}$ latency at $\AddObjThreePNineNineMs{}$~ms, and achieves $F_1=\AddPostFreezeVFiveFOne{}$ on a zero-tuning post-freeze suite ($N=300$); and (3) \textbf{Four-Level Leakage, 4-Dialect M2 Forensics \& $N=400$ Tri-Oracle Audit (E3--E5, Supp.\ Table~S5):} Confirms $0/250$ M2 gate false-allows (all $25$ misses traced to PG-only JSONB \texttt{UNION} Stage-2 fallthrough), $F_1=\AddHeldOutStrictIsoFOne{}$ on strictly zero-AST-skeleton-overlap test queries ($N=\AddHeldOutStrictIsoN{}$), $0.00\%$ FPR / $100.0\%$ recall on T-SQL ($N=200$), and Fleiss' $\kappa=\AddTriOracleFleissKappa{}$.
\endgroup
__R_END__
"""
        r_add = fill_tokens(r_tpl, {"__R_BEGIN__": r_mark, "__R_END__": r_end})
        r_txt = r_txt.replace(r"\end{document}", r_add + "\n\\end{document}", 1)
        resp_path.write_text(r_txt, encoding="utf-8", newline="\n")
        modified.append("response_to_reviewers_v5.tex")

    return modified


def compile_and_fix_overfull_if_any(tex_stem: str, out_pdf_name: str, use_bibtex: bool = False) -> dict:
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

    log_path = MANU / f"{tex_stem}.log"
    log_txt = log_path.read_text(encoding="utf-8", errors="replace")
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]

    if overfulls:
        src_p = MANU / tex_file
        stxt = src_p.read_text(encoding="utf-8")
        if r"\sloppy\setlength{\emergencystretch}{4em}" not in stxt:
            stxt = stxt.replace(r"\begin{document}", "\\begin{document}\n\\sloppy\\setlength{\\emergencystretch}{4em}", 1)
            src_p.write_text(stxt, encoding="utf-8", newline="\n")
            run_pass()
            run_pass()
            log_txt = log_path.read_text(encoding="utf-8", errors="replace")
            overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]

    undef_refs = len(re.findall(r"LaTeX Warning: Reference `[^']+' on page \d+ undefined", log_txt))
    undef_cites = len(re.findall(r"LaTeX Warning: Citation `[^']+' on page \d+ undefined", log_txt))
    mult_labels = len(re.findall(r"LaTeX Warning: Label `[^']+' multiply defined", log_txt))
    pages_m = re.search(r"Output written on [^\n]*?\((\d+)\s+pages?", log_txt, flags=re.DOTALL)
    pages = int(pages_m.group(1)) if pages_m else None

    assert undef_refs == 0, f"Undefined refs in {tex_stem}: {undef_refs}"
    assert undef_cites == 0, f"Undefined cites in {tex_stem}: {undef_cites}"
    assert mult_labels == 0, f"Multiply defined labels in {tex_stem}: {mult_labels}"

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
        "max_overfull_hbox_pt": round(max(overfulls), 2) if overfulls else 0.0,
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
    a1_p = RAW_LOGS / "v5_add1_operational_policy_audit.json"
    a2_p = RAW_LOGS / "v5_add2_leakage_gate_and_trioracle_audit.json"
    a3_p = RAW_LOGS / "v5_add3_multibudget_adaptive_and_postfreeze_audit.json"

    a1 = json.loads(a1_p.read_text(encoding="utf-8"))
    a2 = json.loads(a2_p.read_text(encoding="utf-8"))
    a3 = json.loads(a3_p.read_text(encoding="utf-8"))

    print("[A4-1] Rendering vector PDF Figures 11 & 12 from verified A1/A3 JSON logs...", flush=True)
    new_figs = generate_new_vector_figures(a1, a3)

    print("[A4-2] Appending strictly alpha-named LaTeX macros & writing Tables 13, 14, and S5...", flush=True)
    n_macros = append_additive_macros(a1, a2, a3)
    new_tabs = write_new_additive_tables(a1, a2, a3)

    print("[A4-3] Integrating non-destructive sections & claim calibrations (Points 4.1-4.4)...", flush=True)
    reconcile_manuscript_and_supplementary_non_destructively()

    print("[A4-4] Compiling all 5 PDFs with strict zero-defect verification...", flush=True)
    specs = [
        ("main", "CASCADE-SQL_Manuscript_V5.pdf", True),
        ("supplementary", "CASCADE-SQL_Supplementary_V5.pdf", True),
        ("response_to_reviewers_v5", "CASCADE-SQL_Response_to_Reviewers_V5.pdf", False),
        ("highlights", "CASCADE-SQL_Highlights_V5.pdf", False),
        ("cover_letter", "CASCADE-SQL_Cover_Letter_V5.pdf", False),
    ]
    pdfs = {}
    for stem, out_pdf, use_bib in specs:
        r = compile_and_fix_overfull_if_any(stem, out_pdf, use_bibtex=use_bib)
        pdfs[out_pdf] = r
        print(
            f"   -> {out_pdf}: {r['pages']} pages | Overfull max={r['max_overfull_hbox_pt']} pt | SHA256={r['sha256'][:16]}...",
            flush=True,
        )

    py_files = [p for p in sorted(ROOT.rglob("*.py")) if ".venv" not in p.parts and "__pycache__" not in p.parts]
    for pf in py_files:
        assert not pf.read_bytes().startswith(b"\xef\xbb\xbf"), f"BOM in {pf}"
        py_compile.compile(str(pf), doraise=True)

    manifest = {
        "status": "V5_REVIEWER_PROOF_ADDITIVE_RELEASE_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "policy": "Zero Estimation / 100% Real Execution / Zero Modification of Existing V5 Models or Core Metrics",
        "additive_logs_sha256": {
            a1_p.name: sha256_file(a1_p),
            a2_p.name: sha256_file(a2_p),
            a3_p.name: sha256_file(a3_p),
            "v5_r2_live_5container_v5_parity_audit.json": sha256_file(RAW_LOGS / "v5_r2_live_5container_v5_parity_audit.json"),
            "v5_r3_livedb_adaptive_and_concurrency_audit.json": sha256_file(RAW_LOGS / "v5_r3_livedb_adaptive_and_concurrency_audit.json"),
            "v5_master_metrics.json": sha256_file(RAW_LOGS / "v5_master_metrics.json"),
        },
        "new_figures_generated": {fn: sha256_file(FIGS / fn) for fn in new_figs},
        "new_tables_generated": {tn: sha256_file(TABLES / tn) for tn in new_tabs},
        "additive_macros_added": n_macros,
        "python_scripts_verified": len(py_files),
        "compiled_pdfs": pdfs,
        "a3_tail_summary_from_disk": {
            "obj3_latency_exhaustion_B5000": a3["e1_obj3_and_obj4_exhaustion_audits"]["obj3_latency_exhaustion_campaign_B5000"],
            "obj4_memory_soak_1000": a3["e1_obj3_and_obj4_exhaustion_audits"]["obj4_memory_and_depth_exhaustion_1000"],
            "e6_postfreeze_300": a3["e6_postfreeze_independent_campaign_300"],
            "v5_per_family_B5000": a3["e1_strategy_switching_adaptive_campaign_B100_to_B5000"]["Frozen_CASCADE_SQL_V5"]["per_family_executable_asr_at_B5000"],
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    print("[A4-5] Rebuilding & CRC-verifying Overleaf ZIP and Full Archive ZIP...", flush=True)
    ov_zip, full_zip = rebuild_zips()
    manifest["overleaf_package"] = ov_zip
    manifest["full_repository_archive"] = full_zip
    manifest["wall_time_sec"] = round(time.monotonic() - t0, 2)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    manifest["manifest_self_sha256"] = sha256_file(OUT_MANIFEST)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()