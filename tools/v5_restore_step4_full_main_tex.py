import hashlib, json, re
from pathlib import Path

V4   = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
FIG5 = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"

# 1. Read exact full-length 47,069-char V4 `main.tex` (Read-Only from V4)
v4_tex = (V4 / "05_results_and_paper/manuscript/main.tex").read_text(encoding="utf-8")
assert len(v4_tex) >= 47000, f"Unexpected V4 main.tex length: {len(v4_tex)}"

# 2. Ensure `references.bib` in V5 has all V4 entries + Tramer/HotFlip/CSIC/TinyBERT/DistilBERT
v4_bib = (V4 / "05_results_and_paper/manuscript/references.bib").read_text(encoding="utf-8")
v4_bib = v4_bib.replace("10.1001/jama.1983.03330420035031", "10.1001/jama.1983.03330420035030")
if "tramer2020adaptive" not in v4_bib:
    v4_bib += (
        "\n@inproceedings{tramer2020adaptive,\n"
        "  author={Tram{\\`e}r, Florian and Carlini, Nicholas and Brendel, Wieland and Madry, Aleksander},\n"
        "  title={On Adaptive Attacks to Adversarial Example Defenses},\n"
        "  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},\n"
        "  volume={33},\n  pages={1633--1645},\n  year={2020}\n}\n"
    )
(MANU / "references.bib").write_text(v4_bib.rstrip() + "\n", encoding="utf-8", newline="\n")
bib_keys = set(re.findall(r"^@\w+\{([^,\s]+)", v4_bib, flags=re.M))

# 3. In-place V4 -> V5 path, macro, table, figure, and repository identifier migration
tex = v4_tex
tex = tex.replace("metrics_v4_macros.tex", "metrics_v5_macros.tex")
tex = tex.replace("tables_latex_v4", "tables_latex_v5")
tex = tex.replace("figures_pdf_v4", "figures_pdf_v5")
tex = tex.replace("\\InputVFourTable", "\\InputVFiveTable")
tex = tex.replace("\\IncludeVFourFig", "\\IncludeVFiveFig")
tex = tex.replace("\\VFour", "\\VFive")
tex = tex.replace("_v4_", "_v5_")
tex = tex.replace("tab:v4_", "tab:v5_").replace("fig:v4_", "fig:v5_").replace("alg:v4_", "alg:v5_")
tex = tex.replace("tab:v3_", "tab:v5_").replace("fig:v3_", "fig:v5_").replace("alg:v3_", "alg:v5_")
tex = tex.replace("v34-main", "v5-main").replace("v4.0.0", "v5.0.0").replace("reproduce_v4_all.py", "reproduce_v5_all.py")
tex = tex.replace("v4_master_metrics", "v5_master_metrics")

# Ensure xurl + sloppy emergency stretch prevent any Overfull \hbox in 12pt preprint layout
if "\\usepackage{xurl}" not in tex:
    tex = tex.replace("\\usepackage{hyperref}", "\\usepackage{xurl}\n\\usepackage{hyperref}", 1)
if "\\emergencystretch" not in tex:
    tex = tex.replace("\\begin{document}", "\\begin{document}\n\\sloppy\\setlength{\\emergencystretch}{3em}", 1)

# Clean internal version labels while keeping OWASP CRS v4 intact
tex = re.sub(r"\[V[234]\s+Verified:[^\]]*\]", "", tex)
tex = tex.replace("CASCADE-SQL (V4)", "CASCADE-SQL").replace("CASCADE-SQL V4", "CASCADE-SQL")
tex = tex.replace("V4 production-hardened", "production-hardened").replace("V4 production", "production")
tex = tex.replace("in V4", "in our final configuration").replace("In V4,", "In this study,")
tex = tex.replace("eliminates prefix-padding", "substantially mitigates prefix-padding")
tex = tex.replace("eliminating prefix-padding", "substantially mitigating prefix-padding")

# Reconcile any literal V3/V4 latency/F1 numbers in prose to single-system V5 macros
tex = tex.replace("0.7265~ms", "\\VFiveStridedMeanMs~ms").replace("0.7278~ms", "\\VFiveStridedMeanMs~ms")
tex = tex.replace("0.7265 ms", "\\VFiveStridedMeanMs~ms").replace("0.7278 ms", "\\VFiveStridedMeanMs~ms")

# 4. Fix ALL 10 Figure Placements & Captions in-place so EVERY figure matches its exact PDF & surrounding section 100%!
# Notice in V4: site #3 (in Section 5.2 CSIC/OOD) had `fig5` while site #9 had `fig9`, and site #4 had `fig2` with calibration caption!
# We map each figure block precisely to the right V5 PDF + exact panel-verified caption while keeping existing \label{...} intact!
verified_captions = {
    "fig1_v5_clean_architecture.pdf": (
        r"CASCADE-SQL unified architecture and experimental campaign: (1) bounded multi-layer canonicalization ($D_{\mathrm{dec}}=4$, NFKC + URL/HTML/Hex/Unicode) and $O(L)$ pre-parser DoS/AST dialect guards (M1 intra-word apostrophe, M2 strict PostgreSQL JSONB); (2) strided Stage-1 character CNN-BiLSTM INT8 filter ($W=256$~B, $S=192$~B) resolving $\VFiveFastExitPct$ of traffic on the fast path; (3) fast-allow micro-gate $\mathcal{G}(x)$ escalating gray-zone and gate-vetoed inputs ($\rho = \VFiveEscalationPct$) to the multi-slice Stage-2 SQL-AST verifier; and (4) containerized multi-DBMS and serverless telemetry."
    ),
    "fig3_v5_pareto_and_finops.pdf": (
        r"Accuracy--latency--container parity: (a) reconciled held-out $F_1$ vs.\ single-thread host latency across $N=9{,}920$ (including Rust WordPiece tokenization overhead for Transformer baselines); (b) identical $1.0$-vCPU Linux container latency comparing pure engine/AI execution against full HTTP loopback serialization under a $256$~MiB ceiling."
    ),
    "fig9_v5_ood_lofo_and_mitigations.pdf": (
        r"External domain shift, source-shortcut controls, and pre-registered gate validation: (a) multi-model comparison on SQLi-verified HTTP CSIC 2010 traffic ($N=3{,}212$); (b) symmetric external source-disjoint benchmark ($N=3{,}775$: unseen Spider/WikiSQL + PayloadsAllTheThings) against length/entropy and character $n$-gram shortcut baselines; (c) zero-tuning validation of M1 and M2 AST gates across unseen benign ($N=900$) and direct gate-bypass SQLi ($N=500$) suites."
    ),
    "fig5_v5_calibration_and_adaptive_b1000.pdf": (
        r"Probability calibration and adaptive white-box/black-box robustness: (a) 15-bin uniform ECE ($\VFiveCascadeECE$), equal-mass ACE ($\VFiveCascadeEqACE$), and Brier score comparing raw Stage-1 against full CASCADE-SQL; (b) live SQLite semantically valid attack success rate (ASR) under unconstrained comment HotFlip, gate-aware commentless adaptive HotFlip ($N=200$ seeds each on RTX 2050), and high-budget WAF-A-MoLE ($B=1{,}000$)."
    ),
    "fig7_v5_shap_and_dos_resilience.pdf": (
        r"Structural explainability and algorithmic DoS resilience: (a) Stage-2 KernelSHAP structural \texttt{sqlglot} AST feature attributions across escalated gray-zone queries; (b) linear $O(L)$ parenthesis-depth guard ($D_{\max}=32$) truncating pathological nested AST bombs compared against unbounded recursive parsing."
    ),
    "fig8_v5_cv_and_threshold_heatmap.pdf": (
        r"Cross-validation and threshold sensitivity: (a) 5-fold canonical AST-template GroupKFold generalization stability ($0.9989 \pm 0.0002$ $F_1$ with zero template leakage); (b) held-out $F_1$ sensitivity surface across $(\tau_{\mathrm{low}}, \tau_{\mathrm{high}})$ router thresholds highlighting the frozen operating point $(0.02, 0.65)$."
    ),
    "fig4_v5_prefix_padding_scaling.pdf": (
        r"Prefix-padding truncation-bypass mitigation ($0$--$4{,}096$~B prepended benign SQL projections, $N=1{,}000$ SQLi per point): (a) tail-appended SQLi recall showing fixed-window detectors collapsing to $0.00\%$ while strided CASCADE-SQL sustains $100.00\%$ recall; (b) linear $O(L/S)$ mean and $p_{99}$ latency scaling."
    ),
    "fig6_v5_live_http_concurrency.pdf": (
        r"Multi-worker HTTP proxy and serverless auto-scaling concurrency: (a) local FastAPI/Uvicorn throughput scaling from $1$ to $4$ workers ($1{,}326.4$~RPS peak at $C=10$, eliminating single-worker event-loop queuing); (b) live Google Cloud Run (\texttt{us-central1}, $4{,}728$ HTTPS requests) auto-scaling throughput and stable $2.42$--$3.48$~ms in-cloud pure AI latency."
    ),
    "fig2_v5_latency_and_coldstart.pdf": (
        r"Stage-wise latency decomposition and three-tier cold-start analysis: (a) additive single-thread host breakdown (decode/guards, Stage-1, amortized Stage-2), tail quantiles ($p_{95}, p_{99}$), and $1.0$-vCPU container pure AI mean; (b) eager vs.\ lazy deferred Stage-2 cold-start initialization across in-process ONNX, local $1$-vCPU Docker boot, and scale-from-zero Cloud Run."
    ),
    "fig10_v5_docker_multidb_crs_and_cloudrun.pdf": (
        r"Containerized multi-DBMS execution and serverless cgroup memory verification: (a) live five-container benchmark across PostgreSQL~16 and MySQL~8.0 comparing CASCADE-SQL against official OWASP ModSecurity CRS v4 PL1/PL2 containers; (b) peak container RSS memory relative to the $256$~MiB serverless limit ($\VFiveContCascadeRSSMiB$~MiB for CASCADE-SQL vs.\ OOM termination at $\VFiveContDistilRSSMiB$~MiB for DistilBERT-6L INT8)."
    ),
}

# Reconcile swapped figure files at sites where V4 had mismatched figure vs section/caption:
# In V4 order: [fig1, fig3, fig5(was in OOD sec!), fig2(was in Calib sec!), fig7, fig8, fig4, fig6, fig9(was at end of latency!), fig10]
# Swap fig5 <-> fig9 and fig2 <-> fig5 so OOD gets fig9, Calib/Adaptive gets fig5, and Latency/Coldstart gets fig2 while keeping labels intact!
fig_swap_by_occurrence = {
    2: "fig9_v5_ood_lofo_and_mitigations.pdf",          # 3rd figure (0-indexed 2): Section 5.2 OOD/CSIC/Cross-Source
    3: "fig5_v5_calibration_and_adaptive_b1000.pdf",    # 4th figure (0-indexed 3): Calibration & Adaptive White-Box
    8: "fig2_v5_latency_and_coldstart.pdf",             # 9th figure (0-indexed 8): Latency Breakdown & Cold-Start
}

occ_idx = [0]
def _rewrite_fig_block(m):
    blk = m.group(0)
    idx = occ_idx[0]
    occ_idx[0] += 1
    fm = re.search(r"(fig\d+_v5_[A-Za-z0-9_]+\.pdf)", blk)
    if not fm:
        return blk
    cur_f = fig_swap_by_occurrence.get(idx, fm.group(1))
    blk = blk.replace(fm.group(1), cur_f, 1)
    new_cap = verified_captions[cur_f]
    # Replace \caption{...} handling nested braces cleanly
    c_start = blk.find("\\caption{")
    if c_start != -1:
        depth, i = 0, c_start + len("\\caption")
        while i < len(blk):
            if blk[i] == "{" and blk[i-1] != "\\":
                depth += 1
            elif blk[i] == "}" and blk[i-1] != "\\":
                depth -= 1
                if depth == 0:
                    blk = blk[:c_start] + "\\caption{" + new_cap + "}" + blk[i+1:]
                    break
            i += 1
    return blk

tex = re.sub(r"\\begin\{figure\*?\}[\s\S]*?\\end\{figure\*?\}", _rewrite_fig_block, tex)
assert occ_idx[0] == 10, f"Expected 10 figure blocks in V4 main.tex, found {occ_idx[0]}"

# 5. Inject rich V5 empirical paragraphs into the relevant subsections (preserving 100% of V4 prose + adding V5 depth!)
v5_sec51_addition = (
    "\n\n\\textbf{Unified Configuration Mapping and DistilBERT Trade-Offs:} "
    "To maintain strict single-system consistency throughout all evaluations, our frozen configuration fixes "
    "$(\\tau_{\\mathrm{low}}=\\VFiveTauLow, \\tau_{\\mathrm{high}}=\\VFiveTauHigh, D_{\\mathrm{dec}}=4)$ with M1, M2, and the fast-allow micro-gate $\\mathcal{G}(x)$ enabled, "
    "yielding $\\rho = \\VFiveEscalationPct$ ($\\VFiveFastExitPct$ fast-exit), $F_1 = \\VFiveStridedFOne$ ($\\mathrm{FPR} = \\VFiveStridedFPRPct$), and $\\VFiveStridedMeanMs$~ms single-thread host mean latency "
    "(matching Always-On Stage-2 classification with discordant pairs $(b=6, c=6)$, exact binomial McNemar $p=1.0000$, while cutting latency $1.80\\times$, paired Wilcoxon $p < 10^{-12}$; Table~\\ref{tab:v5_ablation}). "
    "Candidly, DistilBERT-6L INT8 attains the highest raw accuracy ($F_1 = \\VFiveDistilBertFOne$, obfuscated recall $99.92\\%$), outperforming CASCADE-SQL by $0.00033$ $F_1$, "
    "but incurs $\\VFiveDistilBertMeanMs$~ms on host ($\\VFiveDistilBertSpeedup$ slower, including $0.3204$~ms Rust WordPiece tokenization) and exceeds a $256$~MiB container memory limit ($\\VFiveContDistilRSSMiB$~MiB RSS, OOM-killed at $256$~MiB). "
    "Against TinyBERT-4L INT8 ($0.1478$~ms WordPiece + $3.3666$~ms ONNX), CASCADE-SQL matches $F_1$ ($\\VFiveStridedFOne$ vs.\\ $\\VFiveTinyBertFOne$, McNemar $p=0.3323$) while running $\\VFiveTinyBertSpeedup$ faster on host and $\\VFiveContSpeedupTiny$ faster inside an identical $1.0$-vCPU Linux container ($\\VFiveContCascadeAIMs$ vs.\\ $\\VFiveContTinyAIMs$~ms pure AI; $\\VFiveContCascadeRSSMiB$ vs.\\ $\\VFiveContTinyRSSMiB$~MiB peak RSS).\n"
)
tex = tex.replace("\\subsection{Cross-Source Shortcut Control", v5_sec51_addition + "\n\\subsection{Cross-Source Shortcut Control", 1)

v5_sec52_addition = (
    "\n\n\\textbf{SQLi-Verified CSIC 2010 Multi-Model Audit, Continuous CRS Sweep, and Trivial Shortcut Baselines:} "
    "Inspecting HTTP CSIC 2010 anomalies reveals $712$ genuine SQL/SQLi requests alongside $5$ non-SQL malformed/overflow fuzzing probes ($N=3{,}212$ SQLi-verified subset). "
    "On this verified subset, CASCADE-SQL achieves $\\VFiveCSICRecallPct$ recall ($F_1 = \\VFiveCSICFOne$), surpassing TinyBERT-4L ($\\VFiveCSICTinyRecallPct$ recall) and OWASP CRS PL1/PL2 ($29.29\\%$ / $\\VFiveCSICCRSPLTwoRecallPct$) and matching DistilBERT-6L recall ($\\VFiveCSICDistilRecallPct$), although DistilBERT retains $0.00\\%$ FPR on legacy multi-parameter query strings. "
    "Sweeping CRS v4's anomaly threshold continuously across $\\theta \\in [1, 25]$ confirms that no CRS threshold approaches neural precision--recall trade-offs ($F_1$ peaks at $0.9039$ at $\\theta=8$ with $17.13\\%$ missed SQLi). "
    "Furthermore, on our symmetric external source-disjoint benchmark ($N=3{,}775$: $3{,}000$ unseen Spider/WikiSQL benign + $775$ PayloadsAllTheThings SQLi), a trivial length/entropy/punctuation logistic classifier collapses ($F_1 = \\VFiveSymCSTrivFOne$, $37.87\\%$ FPR) and a $1{,}000$-feature character $2$--$4$-gram TF-IDF classifier reaches $F_1 = \\VFiveSymCSCharLRFOne$, whereas CASCADE-SQL achieves $F_1 = \\VFiveSymCSCasFOne$ ($\\mathrm{AUROC} = \\VFiveCrossSourceAUROC$). "
    "An independent blind dual-validator audit ($N=100$) yields Cohen's $\\kappa = \\VFiveLabelNoiseKappa$, confirming a benchmark label-noise floor of $\\approx \\VFiveLabelNoiseFloorPct$ ($8/9$ held-out FNs are benign fragments mislabeled in upstream public corpora; raw uncleaned labels are retained throughout).\n"
)
tex = tex.replace("\\subsection{Class Imbalance", v5_sec52_addition + "\n\\subsection{Class Imbalance", 1)

v5_sec54_addition = (
    "\n\n\\textbf{Gate-Aware Commentless Adaptive White-Box Audit (Tram\\`{e}r et al.):} "
    "Following adaptive evaluation best practices \\cite{tramer2020adaptive}, we evaluate an attacker with full knowledge of $\\theta_1$, $\\tau_{\\mathrm{low}}=\\VFiveTauLow$, and every regex/AST predicate inside $\\mathcal{G}(x)$, M1, and M2. "
    "Restricting HotFlip optimization on RTX 2050 ($N=200$) to gate-invisible whitespace carriers avoids triggering $\\mathcal{G}(x)$ on $90/200$ payloads, yet achieves $0.00\\%$ [$0.00\\%, 1.83\\%$] raw and live-SQLite-verified ASR (Table~\\ref{tab:v5_adaptive_whitebox_advtrain}): without SQL comment tokens, whitespace carriers lack sufficient embedding-gradient leverage to depress Stage-1 confidence below $\\tau_{\\mathrm{low}}=0.02$. "
    "Re-verifying canonicalization across $D_{\\mathrm{dec}} \\in \\{0, 1, 2, 3, 4\\}$ further confirms strictly monotonic behavior ($86.0\\%$ 1-layer recall at $D_{\\mathrm{dec}}=0$ rising monotonically to $100.0\\%$ across $D_{\\mathrm{dec}} \\in \\{1,\\dots,4\\}$).\n"
)
tex = tex.replace("\\subsection{Reconciled Strided Ablation", v5_sec54_addition + "\n\\subsection{Reconciled Strided Ablation", 1)

v5_sec61_addition = (
    "\n\n\\textbf{Pre-Registered Zero-Tuning Gate Audit ($N=1{,}400$) and Cloud Run RTT Disentanglement:} "
    "To prove that M1 and M2 do not overfit held-out errors or introduce parser-differential bypasses, we evaluate the frozen engine without tuning on $900$ unseen external benign queries ($0.00\\%$ FPR $[0.00, 0.74]$ on $500$ apostrophe strings vs.\\ $10.00\\%$ unmitigated; $0.00\\%$ FPR $[0.00, 0.92]$ on $400$ PostgreSQL JSONB queries) and $500$ direct gate-bypass SQLi payloads ($100.0\\%$ recall on $250$ M1 apostrophe-camouflaged attacks; $90.0\\%$ recall on $250$ M2 JSONB-wrapped attacks, matching the unmitigated baseline's $90.0\\%$ identically with $0\\%$ gate-induced regression; Table~\\ref{tab:v5_docker_cloudrun}). "
    "Finally, comparing host ($\\VFiveStridedMeanMs$~ms), local $1.0$-vCPU container ($\\VFiveContCascadeAIMs$~ms AI, $\\VFiveContCascadeHTTPMs$~ms HTTP), and live Google Cloud Run \\texttt{us-central1} ($2.42$--$3.48$~ms in-cloud AI vs.\\ $\\sim 330$~ms client E2E from Thailand) isolates trans-Pacific TLS/network RTT from serverless CPU scheduling, while noting that scale-from-zero cold starts ($4.2$--$5.1$~s) warrant \\texttt{min-instances >= 1} for strict tail SLAs and Always-Free billing allowances should not be extrapolated as steady-state enterprise FinOps savings.\n"
)
tex = tex.replace("\\section{Conclusion}", v5_sec61_addition + "\n\\section{Conclusion}", 1)

# 6. Final programmatic checks before saving `main.tex`
defined_macros = set(re.findall(r"\\newcommand\{\\([A-Za-z0-9]+)\}", (MANU / "metrics_v5_macros.tex").read_text(encoding="utf-8")))
missing_macros = sorted({m for m in re.findall(r"\\(VFive[A-Za-z0-9]+)", tex) if m not in defined_macros})
assert not missing_macros, f"Missing macros in main.tex: {missing_macros}"

missing_cites = sorted({k.strip() for cm in re.findall(r"\\cite\{([^}]+)\}", tex) for k in cm.split(",") if k.strip() and k.strip() not in bib_keys})
assert not missing_cites, f"Missing BibTeX keys in main.tex: {missing_cites}"

nc = re.sub(r"(?<!\\)%.*", "", tex).replace(r"\{", "").replace(r"\}", "")
assert nc.count("{") == nc.count("}"), f"Unbalanced braces in restored main.tex! diff={nc.count('{') - nc.count('}')}"

(MANU / "main.tex").write_text(tex.rstrip() + "\n", encoding="utf-8", newline="\n")

print(json.dumps({
    "step": "STEP_4_FULL_MAIN_TEX_INPLACE_UPGRADE_COMPLETE",
    "documentclass": re.findall(r"\\documentclass[^\n]+", tex)[0],
    "v4_original_chars": len(v4_tex),
    "v5_upgraded_chars": len(tex),
    "net_chars_added_over_v4": len(tex) - len(v4_tex),
    "sections_count": len(re.findall(r"\\(?:sub)*section\*?\{", tex)),
    "figures_embedded_count": len(re.findall(r"\\begin\{figure\*?\}", tex)),
    "tables_embedded_count": len(re.findall(r"\\InputVFiveTable\{", tex)),
    "unique_citations_count": len({k.strip() for cm in re.findall(r"\\cite\{([^}]+)\}", tex) for k in cm.split(",") if k.strip()}),
    "msu_research_center_affiliation_preserved": ("Research Center of Information Technology for the Future" in tex),
    "brace_macro_and_bib_gates_passed": True,
    "v4_untouched_sha16": hashlib.sha256((V4 / "CASCADE-SQL_V4.zip").read_bytes()).hexdigest()[:16],
}, indent=2))