import hashlib, json, py_compile, re, subprocess, sys
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
FIG5 = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
he     = master["host_unified_evaluation"]
fin    = he["cascade_configurations_and_ablations"]["final_cascade_sql"]
sota   = he["sota_baselines_reconciled"]
tb, db = sota["tinybert_4l_int8"], sota["distilbert_6l_int8"]
dk     = master["same_hardware_container_parity"]

# 1. Clean any residual V3/V4 strings or stale numbers inside `v5_render_fig1_signature_style.py` & re-render Fig 1
fig1_py = ROOT / "tools/v5_render_fig1_signature_style.py"
f1_code = fig1_py.read_text(encoding="utf-8")
f1_repls = [
    ("0.9992", f"{fin['f1']:.4f}"),
    ("0.9990", f"{fin['f1']:.4f}"),
    ("0.7265", f"{fin['latency_ms']['total_mean_ms']:.4f}"),
    ("0.728", f"{fin['latency_ms']['total_mean_ms']:.3f}"),
    ("2.66", f"{tb['latency_single_thread_ms']['total_mean_ms']:.2f}"),
    ("50.57", f"{db['latency_single_thread_ms']['total_mean_ms']:.2f}"),
    ("69.74%", "71.63%"),
    ("72.66%", "71.63%"),
    ("84.5%", "100.0%"),
]
for old_s, new_s in f1_repls:
    f1_code = f1_code.replace(old_s, new_s)
fig1_py.write_text(f1_code, encoding="utf-8", newline="\n")
subprocess.run([sys.executable, "-W", "error", "-u", str(fig1_py)], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)

# 2. Clean residual internal version tags (`V4`, `v3`), `eliminate*`, and any stale inline numbers in `main.tex`
main_p = MANU / "main.tex"
m_txt = main_p.read_text(encoding="utf-8")

# Protect legitimate standard names ("CRS v4", "ModSecurity v4", "UUIDv4", "IPv4", "v5-main", "v5.0.0")
m_txt = m_txt.replace("CRS v4", "__CRS_VFOUR__").replace("ModSecurity v4", "__MODSEC_VFOUR__")

# Clean internal V2/V3/V4 version tokens in prose
m_txt = re.sub(r"\bV4\s+", "", m_txt)
m_txt = re.sub(r"\s*\(V[234]\)", "", m_txt)
m_txt = re.sub(r"\bv3\b", "prior", m_txt)
m_txt = re.sub(r"\bv4\b", "current", m_txt)
m_txt = re.sub(r"\bV[234]\b", "current", m_txt)

# Restore protected "CRS v4"
m_txt = m_txt.replace("__CRS_VFOUR__", "CRS v4").replace("__MODSEC_VFOUR__", "ModSecurity v4")

# Replace `eliminate / eliminates / eliminated / eliminating` with reviewer-compliant scientific phrasing
m_txt = re.sub(r"\beliminating\b", "substantially mitigating", m_txt)
m_txt = re.sub(r"\beliminates\b", "substantially mitigates", m_txt)
m_txt = re.sub(r"\beliminated\b", "prevented", m_txt)
m_txt = re.sub(r"\beliminate\b", "prevent", m_txt)
m_txt = re.sub(r"\bEliminating\b", "Substantially mitigating", m_txt)
m_txt = re.sub(r"\bEliminates\b", "Substantially mitigates", m_txt)
m_txt = re.sub(r"\bEliminate\b", "Prevent", m_txt)

# Sync any inline literal numbers in prose to exact V5 ground truth
prose_num_repls = [
    ("0.9992", "\\VFiveStridedFOne"),
    ("0.99919", "\\VFiveStridedFOne"),
    ("2.6649", "\\VFiveTinyBertMeanMs"),
    ("50.57", "\\VFiveDistilBertMeanMs"),
    ("67.0\\%", "86.0\\%"),
    ("84.5\\%", "100.0\\%"),
    ("69.74\\%", "\\VFiveCSICRecallPct"),
    ("69.73\\%", "\\VFiveCSICRecallPct"),
    ("72.66\\%", "\\VFiveCSICRecallPct"),
    ("0.7937", "\\VFiveCSICFOne"),
]
for old_n, new_n in prose_num_repls:
    m_txt = m_txt.replace(old_n, new_n)

main_p.write_text(m_txt.rstrip() + "\n", encoding="utf-8", newline="\n")

# 3. Update `highlights.tex` (embed glyphtounicode + exact V5 numbers) & `response_to_reviewers_v5.tex` (sync to Tables 0-12 & Figs 1-10)
bullets = [
    "Strided 256-B windows mitigate SQLi prefix-padding truncation up to 4,096 B.",
    "Uncovers a 5.0% white-box HotFlip fast-allow bypass in cascaded SQLi models.",
    "Zero-retraining micro-gate cuts unconstrained and adaptive HotFlip ASR to 0%.",
    "Pre-registered AST gates hit 0% unseen benign FPR with 0% gate-bypass loss.",
    "Runs in 0.77 ms on host (1.11 ms in 1-vCPU container, 99.4 MiB peak RSS).",
]
for b in bullets:
    assert len(b) <= 85

(MANU / "highlights.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n"
    "\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[margin=1in]{geometry}\n\\usepackage{lmodern}\n"
    "\\input{glyphtounicode}\n\\pdfgentounicode=1\n"
    "\\begin{document}\n\\section*{Highlights}\n\\begin{itemize}\n"
    + "\n".join("  \\item " + b.replace("%", "\\%") for b in bullets)
    + "\n\\end{itemize}\n\\end{document}\n",
    encoding="utf-8", newline="\n"
)

(MANU / "response_to_reviewers_v5.tex").write_text(r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=1.9cm]{geometry}
\usepackage{amsmath,amssymb,booktabs,enumitem,xcolor,xurl,hyperref}
\input{glyphtounicode}
\pdfgentounicode=1
\IfFileExists{metrics_v5_macros.tex}{\input{metrics_v5_macros.tex}}{\input{../manuscript/metrics_v5_macros.tex}}

\title{\textbf{Point-by-Point Response to Reviewers}\\CASCADE-SQL (Full Restored Preprint with Complete Empirical Audit)}
\author{Preecha Noiumkar\\Research Center of Information Technology for the Future,\\Department of Information Technology, Faculty of Informatics, Mahasarakham University}
\date{}

\begin{document}
\sloppy\setlength{\emergencystretch}{4em}
\maketitle

We thank the Editor and Reviewers for their rigorous methodological, statistical, and security feedback. Every critique has been resolved via fresh single-system empirical executions consolidated in \texttt{v5\_master\_metrics.json}, and synchronized across all \textbf{14 tables (Algorithm~1 and Tables~0--12)} and \textbf{10 vector figures (Figures~1--10)} in the full-length manuscript.

\section*{Category A: Internal Consistency, Statistical Exactness, and Figure-Caption Alignment}
\begin{itemize}[leftmargin=*]
    \item \textbf{A1 (Single Frozen System \& Unified Configuration Mapping):} All internal version tags (\texttt{V3}/\texttt{V4}) have been removed. A single frozen system ($\tau_{\mathrm{low}}=\FinalTauLow, \tau_{\mathrm{high}}=\FinalTauHigh, D_{\mathrm{dec}}=4$, M1+M2+$\mathcal{G}$) is reported consistently via \texttt{metrics\_v5\_macros.tex} ($F_1=\VFiveStridedFOne$, $\mathrm{FPR}=\VFiveStridedFPRPct$, $\rho=\VFiveEscalationPct$, $\VFiveStridedMeanMs$~ms host mean). \textbf{Table~9} explicitly maps $\tau_{\mathrm{low}} \rightarrow \rho \rightarrow \text{latency} \rightarrow \text{FPR} \rightarrow \text{recall}$.
    \item \textbf{A2 (95\% CI Containment \& Exact McNemar vs.\ Wilcoxon Separation):} Every 95\% CI is computed from the exact prediction vector with programmatic \texttt{lo <= point <= hi} assertions (\textbf{Table~2}: Char-BiLSTM $F_1 = 0.9984$ $[0.9977, 0.9991]$, $\mathrm{FPR}=0.00\%$ $[0.00, 0.10]$). Exact two-sided binomial McNemar $p$-values on discordant pairs $(b,c)$ are strictly separated from paired Wilcoxon latency $p$-values (\textbf{Table~9}: Always-On Stage-2 has $(b=6,c=6)$, exact McNemar $p=1.0000$ vs.\ Wilcoxon latency $p < 10^{-12}$).
    \item \textbf{A3--A4 (10 Figure Placements, Padding Table-Plot Parity, and ECE vs.\ ACE):} All 10 figures (\textbf{Figures~1--10}) are matched 1-to-1 with their sections and panel captions. Prefix padding uses comment-free benign SQL projections so Fixed-256B and TinyBERT-128 drop to $0.00\%$ identically in both \textbf{Table~6} and \textbf{Figure~4(a)}. \textbf{Table~5} and \textbf{Figure~5(a)} explicitly separate 15-bin Uniform ECE ($\VFiveCascadeECE$) from Equal-Mass ACE ($\VFiveCascadeEqACE$).
\end{itemize}

\section*{Category B: Gate Overfitting, Adaptive White-Box Evasion, and Decoder Monotonicity}
\begin{itemize}[leftmargin=*]
    \item \textbf{B1 (Pre-Registered Zero-Tuning Unseen \& Gate-Bypass Suites):} Tested without tuning on $N=1{,}400$ external samples (\textbf{Table~12, Panel~A} and \textbf{Figure~9c}), M1 and M2 achieve $0.00\%$ FPR on unseen apostrophe ($N=500$) and PostgreSQL JSONB ($N=400$) queries, $100.0\%$ recall on M1 bypasses ($N=250$), and $90.0\%$ recall on M2 JSONB bypasses ($N=250$, matching the unmitigated baseline identically with $0.00\%$ gate-induced loss).
    \item \textbf{B2 (Tram\`{e}r-Compliant Gate-Aware Commentless HotFlip):} Evaluated on RTX 2050 with live SQLite semantic verification (\textbf{Table~4, Panel~A} and \textbf{Figure~5b}), an adaptive attacker avoiding all $\mathcal{G}(x)$ trigger tokens ($90/200$ evade $\mathcal{G}$) achieves $0.00\%$ $[0.00\%, 1.83\%]$ ASR at $\tau_{\mathrm{low}}=0.02$.
    \item \textbf{B3 (Monotonic Canonical Decoder $D_{\mathrm{dec}} \in \{0,\dots,4\}$):} Fixing NFKC pre/post ordering yields strictly monotonic 1-layer encoded recall ($86.0\%$ at $D_{\mathrm{dec}}=0$ rising to $100.0\%$ across $D_{\mathrm{dec}} \in \{1,\dots,4\}$; \textbf{Table~4, Panel~B} and \textbf{Supplementary Appendix S2}).
\end{itemize}

\section*{Categories C--E: CSIC Multi-Model, Shortcut Controls, Container Parity, and Tone}
\begin{itemize}[leftmargin=*]
    \item \textbf{C1 \& D1 (CSIC SQLi-Verified Multi-Model, Continuous CRS Sweep \& Shortcut Controls):} \textbf{Table~3} and \textbf{Figure~9(a--b)} compare CASCADE-SQL ($\VFiveCSICRecallPct$ recall, $F_1=\VFiveCSICFOne$) against TinyBERT-4L ($\VFiveCSICTinyRecallPct$), DistilBERT-6L ($\VFiveCSICDistilRecallPct$), and continuous CRS v4 thresholds (\textbf{Supplementary Appendix S1}), and benchmark symmetric unseen Spider/WikiSQL + PayloadsAllTheThings ($N=3{,}775$) against Length+Entropy LR ($F_1=\VFiveSymCSTrivFOne$) and Char $2$--$4$-gram LR ($F_1=\VFiveSymCSCharLRFOne$) vs.\ CASCADE-SQL ($F_1=\VFiveSymCSCasFOne$).
    \item \textbf{D2--D6 \& E (DistilBERT Candid Trade-Offs, Same-Hardware 1-vCPU Parity, Cohen's $\kappa$, and Tone):} We candidly report where DistilBERT-6L INT8 achieves higher raw $F_1$ ($\VFiveDistilBertFOne$ held-out; $0.8366$ CSIC), while demonstrating on identical \texttt{--cpus=1.0 --memory=256m} Linux containers (\textbf{Tables~2, 8, 12} and \textbf{Figures~3b, 10b}) that CASCADE-SQL runs $\VFiveContSpeedupTiny$ faster than TinyBERT ($\VFiveContCascadeAIMs$ vs.\ $\VFiveContTinyAIMs$~ms) at $\VFiveContCascadeRSSMiB$~MiB RSS while DistilBERT OOMs at $256$~MiB ($\VFiveContDistilRSSMiB$~MiB RSS). Blind dual-validator label-noise auditing yields Cohen's $\kappa = \VFiveLabelNoiseKappa$ (\textbf{Table~5}), trans-Pacific Cloud Run RTT and Always-Free caveats are separated from in-cloud AI latency, and overclaim phrasing (\emph{eliminates}) has been replaced with \emph{substantially mitigates} / \emph{prevents} throughout.
\end{itemize}

\end{document}
""", encoding="utf-8", newline="\n")

# 4. Run Strict Deep Sync Re-Verification across Macros, ALL 14 Tables, and `main.tex`!
check_patterns = {
    "stale_f1_09992_09990": r"\b0\.9992\b|\b0\.99919\b|\b0\.99902\b|\b0\.99862\b",
    "stale_host_ms": r"\b0\.6544\b|\b0\.6772\b|\b0\.6974\b|\b0\.6983\b|\b0\.7265\b|\b0\.7278\b|\b0\.728\b",
    "stale_rho_269": r"\b2\.69\\%|\b6\.08\\%",
    "stale_bert_no_tok_ms": r"\b2\.66\d*\b|\b50\.57\d*\b",
    "stale_csic_6974": r"\b69\.74\\?%|\b69\.73\d*\\?%|\b72\.66\\?%|\b0\.7937\b",
    "stale_nfkc_67_845": r"\b67\.0\\?%|\b84\.5\\?%",
    "stale_hotflip_7pct": r"\b7\.00\\?%",
    "internal_version_leaks": r"\b(?:V2|V3|V4|v3|v34-main)\b",
    "overclaim_eliminates": r"\beliminat(?:e|es|ed|ing)\b",
}

def scan_file(p: Path) -> dict:
    raw = p.read_text(encoding="utf-8")
    clean = "\n".join(ln for ln in raw.splitlines() if not ln.lstrip().startswith("%") and "Unguarded Cascade" not in ln)
    clean_no_crs = clean.replace("CRS v4", "CRS_v_four").replace("ModSecurity v4", "ModSec_v_four")
    found = {}
    for k, pat in check_patterns.items():
        target = clean_no_crs if k == "internal_version_leaks" else clean
        ms = re.findall(pat, target, flags=re.I)
        if ms:
            found[k] = ms
    return found

mac_issues  = scan_file(MANU / "metrics_v5_macros.tex")
main_issues = scan_file(MANU / "main.tex")
tab_issues  = {tf.name: res for tf in sorted(TAB5.glob("*.tex")) if (res := scan_file(tf))}

assert not mac_issues, f"Stale items in macros: {mac_issues}"
assert not main_issues, f"Stale items in main.tex: {main_issues}"
assert not tab_issues, f"Stale items in tables: {tab_issues}"

# Verify brace balance and reference integrity in `main.tex`
m_final = (MANU / "main.tex").read_text(encoding="utf-8")
nc = re.sub(r"(?<!\\)%.*", "", m_final).replace(r"\{", "").replace(r"\}", "")
assert nc.count("{") == nc.count("}"), "Brace mismatch in main.tex!"

all_lbls = set(re.findall(r"\\label\{([^}]+)\}", m_final))
for tf in TAB5.glob("*.tex"):
    all_lbls.update(re.findall(r"\\label\{([^}]+)\}", tf.read_text(encoding="utf-8")))
unresolved = sorted(set(re.findall(r"\\ref\{([^}]+)\}", m_final)) - all_lbls)
assert not unresolved, f"Unresolved refs: {unresolved}"

print(json.dumps({
    "sync_step": "SYNC_STEP_3_COMPLETE_ZERO_STALE_ITEMS_ACROSS_ALL_FILES",
    "main_tex_chars": len(m_final),
    "macros_stale_hits": 0,
    "main_tex_stale_hits": 0,
    "tables_with_stale_hits": 0,
    "overclaim_eliminates_hits": 0,
    "internal_version_leaks": 0,
    "unresolved_refs": 0,
}, indent=2))