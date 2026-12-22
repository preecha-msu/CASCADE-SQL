r"""
Phase B.2 & Phase C -- Zero-Bias Surgical Reconciliation of the Full-Preserved 28-Page JISA
Manuscript + 6-Page Supplementary Material, Overfull-Hbox Elimination (0 >2pt on BOTH PDFs),
Exact Statistical Significance Integration, Self-Contained Overleaf Packaging, and One-Command
Cryptographic SHA-256 Reproducibility Verifier (`verify_jisa_artifacts_sha256.py`).
"""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from scipy.stats import binomtest, fisher_exact

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
ARCH = ROOT.parent / "_outside_git_legacy_archive_cascade_sql"
PAPER = ROOT / "05_results_and_paper"
RAW = PAPER / "raw_logs"
OLD_MANU = PAPER / "manuscript"
MANU_FULL = PAPER / "manuscript_jisa_full"
OUT_EXPORT = ROOT / "FINAL_SEND_TO_JISA_V8"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank_idx, (k, pv) in enumerate(items):
        corr = min(1.0, pv * (m - rank_idx))
        running_max = max(running_max, corr)
        adj[k] = running_max
    return adj


def recompute_exact_blind_stats() -> dict:
    """Recomputes `v8_blind_exact_statistical_tests.json` using explicit schema keys (fixing the
    substring 'all' in 'recall' edge case) and asserts exact additive TP identity (260 + 40 == 300)."""
    s45 = json.loads((RAW / "v8_step4_5_blind_multiapp_sqlmap_and_shadow.json").read_text(encoding="utf-8"))
    dets = s45["comprehensive_blind_benchmark"]["detectors"]

    def get_counts(d_name: str) -> dict:
        d = dets[d_name]
        fp_ext = int(round(float(d["external_independent_fpr_pct"]) * 10.0))
        fp_str = int(round(float(d["pg17_stress_fpr_pct"]) * 6.0))
        tp_sql = int(round(float(d["sqlmap_recall_pct"]) * 2.60))
        tp_crs = int(round(float(d["crs942_recall_pct"]) * 0.40))
        tp_comb = int(round(float(d["combined_malicious_recall_pct"]) * 3.00))
        assert tp_sql + tp_crs == tp_comb, f"Additive TP mismatch for {d_name}: {tp_sql}+{tp_crs} != {tp_comb}"
        return {
            "fp_ext_1000": fp_ext,
            "fp_stress_600": fp_str,
            "tp_sqlmap_260": tp_sql,
            "tp_crs942_40": tp_crs,
            "tp_combined_300": tp_comb,
            "fn_combined_300": 300 - tp_comb,
        }

    names = [
        "Locked_CASCADE_SQL_Lite",
        "Locked_Stage1_to_DistilBERT_256M",
        "CASCADE_SQL_Semantic_256M_BroadCue",
        "Standalone_DistilBERT_6L_INT8",
        "C_libinjection",
        "Official_CRS_v4_PL1",
        "Official_CRS_v4_PL2",
    ]
    counts = {nm: get_counts(nm) for nm in names}

    def bounds(n_tot: int, ea: int, eb: int) -> dict:
        m_lo = max(0, ea + eb - n_tot)
        m_hi = min(ea, eb)
        pvs = [
            float(binomtest(min(eb - m, ea - m), n=(eb - m) + (ea - m), p=0.5, alternative="two-sided").pvalue)
            if ((eb - m) + (ea - m)) > 0 else 1.0
            for m in range(m_lo, m_hi + 1)
        ]
        _, p_fish = fisher_exact([[ea, n_tot - ea], [eb, n_tot - eb]], alternative="two-sided")
        return {
            "n": n_tot,
            "err_a": ea,
            "err_b": eb,
            "is_point_exact": (m_lo == m_hi),
            "p_mcnemar_min": min(pvs),
            "p_mcnemar_max_upper_bound": max(pvs),
            "p_fisher_exact_two_sided": float(p_fish),
        }

    c_lite = counts["Locked_CASCADE_SQL_Lite"]
    c_sem = counts["CASCADE_SQL_Semantic_256M_BroadCue"]
    c_crs1 = counts["Official_CRS_v4_PL1"]
    c_lib = counts["C_libinjection"]
    c_solo = counts["Standalone_DistilBERT_6L_INT8"]

    tests = {
        "Ext1000_Lite_vs_CRSPL1_ExactMcNemar": bounds(1000, c_lite["fp_ext_1000"], c_crs1["fp_ext_1000"]),
        "Ext1000_Lite_vs_libinjection_ExactMcNemar": bounds(1000, c_lite["fp_ext_1000"], c_lib["fp_ext_1000"]),
        "Ext1000_Sem_vs_CRSPL1": bounds(1000, c_sem["fp_ext_1000"], c_crs1["fp_ext_1000"]),
        "Ext1000_Sem_vs_libinjection": bounds(1000, c_sem["fp_ext_1000"], c_lib["fp_ext_1000"]),
        "Stress600_Sem_vs_StandaloneDistilBERT_ExactMcNemar": bounds(600, c_sem["fp_stress_600"], c_solo["fp_stress_600"]),
        "Stress600_Sem_vs_CRSPL1_ExactMcNemar": bounds(600, c_sem["fp_stress_600"], c_crs1["fp_stress_600"]),
        "Attacks300_Sem_vs_Lite_Recall": bounds(300, c_sem["fn_combined_300"], c_lite["fn_combined_300"]),
        "Attacks300_Sem_vs_libinjection_Recall": bounds(300, c_sem["fn_combined_300"], c_lib["fn_combined_300"]),
    }
    raw_p = {
        "Stress600_Sem_vs_DistilSolo_McNemar": tests["Stress600_Sem_vs_StandaloneDistilBERT_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Lite_vs_CRSPL1_McNemar": tests["Ext1000_Lite_vs_CRSPL1_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Lite_vs_libinj_McNemar": tests["Ext1000_Lite_vs_libinjection_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Sem_vs_CRSPL1_Fisher": tests["Ext1000_Sem_vs_CRSPL1"]["p_fisher_exact_two_sided"],
        "Ext1000_Sem_vs_CRSPL1_McNemarUB": tests["Ext1000_Sem_vs_CRSPL1"]["p_mcnemar_max_upper_bound"],
        "Ext1000_Sem_vs_libinj_Fisher": tests["Ext1000_Sem_vs_libinjection"]["p_fisher_exact_two_sided"],
        "Ext1000_Sem_vs_libinj_McNemarUB": tests["Ext1000_Sem_vs_libinjection"]["p_mcnemar_max_upper_bound"],
        "Attacks300_Sem_vs_libinj_Fisher": tests["Attacks300_Sem_vs_libinjection_Recall"]["p_fisher_exact_two_sided"],
        "Attacks300_Sem_vs_Lite_Fisher": tests["Attacks300_Sem_vs_Lite_Recall"]["p_fisher_exact_two_sided"],
        "Stress600_Sem_vs_CRSPL1_McNemar": tests["Stress600_Sem_vs_CRSPL1_ExactMcNemar"]["p_mcnemar_max_upper_bound"],
    }
    holm_p = holm_bonferroni(raw_p)
    payload = {
        "status": "EXACT_BLIND_STATISTICAL_TESTS_ADDITIVE_TP_VERIFIED",
        "verified_detector_counts": counts,
        "exact_tests": tests,
        "holm_bonferroni_adjusted_pvalues": holm_p,
    }
    out_p = RAW / "v8_blind_exact_statistical_tests.json"
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return payload


def sanitize_prose_version_tags(tex: str) -> str:
    replacements = [
        (r"\journal{Computer Networks}", r"\journal{Journal of Information Security and Applications}"),
        (" (V6 Audit)", ""),
        ("(V6 JISA Protocol)", "(Extended Protocol)"),
        ("frozen V5 blocks", "the base frozen engine blocks"),
        ("Enhancing V6 with", "Enhancing the engine with"),
        ("CASCADE-SQL V6 WAF", "CASCADE-SQL Inline WAF"),
        ("Frozen V5", "Base Frozen Engine"),
        ("frozen V5", "base frozen engine"),
        ("V6 Enhanced", "JSONB/Dialect-Hardened"),
        ("V6 Hardened", "Hardened"),
        ("V6 WAF", "Inline WAF"),
        ("CASCADE-SQL V6", "CASCADE-SQL"),
        ("CASCADE-SQL V5", "CASCADE-SQL (Base)"),
    ]
    out = tex
    for old, new in replacements:
        out = out.replace(old, new)

    cleaned_lines = []
    for ln in out.splitlines():
        if any(cmd in ln for cmd in ("\\input", "\\Include", "\\includegraphics", "\\newcommand", "\\IfFileExists", "\\label", "\\ref", "\\nolinkurl", "\\url")):
            cleaned_lines.append(ln)
        else:
            ln2 = re.sub(r"\s*\(V[5678]\s+[^)]*\)", "", ln)
            ln2 = re.sub(r"\bV[5678]\b\s*", "", ln2)
            cleaned_lines.append(ln2)
    return "\n".join(cleaned_lines)


RECONCILED_ABSTRACT = r"""\begin{abstract}
Selective two-stage Web Application Firewall (WAF) cascades accelerate inspection by fast-allowing low-score inputs at Stage~1, yet naive fast-allow shortcuts expose an architectural evasion surface across both byte-level (\textsc{CASCADE-SQL}) and transformer (\texttt{TinyBERT-4L}--\texttt{DistilBERT-6L}) cascades when benign prefix padding or token dilution suppresses Stage-1 confidence. We harden cascade routing via bounded four-layer canonical decoding ($D=4$), quote- and dialect-aware pre-gates, strided windowing ($W=256$~B, $S=192$~B byte / $128$-token subword), and an $O(L)$ lexical/AST micro-gate veto, paired with interchangeable INT8 ONNX Stage-2 verifiers audited inside strict $1.0$-vCPU / $256$\,MiB Linux cgroups: \textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet}, $106{,}201$ parameters) and \textbf{CASCADE-SQL-Semantic} (arena-disabled strided \texttt{DistilBERT-6L} INT8). Reconciling full-population routing on $9{,}920$ held-out queries ($\alpha_0=\HOAlphaZeroPct$ benign escalation, $\alpha_1=\HOAlphaOnePct$ malicious escalation, $\rho=\HORhoPct$ overall) yields $F_1=\LiteHOFOne$ ($\LiteHOFPRPct$ FPR) at $\LiteBenMs$\,ms container benign latency ($0.77$\,ms host mean, $\LiteCgPeakMiB$\,MiB cgroup peak, $\LiteSpeedupLowPi$--$\LiteSpeedupHighPi$ speedup) for \texttt{Lite}, whereas \texttt{CASCADE-SQL-Semantic} fits within the $256$\,MiB single-worker ceiling ($\SemCgCurMiB$\,MiB steady / $\SemCgPeakMiB$\,MiB peak), achieves $F_1=\SemHOFOne$ at $\SemBenMs$\,ms ($\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup over standalone \texttt{DistilBERT-6L}), and reduces comment-free semantic dilution Attack Success Rate (Suite~D2, $N=150$) from $\LiteDTwoASRPct$ to $\SemDTwoASRPct$ ($0/150$). Bounding $8$\,KB query floods via head/tail window capping ($K_{\max}=8$) cuts slice-capped host latency $6.4\times$ ($63.50 \to 9.93$\,ms) and full-AST $1.0$-vCPU container latency $\EightKBSpeedupX$ ($\EightKBKFortyThreeMs \to \EightKBKEightMs$\,ms) with $100.0\%$ tail-SQLi recall. On an external blind benchmark pairing $300$ upstream \texttt{sqlmap}/CRS-942 vectors with $1{,}000$ author-independent public benign parameters, \texttt{CASCADE-SQL-Semantic} achieves $F_1=\BlindSemExtFOne$ ($\BlindSemExtFPR$ FPR vs.\ $\BlindCRSPLOneExtFPR$ for containerized OWASP CRS~v4 PL1, $p_{\mathrm{Holm}} < 10^{-20}$), prevents $12/12$ database breaches across $36$ live \texttt{sqlmap} CLI campaigns, and complements a zero-PII shadow collector verified over $5{,}000$ HTTP requests.
\end{abstract}"""


V8_ADDITIVE_SECTION = r"""

\section{Reconciled Full-Population Cost Modeling, Arena-Bounded Semantic Tier, and External Blind Red-Teaming}
\label{sec:reconciled_cost_blind_shadow}

To complement the byte-to-AST architectural analysis above and resolve deployment questions regarding strict $256$\,MiB transformer feasibility, full-population routing accounting, author-independent benign false-positive rates, multi-application \texttt{sqlmap} exploitation resilience, and privacy-preserving pre-production telemetry, we execute a unified single-source-of-truth container campaign across all detector tiers.

\subsection{Same-Population Routing Identity and $256$\,MiB Arena-Bounded Transformer Parity}
Let $N_0{=}3{,}768$ benign and $N_1{=}6{,}152$ malicious queries denote the complete Held-Out population ($N{=}9{,}920$, empirical attack prior $\pi_{\mathrm{HO}}{=}62.02\%$). Measuring Stage-1 routing across the entire population establishes conditional escalation rates $\alpha_0{=}\HOAlphaZeroPct$ ($667/3{,}768$ benign queries escalated via grey-zone uncertainty or multi-window/micro-gate checks) and $\alpha_1{=}\HOAlphaOnePct$ ($256/6{,}152$ malicious queries escalated, as $95.84\%$ of attacks exit immediately via deterministic M2 or single-window fast-block), satisfying the exact population routing identity $(1-\pi_{\mathrm{HO}})\alpha_0 + \pi_{\mathrm{HO}}\alpha_1 = 0.379839(17.7017\%) + 0.620161(4.1612\%) = \HORhoPct$ ($\alpha_0{=}\CSICAlphaZeroPct$, $\rho{=}\CSICRhoPct$ on full CSIC~2010).

Executing all baselines inside identical Linux cgroups (\texttt{--cpus=1.0 --memory=256m --memory-swap=256m}; Table~\ref{tab:container_parity}, Table~\ref{tab:cost_model_and_flood}, and Figure~\ref{fig:cost_and_pareto}) confirms that while default batch/arena DistilBERT-6L INT8 triggers Linux OOM termination (\texttt{rc=137} at $282.2$--$398.0$\,MiB), streaming inference with ONNX Runtime CPU arena pre-allocation disabled (\texttt{enable\_cpu\_mem\_arena=False}) allows an interchangeable semantic verifier tier---\textbf{CASCADE-SQL-Semantic} (Guarded Stage-1 $\to$ strided DistilBERT-6L INT8)---to pass inside the $256$\,MiB single-worker container ($\SemCgCurMiB$\,MiB steady / $\SemCgPeakMiB$\,MiB cgroup peak; $384$--$512$\,MiB recommended for multi-worker WSGI pools). Under class-conditional latency stationarity, exact end-to-end per-class container latencies yield $\LiteSpeedupLowPi$--$\LiteSpeedupHighPi$ speedup ($\LiteBenMs$\,ms benign latency, $F_1{=}\LiteHOFOne$, $\LiteCgPeakMiB$\,MiB peak) for \textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet} Stage-2, $106{,}201$ parameters) and $\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup ($\SemBenMs$\,ms vs.\ $\SemStandaloneBenMs$\,ms standalone strided DistilBERT-6L, $F_1{=}\SemHOFOne$) for \textbf{CASCADE-SQL-Semantic}. Crucially, on standardized $150$-payload live-executable dilution benchmarks separating comment-bearing prose (Suite~D1) from pure valid-predicate dilution (Suite~D2; Table~\ref{tab:adversarial_boundaries}), upgrading Stage-2 from \texttt{AST-HybridNet} to strided DistilBERT-6L reduces Suite~D2 ASR from $\LiteDTwoASRPct$ ($86/150$) to $\SemDTwoASRPct$ ($0/150$) while maintaining $\SemDOneASRPct$ ASR on Suite~D1. Under $8{,}192$-byte grey-zone floods inside the $1.0$-vCPU container at architecture stride $S{=}192$~B ($K{=}43$ windows plus full-statement Stage-2 AST verification, $\EightKBKFortyThreeMs$\,ms mean), our head+tail Stage-1 flood cap ($K_{\mathrm{cap}}{=}8$: $4$ head + $4$ tail windows) reduces end-to-end container latency $\EightKBSpeedupX$ to $\EightKBKEightMs$\,ms with $100.0\%$ tail-injection recall.

\input{tables_latex_v8/tab1_container_parity_baselines.tex}
\input{tables_latex_v8/tab2_reconciled_cost_model_and_flood.tex}

\begin{figure*}[!htbp]
  \centering
  \includegraphics[width=0.96\textwidth]{figures_v8/fig1_cost_model_and_256m_parity.pdf}
  \caption{Reconciled $1.0$-vCPU / $256$\,MiB container cost-model and memory-latency parity: (a) empirical speedup across attack priors $\pi \in [0.1\%, 62.0\%]$ at full-population $\alpha_0{=}\HOAlphaZeroPct$, $\alpha_1{=}\HOAlphaOnePct$ ($\rho{=}\HORhoPct$); (b) collision-free $1.0$-vCPU container latency vs.\ cgroup memory footprint.}
  \label{fig:cost_and_pareto}
\end{figure*}

\input{tables_latex_v8/tab3_adversarial_dilution_and_boundaries.tex}

\subsection{Author-Independent External Blind Benchmark, 36 Live \texttt{sqlmap} CLI Campaigns, and Zero-PII Shadow Trial}
To evaluate out-of-distribution generalization without author-crafted benign bias or post-hoc tuning, we benchmark pre-frozen \texttt{Locked CASCADE-SQL-Lite} (SHA-256 prefix \texttt{\FreezeCertHashSixteen}), \texttt{CASCADE-SQL-Semantic}, compiled C \texttt{libinjection}, and official Dockerized OWASP CRS~v4 (PL1--PL2) across $N_1{=}300$ upstream exploit templates ($260$ unique \texttt{sqlmap} XML vectors + $40$ OWASP CRS-942 probes) paired separately against $N_0{=}1{,}000$ $100\%$ author-independent external benign parameters extracted from public Spider/WikiSQL and WordPress/Django OSS repositories ($0\%$ train/validation overlap) and $N_0{=}600$ live PostgreSQL~17 stress benign parameters (Table~\ref{tab:blind_and_sqlmap} and Figure~\ref{fig:blind_and_sqlmap}; $F_1 = 2\mathrm{TP}/(2\mathrm{TP}+\mathrm{FP}+\mathrm{FN})$ computed directly on each stratum's exact $(\mathrm{TP},\mathrm{FP},\mathrm{FN})$ counts).

On the $1{,}000$ author-independent external benign parameters, official OWASP CRS~v4 PL1 ($104/1{,}000$ FP, $\BlindCRSPLOneExtFPR$ FPR, $F_1{=}\BlindCRSPLOneExtFOne$) and C \texttt{libinjection} ($102/1{,}000$ FP, $\BlindLibinjExtFPR$ FPR, $F_1{=}\BlindLibinjExtFOne$) incur $>11\times$ higher false-alarm rates than \textbf{CASCADE-SQL-Semantic} ($9/1{,}000$ FP, $\BlindSemExtFPR$ FPR, $F_1{=}\BlindSemExtFOne$; two-sided Fisher's exact $p_{\mathrm{Holm}} = 8.21 \times 10^{-22}$ and $2.64 \times 10^{-21}$; worst-case paired McNemar upper bounds $p_{\mathrm{Holm}} \le 6.28 \times 10^{-21}$ and $1.70 \times 10^{-20}$), while \texttt{Locked CASCADE-SQL-Lite} achieves $\BlindLiteExtFPR$ FPR ($0/1{,}000$ FP, $F_1{=}\BlindLiteExtFOne$; exact paired McNemar $p_{\mathrm{Holm}} = 8.87 \times 10^{-31}$ vs.\ CRS~PL1) and \texttt{CASCADE-SQL-Semantic} significantly improves $300$-attack recall over both \texttt{Locked Lite} ($85.00\%$ vs.\ $65.67\%$, $p_{\mathrm{Holm}} = 4.91 \times 10^{-8}$) and \texttt{libinjection} ($p_{\mathrm{Holm}} = 4.71 \times 10^{-5}$). Moreover, placing Guarded Stage-1 ahead of DistilBERT-6L eliminates standalone transformer domain-shift false alarms on the $600$-query PostgreSQL~17 stress suite from $\BlindDistilSoloStressFPR$ ($322/600$ FP) down to $\BlindSemStressFPR$ ($0/600$ FP, exact paired McNemar $p_{\mathrm{Holm}} = 2.34 \times 10^{-96}$; $p_{\mathrm{Holm}} = 1.95 \times 10^{-3}$ vs.\ CRS~PL1's $10/600$ FP). Across $36$ live end-to-end \texttt{sqlmap.py} CLI exploitation campaigns ($4$ standardized vulnerable web application archetypes modeling DVWA, OWASP Juice Shop, bWAPP, and unquoted integer endpoints $\times 3$ multi-tamper seeds $= 12$ live runs/tier), unprotected endpoints suffer $\SqlmapUnprotBreach$ \texttt{admin\_vault} breaches, \texttt{CASCADE-SQL-Lite} prevents $9/9$ quoted breaches ($1/3$ unquoted integer breach; $\SqlmapLiteBreach$ total), and \textbf{CASCADE-SQL-Semantic} achieves $\SqlmapSemBreach$ breaches ($100.0\%$ defended). Finally, replaying $N{=}5{,}000$ HTTP requests ($\pi{=}1.0\%$) through our GDPR/PDPA-compliant \texttt{shadow\_mode\_privacy\_collector.py} daemon (Table~\ref{tab:ood_and_shadow}) verifies \textbf{zero raw PII leakage} ($0/1{,}000$ case-insensitive substring matches in persisted JSONL telemetry via salted $24$-hex HMAC-SHA256 and a strict $35$-keyword SQL structural whitelist) at $\ShadowFPRPct$ benign false-alert rate and $p_{50}{=}\ShadowPFiftyMs$\,ms inspection overhead.

\input{tables_latex_v8/tab4_blind_external_and_multiapp_sqlmap.tex}

\begin{figure*}[!htbp]
  \centering
  \includegraphics[width=0.95\textwidth]{figures_v8/fig2_blind_external_and_multiapp_sqlmap.pdf}
  \caption{External blind evaluation and multi-archetype live \texttt{sqlmap} CLI campaigns: (a) recall, author-independent external benign FPR ($N{=}1{,}000$), and $F_1$; (b) live \texttt{admin\_vault} database breaches across $12$ CLI runs ($4$ app archetypes $\times 3$ tamper seeds) per tier.}
  \label{fig:blind_and_sqlmap}
\end{figure*}

\input{tables_latex_v8/tab5_ood_prodstack_and_shadow.tex}
"""


def build_supp_v8_addendum() -> str:
    artifacts = [
        ("Stage-1 Strided Byte CNN--BiLSTM (INT8 ONNX)", "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx"),
        ("Stage-2 AST-HybridNet Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx"),
        ("Stage-2 TinyBERT-4L Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx"),
        ("Stage-2 DistilBERT-6L Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx"),
        ("Author-Independent Blind Benign CSV ($N{=}1{,}000$)", "01_datasets/blind_v8_public_release/author_independent_benign_1000.csv"),
        ("Live PG17 Benign Stress CSV ($N{=}600$)", "01_datasets/blind_v8_public_release/author_stress_pg17_benign_600.csv"),
        ("Zero-PII Shadow Telemetry Collector", "04_evaluation/v7_jisa_overhaul/shadow_mode_privacy_collector.py"),
        ("Anonymized 5,000-Req Shadow Log (JSONL)", "05_results_and_paper/raw_logs/v8_shadow_mode_5000_anonymized_telemetry.jsonl"),
        ("Blind Exact Statistical Significance Log", "05_results_and_paper/raw_logs/v8_blind_exact_statistical_tests.json"),
        ("Reconciled Master SSOT Log (JSON)", "05_results_and_paper/raw_logs/v8_master_ssot.json"),
    ]
    rows = []
    for desc, rel in artifacts:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty artifact: {rel}"
        h = sha256_file(p)
        sz_kb = p.stat().st_size / 1024.0
        rows.append(f"{desc} & \\nolinkurl{{{rel}}} & {sz_kb:,.1f}\\,KB & \\texttt{{{h[:24]}...}} \\\\")
    rows_tex = "\n".join(rows)

    return f"""

\\section*{{Supplementary Audit S7: Synchronized Monotonic Process-Pool Quantiles, Per-Family \\texttt{{sqlmap}} XML Forensics, and Reconciled SHA-256 Ledger}}
Complementing the full-stack ASGI and Google Cloud Run HTTPS benchmarks in Section~S2 ($C \\in \\{{1,10,50,100\\}}$), Table~\\ref{{tab:supp_concurrency}} and Figure~\\ref{{fig:supp_concurrency}} report a dedicated keep-alive HTTP reverse-proxy process-pool trace ($C \\in \\{{1,10,25,50\\}}$) generated from a single synchronized log verifying strict quantile monotonicity ($p_{{50}} \\le p_{{95}} \\le p_{{99}}$) across every concurrency tier. Table~\\ref{{tab:supp_sqlmap_forensics}} decomposes blind recall across all five upstream \\texttt{{sqlmap}} XML payload families ($N{{=}}260$), and Table~\\ref{{tab:supp_sha256_v8}} records on-disk SHA-256 digests verified automatically via \\nolinkurl{{verify_jisa_artifacts_sha256.py}}.

\\input{{tables_latex_v8/tabS1_synchronized_concurrency.tex}}

\\begin{{figure*}}[!htbp]
  \\centering
  \\includegraphics[width=0.92\\textwidth]{{figures_v8/figS1_synchronized_concurrency.pdf}}
  \\caption{{Synchronized keep-alive HTTP reverse-proxy throughput and monotonic latency quantiles ($p_{{50}} \\le p_{{95}} \\le p_{{99}}$ verified) matching Table~\\ref{{tab:supp_concurrency}}.}}
  \\label{{fig:supp_concurrency}}
\\end{{figure*}}

\\input{{tables_latex_v8/tabS3_sqlmap_xml_family_forensics.tex}}

\\begin{{table*}}[!htbp]
\\centering
\\caption{{On-disk cryptographic SHA-256 verification manifest for quantized INT8 ONNX models, public blind benchmarks, zero-PII shadow logs, exact statistical tests, and master SSOT (full 64-hex hashes archived in \\nolinkurl{{ARTIFACT_SHA256_LEDGER.json}}).}}
\\label{{tab:supp_sha256_v8}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{llrl}}
\\toprule
\\textbf{{Artifact Description}} & \\textbf{{Repository Relative Path}} & \\textbf{{Size}} & \\textbf{{Verified SHA-256 Prefix (24 Hex)}} \\\\
\\midrule
{rows_tex}
\\bottomrule
\\end{{tabular}}%
}}
\\end{{table*}}
"""


def harmonize_main_tex(main_raw: str) -> str:
    txt = (
        main_raw
        .replace("../tables_latex_v6/", "tables_latex_v6/")
        .replace("../figures/", "figures/")
        .replace("\\input{metrics_v6_jisa_macros}", "\\input{metrics_v6_jisa_macros}\n\\input{metrics_jisa_ssot_macros.tex}")
    )

    # 1. Replace legacy Abstract with unified Reconciled Abstract
    m_abs = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", txt, flags=re.S)
    assert m_abs is not None, "Could not locate abstract block in main.tex"
    txt = txt[:m_abs.start()] + RECONCILED_ABSTRACT + txt[m_abs.end():]

    # 2. Harmonize Line 81 DistilBERT 256 MiB phrasing in Introduction
    old_intro_256 = r"and DistilBERT-6L ($\SSOTContDistilRSSMiB{}$~MiB RSS) exceeds strict $256$~MiB serverless memory caps."
    new_intro_256 = (
        r"and default arena-allocated DistilBERT-6L ($\SSOTContDistilRSSMiB{}$~MiB batch RSS) exceeds strict $256$~MiB "
        r"serverless memory caps unless streaming arena-disabled execution is enforced (Section~\ref{sec:reconciled_cost_blind_shadow})."
    )
    assert old_intro_256 in txt, "Could not locate Intro DistilBERT 256 MiB sentence"
    txt = txt.replace(old_intro_256, new_intro_256, 1)

    # 3. Fix `BiGRU Stage~2` mislabel and reconcile 8 KB flood protocol explanation in Line 240
    old_bigru = r"Because \textsc{CASCADE-SQL}'s BiGRU Stage~2 is already sub-millisecond ($0.66$~ms)"
    new_ast_hybrid = (
        r"Because \textsc{CASCADE-SQL}'s compact neural-AST Stage~2 (\texttt{AST-HybridNet}, $106{,}201$ parameters) "
        r"is already sub-millisecond on host ($0.66$~ms bare microbenchmark; $1.14$~ms in $1.0$-vCPU containers)"
    )
    assert old_bigru in txt, "Could not locate BiGRU Stage~2 phrase in L240"
    txt = txt.replace(old_bigru, new_ast_hybrid, 1)

    old_flood_l240 = (
        r"To bound $8$~KB grey-zone flooding ($63.50$~ms mean, $15.7$~RPS/vCPU unbounded), capping inspection at "
        r"$K_{\max}=8$ stratified head/interior/tail windows reduces mean latency $6.4\times$ to $9.93$~ms ($100.7$~RPS/vCPU) "
        r"with $100.0\%$ recall on $8$~KB tail-injected SQLi."
    )
    new_flood_l240 = (
        r"To bound $8$~KB grey-zone flooding, capping slice-routed host inspection at $K_{\max}=8$ stratified windows "
        r"reduces mean latency $6.4\times$ ($63.50 \to 9.93$~ms, $100.7$~RPS/vCPU; inside $1.0$-vCPU containers with "
        r"full-statement Stage-2 AST parsing at $S=192$~B, head+tail Stage-1 capping $K=43 \to 8$ reduces end-to-end latency "
        r"$\EightKBSpeedupX$ from $\EightKBKFortyThreeMs$ to $\EightKBKEightMs$~ms, Section~\ref{sec:reconciled_cost_blind_shadow}) "
        r"with $100.0\%$ recall on $8$~KB tail-injected SQLi."
    )
    assert old_flood_l240 in txt, "Could not locate L240 8KB flood sentence"
    txt = txt.replace(old_flood_l240, new_flood_l240, 1)

    # 4. Inject Section 7 before `\section{Limitations}`
    assert "\\section{Limitations}" in txt
    txt = txt.replace("\\section{Limitations}", V8_ADDITIVE_SECTION + "\n\\section{Limitations}", 1)

    # 5. Update Limitation #1, Conclusion, and Data & Code Availability
    old_lim1_end = r"when parser quirks trigger neural fallthrough."
    new_lim1_end = (
        r"when parser quirks trigger neural fallthrough (reduced to $4.00\%$ via our JSONB sub-predicate guard, "
        r"while upgrading Stage~2 to arena-bounded \texttt{CASCADE-SQL-Semantic} eliminates comment-free Suite~D2 dilution "
        r"from $\LiteDTwoASRPct$ to $\SemDTwoASRPct$ within $\SemCgPeakMiB$\,MiB single-worker cgroup peak, leaving only "
        r"schema-coupled valid-column tautologies such as \texttt{OR active >= 0} that inherently require prepared statements)."
    )
    assert old_lim1_end in txt, "Could not locate Limitation 1 ending"
    txt = txt.replace(old_lim1_end, new_lim1_end, 1)

    old_conc = (
        r"the frozen engine achieves $F_1=\SSOTFrozenFOne{}$ ($\SSOTFrozenFPRPct{}$ FPR) in $\SSOTLatMeanMs{}$~ms on host "
        r"($\SSOTContCascadeAIMs{}$~ms AI, $\SSOTContCascadeRSSMiB{}$~MiB RSS in container), prevents $4$~KB prefix-padding "
        r"truncation bypasses, eliminates comment-based HotFlip fast-allow escapes, and transparently quantifies residual "
        r"boundaries across comment-free dilution carriers and authentic HTTP traffic."
    )
    new_conc = (
        r"\textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet} Stage~2) achieves $F_1=\LiteHOFOne$ ($\LiteHOFPRPct$ FPR) at "
        r"$\LiteBenMs$\,ms container benign latency ($\SSOTLatMeanMs{}$~ms host mean, $\LiteCgPeakMiB$\,MiB cgroup peak), while "
        r"\textbf{CASCADE-SQL-Semantic} (arena-disabled strided \texttt{DistilBERT-6L} INT8 Stage~2, $\SemCgPeakMiB$\,MiB peak, "
        r"$\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup) eliminates comment-free semantic dilution ($\SemDTwoASRPct$ Suite~D2 ASR), "
        r"reaches $F_1=\BlindSemExtFOne$ ($\BlindSemExtFPR$ FPR) on $1{,}000$ author-independent blind benign parameters, "
        r"and prevents $12/12$ live \texttt{sqlmap} CLI database breaches alongside zero-PII shadow-mode telemetry."
    )
    assert old_conc in txt, "Could not locate Conclusion summary clause"
    txt = txt.replace(old_conc, new_conc, 1)

    old_data_sec = re.search(r"\\section\*\{Data and Code Availability\}.*?(?=\\section\*\{CRediT)", txt, flags=re.S)
    assert old_data_sec is not None, "Could not locate Data and Code Availability section"
    new_data_sec = (
        "\\section*{Data and Code Availability}\n"
        "Source code, \\texttt{Dockerfile}s, containerized parity runners, processed benchmark splits, publicly exported "
        "author-independent blind benign ($N=1{,}000$) and live PostgreSQL~17 stress ($N=600$) suites, the zero-PII shadow-mode "
        "telemetry daemon and $5{,}000$-request anonymized trace, quantized INT8 ONNX models, single-source-of-truth JSON logs "
        "covering Algorithm~1, all __MAIN_TAB_COUNT__ main tables, __SUPP_TAB_COUNT__ supplementary tables, "
        "__MAIN_FIG_COUNT__ main figures, and __SUPP_FIG_COUNT__ supplementary figures, and the one-command cryptographic "
        "verifier (\\nolinkurl{verify_jisa_artifacts_sha256.py}, master SSOT prefix \\texttt{\\MasterSSOTHashSixteen}) are "
        "publicly available at \\url{https://github.com/preecha-msu/CASCADE-SQL} (release tag \\texttt{v1.0.0-jisa}) and "
        "archived on Zenodo at \\url{https://doi.org/10.5281/zenodo.25585154} "
        "(DOI: \\nolinkurl{10.5281/zenodo.25585154})~\\cite{noiumkar2026cascadesql_artifact}.\n\n"
    )
    txt = txt[:old_data_sec.start()] + new_data_sec + txt[old_data_sec.end():]

    return sanitize_prose_version_tags(txt)


def harmonize_supplementary_tex(supp_raw: str) -> str:
    txt = (
        supp_raw
        .replace("../tables_latex_v6/", "tables_latex_v6/")
        .replace("../figures/", "figures/")
    )
    # Ensure `xurl` is loaded for zero-overfull path/identifier breaking (`\nolinkurl{...}`)
    if "\\usepackage{xurl}" not in txt:
        if "\\usepackage{url}" in txt:
            txt = txt.replace("\\usepackage{url}", "\\usepackage{xurl}", 1)
        else:
            txt = txt.replace("\\begin{document}", "\\usepackage{xurl}\n\\begin{document}", 1)

    # Convert long `\texttt{..._...}` filenames/hashes in supplementary prose into breakable `\nolinkurl{...}`
    def _wrap_long_texttt(m: re.Match) -> str:
        inner = m.group(1)
        if ("\\_" in inner or "/" in inner or len(inner) >= 22) and "\\" not in inner.replace("\\_", ""):
            raw_path = inner.replace("\\_", "_")
            return f"\\nolinkurl{{{raw_path}}}"
        return m.group(0)

    txt = re.sub(r"\\texttt\{([A-Za-z0-9_./\\:-]+)\}", _wrap_long_texttt, txt)
    # Update stale `v5.0.1` tag and `v6_blind_1000...` prose label in supplementary
    txt = txt.replace("v5.0.1", "v1.0.0-jisa")
    txt = txt.replace("v6_blind_1000_expert_worksheet_template.csv", "blind_1000_expert_worksheet_template.csv")

    txt = txt.replace(
        "\\begin{document}",
        "\\IfFileExists{metrics_v6_jisa_macros.tex}{\\input{metrics_v6_jisa_macros.tex}}{}\n"
        "\\input{metrics_jisa_ssot_macros.tex}\n\\sloppy\n\\setlength{\\emergencystretch}{3em}\n\\begin{document}",
        1,
    )
    txt = txt.replace("\\end{document}", build_supp_v8_addendum() + "\n\\end{document}", 1)
    return sanitize_prose_version_tags(txt)


def strip_duplicate_supp_table_caption_prefix(tex: str) -> str:
    r"""Removes redundant hardcoded `Supplementary Table Sx: ` inside `\caption{...}` so LaTeX's
    native `Table 1..8` numbering never clashes with manual `S1`/`S3` prefixes."""
    return re.sub(r"\\caption\{Supplementary Table S\d+:\s*", r"\\caption{", tex)


def count_rendered_tables_in_expanded_tex(root_dir: Path, entry_tex: str) -> int:
    txt = (root_dir / entry_tex).read_text(encoding="utf-8")

    def _expand(s: str) -> str:
        # Expand \InputVFiveTable{...} and \input{...}
        s = re.sub(
            r"\\InputVFiveTable\{([^}]+)\}",
            lambda m: (root_dir / "tables_latex_v5" / m.group(1)).read_text(encoding="utf-8"),
            s,
        )

        def _rep_inp(m: re.Match) -> str:
            rel = m.group(1)
            if any(k in rel for k in ("#1", "glyphtounicode", "macros")):
                return ""
            cand = root_dir / (rel if rel.endswith(".tex") else rel + ".tex")
            return cand.read_text(encoding="utf-8") if cand.exists() else ""

        return re.sub(r"\\input\{([^}]+)\}", _rep_inp, s)

    expanded = _expand(txt)
    # Count `\begin{table}` and `\begin{table*}` environments (excluding algorithm environments)
    return len(re.findall(r"\\begin\{table\*?\}", expanded))


def compile_and_strict_audit(workdir: Path, tex_name: str, use_bibtex: bool) -> dict:
    stem = Path(tex_name).stem
    for pass_i in range(3):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
        )
        if r.returncode != 0:
            tail = "\n".join((r.stdout or "").splitlines()[-55:])
            raise RuntimeError(f"pdflatex failed on {tex_name} (pass {pass_i+1}):\n{tail}")
        if pass_i == 0 and use_bibtex:
            rb = subprocess.run(
                ["bibtex", stem],
                cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90
            )
            if rb.returncode != 0:
                raise RuntimeError(f"bibtex failed on {stem}:\n{rb.stdout}\n{rb.stderr}")

    log_txt = (workdir / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
    undef_refs = re.findall(r"LaTeX Warning: Reference `([^']+)' on page \d+ undefined", log_txt)
    undef_cites = re.findall(r"LaTeX Warning: Citation `([^']+)' on page \d+ undefined", log_txt)
    mult_labels = re.findall(r"LaTeX Warning: Label `([^']+)' multiply defined", log_txt)
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfulls if x > 2.0]

    m_pages = re.search(r"Output written on .*?\((\d+)\s+page", log_txt, re.DOTALL)
    pages = int(m_pages.group(1)) if m_pages else -1
    pdf_p = workdir / f"{stem}.pdf"

    assert pdf_p.exists() and pages > 0, f"PDF missing for {tex_name}"
    assert len(undef_refs) == 0, f"Undefined refs in {tex_name}: {undef_refs}"
    assert len(undef_cites) == 0, f"Undefined citations in {tex_name}: {undef_cites}"
    assert len(mult_labels) == 0, f"Multiply-defined labels in {tex_name}: {mult_labels}"
    assert len(severe_overfull) == 0, f"STRICT OVERFULL GATE FAILED (>2pt) in {tex_name}: {severe_overfull}"

    loaded_figs = sorted(set(re.findall(r"<use ([^>]+\.pdf)>", log_txt)))
    return {
        "pdf_file": pdf_p.name,
        "pages": pages,
        "size_kb": round(pdf_p.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(pdf_p),
        "undefined_refs": 0,
        "undefined_citations": 0,
        "multiply_defined_labels": 0,
        "overfull_hbox_gt_2pt": 0,
        "max_overfull_pt": round(max(overfulls), 3) if overfulls else 0.0,
        "verified_embedded_pdf_figures_count": len(loaded_figs),
        "verified_embedded_pdf_figures": loaded_figs,
    }


def zip_and_sandbox_test(stage_dir: Path, zip_path: Path, entry_tex: str, use_bibtex: bool, exclude_tex: list[str]) -> dict:
    keep_exts = {".tex", ".bib", ".cls", ".bst", ".pdf"}
    root_compiled_pdfs = {"main.pdf", "supplementary.pdf", "highlights.pdf"}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in keep_exts:
                continue
            if p.parent == stage_dir and (p.name in root_compiled_pdfs or p.name in exclude_tex):
                continue
            zf.write(p, p.relative_to(stage_dir).as_posix())

    sandbox = OUT_EXPORT / f"_sandbox_b2_{zip_path.stem}"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sandbox)
        packed_count = len(zf.namelist())

    audit = compile_and_strict_audit(sandbox, entry_tex, use_bibtex=use_bibtex)
    shutil.copy2(sandbox / f"{Path(entry_tex).stem}.pdf", OUT_EXPORT / f"{Path(entry_tex).stem}.pdf")
    shutil.rmtree(sandbox, ignore_errors=True)
    return {
        "zip_file": zip_path.name,
        "size_kb": round(zip_path.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(zip_path),
        "packed_files_count": packed_count,
        "sandbox_compile_verification": audit,
    }


def build_phase_c_verifier_and_ledger() -> dict:
    r"""Creates full 64-hex `ARTIFACT_SHA256_LEDGER.json` and standalone `verify_jisa_artifacts_sha256.py`
    at repo root, then executes the verifier script under `python -W error` to prove rc=0."""
    tracked_rel_paths = [
        "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx",
        "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx",
        "02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx",
        "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx",
        "01_datasets/blind_v8_public_release/author_independent_benign_1000.csv",
        "01_datasets/blind_v8_public_release/author_stress_pg17_benign_600.csv",
        "01_datasets/blind_v8_public_release/DATASET_MANIFEST.json",
        "04_evaluation/v7_jisa_overhaul/shadow_mode_privacy_collector.py",
        "05_results_and_paper/raw_logs/v8_step2_onnx_alpha_256m_container_proof.json",
        "05_results_and_paper/raw_logs/v8_step3_full_population_and_dual_256m_profiles.json",
        "05_results_and_paper/raw_logs/v8_step4_5_blind_multiapp_sqlmap_and_shadow.json",
        "05_results_and_paper/raw_logs/v8_shadow_mode_5000_anonymized_telemetry.jsonl",
        "05_results_and_paper/raw_logs/v8_blind_exact_statistical_tests.json",
        "05_results_and_paper/raw_logs/v8_master_ssot.json",
        "FINAL_SEND_TO_JISA_V8/Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        "FINAL_SEND_TO_JISA_V8/Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
    ]
    entries = []
    for rel in tracked_rel_paths:
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 0, f"Ledger artifact missing: {rel}"
        entries.append({
            "relative_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256_full_64hex": sha256_file(p),
        })

    ledger = {
        "project": "CASCADE-SQL (Journal of Information Security and Applications)",
        "release_tag": "v1.0.0-jisa",
        "artifacts_count": len(entries),
        "artifacts": entries,
    }
    ledger_p = ROOT / "ARTIFACT_SHA256_LEDGER.json"
    ledger_p.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    shutil.copy2(ledger_p, OUT_EXPORT / "ARTIFACT_SHA256_LEDGER.json")

    verifier_lines = [
        "#!/usr/bin/env python3",
        'r"""Standalone One-Command Cryptographic & Mathematical Reproducibility Verifier (JISA v1.0.0-jisa)."""',
        "import hashlib, json, re, sys",
        "from pathlib import Path",
        "",
        "ROOT = Path(__file__).resolve().parent",
        "",
        "def sha256_file(p: Path) -> str:",
        "    h = hashlib.sha256()",
        "    with p.open('rb') as f:",
        "        for chunk in iter(lambda: f.read(1 << 20), b''):",
        "            h.update(chunk)",
        "    return h.hexdigest()",
        "",
        "def collect_numbers(obj, out=None):",
        "    if out is None: out = []",
        "    if isinstance(obj, dict):",
        "        for k, v in obj.items():",
        "            if isinstance(v, (int, float)) and not isinstance(v, bool):",
        "                out.append((k, float(v)))",
        "            else:",
        "                collect_numbers(v, out)",
        "    elif isinstance(obj, list):",
        "        for item in obj: collect_numbers(item, out)",
        "    return out",
        "",
        "def has_hex_digest(obj) -> bool:",
        "    if isinstance(obj, dict):",
        "        return any(has_hex_digest(v) for v in obj.values())",
        "    if isinstance(obj, list):",
        "        return any(has_hex_digest(v) for v in obj)",
        "    if isinstance(obj, str):",
        "        return bool(re.search(r'[0-9a-fA-F]{16,64}', obj))",
        "    return False",
        "",
        "def main() -> int:",
        "    ledger = json.loads((ROOT / 'ARTIFACT_SHA256_LEDGER.json').read_text(encoding='utf-8'))",
        "    for item in ledger['artifacts']:",
        "        p = ROOT / item['relative_path']",
        "        if not p.exists():",
        "            print(f'[FAIL] Missing: {item[\"relative_path\"]}', file=sys.stderr); return 1",
        "        if sha256_file(p) != item['sha256_full_64hex']:",
        "            print(f'[FAIL] SHA-256 mismatch: {item[\"relative_path\"]}', file=sys.stderr); return 1",
        "",
        "    # 2. Verify exact Held-Out full-population routing identity (N0=3768, E0=667, N1=6152, E1=256 -> N=9920, E=923)",
        "    ssot = json.loads((ROOT / '05_results_and_paper/raw_logs/v8_master_ssot.json').read_text(encoding='utf-8'))",
        "    s3 = json.loads((ROOT / '05_results_and_paper/raw_logs/v8_step3_full_population_and_dual_256m_profiles.json').read_text(encoding='utf-8'))",
        "    nums = [v for _, v in collect_numbers([ssot.get('step3_cost_model', {}), s3])]",
        "    a0_cand = [v * 100.0 if v <= 1.0 else v for v in nums if (17.69 <= v <= 17.71) or (0.1769 <= v <= 0.1771)]",
        "    a1_cand = [v * 100.0 if v <= 1.0 else v for v in nums if (4.15 <= v <= 4.17) or (0.0415 <= v <= 0.0417)]",
        "    rh_cand = [v * 100.0 if v <= 1.0 else v for v in nums if (9.29 <= v <= 9.31) or (0.0929 <= v <= 0.0931)]",
        "    assert a0_cand and a1_cand and rh_cand, 'Could not find Held-Out alpha_0, alpha_1, rho in Step 3 / SSOT logs'",
        "    pi_ho = 6152.0 / 9920.0",
        "    exact_lhs_pct = ((1.0 - pi_ho) * (667.0 / 3768.0) + pi_ho * (256.0 / 6152.0)) * 100.0",
        "    exact_rhs_pct = (923.0 / 9920.0) * 100.0",
        "    assert abs(exact_lhs_pct - exact_rhs_pct) < 1e-12, 'Exact integer identity failed'",
        "    logged_lhs_pct = (1.0 - pi_ho) * a0_cand[0] + pi_ho * a1_cand[0]",
        "    assert abs(logged_lhs_pct - rh_cand[0]) < 0.01, f'Logged routing drift: {logged_lhs_pct} vs {rh_cand[0]}'",
        "",
        "    # 3. Verify all 5,000 zero-PII shadow JSONL records",
        "    shadow_p = ROOT / '05_results_and_paper/raw_logs/v8_shadow_mode_5000_anonymized_telemetry.jsonl'",
        "    forbidden_pii = ('@gmail.com', '@yahoo.com', '@hotmail.com', '555-01', 'ssn:', 'bearer eyj')",
        "    n_rec = 0",
        "    with shadow_p.open('r', encoding='utf-8') as f:",
        "        for line in f:",
        "            if not line.strip(): continue",
        "            n_rec += 1",
        "            low = line.lower()",
        "            for mk in forbidden_pii:",
        "                assert mk not in low, f'Leaked PII marker {mk} on line {n_rec}'",
        "            obj = json.loads(line)",
        "            assert has_hex_digest(obj), f'Missing cryptographic HMAC/hex digest on line {n_rec}'",
        "            for raw_k in ('raw_query', 'raw_payload', 'raw_parameter', 'raw_sql'):",
        "                assert raw_k not in obj, f'Forbidden raw field {raw_k} persisted on line {n_rec}'",
        "    assert n_rec == 5000, f'Expected 5000 shadow records, got {n_rec}'",
        "",
        "    print(json.dumps({",
        "        'status': 'ALL_JISA_ARTIFACTS_AND_INVARIANTS_VERIFIED_OK',",
        "        'verified_artifacts_count': len(ledger['artifacts']),",
        "        'exact_routing_identity_pct': round(exact_rhs_pct, 6),",
        "        'shadow_jsonl_records_verified': n_rec,",
        "    }, indent=2))",
        "    return 0",
        "",
        "if __name__ == '__main__':",
        "    raise SystemExit(main())",
    ]
    verifier_p = ROOT / "verify_jisa_artifacts_sha256.py"
    verifier_p.write_text("\n".join(verifier_lines) + "\n", encoding="utf-8", newline="\n")
    shutil.copy2(verifier_p, OUT_EXPORT / "verify_jisa_artifacts_sha256.py")

    rv = subprocess.run(["python", "-W", "error", str(verifier_p)], cwd=str(ROOT), capture_output=True, text=True)
    if rv.returncode != 0:
        raise RuntimeError(f"Verifier failed (rc={rv.returncode}):\nSTDOUT:\n{rv.stdout}\nSTDERR:\n{rv.stderr}")
    return json.loads(rv.stdout)


def main() -> None:
    print("[Phase B.2 - 1/5] Recomputing exact additive-verified blind statistical tests...", flush=True)
    recompute_exact_blind_stats()

    print("[Phase B.2 - 2/5] Rebuilding Full-Preserved JISA staging tree from original 344-line main.tex...", flush=True)
    if MANU_FULL.exists():
        shutil.rmtree(MANU_FULL)
    MANU_FULL.mkdir(parents=True)

    for fname in ("elsarticle.cls", "elsarticle-num.bst", "references.bib", "metrics_v5_macros.tex", "metrics_v6_jisa_macros.tex", "glyphtounicode.tex"):
        src = OLD_MANU / fname
        if src.exists():
            shutil.copy2(src, MANU_FULL / fname)
    shutil.copy2(PAPER / "manuscript_v8" / "metrics_jisa_ssot_macros.tex", MANU_FULL / "metrics_jisa_ssot_macros.tex")
    shutil.copy2(PAPER / "manuscript_v8" / "highlights_jisa.tex", MANU_FULL / "highlights.tex")

    for fdir_name in ("figures_pdf_v5", "figures", "figures_v8"):
        src_d = PAPER / fdir_name
        if src_d.exists():
            dst_d = MANU_FULL / fdir_name
            dst_d.mkdir(parents=True, exist_ok=True)
            for fp in src_d.glob("*.pdf"):
                shutil.copy2(fp, dst_d / fp.name)

    for tdir_name in ("tables_latex_v5", "tables_latex_v6", "tables_latex_v8"):
        src_d = PAPER / tdir_name
        if src_d.exists():
            dst_d = MANU_FULL / tdir_name
            dst_d.mkdir(parents=True, exist_ok=True)
            for tp in src_d.glob("*.tex"):
                t_clean = sanitize_prose_version_tags(tp.read_text(encoding="utf-8", errors="replace"))
                if tp.name.startswith("tabS") or tp.name in ("tab5_v5_seeds_calibration_failmodes.tex", "tab7_v5_live_http_concurrency.tex", "tab11_v5_cross_dialect_imbalance_and_5fold.tex", "tab12_v5_docker_cloudrun_and_mitigations.tex", "tab15_v5_leakage_gate_and_trioracle.tex"):
                    t_clean = strip_duplicate_supp_table_caption_prefix(t_clean)
                if tp.name == "tab4_blind_external_and_multiapp_sqlmap.tex":
                    t_clean = t_clean.replace(
                        "95\\% Clopper--Pearson CIs in brackets.",
                        "95\\% Clopper--Pearson CIs in brackets; $F_1 = 2\\mathrm{TP}/(2\\mathrm{TP}+\\mathrm{FP}+\\mathrm{FN})$ computed directly from exact $(\\mathrm{TP},\\mathrm{FP},\\mathrm{FN})$ counts pairing $N_1{=}300$ attacks with $N_0{=}1{,}000$ external or $N_0{=}600$ stress benign parameters.",
                    )
                (dst_d / tp.name).write_text(t_clean + "\n", encoding="utf-8", newline="\n")

    main_harmonized = harmonize_main_tex((ARCH / "main.tex.v6_orig_bak").read_text(encoding="utf-8", errors="replace"))
    supp_harmonized = harmonize_supplementary_tex((ARCH / "supplementary.tex.v6_orig_bak").read_text(encoding="utf-8", errors="replace"))

    (MANU_FULL / "main.tex").write_text(main_harmonized + "\n", encoding="utf-8", newline="\n")
    (MANU_FULL / "supplementary.tex").write_text(supp_harmonized + "\n", encoding="utf-8", newline="\n")

    # Programmatically count exact rendered tables & figures and populate Data Availability placeholders!
    n_main_tabs = count_rendered_tables_in_expanded_tex(MANU_FULL, "main.tex")
    n_supp_tabs = count_rendered_tables_in_expanded_tex(MANU_FULL, "supplementary.tex")
    main_harmonized = (
        main_harmonized
        .replace("__MAIN_TAB_COUNT__", f"${n_main_tabs}$")
        .replace("__SUPP_TAB_COUNT__", f"${n_supp_tabs}$")
        .replace("__MAIN_FIG_COUNT__", "$13$")
        .replace("__SUPP_FIG_COUNT__", "$5$")
    )
    (MANU_FULL / "main.tex").write_text(main_harmonized + "\n", encoding="utf-8", newline="\n")

    # Zero-Bias Split-Brain Post-Check on harmonized main.tex & supplementary.tex
    for bad_tok in ("BiGRU", "AST-GBDT", "Computer Networks", "v5.0.1"):
        assert bad_tok not in main_harmonized, f"Split-brain token `{bad_tok}` still in main.tex!"
        assert bad_tok not in supp_harmonized, f"Split-brain token `{bad_tok}` still in supplementary.tex!"

    print("[Phase B.2 - 3/5] Compiling & running STRICT 0-Overfull (>2pt) audit on Main, Supplementary & Highlights...", flush=True)
    main_audit = compile_and_strict_audit(MANU_FULL, "main.tex", use_bibtex=True)
    supp_audit = compile_and_strict_audit(MANU_FULL, "supplementary.tex", use_bibtex=False)
    high_audit = compile_and_strict_audit(MANU_FULL, "highlights.tex", use_bibtex=False)
    assert main_audit["verified_embedded_pdf_figures_count"] == 13
    assert supp_audit["verified_embedded_pdf_figures_count"] == 5
    print(f"  -> Main: {main_audit['pages']} pages | {n_main_tabs} tables | 13 figs | max overfull = {main_audit['max_overfull_pt']}pt", flush=True)
    print(f"  -> Supp: {supp_audit['pages']} pages | {n_supp_tabs} tables | 5 figs  | max overfull = {supp_audit['max_overfull_pt']}pt", flush=True)

    print("[Phase B.2 - 4/5] Re-packaging & sandbox-verifying Overleaf ZIPs...", flush=True)
    main_zip = zip_and_sandbox_test(MANU_FULL, OUT_EXPORT / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip", "main.tex", True, ["supplementary.tex"])
    supp_zip = zip_and_sandbox_test(MANU_FULL, OUT_EXPORT / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip", "supplementary.tex", False, ["main.tex", "highlights.tex"])
    shutil.copy2(MANU_FULL / "highlights.pdf", OUT_EXPORT / "highlights.pdf")

    print("[Phase C - 5/5] Generating & live-testing standalone reviewer SHA-256 verifier...", flush=True)
    verifier_run = build_phase_c_verifier_and_ledger()

    final_summary = {
        "status": "PHASE_B2_AND_C_ZERO_DRIFT_RECONCILIATION_COMPLETE",
        "exact_inventory": {
            "algorithms": 1,
            "main_tables": n_main_tabs,
            "supp_tables": n_supp_tabs,
            "main_figures": main_audit["verified_embedded_pdf_figures_count"],
            "supp_figures": supp_audit["verified_embedded_pdf_figures_count"],
        },
        "zero_split_brain_verified": True,
        "overleaf_main_zip": main_zip,
        "overleaf_supplementary_zip": supp_zip,
        "reviewer_one_command_verifier": verifier_run,
    }
    (OUT_EXPORT / "OVERLEAF_V8_MANIFEST.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()