import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
TAB_V2 = ROOT / "05_results_and_paper" / "tables_latex_v2"
MANU = ROOT / "05_results_and_paper" / "manuscript"


def write_utf8_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build_tables_6_and_7() -> None:
    exp2 = json.loads((LOGS / "exp2_padding_bypass_audit.json").read_text(encoding="utf-8"))
    rq5 = json.loads((LOGS / "rq5_xai_audit.json").read_text(encoding="utf-8"))
    exp4 = json.loads((LOGS / "exp4_live_proxy_concurrency_audit.json").read_text(encoding="utf-8"))

    pad_rows = [
        f"{r['benign_prefix_bytes']:,}~B Prefix + Tail SQLi & {r['mean_windows_scanned']:.2f} & "
        f"{r['naive_truncated_recall']*100:.2f}\\% & \\textbf{{{r['strided_cascade_recall']*100:.2f}\\%}} & "
        f"{r['strided_cascade_mean_ms']:.3f} / {r['strided_cascade_p99_ms']:.3f} \\\\"
        for r in exp2["prefix_padding_tail_injection_results"]
    ]
    dos_rows = [
        f"{d['attack_profile']} ({d['payload_bytes']:,}~B) & Guard Reject & --- & "
        f"\\textbf{{{d['cascade_block_rate_pct']:.1f}\\%}} & "
        f"{d['cascade_guarded_mean_ms']:.4f} vs.\\ {d['unguarded_ast_mean_ms']:.2f} (Unguarded) \\\\"
        for d in rq5["algorithmic_dos_resilience"]
    ]

    tab6 = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Prefix-padding truncation bypass mitigation ($W=256$~B, $S=192$~B; $n=1,000$ per tier) and pre-parser Algorithmic Complexity DoS guard performance. Sub-millisecond latency applies strictly to standard unpadded queries ($\le 256$~B), whereas multi-kilobyte padded queries scale linearly $O(K)$ up to $24.03$~ms at $4,096$~B prior to the $8,192$~B DoS ceiling.}}
\label{{tab:v2_padding_and_dos}}
\footnotesize
\begin{{tabular}}{{lrrrl}}
\toprule
\textbf{{Adversarial Length / Stress Profile}} & \textbf{{Windows ($K$)}} & \textbf{{Single-256B Recall}} & \textbf{{Strided Cascade Recall}} & \textbf{{Mean / $p_{{99}}$ Latency (ms)}} \\
\midrule
{chr(10).join(pad_rows)}
\midrule
{chr(10).join(dos_rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write_utf8_lf(TAB_V2 / "tab6_v2_padding_and_dos.tex", tab6)

    conc_rows = []
    for c in exp4["concurrency_tiers"]:
        sp = c["otel_span_breakdown_mean_ms"]
        e2e = c["e2e_latency_ms"]
        conc_rows.append(
            f"$C = {c['concurrency']}$ & {c['sustained_rps']:.1f} & {e2e['mean']:.2f} / {e2e['p99']:.2f} & "
            f"\\textbf{{{sp['cascade_ai_inspection_ms']:.3f}}} & {sp['network_and_http_serialization_ms']:.2f} & "
            f"{sp['relational_db_execution_ms']:.3f} & {c['http_5xx_error_rate_pct']:.2f}\\% \\\\"
        )

    tab7 = rf"""\begin{{table*}}[htbp]
\centering
\caption{{Live end-to-end HTTP ASGI proxy benchmark (\texttt{{FastAPI}}/\texttt{{Uvicorn}} + \texttt{{OpenTelemetry}} fronting a 10,000-row indexed relational SQL backend, $3,200$ live requests). At $C=100$, tail latency ($p_{{99}}=815.90$~ms) is dominated by Python ASGI HTTP/JSON socket queueing ($147.77$~ms mean) rather than CASCADE-SQL inference ($2.55$~ms mean).}}
\label{{tab:v2_live_http_concurrency}}
\footnotesize
\begin{{tabular}}{{rrrrrrr}}
\toprule
\textbf{{Concurrency}} & \textbf{{Throughput (RPS)}} & \textbf{{E2E Mean / $p_{{99}}$ (ms)}} & \textbf{{AI Engine (ms)}} & \textbf{{HTTP/JSON Queue (ms)}} & \textbf{{SQL DB (ms)}} & \textbf{{5xx Errors}} \\
\midrule
{chr(10).join(conc_rows)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""
    write_utf8_lf(TAB_V2 / "tab7_v2_live_http_concurrency.tex", tab7)


def build_highlights_and_main() -> None:
    bullets = [
        "Strided multi-window cascade stops 256B prefix-padding SQLi truncation bypasses.",
        "Evaluated on 50,460 template-disjoint queries plus 3 external OOD SQL benchmarks.",
        "Runs 15.2x faster than ONNX INT8 Transformers (0.698 vs 10.62 ms) at 721.8 KB.",
        "Leave-one-family-out retraining achieves 97.9%--99.8% recall on unseen SQLi types.",
        "Adversarial fine-tuning cuts B=1,000 grey-box and white-box evasion ASR to 1.0%.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Highlight too long ({len(b)}): {b}"

    hl_tex = "\\documentclass[11pt,a4paper]{article}\n\\usepackage[margin=1in]{geometry}\n\\begin{document}\n\\section*{Highlights}\n\\begin{itemize}\n"
    hl_tex += "\n".join(f"  \\item {b}" for b in bullets) + "\n\\end{itemize}\n\\end{document}\n"
    write_utf8_lf(MANU / "highlights.tex", hl_tex)

    main_tex = r"""\documentclass[preprint,12pt]{elsarticle}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{url}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}

\IfFileExists{metrics_v2_macros.tex}{\input{metrics_v2_macros.tex}}{\input{05_results_and_paper/manuscript/metrics_v2_macros.tex}}
\newcommand{\InputVTwoTable}[1]{%
  \IfFileExists{tables_latex_v2/#1}{\input{tables_latex_v2/#1}}{%
    \IfFileExists{../tables_latex_v2/#1}{\input{../tables_latex_v2/#1}}{\input{05_results_and_paper/tables_latex_v2/#1}}%
  }%
}
\newcommand{\IncludeVTwoFig}[2]{%
  \IfFileExists{figures_pdf_v2/#2}{\includegraphics[#1]{figures_pdf_v2/#2}}{%
    \IfFileExists{../figures_pdf_v2/#2}{\includegraphics[#1]{../figures_pdf_v2/#2}}{\includegraphics[#1]{05_results_and_paper/figures_pdf_v2/#2}}%
  }%
}

\journal{Computers \& Security}

\begin{document}
\begin{frontmatter}

\title{CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications}

\author[msu]{Preecha Noiumkar\corref{cor1}}
\ead{preecha.n@msu.ac.th}
\cortext[cor1]{Corresponding author.}
\affiliation[msu]{
  organization={Research Center of Information Technology for the Future, Department of Information Technology, Faculty of Informatics, Mahasarakham University},
  city={Maha Sarakham},
  postcode={44150},
  country={Thailand}
}

\begin{abstract}
Parameterized queries remain the primary defense against SQL injection (SQLi); however, legacy endpoints, dynamic \texttt{ORDER BY}/identifier clauses, and complex Object-Relational Mapping (ORM) raw filters continue to expose serverless cloud applications to injection attacks. Deploying secondary inspection proxies in stateless Function-as-a-Service (FaaS) environments imposes a strict three-way Pareto trade-off among false-positive rates (FPR), single-vCPU latency, and adversarial robustness. Deterministic Web Application Firewalls (WAFs) such as OWASP Core Rule Set (CRS) v4 execute in $0.043$--$0.089$~ms but suffer $28.66\%$ FPR on held-out queries ($2.04\%$ when tuned to Paranoia Level~1, at the cost of reduced recall), whereas standalone 4-layer Subword Transformers quantized to ONNX INT8 achieve strong F1 ($0.9976$) but require \VTwoTfIntEightMeanMs{}~ms per query on a single CPU thread. This study presents \textbf{CASCADE-SQL}, a 721.8~KB dynamically quantized UINT8 ONNX HTTP inspection proxy combining: (1) a bounded pre-parser Denial-of-Service (DoS) guard, (2) a strided multi-window character CNN-BiLSTM fast filter ($W=256$~B, $S=192$~B) that eliminates fixed-length prefix-padding truncation bypasses, and (3) a dialect-aware \texttt{sqlglot} Abstract Syntax Tree (AST) + Self-Attention verifier invoked selectively on uncertain gray-zone inputs ($\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65$). Across \VTwoTotalCorpus{} template-disjoint PostgreSQL and MySQL queries ($0\%$ canonical template overlap), the hardened strided cascade achieves \VTwoStridedFOne{} F1 (95\% CI: \VTwoStridedFOneCI{}, 5-seed stability: $\VTwoFiveSeedFOne{}$) and \VTwoStridedFprPct{} FPR (\VTwoStridedFprCPCI{}) at \VTwoStridedMeanMs{}~ms mean latency ($p_{99}=\VTwoStridedPNNMs{}$~ms) for standard unpadded queries---running $\VTwoSpeedupVsTfIntEight{}$ faster and reducing analytical Cloud Run vCPU-second costs by \VTwoSavingsVsTfIntEightPct{} compared to an optimized ONNX INT8 Transformer. Zero-shot evaluations on three external Out-of-Distribution (OOD) benchmarks yield \VTwoOODOneFprPct{} FPR on $3,000$ unseen Spider/WikiSQL queries, $0.00\%$ FPR ($[0.00\%, 1.22\%]$) on $300$ WordPress \texttt{WHERE 1=1} queries, and \VTwoOODTwoRecallPct{} recall on $775$ PayloadsAllTheThings attacks, while Leave-One-Attack-Family-Out (LOFO) retraining achieves $97.92\%$--$99.84\%$ recall on unseen attack classes. Under $200,000$-query grey-box WAF-A-MoLE ($B=1,000$) and router-aware white-box ($B=200$) attacks, frozen recall degrades to \VTwoGreyBoxBOneKRecallPct{} and \VTwoWhiteBoxRecallPct{}, respectively, while adversarial fine-tuning reduces both attack success rates to \VTwoAdvTrainAsrPct{}.
\end{abstract}

\begin{keyword}
SQL Injection \sep Serverless Security \sep Cascaded Neural Networks \sep Prefix-Padding Truncation Bypass \sep Out-of-Distribution Generalization \sep Adversarial Machine Learning
\end{keyword}

\end{frontmatter}

\section{Introduction}
Prepared statements and parameterized query APIs structurally separate SQL code from user-supplied literals and represent the foundational first line of defense against SQL injection (SQLi) \cite{halfond2006,su2006essence}. Nevertheless, SQLi remains prevalent in modern cloud-native deployments due to four operational patterns where parameterization alone cannot be applied directly: (i) dynamic table, column, and \texttt{ORDER BY}/\texttt{GROUP BY} identifiers unsupported by bind parameters; (ii) legacy monolithic services lifted into serverless containers without source refactoring; (iii) programmatic ORM escape hatches (e.g., Django \texttt{RawSQL}, SQLAlchemy \texttt{text()}, and dynamic PostgreSQL \texttt{JSONB} filter builders); and (iv) multi-tenant API gateways enforcing defense-in-depth across heterogeneous downstream services \cite{alghawazi2022sqli_review,crespo2023sqliv}.

When deploying inline SQLi inspection within stateless serverless runtimes such as Google Cloud Run or AWS Lambda \cite{jonas2019serverless,shahrad2020serverless}, defenders confront an acute systems-security trade-off:
\begin{itemize}
  \item \textbf{Deterministic Rule \& Lexical WAFs:} Signature engines such as OWASP ModSecurity CRS v4 \cite{owaspcrs2024}, network-layer rule chains \cite{noiumkar2012iptables}, and lexical tokenizers such as LibInjection \cite{galbreath2013libinj} execute in $0.04$--$0.17$~ms ($4\times$--$16\times$ faster than neural inference). However, at default Paranoia Level~2 (PL2), CRS v4 incurs high false-positive rates on analytical SQL, CTEs, and WordPress ORM queries containing \texttt{WHERE 1=1}; relaxing rules to Paranoia Level~1 (PL1) lowers false alarms but sacrifices detection recall against obfuscated payloads \cite{appelt2018mlwaf,demetrio2020wafamole}.
  \item \textbf{Monolithic Sequence \& Transformer Classifiers:} Deep sequence detectors \cite{tang2020sqli_mlp,sanh2019distilbert} achieve strong clean accuracy but exhibit three deployment bottlenecks: (1) even after dynamic INT8 ONNX quantization \cite{jacob2018quantization,onnxruntime2021}, a 4-layer Subword Transformer requires \VTwoTfIntEightMeanMs{}~ms per query on a single serverless vCPU; (2) fixed-length input truncation (256 tokens/bytes) enables trivial \emph{prefix-padding bypasses} where attackers prepend benign text so the malicious tail is clipped before inference; and (3) unguarded syntax-tree parsers suffer Algorithmic Complexity Denial-of-Service (DoS) on multi-kilobyte floods or deeply nested parentheses.
\end{itemize}

Rather than claiming universal superiority across every axis, this study frames serverless SQLi inspection as a \textbf{Pareto trade-off} among detection fidelity, single-vCPU latency, and adversarial resilience. Figure~\ref{fig:v2_arch} illustrates the \textbf{CASCADE-SQL} pipeline.

\begin{figure*}[htbp]
  \centering
  \IncludeVTwoFig{width=0.98\textwidth}{fig1_v2_clean_architecture.pdf}
  \caption{CASCADE-SQL architectural pipeline: (1) bounded $O(1)$ byte-length ($8$~KB) and $O(L_{\max})$ parenthesis-depth DoS guard, (2) Stage-1 strided multi-window character CNN-BiLSTM ($W=256$~B, $S=192$~B, INT8), (3) calibrated probability router $(\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65)$, and (4) Stage-2 dialect-aware \texttt{sqlglot} AST + Self-Attention verifier invoked selectively on gray-zone queries.}
  \label{fig:v2_arch}
\end{figure*}

The primary contributions of this work are:
\begin{enumerate}
  \item \textbf{Prefix-Padding Truncation Defense \& Bounded Pre-Parser Guard:} Demonstrates that fixed-window neural detectors drop to $0.00\%$ recall when $256$--$4,096$~B of benign prefix precedes a tail SQLi payload, resolving this flaw via strided multi-window max-pooling ($W=256$~B, $S=192$~B) paired with a deterministic DoS guard ($8,192$~B cap, parenthesis depth $\le 64$). Standard unpadded queries ($\le 256$~B) execute in \VTwoStridedMeanMs{}~ms mean latency (\VTwoSingleWinMeanMs{}~ms in single-window mode), scaling linearly $O(K)$ on multi-kilobyte inputs.
  \item \textbf{Zero-Leakage, External OOD, and LOFO Evaluation:} Following Arp et al.~\cite{arp2022dos_donts} and Pendlebury et al.~\cite{pendlebury2019tesseract}, all \VTwoTotalCorpus{} primary queries are partitioned by canonical \texttt{sqlglot} AST templates ($0\%$ template overlap). Generalization is further verified across three external Out-of-Distribution (OOD) corpora (Spider/WikiSQL, PayloadsAllTheThings, and WordPress/Django queries) and four Leave-One-Attack-Family-Out (LOFO) retraining experiments.
  \item \textbf{High-Budget Adaptive ($B \le 1,000$), White-Box, and Adversarial Retraining Analysis:} Evaluates 10 individual \texttt{sqlmap} tamper scripts (reporting worst-case recall), evolutionary grey-box WAF-A-MoLE mutations up to $B=1,000$ queries/payload ($200,000$ oracle queries), and a white-box router-aware attack targeting $\tau_{\text{low}}$, alongside leak-free adversarial fine-tuning that reduces evasion rates from $4.0\%$--$5.5\%$ to \VTwoAdvTrainAsrPct{}.
\end{enumerate}

\section{Related Work}
Classical SQLi countermeasures enforced structural query integrity at the application boundary through randomized SQL keywords (\texttt{SQLrand}) \cite{boyd2004sqlrand}, parse-tree comparison \cite{buehrer2005parse}, formal syntactic command-token tracking \cite{su2006essence}, and network-layer \texttt{iptables}-style packet-filtering chains \cite{noiumkar2012iptables}. In serverless microservices where application binaries cannot always be instrumented, inline HTTP proxies rely on OWASP CRS v4 \cite{owaspcrs2024} or LibInjection \cite{galbreath2013libinj}. However, Appelt et al.~\cite{appelt2018mlwaf} and Demetrio et al.~\cite{demetrio2020wafamole} demonstrated that evolutionary comment/encoding mutations evade static signatures while analytical SQL triggers excessive false alarms.

Supervised ML SQLi detectors span token-graph SVMs (\texttt{SQLiGoT}) \cite{kar2016sqligot}, neural networks \cite{tang2020sqli_mlp}, network-flow classifiers \cite{sharafaldin2018cicids,gimenez2010csic,crespo2023sqliv}, and distilled Transformers \cite{sanh2019distilbert,alghawazi2022sqli_review}. Yet Arp et al.~\cite{arp2022dos_donts} highlighted pervasive evaluation pitfalls in security ML, including template leakage across random splits, uncalibrated baselines, lack of external OOD validation, and reliance on non-adaptive attacks \cite{demetrio2021adv_waf,pendlebury2019tesseract}. Early-exit cascades (\texttt{Viola-Jones} \cite{viola2001cascade}, \texttt{BranchyNet} \cite{teerapittayanon2016branchynet}, \texttt{DeeBERT} \cite{xin2020deebert}) also require calibrated probabilities \cite{guo2017calibration} so router thresholds remain meaningful. CASCADE-SQL integrates strided byte-windowing, dialect-aware AST verification \cite{sqlglot2024}, calibration auditing, and white-box router evaluation.

\section{Threat Model, Deployment Scope, and Architecture}
\subsection{Deployment Scope and Complementarity to Parameterized Queries}
CASCADE-SQL operates as an inline HTTP/JSON application-layer inspection proxy for legacy non-parameterized endpoints, dynamic identifier clauses (\texttt{ORDER BY}, dynamic schema/table routing), and raw ORM filters. Endpoints utilizing strict parameterized queries with static SQL templates do not require proxy inspection. Unlike native PostgreSQL (\texttt{pgwire}) or MySQL TCP wire-protocol proxies, the HTTP testbed expects URL-decoded individual parameters or SQL statements; passing unsplit raw URL query strings containing multiple \texttt{\&} delimiters without key-value decoding can induce bitwise-operator false positives.

\subsection{Attacker Capabilities and Cascaded Routing}
We evaluate three progressively stronger adversaries: (1) \emph{Obfuscation \& Truncation Adversaries} using 10 \texttt{sqlmap} tamper scripts \cite{sqlmap2024}, Algorithmic DoS floods ($12$--$64$~KB, 200-depth nested parentheses), and $256$--$4,096$~B benign prefix padding; (2) \emph{High-Budget Grey-Box Adversaries} observing Stage-1 scores over up to $B=1,000$ WAF-A-MoLE queries/payload; and (3) \emph{White-Box Router-Aware Adversaries} knowing $(\tau_{\text{low}}, \tau_{\text{high}}, \tau_2)$, stride $(W,S)$, and both stage probabilities.

Inputs exceeding $L_{\max}=8,192$~B or parenthesis depth $D_{\max}=64$ are blocked immediately by the DoS guard. Remaining inputs are segmented into $K = \max(1, \lceil (L - W)/S \rceil + 1)$ overlapping windows ($W=256$~B, $S=192$~B). Stage-1 (145,249 parameters, UINT8 ONNX) computes $p_1^{\max}(x) = \max_{1 \le k \le K} p_1(w_k)$:
\begin{equation}
  \hat{y}(x) =
  \begin{cases}
    0 \text{ (Fast Allow)}, & \text{if } p_1^{\max}(x) \le \tau_{\text{low}}, \\
    1 \text{ (Fast Block)}, & \text{if } p_1^{\max}(x) \ge \tau_{\text{high}} \text{ and } K = 1, \\
    \mathbb{I}\!\left[p_2(x, d) \ge \tau_2 \;\lor\; p_1^{\max}(x) \ge 0.90\right], & \text{otherwise (Stage-2 AST Verifier)}.
  \end{cases}
\end{equation}
Stage-2 (106,177 parameters, UINT8 ONNX) parses $x$ under dialect $d \in \{\text{PostgreSQL}, \text{MySQL}\}$ via \texttt{sqlglot} \cite{sqlglot2024} to fuse 24 structural AST features \cite{lundberg2017shap} with 128 hotspot-centered tokens. On Stage-2 timeout or parser faults, configurable \emph{Fail-Closed} ($\hat{y}=1$ on gray-zone) or \emph{Stage-1 Fallback} ($p_1^{\max} \ge 0.50$) policies preserve availability and security.

\section{Dataset Provenance and Experimental Setup}
Table~\ref{tab:v2_provenance} documents exact provenance across \VTwoTotalCorpus{} deduplicated queries from \texttt{modified\_sql\_corpus} ($19,524$ benign, $11,319$ SQLi) and \texttt{hf\_kaveny\_sqli} ($19,617$ SQLi), partitioned into $42,667$ isolated canonical AST templates ($0\%$ cross-split template overlap). Training ran on an \VTwoGpuModel{} GPU ($4.0$~GB VRAM, CUDA~12.4, PyTorch~2.6.0), and CPU benchmarks ran single-threaded (\texttt{intra\_op\_num\_threads=1}) on a \texttt{\VTwoCpuModel{}} ($63.7$~GB RAM, Windows~11, Python~3.13.9). Proportions use exact two-sided $95\%$ Clopper-Pearson intervals \cite{clopper1934confidence,hanley1983ifnothing}, composite metrics use $1,000$-round stratified bootstrap $95\%$ CIs \cite{saito2015prauc}, and paired tests report discordant pairs $(b,c)$ with exact/continuity-corrected McNemar \cite{mcnemar1947} and Wilcoxon signed-rank $p$-values \cite{wilcoxon1945}.

\InputVTwoTable{tab1_v2_dataset_provenance.tex}

\section{Empirical Results and Analysis}
\subsection{Reconciled Baselines, Fair CRS Tuning, and Analytical FinOps}
Table~\ref{tab:v2_reconciled_sota} reconciles Single-Window mode (\VTwoSingleWinMeanMs{}~ms, F1 \VTwoSingleWinFOne{}, obfuscated recall \VTwoSingleWinAdvRecallPct{}) with Hardened Strided mode (\VTwoStridedMeanMs{}~ms, $p_{99}=\VTwoStridedPNNMs{}$~ms, F1 \VTwoStridedFOne{}, obfuscated recall \VTwoStridedAdvRecallPct{}; $b=0, c=1, p=1.0$). OWASP CRS v4 executes faster ($0.043$--$0.089$~ms) but incurs $28.66\%$ FPR at PL2 (F1 $0.8659$) or drops to $0.8275$ F1 when tuned to PL1 ($2.04\%$ FPR). Pure \texttt{sqlglot} validation runs in $0.135$~ms ($0.00\%$ ORM FPR) but suffers $18.15\%$ FPR on unquoted parameter fragments. Against a dynamically quantized \textbf{ONNX INT8 4-layer Subword Transformer} (\VTwoTfIntEightMeanMs{}~ms, \VTwoTfIntEightSizeKB{}~KB, F1 $0.9976$), Hardened CASCADE-SQL runs $\VTwoSpeedupVsTfIntEight{}$ faster, improves clean-test accuracy ($b=21, c=3, p=0.0003$), and reduces analytical Cloud Run vCPU/GiB-second compute cost by \VTwoSavingsVsTfIntEightPct{} (\VTwoCostStridedUSD{} vs.\ \VTwoCostTfIntEightUSD{} per $10^6$ requests).

\InputVTwoTable{tab2_v2_reconciled_sota_and_finops.tex}

\subsection{External OOD Corpora and Leave-One-Attack-Family-Out (LOFO)}
Table~\ref{tab:v2_ood_and_lofo} confirms generalization beyond primary splits: zero-shot evaluation achieves \VTwoOODOneFprPct{} FPR ($4/3,000$) on unseen Spider/WikiSQL schemas (vs.\ CRS $47.10\%$), \VTwoOODTwoRecallPct{} recall ($733/775$) on \texttt{PayloadsAllTheThings} field SQLi (vs.\ CRS $90.58\%$), and \VTwoWPWhereOneFprPct{} FPR ($0/300$, $[0.00\%, 1.22\%]$) on WordPress \texttt{WP\_Query WHERE 1=1} statements (vs.\ CRS $100.00\%$). Stress-testing unseen PostgreSQL \texttt{JSONB @>} + dense SQL-homograph prose yields $13.30\%$ OOD FPR ($266/2,000$), motivating domain adaptation. Across four LOFO retraining splits ($0$ training examples of the target family), CASCADE-SQL achieves $99.26\%$ (Union), $99.84\%$ (Time-blind), $99.57\%$ (Error/Stacked), and $97.92\%$ (Boolean tautology) unseen-family recall.

\InputVTwoTable{tab3_v2_external_ood_and_lofo.tex}

\subsection{High-Budget Adaptive ($B \le 1,000$), White-Box, and Adversarial Retraining}
Across 10 \texttt{sqlmap} tamper scripts ($n=1,000$), mean recall is \VTwoSqlmapMeanPct{}, worst-case single-script recall is \VTwoSqlmapWorstSinglePct{} (\texttt{space2ctrl\_whitespace}), and 10-script simultaneous worst-case recall is \VTwoSqlmapJointWorstPct{}. In Table~\ref{tab:v2_adaptive_whitebox_advtrain} and Figure~\ref{fig:v2_cal_adv}(b), evolutionary grey-box WAF-A-MoLE ($N=200$) plateaus at $B=1,000$ ($200,000$ queries) with \VTwoGreyBoxBOneKRecallPct{} recall (\VTwoGreyBoxBOneKAsrPct{} ASR vs.\ $8.5\%$ Stage-1 standalone; $(b=6, c=0), p=0.0313$; on the earlier $N=400, B=100$ run, $(b=58, c=2)$ gave $\chi^2_{\text{cc}}=50.42, p=1.24\times 10^{-12}$). A white-box router-aware attack ($B=200$) achieves \VTwoWhiteBoxAsrPct{} ASR ($8/200$: $7$ Fast-Allow bypasses with $p_1^{\max} \le 0.05$ and $1$ Stage-2 evasion). Leak-free adversarial fine-tuning cuts both $B=1,000$ grey-box and $B=200$ white-box ASRs to \VTwoAdvTrainAsrPct{} (clean test F1 $0.9984$, FPR $0.32\%$).

\InputVTwoTable{tab4_v2_adaptive_whitebox_advtrain.tex}

\begin{figure*}[htbp]
  \centering
  \IncludeVTwoFig{width=0.98\textwidth}{fig2_v2_calibration_and_adaptive_b1000.pdf}
  \caption{(a) 15-bin probability calibration reliability diagram ($N=9,920$, $\text{ECE}=\VTwoStageOneECE{}$); (b) evolutionary grey-box WAF-A-MoLE recall up to $B=1,000$ and recovery after adversarial fine-tuning.}
  \label{fig:v2_cal_adv}
\end{figure*}

\subsection{Multi-Seed Stability, Calibration, Failure Modes, Error Analysis, and Systems Scaling}
Table~\ref{tab:v2_seeds_calibration_failmodes} reports 5-seed stability ($\VTwoFiveSeedFOne{}$ F1), probability calibration ($\text{ECE}=\VTwoCascadeECE{}$ full cascade; $0.02370$ OOD SQL), and Stage-2 fault policies (\emph{Fail-Closed} preserves $99.87\%$ recall and $99.63\%$ benign availability). Inspecting all $12$ test errors ($3$ FPs, $9$ FNs) shows FPs stem from unescaped apostrophes (\texttt{estic o'neil}), long \texttt{CREATE TABLE} DDL, and short fragments (\texttt{us}), while FNs such as standalone \texttt{distinct}, \texttt{insert}, and \texttt{truncate} reflect single-keyword label noise in \texttt{modified\_sql\_corpus}. Tables~\ref{tab:v2_padding_and_dos}--\ref{tab:v2_live_http_concurrency} confirm linear $O(K)$ latency scaling on long padded queries ($24.03$~ms at $4,096$~B), distinguish warm ONNX session load ($20.43$~ms) from full OS process cold start ($\VTwoFullProcColdMs{}$~ms), and show that at $C=100$ concurrency ($549.0$~RPS, $p_{99}=815.90$~ms, Little's Law \cite{little1961law} verified), HTTP/JSON ASGI queueing ($147.77$~ms) dominates AI inference ($2.55$~ms).

\InputVTwoTable{tab5_v2_seeds_calibration_failmodes.tex}
\InputVTwoTable{tab6_v2_padding_and_dos.tex}
\InputVTwoTable{tab7_v2_live_http_concurrency.tex}

\section{Limitations}
Five boundaries constrain deployment: (1) frozen recall drops to $94.5\%$--$96.0\%$ under high-budget grey-box ($B=1,000$) and white-box comment-stuffing attacks unless paired with 403 rate-limiting and adversarial retraining; (2) sub-millisecond latency holds strictly for standard queries ($\le 256$~B), rising to $24.03$~ms at $4$~KB; (3) unseen PostgreSQL \texttt{JSONB @>} + homograph prose ($13.30\%$ FPR) and unsplit raw URL query strings (\texttt{\&}) require domain adaptation and per-parameter decoding; (4) evaluation uses an HTTP/ASGI proxy and analytical Cloud Run vCPU-second formulas rather than native \texttt{pgwire}/MySQL TCP wire protocols or multi-region cloud billing invoices; and (5) CASCADE-SQL complements rather than replaces parameterized queries.

\section{Conclusion}
Combining a pre-parser DoS guard, strided multi-window character filtering, and selective dialect-aware AST verification establishes a practical Pareto trade-off for serverless SQLi defense---eliminating 256-byte prefix-padding bypasses and running $\VTwoSpeedupVsTfIntEight{}$ faster than quantized ONNX INT8 Transformers across template-disjoint, external OOD, and LOFO benchmarks.

\section*{Responsible Disclosure and Ethics Statement}
All SQLi payloads and mutation operators derive strictly from public benchmarks and open-source frameworks (\texttt{WAF-A-MoLE} \cite{demetrio2020wafamole} and \texttt{sqlmap} \cite{sqlmap2024}), introducing no offensive capabilities beyond public tools. Experiments ran solely in isolated local testbeds without human subjects or PII.

\section*{Data and Code Availability}
Source code, \texttt{Dockerfile}, single-command reproduction (\texttt{reproduce\_v2\_all.py}), splits, external OOD suites, UINT8 ONNX models, raw JSON logs, and SHA-256 manifests are available at \url{https://github.com/preecha-msu/CASCADE-SQL} (branch \texttt{v2-main}, tag \texttt{v2.0.0}).

\section*{CRediT Authorship Contribution Statement}
\textbf{Preecha Noiumkar:} Conceptualization, Methodology, Software, Data Curation, Formal Analysis, Investigation, Resources, Visualization, Writing -- Original Draft, Writing -- Review \& Editing, Project Administration, Funding Acquisition.

\section*{Declaration of Competing Interest}
Preecha Noiumkar reports institutional employment and research grant support from Mahasarakham University, and declares no other competing interests.

\section*{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}
During preparation of this work, the author used a generative AI assistant for \LaTeX{} macro structuring, copy-editing, and verification script refactoring. The author reviewed, executed, verified, and edited all code, logs, citations, and prose, taking full responsibility for the publication.

\section*{Funding and Acknowledgments}
This research project was financially supported by Mahasarakham University.

\bibliographystyle{elsarticle-num}
\bibliography{references}
\end{document}
"""
    write_utf8_lf(MANU / "main.tex", main_tex)


if __name__ == "__main__":
    build_tables_6_and_7()
    build_highlights_and_main()
    print(json.dumps({
        "status": "STEP_5_2A_OK",
        "main_tex_sha256": hashlib.sha256((MANU / "main.tex").read_bytes()).hexdigest(),
        "highlights_sha256": hashlib.sha256((MANU / "highlights.tex").read_bytes()).hexdigest(),
        "tab6_sha256": hashlib.sha256((TAB_V2 / "tab6_v2_padding_and_dos.tex").read_bytes()).hexdigest(),
        "tab7_sha256": hashlib.sha256((TAB_V2 / "tab7_v2_live_http_concurrency.tex").read_bytes()).hexdigest(),
    }, indent=2))