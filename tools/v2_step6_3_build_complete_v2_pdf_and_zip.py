import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_ROOT = ROOT.parent / "cascade-sql-q1"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
TAB_V2 = ROOT / "05_results_and_paper" / "tables_latex_v2"
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"
MANU = ROOT / "05_results_and_paper" / "manuscript"

MANU_V2_ZIP = ROOT / "05_results_and_paper" / "CASCADE-SQL_manuscript_V2.zip"
FULL_V2_ZIP = ROOT / "CASCADE-SQL_V2.zip"
MANIFEST_V2 = LOGS / "cascade_sql_v2_manifest.json"
SHA256_V2 = LOGS / "sha256_manifest_v2.json"

EXPECTED_V1_HEAD = "d01c1a70a73a11e556a6fe120f7a3d8580874196"
EXPECTED_V1_ZIP_SHA256 = "3c191977f7edc55d7bd0c0f7530f3f4c763fd54f66d710c254ff3c7aff538ad2"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zip_read_only(zpath: Path) -> int:
    with zipfile.ZipFile(zpath, mode="r") as zf:
        names = zf.namelist()
        assert len(names) == len(set(names)), f"Duplicate entries in {zpath.name}"
        assert zf.testzip() is None, f"CRC mismatch in {zpath.name}"
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
        return len(names)


def write_complete_v2_main_tex() -> None:
    main_tex = r"""\documentclass[preprint,12pt]{elsarticle}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{array}
\usepackage{xurl}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\usepackage{titlesec}
\usepackage{microtype}

\raggedbottom
\Urlmuskip=0mu plus 2mu\relax
\setlength{\emergencystretch}{4em}
\relpenalty=500
\binoppenalty=700
\hfuzz=1.5pt
\hbadness=10000
\setlength{\textfloatsep}{9pt plus 2pt minus 2pt}
\setlength{\floatsep}{7pt plus 2pt minus 2pt}
\setlength{\intextsep}{9pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{5pt}
\setlength{\belowcaptionskip}{4pt}
\titlespacing*{\section}{0pt}{1.35ex plus 0.3ex minus 0.2ex}{0.70ex plus 0.15ex}
\titlespacing*{\subsection}{0pt}{1.05ex plus 0.25ex minus 0.15ex}{0.50ex plus 0.1ex}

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
Parameterized queries remain the foundational defense against SQL injection (SQLi); however, legacy endpoints, dynamic \texttt{ORDER BY}/identifier clauses, and complex Object-Relational Mapping (ORM) raw filters continue to expose serverless cloud microservices to injection attacks. Deploying inline SQLi inspection inside stateless Function-as-a-Service (FaaS) containers imposes an acute three-way Pareto trade-off among false-positive rates (FPR), single-vCPU latency, and adversarial robustness. Deterministic Web Application Firewalls (WAFs) such as OWASP Core Rule Set (CRS) v4 execute in $0.043$--$0.089$~ms ($5\times$--$16\times$ faster than neural inference) but suffer $28.66\%$ FPR on held-out SQL queries ($2.04\%$ when tuned to Paranoia Level~1, at the expense of detection recall), whereas standalone 4-layer Subword Transformers quantized to ONNX INT8 achieve strong clean F1 ($0.9976$) but require \VTwoTfIntEightMeanMs{}~ms per query on a single CPU thread. This study presents \textbf{CASCADE-SQL}, a 721.8~KB dynamically quantized UINT8 ONNX HTTP inspection proxy combining: (1) an $O(1)$/$O(L_{\max})$ pre-parser Denial-of-Service (DoS) guard, (2) a strided multi-window character CNN-BiLSTM fast filter ($W=256$~B, $S=192$~B) that eliminates fixed-length prefix-padding truncation bypasses, and (3) a dialect-aware \texttt{sqlglot} Abstract Syntax Tree (AST) + 4-head Self-Attention verifier invoked selectively on gray-zone inputs ($\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65$). Across \VTwoTotalCorpus{} template-disjoint PostgreSQL and MySQL queries ($0\%$ canonical template overlap), the hardened strided cascade achieves \VTwoStridedFOne{} F1 (95\% CI: \VTwoStridedFOneCI{}, 5-seed stability: $\VTwoFiveSeedFOne{}$) and \VTwoStridedFprPct{} FPR (\VTwoStridedFprCPCI{}) at \VTwoStridedMeanMs{}~ms mean latency ($p_{99}=\VTwoStridedPNNMs{}$~ms) for standard unpadded queries---running $\VTwoSpeedupVsTfIntEight{}$ faster and reducing analytical Cloud Run vCPU-second costs by \VTwoSavingsVsTfIntEightPct{} relative to an optimized ONNX INT8 Transformer. Zero-shot evaluations on three external Out-of-Distribution (OOD) benchmarks yield \VTwoOODOneFprPct{} FPR on $3,000$ unseen Spider/WikiSQL queries, $0.00\%$ FPR ($[0.00\%, 1.22\%]$) on $300$ WordPress \texttt{WHERE 1=1} queries, and \VTwoOODTwoRecallPct{} recall on $775$ PayloadsAllTheThings attacks, while Leave-One-Attack-Family-Out (LOFO) retraining achieves $97.92\%$--$99.84\%$ recall on unseen SQLi classes. Under $200,000$-query grey-box WAF-A-MoLE ($B=1,000$) and router-aware white-box ($B=200$) attacks, frozen recall degrades to \VTwoGreyBoxBOneKRecallPct{} and \VTwoWhiteBoxRecallPct{}, respectively, while leak-free adversarial fine-tuning reduces both attack success rates to \VTwoAdvTrainAsrPct{}.
\end{abstract}

\begin{keyword}
SQL Injection \sep Serverless Security \sep Cascaded Neural Networks \sep Prefix-Padding Truncation Bypass \sep Out-of-Distribution Generalization \sep Adversarial Machine Learning
\end{keyword}

\end{frontmatter}

\section{Introduction}
\label{sec:intro}
Prepared statements and parameterized query APIs structurally separate SQL commands from user-supplied literals and represent the primary countermeasure against SQL injection (SQLi) \cite{halfond2006,su2006essence}. Nevertheless, SQLi remains a persistent vulnerability across cloud-native microservices due to four recurring architectural patterns where bind parameters cannot be applied directly: (i) dynamic table, schema, and \texttt{ORDER BY}/\texttt{GROUP BY} identifiers unsupported by prepared statement placeholders; (ii) legacy monolithic services migrated into serverless containers without source-code refactoring; (iii) programmatic ORM escape hatches (e.g., Django \texttt{RawSQL}, SQLAlchemy \texttt{text()}, and dynamic PostgreSQL \texttt{JSONB} query builders); and (iv) multi-tenant HTTP API gateways enforcing defense-in-depth across polyglot downstream databases \cite{alghawazi2022sqli_review,crespo2023sqliv}.

Deploying inline SQLi inspection inside stateless serverless runtimes such as Google Cloud Run or AWS Lambda \cite{jonas2019serverless,shahrad2020serverless} exposes a fundamental three-way Pareto tension:
\begin{itemize}
  \item \textbf{Deterministic Rule \& Lexical WAFs:} Signature engines such as OWASP ModSecurity CRS v4 \cite{owaspcrs2024}, network packet-filtering chains \cite{noiumkar2012iptables}, and 5-token lexical analyzers such as LibInjection \cite{galbreath2013libinj} execute in $0.04$--$0.17$~ms, roughly $4\times$--$16\times$ faster than neural inference. However, at default Paranoia Level~2 (PL2), CRS v4 incurs prohibitive false-positive rates on analytical CTEs, window functions, and WordPress ORM queries containing \texttt{WHERE 1=1}; relaxing rules to Paranoia Level~1 (PL1) lowers false alarms but sacrifices recall against obfuscated attacks \cite{appelt2018mlwaf,demetrio2020wafamole}.
  \item \textbf{Monolithic Sequence \& Transformer Classifiers:} Deep sequence detectors \cite{tang2020sqli_mlp,sanh2019distilbert} attain high accuracy on clean benchmarks but exhibit three operational bottlenecks: (1) even after dynamic INT8 ONNX quantization \cite{jacob2018quantization,onnxruntime2021}, a 4-layer Subword Transformer requires \VTwoTfIntEightMeanMs{}~ms per query on a single serverless vCPU; (2) fixed-length input truncation (256 tokens/bytes) creates severe \emph{prefix-padding bypasses} where attackers prepend benign SQL/text so the malicious tail is clipped prior to inference; and (3) unguarded syntax-tree parsers suffer Algorithmic Complexity Denial-of-Service (DoS) under multi-kilobyte floods or deeply nested parentheses.
\end{itemize}

Rather than claiming universal dominance across every axis, this work formulates serverless SQLi defense as a \textbf{Pareto trade-off} among detection fidelity, single-vCPU latency, and adversarial resilience. Figure~\ref{fig:v2_arch} presents the unified architectural pipeline and evaluation campaign of \textbf{CASCADE-SQL}.

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig1_v2_clean_architecture.pdf}
  \caption{CASCADE-SQL unified architectural framework and V2 Pareto evaluation campaign: (Phase 1--2) canonical AST template-isolated corpus and offline UINT8 ONNX quantization, (Pre-Parser Layer) bounded $8$~KB and $64$-depth DoS guard with per-parameter URL decoding, and (Phase 3) strided multi-window CNN-BiLSTM fast filtering coupled with selective \texttt{sqlglot} AST + Self-Attention verification.}
  \label{fig:v2_arch}
\end{figure}

The primary contributions of this study are:
\begin{enumerate}
  \item \textbf{Prefix-Padding Truncation Defense \& Bounded Pre-Parser Guard:} Demonstrates that fixed 256-byte neural detectors collapse to $0.00\%$ recall under $256$--$4,096$~B benign prefix padding, resolving this vulnerability via strided multi-window max-pooling ($W=256$~B, $S=192$~B) paired with an $O(1)$/$O(L_{\max})$ pre-parser DoS guard ($8,192$~B ceiling, parenthesis depth $\le 64$). Standard unpadded queries ($\le 256$~B) execute in \VTwoStridedMeanMs{}~ms mean latency (\VTwoSingleWinMeanMs{}~ms in single-window fast mode), while multi-kilobyte padded inputs scale linearly $O(K)$.
  \item \textbf{Zero-Leakage, External OOD, Cross-Dialect, and LOFO Rigor:} Following Arp et al.~\cite{arp2022dos_donts} and Pendlebury et al.~\cite{pendlebury2019tesseract}, all \VTwoTotalCorpus{} primary queries are isolated into $42,667$ canonical \texttt{sqlglot} AST templates ($0\%$ cross-split template overlap) and validated via 5-fold group cross-validation, 5-seed initialization stability, 100:1 imbalanced traffic, three unseen external OOD suites (Spider/WikiSQL, PayloadsAllTheThings, WordPress/Django), and four Leave-One-Attack-Family-Out (LOFO) retraining splits.
  \item \textbf{High-Budget Adaptive ($B \le 1,000$), White-Box, Calibration, and SHAP Verification:} Evaluates 10 \texttt{sqlmap} tamper scripts (worst-case recall), $200,000$-query grey-box WAF-A-MoLE evolutions ($B=1,000$), white-box router-aware threshold depression ($B=200$), leak-free adversarial fine-tuning (\VTwoAdvTrainAsrPct{} ASR), 15-bin probability calibration ($\text{ECE}=\VTwoCascadeECE{}$), Stage-2 fault policies, and KernelSHAP structural AST attributions.
\end{enumerate}

\section{Related Work}
\label{sec:related}
Table~\ref{tab:v2_related_work} contrasts CASCADE-SQL against representative SQLi defense families across split hygiene, external OOD validation, prefix-padding safety, adaptive security, and 1-vCPU footprint. Classical defenses enforced syntactic structure via instruction-set randomization (\texttt{SQLrand}) \cite{boyd2004sqlrand}, parse-tree validation \cite{buehrer2005parse}, formal command-token tracking \cite{su2006essence}, and kernel-level \texttt{iptables} filtering rules \cite{noiumkar2012iptables}. Where legacy or serverless applications cannot be refactored at the driver layer, inline proxies rely on OWASP ModSecurity CRS v4 \cite{owaspcrs2024} or LibInjection \cite{galbreath2013libinj}; however, Appelt et al.~\cite{appelt2018mlwaf} and Demetrio et al.~\cite{demetrio2020wafamole} showed that evolutionary comment/encoding mutations evade static signatures while complex analytical SQL induces high false-alarm rates.

Supervised ML approaches evolved from token-graph SVMs (\texttt{SQLiGoT}) \cite{kar2016sqligot} and MLPs \cite{tang2020sqli_mlp} to network-flow classifiers \cite{sharafaldin2018cicids,gimenez2010csic,crespo2023sqliv} and distilled Transformers \cite{sanh2019distilbert,alghawazi2022sqli_review}. Yet Arp et al.~\cite{arp2022dos_donts} documented widespread evaluation pitfalls in security ML, including random-split template leakage, uncalibrated rule/FP32 strawman baselines, absence of external OOD corpora, and omission of white-box/adaptive attacks \cite{demetrio2021adv_waf,pendlebury2019tesseract}. Early-exit cascades (\texttt{Viola-Jones} \cite{viola2001cascade}, \texttt{BranchyNet} \cite{teerapittayanon2016branchynet}, \texttt{DeeBERT} \cite{xin2020deebert}) further require calibrated probabilities \cite{guo2017calibration} so router thresholds remain reliable under distribution shift. CASCADE-SQL directly resolves these methodological and systems gaps.

\InputVTwoTable{tab0_v2_related_work.tex}

\section{Threat Model, Deployment Scope, and Cascaded Architecture}
\label{sec:method}
\subsection{Deployment Scope and Complementarity to Parameterized Queries}
CASCADE-SQL operates as an inline HTTP/JSON application-layer inspection proxy (deployed as a serverless sidecar or API gateway filter) positioned ahead of PostgreSQL and MySQL backends. Endpoints employing strict parameterized queries with static SQL templates do not require proxy inspection; CASCADE-SQL specifically protects legacy non-parameterized endpoints, dynamic identifier clauses (\texttt{ORDER BY}, dynamic table/schema routing), and raw ORM filters. Unlike native PostgreSQL (\texttt{pgwire}) or MySQL TCP wire-protocol proxies, HTTP payloads must be URL-decoded per key-value field prior to inspection so raw URL query delimiters (\texttt{\&}) are not misinterpreted as SQL bitwise operators.

\subsection{Adversarial Threat Model}
Three progressively stronger threat tiers are evaluated: (1) \emph{Obfuscation, Truncation \& DoS Adversaries} applying 10 \texttt{sqlmap} tamper scripts \cite{sqlmap2024}, MySQL versioned comments (\texttt{/*!50000...*/}), PostgreSQL typecasts, $12$--$64$~KB floods, $200$-level nested parentheses, and $256$--$4,096$~B benign prefix padding; (2) \emph{High-Budget Grey-Box Adversaries} observing Stage-1 confidence scores across up to $B=1,000$ evolutionary WAF-A-MoLE queries per payload ($200,000$ oracle queries); and (3) \emph{White-Box Router-Aware Adversaries} possessing complete knowledge of $(\tau_{\text{low}}, \tau_{\text{high}}, \tau_2)$, window stride $(W,S)$, and both Stage-1 and Stage-2 probability outputs.

\subsection{Bounded Multi-Window Routing, AST Verification, and Calibration}
Let $x$ be a decoded input string with UTF-8 byte length $L = |x|_{\text{UTF-8}}$ and maximum parenthesis nesting depth $\text{depth}(x)$. The deterministic pre-parser guard enforces $L_{\max}=8,192$~B and $D_{\max}=64$ before slicing safe-bound inputs into $K = \max(1, \lceil (L - W)/S \rceil + 1)$ overlapping byte windows $\{w_k\}_{k=1}^{K}$ ($W=256$~B, $S=192$~B, $64$~B overlap). Stage-1 (145,249 parameters: 48-D byte embedding, parallel $k \in \{3,5\}$ 1D convolutions, GELU, max-pooling, and BiLSTM, quantized to UINT8 ONNX) evaluates each window and aggregates $p_1^{\max}(x) = \max_{1 \le k \le K} p_1(w_k)$:
\begin{equation}
  \hat{y}(x) =
  \begin{cases}
    0 \text{ (Fast Allow)}, & \text{if } p_1^{\max}(x) \le \tau_{\text{low}}, \\
    1 \text{ (Fast Block)}, & \text{if } p_1^{\max}(x) \ge \tau_{\text{high}} \text{ and } K = 1, \\
    \mathbb{I}\!\left[p_2(x, d) \ge \tau_2 \;\lor\; p_1^{\max}(x) \ge 0.90\right], & \text{otherwise (Stage-2)}.
  \end{cases}
  \label{eq:cascade_router}
\end{equation}
Escalated inputs undergo canonical comment unwrapping before Stage-2 (106,177 parameters, UINT8 ONNX) parses $x$ under dialect $d \in \{\text{PostgreSQL}, \text{MySQL}\}$ via \texttt{sqlglot} \cite{sqlglot2024} to fuse 128 hotspot-centered structural token IDs (processed via two 4-head Self-Attention blocks) with a 24-dimensional AST anomaly vector $\mathbf{f}_{\text{struct}} \in \mathbb{R}^{24}$ including normalized byte length, nesting depth, Shannon character entropy $H(x) = -\sum_{c} p(c)\log_2 p(c)$, tautology subtrees, union-select transitions, stacked statements, and catalog/time-delay probes.

\begin{table}[!htbp]
\centering
\caption{Algorithm 1: Bounded Pre-Parser DoS Guard and Strided Cascaded Inference.}
\label{tab:algo_cascade}
\footnotesize
\renewcommand{\arraystretch}{1.12}
\begin{tabular}{p{0.96\textwidth}}
\toprule
\textbf{Input:} Decoded query/parameter $x$, dialect $d$, byte cap $L_{\max}=8192$, depth cap $D_{\max}=64$, window $(W=256, S=192)$, thresholds $(\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65, \tau_2=0.50)$, fault policy $\pi \in \{\text{FailClosed}, \text{FallbackS1}, \text{FailOpen}\}$. \\
\textbf{Output:} Decision $\hat{y} \in \{0, 1\}$ and audit route tag. \\
\midrule
1: \textbf{if} $|x|_{\text{UTF-8}} > L_{\max}$ \textbf{or} $\text{MaxParenDepth}(x) > D_{\max}$ \textbf{then return} $(1, \texttt{dos\_guard\_block})$ \\
2: Slice $x$ into $K = \max(1, \lceil (|x|_{\text{UTF-8}} - W)/S \rceil + 1)$ overlapping windows $\{w_1, \dots, w_K\}$ \\
3: Compute $p_1^{\max} \leftarrow \max_{1 \le k \le K} \text{Stage1\_ONNX\_INT8}(w_k)$ \\
4: \textbf{if} $p_1^{\max} \le \tau_{\text{low}}$ \textbf{then return} $(0, \texttt{fast\_allow})$ \\
5: \textbf{if} $p_1^{\max} \ge \tau_{\text{high}}$ \textbf{and} $K = 1$ \textbf{then return} $(1, \texttt{fast\_block})$ \\
6: \textbf{try:} $(\mathbf{t}_{128}, \mathbf{f}_{24}) \leftarrow \text{ExtractHotspotAST}(\text{UnwrapComments}(x), d)$;\; $p_2 \leftarrow \text{Stage2\_ONNX\_INT8}(\mathbf{t}_{128}, \mathbf{f}_{24})$ \\
7: \hspace{1.4em}\textbf{return} $(\mathbb{I}[p_2 \ge \tau_2 \lor p_1^{\max} \ge 0.90], \texttt{escalated\_stage2})$ \\
8: \textbf{except} \texttt{TimeoutOrParserFault}: \textbf{return} $\text{ApplyFaultPolicy}(\pi, p_1^{\max})$ \\
\bottomrule
\end{tabular}
\end{table}

Router thresholds $(\tau_{\text{low}}, \tau_{\text{high}})$ are calibrated exclusively on $\mathcal{D}_{\text{val}}$ via constrained expected-latency minimization:
\begin{equation}
  (\tau_{\text{low}}^*, \tau_{\text{high}}^*) = \arg\min_{0 < \tau_{\text{low}} < \tau_{\text{high}} < 1} \Big(\bar{T}_1 + \rho(\tau_{\text{low}}, \tau_{\text{high}})\bar{T}_2\Big) \quad \text{s.t.} \quad \text{FPR}_{\text{val}} \le \epsilon_{\text{FPR}}, \; \text{FNR}_{\text{val}} \le \epsilon_{\text{FNR}},
  \label{eq:router_opt}
\end{equation}
where $\rho(\tau_{\text{low}}, \tau_{\text{high}})$ denotes the validation gray-zone escalation fraction, yielding $(\tau_{\text{low}}^*=0.05, \tau_{\text{high}}^*=0.65, \tau_2=0.50)$. Table~\ref{tab:algo_cascade} summarizes the complete runtime execution procedure.

\section{Dataset Provenance and Experimental Protocol}
\label{sec:setup}
Table~\ref{tab:v2_provenance} documents exact provenance across \VTwoTotalCorpus{} deduplicated queries integrating \texttt{modified\_\allowbreak{}sql\_\allowbreak{}corpus} ($19,524$ benign SQL/ORM inputs and $11,319$ SQLi payloads) and \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} ($19,617$ SQLi payloads). Every query is normalized into a literal-masked canonical \texttt{sqlglot} AST template ($42,667$ unique templates) and partitioned via group-isolated splitting into Train ($34,553$), Validation ($5,987$), and Held-Out Test ($9,920$) with strictly $0.00\%$ cross-split template overlap.

\InputVTwoTable{tab1_v2_dataset_provenance.tex}

Model training ran on an \VTwoGpuModel{} GPU ($4.0$~GB VRAM, CUDA~12.4, PyTorch~2.6.0), while all CPU latency and FinOps evaluations executed single-threaded (\texttt{intra\_\allowbreak{}op\_\allowbreak{}num\_\allowbreak{}threads=\allowbreak{}1}) on {\small\texttt{\VTwoCpuModel{}}} ($12$ logical cores, $63.7$~GB RAM, Windows~11, Python~3.13.9) to match 1-vCPU serverless containers. Proportions report exact two-sided $95\%$ Clopper-Pearson intervals \cite{clopper1934confidence,hanley1983ifnothing}, composite metrics report $1,000$-round stratified bootstrap $95\%$ CIs \cite{saito2015prauc}, and paired tests report discordant pairs $(b,c)$ alongside exact/continuity-corrected McNemar \cite{mcnemar1947} and Wilcoxon signed-rank $p$-values \cite{wilcoxon1945}.

\section{Empirical Results and Analysis}
\label{sec:results}
\subsection{Reconciled Baselines, Latency Breakdown, and Analytical FinOps}
Tables~\ref{tab:v2_reconciled_sota} and~\ref{tab:v2_latency_breakdown} together with Figures~\ref{fig:v2_lat_cold} and~\ref{fig:v2_pareto_finops} evaluate all defense paradigms on the identical hardware session ($N=9,920$):
\begin{itemize}
  \item \textbf{Single-Window vs.\ Strided Multi-Window Reconciliation:} Single-window fast mode (\texttt{256B}) achieves \VTwoSingleWinMeanMs{}~ms mean latency ($p_{99}=\VTwoSingleWinPNNMs{}$~ms, F1 \VTwoSingleWinFOne{}, obfuscated recall \VTwoSingleWinAdvRecallPct{}), while default Hardened Strided mode ($W=256, S=192$) achieves \VTwoStridedMeanMs{}~ms ($p_{99}=\VTwoStridedPNNMs{}$~ms, F1 \VTwoStridedFOne{}, obfuscated recall \VTwoStridedAdvRecallPct{}; $b=0, c=1, p=1.0$). Table~\ref{tab:v2_latency_breakdown} and Figure~\ref{fig:v2_lat_cold}(b) further separate warm worker ONNX session loading ($20.43 \pm 1.38$~ms) from full fresh OS process cold start ($\VTwoFullProcColdMs{}$~ms).
  \item \textbf{Fair OWASP CRS v4 Tuning \& Pure \texttt{sqlglot} Baseline:} CRS v4 executes $7.8\times$--$16.2\times$ faster ($0.089$~ms at PL2; $0.043$~ms at PL1) than CASCADE-SQL, but incurs $28.66\%$ test FPR at PL2 (F1 $0.8659$) or drops to $0.8275$ F1 when tuned to PL1 ($2.04\%$ FPR). Pure non-ML \texttt{sqlglot} validation runs in $0.135$~ms ($0.00\%$ ORM SQL FPR) but suffers $18.15\%$ FPR on unquoted parameter fragments ($b=1246, c=4, p < 10^{-99}$).
  \item \textbf{Quantized ONNX INT8 Transformer & FinOps Pareto Frontier:} Against a dynamically quantized \textbf{ONNX INT8 4-layer Subword Transformer} (\VTwoTfIntEightMeanMs{}~ms, \VTwoTfIntEightSizeKB{}~KB, F1 $0.9976$), Hardened CASCADE-SQL ($721.8$~KB) runs $\VTwoSpeedupVsTfIntEight{}$ faster, achieves superior clean-test accuracy ($b=21, c=3, p=0.0003$), and cuts analytical Cloud Run Tier-1 vCPU/GiB-second compute costs by \VTwoSavingsVsTfIntEightPct{} (\VTwoCostStridedUSD{} vs.\ \VTwoCostTfIntEightUSD{} per $10^6$ requests; Figure~\ref{fig:v2_pareto_finops}).
\end{itemize}

\InputVTwoTable{tab2_v2_reconciled_sota_and_finops.tex}
\InputVTwoTable{tab8_v2_latency_and_coldstart_breakdown.tex}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig2_v2_latency_and_coldstart.pdf}
  \caption{(a) Single-vCPU per-query latency quantiles ($p_{50}$, Mean, $p_{99}$) across rule, parser, quantized Transformer, and CASCADE-SQL modes ($N=9,920$); (b) warm Python worker ONNX INT8 session load versus full fresh OS subprocess cold-start time.}
  \label{fig:v2_lat_cold}
\end{figure}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig3_v2_pareto_and_finops.pdf}
  \caption{(a) Accuracy--latency Pareto frontier illustrating CASCADE-SQL's operating point relative to rule WAFs and quantized Transformers; (b) analytical serverless vCPU/GiB-second compute cost per $10^6$ requests.}
  \label{fig:v2_pareto_finops}
\end{figure}

\subsection{External OOD, LOFO, Cross-Dialect, 100:1 Skew, and 5-Fold CV}
Tables~\ref{tab:v2_ood_and_lofo} and~\ref{tab:v2_imbalance_dialect_cv} alongside Figure~\ref{fig:v2_cv_heatmap} verify generalization across unseen schemas, dialects, attack families, and extreme class imbalance:
\begin{enumerate}
  \item \textbf{Three External OOD Benchmarks:} Zero-shot evaluation yields \VTwoOODOneFprPct{} FPR ($4/3,000$) on unseen Spider/WikiSQL queries (vs.\ CRS $47.10\%$), \VTwoOODTwoRecallPct{} recall ($733/775$) on external \texttt{Payloads\-All\-The\-Things} SQLi payloads (vs.\ CRS $90.58\%$), and \VTwoWPWhereOneFprPct{} FPR ($0/300$, $[0.00\%, 1.22\%]$) on WordPress \texttt{WP\_\allowbreak{}Query} (\texttt{WHERE 1=1}) statements (vs.\ CRS $100.00\%$). Stress-testing unseen PostgreSQL \texttt{JSONB @>} operators mixed with dense SQL-homograph prose exposes $13.30\%$ OOD FPR ($266/2,000$), highlighting where domain adaptation is needed.
  \item \textbf{Leave-One-Attack-Family-Out (LOFO):} Excluding an entire Halfond attack family from training and retraining both stages from scratch yields $99.26\%$ (Union), $99.84\%$ (Time-blind), $99.57\%$ (Error/Stacked), and $97.92\%$ (Boolean tautology) zero-shot recall (AUROC $0.9977$--$0.9999$).
  \item \textbf{100:1 Skew, Cross-Dialect Transfer, and 5-Fold GroupKFold CV:} Under 100:1 realistic benign-to-attack skew ($N=3,737$), CASCADE-SQL sustains $94.87\%$ precision ($0.9737$ F1) versus $3.32\%$ precision for CRS v4 (Table~\ref{tab:v2_imbalance_dialect_cv}). Across 5-fold template-disjoint cross-validation ($N=50,460$), CASCADE-SQL achieves $0.9989 \pm 0.0002$ F1 and a broad high-F1 plateau around $(\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65)$ (Figure~\ref{fig:v2_cv_heatmap}).
\end{enumerate}

\InputVTwoTable{tab3_v2_external_ood_and_lofo.tex}
\InputVTwoTable{tab11_v2_cross_dialect_imbalance_and_5fold.tex}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig8_v2_cv_and_threshold_heatmap.pdf}
  \caption{(a) Out-of-fold F1, Recall, and ROC-AUC stability across 5-fold group-isolated cross-validation ($N=50,460$); (b) validation F1 sensitivity surface across router thresholds $(\tau_{\text{low}}, \tau_{\text{high}})$.}
  \label{fig:v2_cv_heatmap}
\end{figure}

\subsection{Prefix-Padding Truncation Recovery and High-Budget Adaptive Security}
Table~\ref{tab:v2_padding_and_dos} and Figure~\ref{fig:v2_padding} demonstrate that naive 256-byte truncation drops from $99.70\%$ recall at $0$~B prefix to $0.00\%$ recall across $256$--$4,096$~B benign prefixes, whereas strided multi-window scanning ($W=256, S=192$) maintains $99.10\%$--$100.00\%$ recall while scaling linearly in latency ($1.80$~ms at $512$~B up to $24.03$~ms at $4,096$~B).

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig4_v2_prefix_padding_scaling.pdf}
  \caption{(a) Elimination of 256-byte prefix-padding truncation bypasses via strided multi-window max-pooling ($n=1,000$ per tier); (b) corresponding $O(K)$ linear latency scaling across multi-kilobyte padded inputs.}
  \label{fig:v2_padding}
\end{figure}

Across 10 \texttt{sqlmap} tamper scripts ($n=1,000$), CASCADE-SQL achieves \VTwoSqlmapMeanPct{} mean recall, \VTwoSqlmapWorstSinglePct{} worst-case single-script recall (\texttt{space2ctrl\_\allowbreak{}whitespace}), and \VTwoSqlmapJointWorstPct{} simultaneous 10-script worst-case recall. In Table~\ref{tab:v2_adaptive_whitebox_advtrain} and Figure~\ref{fig:v2_cal_adv}(b), evolutionary grey-box WAF-A-MoLE ($N=200$) plateaus at $B=1,000$ ($200,000$ queries) at \VTwoGreyBoxBOneKRecallPct{} recall (\VTwoGreyBoxBOneKAsrPct{} ASR vs.\ $8.5\%$ Stage-1 standalone; $(b=6, c=0), p=0.0313$; on the earlier $N=400, B=100$ sample, $(b=58, c=2)$ yielded $\chi^2_{\text{cc}}=50.42$, $p=1.24\times 10^{-12}$). White-box router-aware attacks ($B=200$) achieve \VTwoWhiteBoxAsrPct{} ASR ($8/200$: $7$ Fast-Allow escapes depressing $p_1^{\max} \le 0.05$ and $1$ Stage-2 evasion). Leak-free adversarial fine-tuning reduces both $B=1,000$ grey-box and $B=200$ white-box ASRs to \VTwoAdvTrainAsrPct{} (clean test F1 $0.9984$, FPR $0.32\%$).

\InputVTwoTable{tab4_v2_adaptive_whitebox_advtrain.tex}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig5_v2_calibration_and_adaptive_b1000.pdf}
  \caption{(a) 15-bin probability calibration reliability diagram ($N=9,920$, Stage-1 $\text{ECE}=\VTwoStageOneECE{}$); (b) evolutionary grey-box WAF-A-MoLE recall up to $B=1,000$ queries/payload and recovery via adversarial fine-tuning.}
  \label{fig:v2_cal_adv}
\end{figure}

\subsection{Ablation, Multi-Seed, Calibration, Fault Modes, SHAP, and Live HTTP Proxy}
Tables~\ref{tab:v2_seeds_calibration_failmodes}, \ref{tab:v2_ablation}, and~\ref{tab:v2_shap_ast} alongside Figure~\ref{fig:v2_shap_dos} validate internal architectural mechanics:
\begin{itemize}
  \item \textbf{Quantization Parity & Component Ablation (Table~\ref{tab:v2_ablation}):} Dynamic UINT8 ONNX quantization yields $0$ discordant predictions against FP32 across all $9,920$ test queries ($p=1.0000$) while significantly accelerating inference (Wilcoxon $p < 10^{-80}$). Removing canonical comment unwrapping degrades obfuscated SQLi recall from $99.59\%$ to $97.74\%$ (McNemar $p < 10^{-4}$).
  \item \textbf{5-Seed Stability, Calibration, Fault Policies & Error Catalog (Table~\ref{tab:v2_seeds_calibration_failmodes}):} Five random seeds yield $\VTwoFiveSeedFOne{}$ F1, full-cascade calibration achieves $\text{ECE}=\VTwoCascadeECE{}$ ($0.02370$ OOD SQL), and a Stage-2 \emph{Fail-Closed} fault policy retains $99.87\%$ recall with $99.63\%$ benign availability. Inspecting all $12$ test errors ($3$ FPs, $9$ FNs) shows FPs arise from unescaped apostrophes (\texttt{estic o'neil}), long \texttt{CREATE TABLE} DDL, and \texttt{us}, while FNs (\texttt{distinct}, \texttt{insert}, \texttt{truncate}) stem from isolated single-keyword label noise in \texttt{modified\_\allowbreak{}sql\_\allowbreak{}corpus}.
  \item \textbf{SHAP Attributions, Pre-Parser DoS Guard & Live HTTP Concurrency (Tables~\ref{tab:v2_padding_and_dos}, \ref{tab:v2_live_http_concurrency}, \ref{tab:v2_shap_ast}; Figures~\ref{fig:v2_http_conc}--\ref{fig:v2_shap_dos}):} KernelSHAP \cite{lundberg2017shap} confirms structural syntax anomalies govern Stage-2 gray-zone decisions, while the pre-parser guard blocks $64$~KB floods and $200$-depth parenthesis bombs in $0.0008$--$0.0015$~ms (Figure~\ref{fig:v2_shap_dos}). Under live \texttt{FastAPI}/\texttt{Uvicorn} HTTP load ($3,200$ requests, Little's Law \cite{little1961law} verified), CASCADE-SQL sustains $549.0$~RPS at $0.00\%$ 5xx errors; at $C=100$, tail latency ($p_{99}=815.90$~ms) reflects single-worker Python ASGI HTTP/JSON socket queueing ($147.77$~ms mean) rather than AI inference ($2.55$~ms mean; Figure~\ref{fig:v2_http_conc}).
\end{itemize}

\InputVTwoTable{tab5_v2_seeds_calibration_failmodes.tex}
\InputVTwoTable{tab9_v2_ablation_and_quantization.tex}
\InputVTwoTable{tab10_v2_shap_ast_attributions.tex}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig7_v2_shap_and_dos_resilience.pdf}
  \caption{(a) Top-8 global Stage-2 structural AST feature attributions via \texttt{shap.KernelExplainer}; (b) pre-parser DoS guard processing latency versus unguarded AST parsing on megapayload and recursion bombs.}
  \label{fig:v2_shap_dos}
\end{figure}

\InputVTwoTable{tab6_v2_padding_and_dos.tex}
\InputVTwoTable{tab7_v2_live_http_concurrency.tex}

\begin{figure}[!htbp]
  \centering
  \IncludeVTwoFig{width=0.95\textwidth}{fig6_v2_live_http_concurrency.pdf}
  \caption{(a) Live HTTP ASGI proxy sustained throughput (RPS) and end-to-end $p_{99}$ latency across concurrency tiers $C \in \{1, 10, 50, 100\}$; (b) OpenTelemetry span decomposition showing Python ASGI HTTP/JSON queueing overhead versus CASCADE-SQL AI inference.}
  \label{fig:v2_http_conc}
\end{figure}

\section{Limitations}
\label{sec:limitations}
Five practical boundaries govern deployment: (1) frozen recall drops to $94.5\%$--$96.0\%$ under high-budget grey-box ($B=1,000$) and white-box comment-stuffing attacks unless paired with 403 rate-limiting and periodic adversarial fine-tuning; (2) sub-millisecond inference holds strictly for standard queries ($\le 256$~B), scaling linearly to $24.03$~ms at $4,096$~B; (3) unseen PostgreSQL \texttt{JSONB @>} + SQL-homograph prose ($13.30\%$ OOD FPR) and unsplit raw URL query strings (\texttt{\&}) require domain adaptation and per-parameter decoding; (4) evaluation employs an HTTP/ASGI proxy and analytical Cloud Run vCPU-second formulas rather than native \texttt{pgwire}/MySQL TCP wire-protocol proxying or multi-region production billing invoices; and (5) CASCADE-SQL complements rather than replaces parameterized queries.

\section{Conclusion}
\label{sec:conclusion}
Pairing a bounded pre-parser DoS guard with strided multi-window character filtering and selective dialect-aware AST verification establishes an effective Pareto trade-off for serverless SQLi defense---eliminating 256-byte prefix-padding bypasses and executing $\VTwoSpeedupVsTfIntEight{}$ faster than quantized ONNX INT8 Transformers across template-disjoint, external OOD, Cross-Dialect, and LOFO benchmarks.

\section*{Responsible Disclosure and Ethics Statement}
All SQLi payloads and evolutionary mutation operators derive strictly from public benchmarks and open-source penetration-testing tools (\texttt{WAF-A-MoLE} \cite{demetrio2020wafamole} and \texttt{sqlmap} \cite{sqlmap2024}), introducing no offensive exploit primitives beyond existing public frameworks. All experiments ran exclusively in isolated local testbeds without human participants or personally identifiable information.

\section*{Data and Code Availability}
Source code, \texttt{Dockerfile}, single-command reproduction (\texttt{reproduce\_\allowbreak{}v2\_\allowbreak{}all.py}), template-isolated splits, external OOD suites, UINT8 ONNX models, raw JSON logs, and SHA-256 manifests reproducing all 12 data tables and 8 figures are available at \url{https://github.com/preecha-msu/CASCADE-SQL} (branch \texttt{v2-main}, tag \texttt{v2.0.0}).

\section*{CRediT Authorship Contribution Statement}
\textbf{Preecha Noiumkar:} Conceptualization, Methodology, Software, Data Curation, Formal Analysis, Investigation, Resources, Visualization, Writing -- Original Draft, Writing -- Review \& Editing, Project Administration, Funding Acquisition.

\section*{Declaration of Competing Interest}
Preecha Noiumkar reports institutional employment and research grant support from Mahasarakham University, and declares no other competing interests.

\section*{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}
During preparation of this work, the author used a generative AI assistant for \LaTeX{} macro structuring, copy-editing, and verification script refactoring. The author reviewed, executed, verified, and edited all code, logs, citations, and prose, taking full responsibility for the publication.

\section*{Funding and Acknowledgments}
This research project was financially supported by Mahasarakham University.

\sloppy
\bibliographystyle{elsarticle-num}
\bibliography{references}
\end{document}
"""
    (MANU / "main.tex").write_text(main_tex, encoding="utf-8", newline="\n")


def compile_and_verify_zero_defects() -> dict:
    main_txt = (MANU / "main.tex").read_text(encoding="utf-8")

    # Assert all 12 external tables + 8 figures are embedded in main.tex
    inc_tabs = re.findall(r"\\InputVTwoTable\{([^}]+)\}", main_txt)
    inc_figs = re.findall(r"\\IncludeVTwoFig\{[^}]+\}\{([^}]+)\}", main_txt)
    assert len(set(inc_tabs)) == 12, f"Expected 12 unique V2 tables in main.tex, found {len(set(inc_tabs))}: {inc_tabs}"
    assert len(set(inc_figs)) == 8, f"Expected 8 unique V2 figures in main.tex, found {len(set(inc_figs))}: {inc_figs}"

    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    assert pdflatex is not None, "pdflatex not found"

    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl", "main.pdf"):
        for f in MANU.glob(pat):
            f.unlink()

    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)
    if bibtex:
        subprocess.run([bibtex, "main"], cwd=str(MANU), capture_output=True, timeout=45, check=True)
        subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)

    log_txt = (MANU / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef_refs = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", log_txt)
    undef_cites = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", log_txt)
    overfull_pts = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfull_pts if x > 3.0]
    pages_m = re.search(r"Output written on main\.pdf \((\d+) pages", log_txt)
    pages = int(pages_m.group(1)) if pages_m else 0

    assert len(undef_refs) == 0, f"Undefined LaTeX references: {undef_refs}"
    assert len(undef_cites) == 0, f"Undefined LaTeX citations: {undef_cites}"
    assert len(severe_overfull) == 0, f"Overfull hbox > 3pt detected: {severe_overfull}"

    out_pdf = ROOT / "CASCADE-SQL_Manuscript_V2.pdf"
    shutil.copy2(MANU / "main.pdf", out_pdf)

    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl"):
        for f in MANU.glob(pat):
            f.unlink()

    return {
        "pdf_file": out_pdf.name,
        "pages": pages,
        "size_bytes": out_pdf.stat().st_size,
        "sha256": sha256_of(out_pdf),
        "embedded_v2_tables": len(set(inc_tabs)),
        "embedded_algorithm_box": 1,
        "embedded_v2_figures": len(set(inc_figs)),
        "undefined_references": len(undef_refs),
        "undefined_citations": len(undef_cites),
        "overfull_boxes_gt_3pt": len(severe_overfull),
        "max_overfull_pt": max(overfull_pts, default=0.0),
    }


def repackage_all_v2_zips(pdf_report: dict) -> dict:
    for z in (MANU_V2_ZIP, FULL_V2_ZIP):
        if z.exists():
            z.unlink()

    hashes = {}
    with zipfile.ZipFile(MANU_V2_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(MANU.glob("*")):
            if fp.is_file() and fp.suffix in (".tex", ".bib", ".pdf"):
                zf.write(fp, arcname=fp.name)
                hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(TAB_V2.glob("*.tex")):
            zf.write(fp, arcname=f"tables_latex_v2/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(FIG_V2.glob("*.pdf")):
            zf.write(fp, arcname=f"figures_pdf_v2/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)

    manu_cnt = verify_zip_read_only(MANU_V2_ZIP)

    manifest = {
        "version": "2.0.2-complete-8figs-12tables",
        "release_tag": "CASCADE-SQL_V2",
        "git_branch": "v2-main",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pdf_verification": pdf_report,
        "manuscript_v2_zip_entries": manu_cnt,
        "manuscript_v2_zip_sha256": sha256_of(MANU_V2_ZIP),
        "artifacts_sha256": hashes,
    }
    MANIFEST_V2.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    SHA256_V2.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    skip_pfx = (".git/", "__pycache__/", "01_datasets/raw/", "02_models_colab/checkpoints/")
    with zipfile.ZipFile(FULL_V2_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf_all:
        for fp in sorted(ROOT.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(ROOT).as_posix()
            if rel in ("CASCADE-SQL_V2.zip", "CASCADE-SQL_V1.zip") or "__pycache__" in rel:
                continue
            if rel.endswith((".pyc", ".bak", ".npz")) or any(rel.startswith(p) for p in skip_pfx):
                continue
            zf_all.write(fp, arcname=f"CASCADE-SQL-V2/{rel}")

    full_cnt = verify_zip_read_only(FULL_V2_ZIP)

    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_zip_sha = sha256_of(V1_ROOT / "CASCADE-SQL_V1.zip")
    assert v1_head == EXPECTED_V1_HEAD and v1_zip_sha == EXPECTED_V1_ZIP_SHA256

    return {
        "manuscript_v2_zip_entries": manu_cnt,
        "manuscript_v2_zip_sha256": sha256_of(MANU_V2_ZIP),
        "full_v2_zip_entries": full_cnt,
        "full_v2_zip_sha256": sha256_of(FULL_V2_ZIP),
        "v1_untouched": True,
    }


if __name__ == "__main__":
    # main.tex already written & sanitized
    pdf_rep = compile_and_verify_zero_defects()
    zip_rep = repackage_all_v2_zips(pdf_rep)
    print(json.dumps({
        "status": "V2_FULL_8FIGS_12TABLES_VERIFIED",
        "pdf_audit": pdf_rep,
        "zip_audit": zip_rep,
    }, indent=2))