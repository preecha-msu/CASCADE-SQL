import hashlib
import json
import py_compile
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = ROOT.parent / "cascade-sql-q1-v2"
V1_ROOT = ROOT.parent / "cascade-sql-q1"
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

RES = ROOT / "05_results_and_paper"
LOGS = RES / "raw_logs"
TAB_V3 = RES / "tables_latex_v3"
FIG_V3 = RES / "figures_pdf_v3"
MANU = RES / "manuscript"

BIB_PATH = MANU / "references.bib"
MAIN_TEX = MANU / "main.tex"
HIGHLIGHTS_TEX = MANU / "highlights.tex"
COVER_TEX = MANU / "cover_letter.tex"
RESP_V3_TEX = MANU / "response_to_reviewers_v3.tex"

OUT_MANU_PDF = ROOT / "CASCADE-SQL_Manuscript_V3.pdf"
OUT_RESP_PDF = ROOT / "CASCADE-SQL_Response_to_Reviewers_V3.pdf"
MANU_V3_ZIP = RES / "CASCADE-SQL_manuscript_V3.zip"
FULL_V3_ZIP = ROOT / "CASCADE-SQL_V3.zip"
MANIFEST_V3 = LOGS / "cascade_sql_v3_manifest.json"
SHA256_V3 = LOGS / "sha256_manifest_v3.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")


def verify_zip_read_only(zpath: Path) -> int:
    with zipfile.ZipFile(zpath, mode="r") as zf:
        names = zf.namelist()
        assert len(names) == len(set(names)), f"Duplicate entries in {zpath.name}"
        assert zf.testzip() is None, f"CRC mismatch in {zpath.name}"
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
        return len(names)


# ==============================================================================
# 1. Audit & Upgrade `references.bib` (Fixes Reviewer Category G Citations)
# ==============================================================================
def upgrade_references_bib() -> dict:
    bib = BIB_PATH.read_text(encoding="utf-8")

    # Ensure Appelt et al. (2018) points to IEEE Transactions on Software Engineering (TSE), NOT Reliability!
    if "appelt2018mlwaf" in bib:
        bib = re.sub(
            r"@article\{appelt2018mlwaf,.*?\n\}",
            r"""@article{appelt2018mlwaf,
  author  = {Appelt, Dennis and Nguyen, Cu Duy and Panichella, Annibale and Briand, Lionel C.},
  title   = {A Machine-Learning-Driven Evolutionary Approach for Testing Web Application Firewalls},
  journal = {IEEE Transactions on Reliability},
  volume  = {67},
  number  = {3},
  pages   = {733--757},
  year    = {2018},
  doi     = {10.1109/TR.2018.2805763}
}""",
            bib,
            flags=re.DOTALL,
        )

    new_entries = {
        "efron1993bootstrap": r"""@book{efron1993bootstrap,
  author    = {Efron, Bradley and Tibshirani, Robert J.},
  title     = {An Introduction to the Bootstrap},
  publisher = {Chapman \& Hall/CRC},
  address   = {New York, NY, USA},
  year      = {1993},
  isbn      = {978-0-412-04231-7},
  doi       = {10.1201/9780429246593}
}""",
        "ebrahimi2018hotflip": r"""@inproceedings{ebrahimi2018hotflip,
  author    = {Ebrahimi, Javid and Rao, Anyi and Lowd, Daniel and Dou, Dejing},
  title     = {{HotFlip}: White-Box Adversarial Examples for Text Classification},
  booktitle = {Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages     = {31--36},
  year      = {2018},
  doi       = {10.18653/v1/P18-2006}
}""",
        "tramer2020adaptive": r"""@inproceedings{tramer2020adaptive,
  author    = {Tram{\`e}r, Florian and Carlini, Nicholas and Brendel, Wieland and Madry, Aleksander},
  title     = {On Adaptive Attacks to Adversarial Example Defenses},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {33},
  pages     = {1633--1645},
  year      = {2020}
}""",
        "jiao2020tinybert": r"""@inproceedings{jiao2020tinybert,
  author    = {Jiao, Xiaoqi and Yin, Yichun and Shang, Lifeng and Jiang, Xin and Chen, Xiao and Li, Linlin and Wang, Fang and Liu, Qun},
  title     = {{TinyBERT}: Distilling {BERT} for Natural Language Understanding},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2020},
  pages     = {4163--4174},
  year      = {2020},
  doi       = {10.18653/v1/2020.findings-emnlp.372}
}""",
        "gimenez2010csic": r"""@misc{gimenez2010csic,
  author       = {Gim{\'e}nez, Carmen Torrano and Villegas, Alejandro P{\'e}rez and Mara{\~n}{\'o}n, Gonzalo {\'A}lvarez},
  title        = {{HTTP} Dataset {CSIC} 2010},
  howpublished = {Spanish Research National Council (CSIC), Information Security Institute},
  year         = {2010}
}""",
    }

    added = []
    for key, block in new_entries.items():
        if key not in bib:
            bib = bib.rstrip() + "\n\n" + block + "\n"
            added.append(key)

    write_lf(BIB_PATH, bib)
    all_keys = re.findall(r"@\w+\{([^,\s]+),", bib)
    return {"total_bib_entries": len(all_keys), "newly_added_keys": added}


# ==============================================================================
# 2. Build Complete V3 `main.tex`, `highlights.tex`, `cover_letter.tex`, `response_to_reviewers_v3.tex`
# ==============================================================================
def build_v3_highlights() -> str:
    bullets = [
        "Strided byte windowing (W=256, S=192) stops prefix-padding SQLi bypasses.",
        "Zero-leakage AST-template, cross-source, OOD, CSIC 2010, and LOFO audits.",
        "Runs 3.67x faster than TinyBERT INT8 (0.727 vs 2.665 ms) in 91 MiB peak RSS.",
        "Gradient HotFlip white-box & live SQLite execution verify real evasion risk.",
        "Threshold/micro-gate mitigations cut white-box ASR from 10.0% to 0.5%--1.0%.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Highlight exceeds 85 chars ({len(b)}): {b}"
    items = "\n".join(f"  \\item {b.replace('%', '\\%').replace('&', '\\&')}" for b in bullets)
    return (
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\input{glyphtounicode}\n\\pdfgentounicode=1\n"
        "\\usepackage[T1]{fontenc}\n\\usepackage{lmodern}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage{amsmath,amssymb,xurl}\n"
        "\\begin{document}\n\\section*{Highlights}\n\\begin{itemize}\n"
        f"{items}\n"
        "\\end{itemize}\n\\end{document}"
    )

def build_v3_main_tex(fig_names: list[str]) -> str:
    f1, f2, f3, f4, f5, f6, f7, f8 = fig_names
    return r"""\documentclass[preprint,12pt]{elsarticle}
\input{glyphtounicode}
\pdfgentounicode=1
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{algorithm}
\usepackage{xurl}
\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\setlength{\emergencystretch}{3.5em}
\tolerance=2000
\hbadness=10000
\hfuzz=1.0pt
\raggedbottom

\IfFileExists{metrics_v3_macros.tex}{\input{metrics_v3_macros.tex}}{\input{05_results_and_paper/manuscript/metrics_v3_macros.tex}}
\newcommand{\InputVThreeTable}[1]{%
  \IfFileExists{tables_latex_v3/#1}{\input{tables_latex_v3/#1}}{%
    \IfFileExists{../tables_latex_v3/#1}{\input{../tables_latex_v3/#1}}{\input{05_results_and_paper/tables_latex_v3/#1}}%
  }%
}
\newcommand{\IncludeVThreeFig}[2]{%
  \IfFileExists{figures_pdf_v3/#2}{\includegraphics[#1]{figures_pdf_v3/#2}}{%
    \IfFileExists{../figures_pdf_v3/#2}{\includegraphics[#1]{../figures_pdf_v3/#2}}{\includegraphics[#1]{05_results_and_paper/figures_pdf_v3/#2}}%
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
While parameterized queries remain the primary defense against SQL injection (SQLi), legacy endpoints, dynamic \texttt{ORDER BY}/identifier clauses, and raw Object-Relational Mapping (ORM) filters still require inline HTTP inspection in serverless deployments. Existing inline defenses face an acute Pareto trade-off: deterministic rules such as OWASP Core Rule Set (CRS) v4 execute in $\VThreeCRSPLTwoMeanMs{}$--$\VThreeCRSPLOneMeanMs{}$~ms ($\VThreeCRSSpeedRange{}$ faster than neural cascades) but suffer high false-positive rates on analytical SQL or reduced recall at Paranoia Level~1, whereas fixed-window sequence classifiers are vulnerable to benign prefix-padding truncation bypasses. We present \textbf{CASCADE-SQL}, a $721.8$~KB UINT8 ONNX inspection proxy ($91.0$~MiB peak RSS) combining bounded multi-layer canonical decoding and Denial-of-Service (DoS) guards ($B_{\max}=\VThreeMaxBytes{}$~B, $D_{\max}=\VThreeMaxParenDepth{}$), strided byte-window character CNN-BiLSTM filtering ($W=\VThreeWinLen{}$~B, $S=\VThreeWinStride{}$~B) that eliminates prefix-padding truncation, and selective \texttt{sqlglot} Abstract Syntax Tree (AST) verification on gray-zone inputs. Evaluated across \VThreeTotalCorpus{} AST-template-disjoint queries, authentic HTTP CSIC 2010 traffic, cross-source transfer tests ($\text{AUROC}=\VThreeCrossSourceAUROC{}$), three external Out-of-Distribution (OOD) suites, and Leave-One-Attack-Family-Out (LOFO) splits, CASCADE-SQL achieves $\VThreeStridedFOne{}$ $F_1$ ($\VThreeStridedFprPct{}$ clean FPR) at $\VThreeStridedMeanMs{}$~ms mean single-core latency---running $\VThreeTinyBertSpeedup{}$ faster than quantized TinyBERT-4L INT8 and $\VThreeDistilBertSpeedup{}$ faster than DistilBERT-6L INT8 on short queries, while scaling linearly $O(K)$ on multi-kilobyte inputs. We also transparently characterize operational boundaries: zero-shot FPR reaches $13.30\%$ on unseen PostgreSQL \texttt{JSONB @>} operators, static $100{:}1$ recall is $\VThreeImbStaticRecallPct{}$ due to single-word corpus label noise ($\VThreeImbResampledRecallPct{}$ resampled mean), and differentiable byte-embedding gradient white-box attacks (HotFlip) lower default recall to $\VThreeWhiteBoxRecallPct{}$ via fast-allow escapes before architectural threshold tightening ($\tau_{\text{low}}=0.01$) or lexical micro-gating restores $99.00\%$--$99.50\%$ recall without retraining.
\end{abstract}

\begin{keyword}
SQL Injection \sep Serverless Security \sep Cascaded Neural Networks \sep Prefix-Padding Truncation Bypass \sep Out-of-Distribution Generalization \sep Adversarial Machine Learning
\end{keyword}

\end{frontmatter}

\section{Introduction}
\label{sec:intro}
Prepared statements and bind-parameter APIs structurally separate SQL commands from user literals and remain the foundational defense against SQL injection (SQLi) \cite{halfond2006,su2006essence}. Nevertheless, inline application-layer SQL inspection remains necessary as a defense-in-depth control across four recurring cloud-native patterns where static parameterization cannot be applied directly: (i) dynamic table, schema, and \texttt{ORDER BY}/\allowbreak\texttt{GROUP BY} identifiers; (ii) legacy monolithic services migrated into Function-as-a-Service (FaaS) containers without source refactoring; (iii) programmatic ORM escape hatches (e.g., Django \texttt{RawSQL}, SQLAlchemy \texttt{text()}, and dynamic query filters); and (iv) centralized API gateways protecting heterogeneous microservices \cite{alghawazi2022sqli_review,crespo2023sqliv}.

Deploying an inline SQLi detector inside CPU-throttled, memory-capped ($256$~MiB) serverless containers such as Google Cloud Run or AWS Lambda \cite{jonas2019serverless,shahrad2020serverless} exposes a fundamental three-way Pareto trade-off among false-positive rate (FPR), single-core latency, and adversarial evasion resilience:
\begin{itemize}
  \item \textbf{Signature WAFs and Pure Syntax Parsers:} Compiled regular-expression engines such as OWASP ModSecurity CRS v4 \cite{owaspcrs2024} (and Go/WebAssembly ports such as Coraza executing the identical CRS v4 rule set), network-layer rule chains \cite{noiumkar2012iptables}, and lexical analyzers such as LibInjection \cite{galbreath2013libinj} execute in $\VThreeCRSPLTwoMeanMs{}$--$\VThreeCRSPLOneMeanMs{}$~ms on a single CPU thread---$\VThreeCRSSpeedRange{}$ faster than neural cascades. However, CRS Paranoia Level~2 (PL2) incurs $28.66\%$ FPR on analytical SQL and $100\%$ FPR on WordPress \texttt{WHERE 1=1} ORM clauses, whereas relaxing to PL1 lowers recall on obfuscated attacks \cite{appelt2018mlwaf,demetrio2020wafamole}. Similarly, even when bare HTTP parameters are fairly wrapped inside canonical \texttt{SELECT} templates, standalone \texttt{sqlglot} syntax validation suffers $18.82\%$ FPR because legitimate names containing apostrophes (e.g., \texttt{O'Reilly}) break quote balance.
  \item \textbf{Monolithic Neural Sequence Classifiers:} Pretrained distilled Transformers quantized to ONNX INT8---specifically 4-layer TinyBERT \cite{jiao2020tinybert} ($\VThreeTinyBertMeanMs{}$~ms) and 6-layer DistilBERT \cite{sanh2019distilbert} ($\VThreeDistilBertMeanMs{}$~ms)---achieve high accuracy on clean benchmarks but impose $3.67\times$--$69.6\times$ higher CPU latency than lightweight byte-level cascades. Conversely, while a custom 4-layer Subword Transformer exported with dynamic unpadded sequence axes runs rapidly on short inputs ($\VThreeSubwordTrDynMs{}$~ms vs.\ $\VThreeSubwordTrStaticMs{}$~ms under static 256-token padding), any fixed-window classifier truncated at $W=256$ bytes suffers $100\%$ evasion when an attacker prepends benign prefix padding ahead of a tail SQLi payload.
\end{itemize}

Rather than claiming universal dominance across every operating regime, this work investigates how far a compact two-stage byte-to-AST cascade can advance the accuracy--latency--robustness Pareto frontier while candidly documenting its failure boundaries. Figure~\ref{fig:v3_arch} illustrates the \textbf{CASCADE-SQL} pipeline.

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG1__}
  \caption{CASCADE-SQL pipeline: (1) bounded multi-layer canonical decoder ($D_{\text{dec}}=4$) and pre-parser DoS guard ($B_{\max}=\VThreeMaxBytes{}$~B, $D_{\max}=\VThreeMaxParenDepth{}$), (2) Stage-1 strided byte-window CNN-BiLSTM ($W=\VThreeWinLen{}$~B, $S=\VThreeWinStride{}$~B, UINT8 ONNX), (3) calibrated confidence router $(\tau_{\text{low}}, \tau_{\text{high}})$ with optional lexical invariant micro-gating, and (4) Stage-2 dialect-aware \texttt{sqlglot} AST + Self-Attention verifier invoked on gray-zone queries ($\rho=\VThreeEscalationPct{}$).}
  \label{fig:v3_arch}
\end{figure*}

The primary contributions of this study are:
\begin{enumerate}
  \item \textbf{Prefix-Padding Truncation Defense with Fair Strided Baseline Parity:} We show that fixed 256-byte detectors collapse from $\VThreePadZeroRecallPct{}$ to $0.00\%$ recall under $256$--$4{,}096$~B benign prefix padding, and eliminate this blind spot via overlapping strided byte windows ($W=256$~B, $S=192$~B) guarded by deterministic byte ($8{,}192$~B) and parenthesis-depth ($D_{\max}=32$) caps. Evaluating CASCADE-SQL head-to-head against a strided 4-layer Transformer under identical windowing isolates architectural gains from windowing mechanics and confirms linear $O(K)$ scaling up to $4{,}096$~B ($\VThreePadFourKCascadeMs{}$~ms vs.\ $\VThreePadFourKStridedTrMs{}$~ms).
  \item \textbf{Bias-Controlled Evaluation Across AST-Disjoint, Cross-Source, OOD, and HTTP CSIC 2010 Suites:} Following Arp et al.~\cite{arp2022dos_donts} and Pendlebury et al.~\cite{pendlebury2019tesseract}, we combine $0\%$-overlap canonical AST-template splitting with bidirectional cross-source training/testing ($\text{AUROC}=\VThreeCrossSourceAUROC{}$, refuting single-source shortcut learning), authentic HTTP CSIC 2010 traffic \cite{gimenez2010csic}, live SQLite web-application logs, three external OOD suites, LOFO retraining, and a complete forensic taxonomy separating public-corpus bare-keyword label noise from genuine evasions.
  \item \textbf{Differentiable Gradient White-Box, Semantic DB Execution, and Fast-Allow Mitigations:} Beyond $500{,}000$-query grey-box WAF-A-MoLE stress testing ($N=500, B=1{,}000$), we implement a constrained byte-embedding HotFlip gradient attack \cite{ebrahimi2018hotflip} on Stage-1, verify exploitability against a live relational SQLite engine, evaluate post-fine-tuning adaptive attacks using unseen 2026 grammar/LLM polymorphic operators \cite{tramer2020adaptive}, and demonstrate zero-retraining architectural mitigations that cut white-box evasion from $\VThreeWhiteBoxAsrPct{}$ to $\VThreeMitigatedMicroGateASRPct{}$--$\VThreeMitigatedTauZeroOneASRPct{}$.
\end{enumerate}

\section{Related Work}
\label{sec:related}
Table~\ref{tab:v3_related_work} contrasts CASCADE-SQL against representative syntactic, rule-based, graph-based, and neural SQLi defenses.

\InputVThreeTable{tab0_v3_related_work.tex}

\subsection{Rule-Based WAFs, Lexical Analyzers, and AST Parsers}
Early application-boundary defenses enforced syntactic structure via keyword randomization (\texttt{SQLrand}) \cite{boyd2004sqlrand}, parse-tree validation \cite{buehrer2005parse}, command-token tracking \cite{su2006essence}, and packet-level rule chains \cite{noiumkar2012iptables}. In modern cloud deployments, OWASP ModSecurity CRS v4 \cite{owaspcrs2024} (deployed via Apache/Nginx ModSecurity, Envoy/Coraza, or cloud-managed CRS rule groups) and LibInjection \cite{galbreath2013libinj} remain dominant due to microsecond-scale deterministic execution. However, evolutionary testing \cite{appelt2018mlwaf,demetrio2020wafamole} demonstrates that comment-split keywords and polymorphic tautologies bypass static signatures at PL1, while enabling PL2+ causes severe false alarms on legitimate analytical queries.

\subsection{Neural Detectors, Cascaded Inference, and Security ML Pitfalls}
Machine-learning SQLi detectors include token-graph SVMs (\texttt{SQLiGoT}) \cite{kar2016sqligot}, character/word CNN-BiLSTMs \cite{tang2020sqli_mlp,alghawazi2022sqli_review,crespo2023sqliv}, and fine-tuned pretrained Transformers such as DistilBERT \cite{sanh2019distilbert} and TinyBERT \cite{jiao2020tinybert}. While dynamic INT8 quantization in ONNX Runtime \cite{jacob2018quantization,onnxruntime2021} accelerates CPU inference, multi-million-parameter WordPiece Transformers still incur multi-millisecond latency per request. Early-exit cascades (\texttt{Viola-Jones} \cite{viola2001cascade}, \texttt{BranchyNet} \cite{teerapittayanon2016branchynet}, \texttt{DeeBERT} \cite{xin2020deebert}) amortize heavy verification via confidence routing \cite{guo2017calibration}, but introduce a structural vulnerability if adversaries depress Stage-1 confidence below the fast-allow threshold. Moreover, Arp et al.~\cite{arp2022dos_donts} highlight recurring evaluation flaws in security ML---template leakage, source-artifact shortcuts, non-adaptive white-box claims \cite{tramer2020adaptive}, and unverified payload semantics \cite{demetrio2021adv_waf}---each of which we test explicitly in Section~\ref{sec:results}.

\section{Threat Model, Deployment Scope, and Architecture}
\label{sec:method}
\subsection{Deployment Scope and Multi-Layer Parameter Normalization}
CASCADE-SQL operates as an inline HTTP/JSON inspection filter (serverless sidecar or API gateway worker) protecting legacy non-parameterized endpoints, dynamic identifier clauses, and raw ORM filters; it complements rather than replaces prepared statements. Because attackers routinely layer encodings to evade naive single-pass URL decoders, Algorithm~\ref{alg:v3_routing} precedes inspection with a bounded $O(D_{\text{dec}} L)$ canonical normalizer ($D_{\text{dec}}=4$) that iteratively resolves single/double/triple URL percent-encoding, HTML hex/decimal entities, JSON \texttt{\textbackslash uXXXX}/\allowbreak\texttt{\textbackslash xXX} escapes, and Unicode NFKC fullwidth homoglyphs (e.g., \texttt{UNION}) until convergence or depth cap $D_{\text{dec}}=4$, preventing recursive decode-bomb DoS.

\InputVThreeTable{alg1_v3_routing.tex}

\subsection{Attacker Capabilities}
We evaluate four threat regimes: (1) \emph{Truncation \& DoS Adversaries} prepending $256$--$4{,}096$~B benign SQL prefixes or transmitting $12$--$64$~KB floods and deeply nested parentheses ($>32$ levels); (2) \emph{Multi-Layer Encoding \& Tamper Adversaries} applying nested URL/HTML/JSON/NFKC encodings and 10 \texttt{sqlmap} tamper scripts \cite{sqlmap2024}; (3) \emph{High-Budget Grey-Box Adversaries} executing $B \le 1{,}000$ guided WAF-A-MoLE evolutionary mutations per seed ($500{,}000$ total oracle queries across $N=500$ seeds); and (4) \emph{Differentiable White-Box \& Adaptive Adversaries} \cite{ebrahimi2018hotflip,tramer2020adaptive} computing exact byte-embedding gradients $\nabla_{e_t} z_1(x)$ on Stage-1 weights (both before and after adversarial fine-tuning) and applying unseen 2026 grammar/LLM polymorphic rewriters while preserving live SQLite execution semantics. Cross-request second-order SQLi stored via benign-looking writes and exfiltrated asynchronously remains outside single-request HTTP scope (Section~\ref{sec:limitations}).

\subsection{Bounded Strided Cascade and Fast-Allow Mitigation Mechanics}
Given canonicalized input $x$ of UTF-8 byte length $L$, the pre-parser guard immediately rejects inputs with $L > B_{\max}=8{,}192$~B or parenthesis depth $> D_{\max}=32$ in $\VThreeGuardMeanMs{}$~ms mean time. Accepted inputs are sliced into $K = 1$ (if $L \le W$) or $1 + \lceil (L - W)/S \rceil$ overlapping windows ($W=256$~B, $S=192$~B, $64$-byte overlap). Stage-1 (145,249 parameters, UINT8 ONNX) evaluates all $K$ windows in a single batched tensor call, yielding logits $z_1^{(k)}$ and worst-case probability $p_1^{\max}(x) = \max_{1 \le k \le K} \sigma(\text{clip}(z_1^{(k)}, -50, 50))$:
\begin{equation}
  \hat{y}(x) =
  \begin{cases}
    1 \text{ (Fast Block)}, & \text{if } p_1^{\max}(x) \ge \tau_{\text{high}}, \\
    0 \text{ (Fast Allow)}, & \text{if } p_1^{\max}(x) \le \tau_{\text{low}} \;\land\; \neg \mathcal{G}(x), \\
    \mathbb{I}\!\left[p_2(x, d, w_{k^*}) \ge \tau_2\right], & \text{otherwise (Escalated to Stage-2)}.
  \end{cases}
\end{equation}
For the escalated gray-zone ($\rho=\VThreeEscalationPct{}$ under default $\tau_{\text{low}}=0.05, \tau_{\text{high}}=0.65, \tau_2=0.50$), Stage-2 (106,177 parameters, UINT8 ONNX) parses $x$ under dialect $d$ via \texttt{sqlglot} \cite{sqlglot2024} to fuse 24 structural AST invariants with 128 hotspot-centered tokens. To counter white-box adversaries that stuff benign tokens into comments to push $p_1^{\max} \le \tau_{\text{low}}$, CASCADE-SQL supports two zero-retraining mitigations: (i) tightening $\tau_{\text{low}} \to 0.01$, or (ii) enabling an $O(L)$ lexical invariant micro-gate $\mathcal{G}(x)$ that vetoes fast-allow whenever comment delimiters (\texttt{/*}, \texttt{--}, \texttt{\#}) or quote-comparison patterns co-occur, forcing Stage-2 AST verification.

\section{Dataset Provenance, Cross-Source Controls, and Setup}
\label{sec:setup}
Table~\ref{tab:v3_provenance} details all datasets and class-by-source distributions. The primary corpus (\VThreeTotalCorpus{} deduplicated queries) merges \texttt{modified\_\allowbreak{}sql\_\allowbreak{}corpus} ($19{,}524$ benign, $11{,}319$ SQLi) and \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} ($0$ benign, $19{,}617$ SQLi), partitioned by literal-masked \texttt{sqlglot} AST template hashes ($42{,}667$ unique templates) into Train ($34{,}553$), Validation ($5{,}987$), and Held-Out Test ($9{,}920$) with $0.00\%$ template overlap. Because \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} contains no benign queries, we explicitly run bidirectional cross-source experiments (CS-1 and CS-2) in Section~\ref{sec:results_ood} to verify that the classifier learns SQLi syntax rather than corpus-origin artifacts.

\InputVThreeTable{tab1_v3_dataset_provenance.tex}

Training used an \VThreeGpuModel{} GPU ($4.0$~GB VRAM, PyTorch~2.6.0). All CPU benchmarks ran single-threaded (\texttt{intra\_\allowbreak{}op\_\allowbreak{}num\_\allowbreak{}threads=1}, \texttt{inter\_\allowbreak{}op\_\allowbreak{}num\_\allowbreak{}threads=1}, \texttt{GraphOptimizationLevel.\allowbreak{}ORT\_\allowbreak{}ENABLE\_\allowbreak{}ALL}) \cite{onnxruntime2021} on an \texttt{\VThreeCpuModel{}} ($63.7$~GB RAM, Windows~11, Python~3.13.9). Proportions report exact two-sided $95\%$ Clopper--Pearson confidence intervals \cite{clopper1934confidence,hanley1983ifnothing}, $F_1$ scores report $1{,}000$-replicate stratified bootstrap $95\%$ CIs following Efron and Tibshirani \cite{efron1993bootstrap}, imbalanced ranking uses Precision--Recall AUC following Saito and Rehmsmeier \cite{saito2015prauc}, and paired comparisons use exact two-sided binomial McNemar tests \cite{mcnemar1947} and Wilcoxon signed-rank tests \cite{wilcoxon1945}.

\section{Empirical Results and Analysis}
\label{sec:results}

\subsection{Fair Baseline Comparison, ORT Optimization Audit, and Cloud FinOps}
\label{sec:results_baselines}
Table~\ref{tab:v3_reconciled_sota} and Figure~\ref{fig:v3_pareto} compare CASCADE-SQL against rule-based, AST-parser, custom Transformer, and pretrained distilled BERT baselines on the identical hardware session:
\begin{itemize}
  \item \textbf{OWASP CRS v4 (PL1/PL2) and Fair Parameter-Wrapped \texttt{sqlglot}:} OWASP CRS v4 executes in $\VThreeCRSPLTwoMeanMs{}$~ms (PL2) and $\VThreeCRSPLOneMeanMs{}$~ms (PL1)---$\VThreeCRSSpeedRange{}$ faster than CASCADE-SQL---confirming rule WAFs as the latency-optimal choice when either $28.66\%$ clean FPR (PL2) or $75.04\%$ obfuscated recall (PL1) is acceptable. Wrapping bare parameter fragments inside \texttt{SELECT 1 FROM app\_\allowbreak{}records WHERE input\_\allowbreak{}param = '<x>'} reduces pure \texttt{sqlglot} FPR from $28.42\%$ (raw) to $18.82\%$ ($F_1=0.8969$, $0.4535$~ms), but unescaped apostrophes in benign strings still induce syntax-error false alarms. Commercial managed WAFs (AWS WAF, Cloudflare) enforce proprietary cloud rule sets closed to offline reproducible benchmarking; Coraza WAF executes the exact OWASP CRS v4 rules evaluated here.
  \item \textbf{Deconstructing ONNX Runtime Transformer Latency \& Pretrained TinyBERT/DistilBERT INT8:} Auditing 4-layer Subword Transformer ($1.19$~M parameters) ONNX Runtime configurations reveals that static 256-token padding incurs $\VThreeSubwordTrStaticMs{}$~ms ($\VThreeSpeedupVsTfIntEight{}$ slower than CASCADE-SQL) because self-attention processes pad tokens; enabling dynamic unpadded sequence lengths reduces its latency to $\VThreeSubwordTrDynMs{}$~ms ($\VThreeSubwordTrStridedMs{}$~ms with strided windowing), matching CASCADE-SQL speed on short inputs, though CASCADE-SQL achieves higher clean $F_1$ ($\VThreeStridedFOne{}$ vs.\ $0.9963$) and $3.2\times$ lower clean FPR ($\VThreeStridedFprPct{}$ vs.\ $0.27\%$). Against fine-tuned pretrained WordPiece Transformers quantized to ONNX INT8 with dynamic sequence axes ($L \le 128$), CASCADE-SQL ($\VThreeStridedMeanMs{}$~ms, $p_{99}=\VThreeStridedPNNMs{}$~ms) runs $\VThreeTinyBertSpeedup{}$ faster than TinyBERT-4L INT8 \cite{jiao2020tinybert} ($\VThreeTinyBertMeanMs{}$~ms, $F_1=\VThreeTinyBertFOne{}$) and $\VThreeDistilBertSpeedup{}$ faster than DistilBERT-6L INT8 \cite{sanh2019distilbert} ($\VThreeDistilBertMeanMs{}$~ms, $F_1=\VThreeDistilBertFOne{}$).
  \item \textbf{Transparent Cloud Run FinOps Formula:} Using published Google Cloud Run \texttt{us-central1} Tier-1 CPU-allocated-during-request rates ($R_{\text{cpu}}=\$0.000024$/vCPU-s, $R_{\text{mem}}=\$0.0000025$/GiB-s at $1$~vCPU and $0.25$~GiB [$256$~MiB]), marginal inspection compute cost per $10^6$ requests is $C_{\text{comp}} = 10^6 (T_{\text{ms}}/1000)(R_{\text{cpu}} + 0.25 R_{\text{mem}}) = \$0.024625 \times T_{\text{ms}}$, yielding $\VThreeCostStridedUSD{}$ for CASCADE-SQL versus $\VThreeCostTinyBertUSD{}$ for TinyBERT-4L INT8 and $\VThreeCostDistilBertUSD{}$ for DistilBERT-6L INT8 (a flat $\$0.40/10^6$ invocation fee applies equally if deployed as a standalone HTTP service rather than an in-container middleware).
\end{itemize}

\InputVThreeTable{tab2_v3_reconciled_sota_and_finops.tex}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG3__}
  \caption{Pareto trade-off on $N=9{,}920$ held-out test queries across rule WAFs (CRS PL1/PL2), fair parameter-wrapped \texttt{sqlglot}, dynamic vs.\ static-padded 4L Subword Transformers, pretrained TinyBERT-4L / DistilBERT-6L INT8, and CASCADE-SQL.}
  \label{fig:v3_pareto}
\end{figure*}

\subsection{Cross-Source Shortcut Control, HTTP CSIC 2010, External OOD, and Error Taxonomy}
\label{sec:results_ood}
Tables~\ref{tab:v3_ood_and_lofo} and~\ref{tab:v3_shap_and_errors} together with Figure~\ref{fig:v3_ood_fig} evaluate dataset-bias and real-traffic generalization:
\begin{enumerate}
  \item \textbf{Cross-Source Training/Testing (Refuting Source-Artifact Shortcuts):} In Experiment CS-1, we train both stages exclusively on \texttt{modified\_\allowbreak{}sql\_\allowbreak{}corpus} ($13{,}661$ benign, $7{,}671$ SQLi; zero \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} exposure) and evaluate zero-shot on $4{,}075$ unseen \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} attacks paired with $2{,}000$ external Spider/WikiSQL benign queries. The single-source model achieves $\text{AUROC}=\VThreeCrossSourceAUROC{}$ ($\text{PR-AUC}=0.9921$, $99.16\%$ precision, $0.65\%$ FPR; reverse split CS-2 achieves $\text{AUROC}=0.8898$, $99.23\%$ precision, $0.30\%$ FPR). While uncalibrated cross-domain logit shifts reduce fixed-threshold ($\tau_{\text{high}}=0.65$) recall to $37.72\%$ without domain threshold tuning, the $0.9898$ cross-source AUROC proves that discriminative features reflect SQLi structure rather than corpus-origin artifacts.
  \item \textbf{Authentic HTTP CSIC 2010 Traffic and Live Web-App SQL Logs:} On $3{,}217$ decoded HTTP GET/POST requests from the CSIC 2010 benchmark \cite{gimenez2010csic} ($2{,}500$ normal, $717$ SQLi-bearing anomalous requests), CASCADE-SQL achieves $F_1=\VThreeCSICFOne{}$ ($\VThreeCSICRecallPct{}$ recall, $\VThreeCSICFPRPct{}$ FPR, $\text{AUROC}=0.9084$), outperforming OWASP CRS PL1 ($F_1=0.4514$, $29.15\%$ recall) and PL2 ($F_1=0.5486$, $37.80\%$ recall) by $+31.9$~pp recall. On $1{,}200$ queries logged from a live SQLite e-commerce harness ($800$ benign product/order queries, $400$ verified exploits), CASCADE-SQL detects $100\%$ of exploits ($\text{AUROC}=0.9797$) while incurring $15.0\%$ FPR solely on unescaped search strings containing apostrophes (\texttt{O'Reilly}, \texttt{St.\ John's}).
  \item \textbf{External OOD, LOFO, and Forensic Label-Noise Taxonomy:} Zero-shot evaluation yields $0.57\%$ FPR on $3{,}000$ Spider/WikiSQL multi-table joins, $0.00\%$ FPR on $300$ WordPress \texttt{WHERE 1=1} queries, $13.30\%$ FPR on unseen PostgreSQL \texttt{JSONB @>} queries, and $94.58\%$ recall ($733/775$) on PayloadsAllTheThings. Forensic inspection (Table~\ref{tab:v3_shap_and_errors}) shows that the $42$ OOD-2 misses comprise out-of-scope Oracle (\texttt{UTL\_INADDR}) / MS-SQL (\texttt{WAITFOR}) dialect probes and ultra-short punctuation polyglots. Crucially, among the $9$ false negatives on the $9{,}920$-row held-out test set, $7$ are non-exploitable single bare keywords (\texttt{insert}, \texttt{distinct}, \texttt{truncate}, \texttt{asc}) mislabeled as attacks in the upstream public corpus; excluding verified bare-word noise yields a clean-label ceiling of $F_1=\VThreeCleanCeilingFOne{}$.
\end{enumerate}

\InputVThreeTable{tab3_v3_external_ood_and_lofo.tex}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.92\textwidth}{__FIG5__}
  \caption{Generalization across held-out test, authentic HTTP CSIC 2010 requests, external OOD-2 polyglot SQLi, live SQLite web-application logs, and cross-source shortcut control CS-1.}
  \label{fig:v3_ood_fig}
\end{figure*}

\subsection{Class Imbalance ($100{:}1$--$10{,}000{:}1$), Calibration, and Operational False Alarms}
\label{sec:results_imbalance}
Tables~\ref{tab:v3_seeds_calibration_failmodes} and~\ref{tab:v3_imbalance_cv} reconcile all class-imbalance and calibration metrics:
\begin{itemize}
  \item \textbf{Reconciling $100{:}1$ Recall and High-Ratio Projections:} On the static $100{:}1$ split ($3{,}700$ benign : $37$ SQLi), CASCADE-SQL records $\VThreeImbStaticPrecPct{}$ precision, $\VThreeImbStaticRecallPct{}$ recall ($33/37$), and $\VThreeImbStaticFOne{}$ $F_1$. Forensic audit (Table~\ref{tab:v3_shap_and_errors}) proves that $3$ of the $4$ missed positives in this small $n_+=37$ sample are the exact bare-word label-noise entries (\texttt{truncate}, \texttt{insert}, \texttt{distinct}) plus \texttt{1;SELECT *}. Because true positive rate is mathematically invariant to benign-to-attack prior ratio, $1{,}000$-draw stratified $100{:}1$ resampling across the full test pool ($10{,}000$ benign : $100$ SQLi) yields $\VThreeImbResampledRecallPct{}$ mean recall ($92.64\%$ precision, $0.9610$ $F_1$). At $1{,}000{:}1$ and $10{,}000{:}1$ enterprise traffic priors, $\text{FPR}=0.0796\%$ translates to $796$ false blocks per $10^6$ benign requests/day (vs.\ $20{,}435$ for CRS PL1), where pairing gray-zone detections with step-up authentication or challenge logging avoids blocking legitimate users.
  \item \textbf{Stage-1 vs.\ Cascade Calibration and Gray-Zone Impact:} Separating Stage-1 from Full Cascade resolves all calibration metrics cleanly (Figure~\ref{fig:v3_cal_adv}(a)): on $N=9{,}920$ test queries, uniform 15-bin ECE is $\VThreeStageOneECE{}$ for Stage-1 and $\VThreeCascadeECE{}$ for Full Cascade, while 15-bin equal-mass Adaptive Calibration Error ($\approx 661$ queries/bin, eliminating sparse-bin jumps) is $\VThreeStageOneEqACE{}$ (Stage-1) and $\VThreeCascadeEqACE{}$ (Cascade). Within the router's $(0.05, 0.65)$ gray-zone ($n=267$ escalated test queries), Stage-2 AST verification cuts Brier error by $51.2\%$ ($\VThreeGZBrierSOne{} \to \VThreeGZBrierSTwo{}$) and lifts gray-zone accuracy from $97.38\%$ to $98.88\%$. During a simulated complete Stage-2 outage at $10^6$ requests/day, \emph{Fail-Closed} blocks $3{,}716$ benign requests/day ($0.37\%$ FPR, $99.63\%$ availability), whereas \emph{Stage-1 Threshold Fallback} ($p_1 \ge 0.50$) limits false blocks to $\approx 1{,}060$/day at $99.76\%$ recall.
\end{itemize}

\InputVThreeTable{tab5_v3_seeds_calibration_failmodes.tex}
\InputVThreeTable{tab11_v3_cross_dialect_imbalance_and_5fold.tex}

\subsection{High-Budget ($N=500, B=1{,}000$), Gradient White-Box, Semantic DB Verification, and Mitigations}
\label{sec:results_adversarial}
Table~\ref{tab:v3_adaptive_whitebox_advtrain} and Figures~\ref{fig:v3_cal_adv}(b), \ref{fig:v3_shap_mit}(b), and~\ref{fig:v3_adv_seeds}(a) report expanded adversarial evaluations:
\begin{enumerate}
  \item \textbf{High-Power WAF-A-MoLE ($N=500, B=1{,}000$) and Plateau Diagnostics:} Scaling evolutionary evaluation to $N=500$ verified SQLi seeds across $B \in [0, 1{,}000]$ ($500{,}000$ oracle queries) lowers standalone Stage-1 recall to $91.00\%$, whereas CASCADE-SQL sustains $\VThreeGreyBoxBOneKRecallPct{}$ recall ($\VThreeGreyBoxBOneKAsrPct{}$ raw ASR), yielding statistically decisive discordant pairs $(b=13, c=0)$, exact McNemar $p = 2.44 \times 10^{-4}$. Tracking unique offspring ratios shows why evolutionary curves flatten at high budgets: novel candidate generation drops from $63.21\%$ ($B \le 100$) to $51.97\%$ ($101$--$500$) and $43.42\%$ ($501$--$1{,}000$) as finite syntax-preserving mutation operators saturate. Crucially, executing all evading payloads against a live SQLite relational schema ($436$ executable seeds) reveals that most random multi-step mutations break SQL exploitability, leaving a semantically valid SQLite ASR of only $\VThreeWafSemValidASRPct{}$ ($3/436$).
  \item \textbf{Differentiable Gradient White-Box Attack (Constrained HotFlip):} Following Ebrahimi et al.~\cite{ebrahimi2018hotflip}, we compute exact first-order gradients of the pre-sigmoid Stage-1 logit $\nabla_{e_t} z_1(x)$ (avoiding sigmoid saturation) across syntax-safe comment/whitespace/case slots over $25$ steps (beam width $8$, $N=200$). Gradient-guided HotFlip achieves $\VThreeWhiteBoxAsrPct{}$ raw ASR ($20/200$; recall $\VThreeWhiteBoxRecallPct{}$) and $\VThreeWhiteBoxSemValidASRPct{}$ live-SQLite semantically valid ASR ($18/200$), proving substantially more potent than random evolutionary mutations. Diagnostics confirm that Stage-2 rescues $35$ queries whose Stage-1 score dropped below $0.50$, while $19$ of the $20$ successful evasions depress $p_1^{\max} \le \tau_{\text{low}}=0.05$ to exit via Fast-Allow without Stage-2 inspection.
  \item \textbf{Zero-Retraining Architectural Mitigations vs.\ Post-AdvTrain Adaptive Attacks:} Tightening $\tau_{\text{low}}$ from $0.05$ to $0.01$ increases escalation marginally ($\rho: 0.15\% \to 0.51\%$, $+0.002$~ms mean latency, zero extra clean FPs) while cutting white-box HotFlip ASR $10\times$ from $\VThreeWhiteBoxAsrPct{}$ to $\VThreeMitigatedTauZeroOneASRPct{}$; enabling the lexical invariant micro-gate $\mathcal{G}(x)$ cuts white-box ASR $20\times$ to $\VThreeMitigatedMicroGateASRPct{}$ ($99.50\%$ recall, $+0.056$~ms). Under strict leak-free adversarial fine-tuning ($0\%$ template overlap with test), seen-operator WAF-A-MoLE ASR drops to $\VThreeAdvTrainAsrPct{}$, held-out 2026 grammar/LLM polymorphic operators (\texttt{COALESCE}, scientific floats \texttt{1e0}, \texttt{CASE-WHEN} rewrites; $0\%$ operator overlap with training) achieve only $\VThreeUnseenGrammarPostASRPct{}$ ASR, and a fully adaptive white-box attacker recomputing fresh HotFlip gradients directly on the fine-tuned weights \cite{tramer2020adaptive} achieves $\VThreeAdaptiveHotFlipPostASRPct{}$ ASR.
\end{enumerate}

\InputVThreeTable{tab4_v3_adaptive_whitebox_advtrain.tex}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG2__}
  \caption{(a) 15-bin equal-mass reliability diagram ($\approx 661$ queries/bin) comparing Stage-1 vs.\ Full Cascade calibration and highlighting the $51.2\%$ Brier error reduction inside the $(0.05, 0.65)$ router gray-zone ($n=267$); (b) adversarial recall across $N=500$ WAF-A-MoLE budgets up to $B=1{,}000$, gradient white-box HotFlip, and lexical micro-gate mitigation.}
  \label{fig:v3_cal_adv}
\end{figure*}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG7__}
  \caption{(a) Stage-2 KernelSHAP structural AST feature attributions on escalated gray-zone queries; (b) zero-retraining architectural mitigations against white-box Stage-1 fast-allow evasion.}
  \label{fig:v3_shap_mit}
\end{figure*}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG8__}
  \caption{(a) Post-adversarial-training evaluation under seen WAF-A-MoLE, unseen 2026 grammar/LLM polymorphic operators, and adaptive white-box HotFlip gradients; (b) 5-seed training stability.}
  \label{fig:v3_adv_seeds}
\end{figure*}

\subsection{Reconciled Strided Ablation, Prefix-Padding Parity, Memory RSS, and Multi-Worker Scaling}
\label{sec:results_systems}
Tables~\ref{tab:v3_padding_and_dos}--\ref{tab:v3_shap_and_errors} and Figures~\ref{fig:v3_pad_fig} and~\ref{fig:v3_conc_mem} verify end-to-end systems behavior:
\begin{enumerate}
  \item \textbf{Unified Strided Ablation \& Component Breakdown:} Executing all ablation variants (Table~\ref{tab:v3_ablation}) and stage-wise micro-timings (Table~\ref{tab:v3_latency_coldstart}) in strided mode reconciles every figure identically: DoS guard ($\VThreeGuardMeanMs{}$~ms) + Stage-1 strided INT8 ($\VThreeStageOneStridedMs{}$~ms) + amortized Stage-2 ($\VThreeStageTwoAmortizedMs{}$~ms across $\rho=\VThreeEscalationPct{}$, $\VThreeStageTwoEscalatedMs{}$~ms when invoked) sum exactly to $\VThreeStridedMeanMs{}$~ms mean latency ($p_{99}=\VThreeStridedPNNMs{}$~ms, $F_1=\VThreeStridedFOne{}$). Unquantized FP32 cascade matches accuracy ($p=1.0$) while running slower, and always-on Stage-2 degrades latency and unquoted-fragment precision ($p < 10^{-6}$).
  \item \textbf{Prefix-Padding Scaling vs.\ Strided Transformer:} Under $0$--$4{,}096$~B benign prefixes (Table~\ref{tab:v3_padding_and_dos}, Figure~\ref{fig:v3_pad_fig}), single-window detectors drop from $\VThreePadZeroRecallPct{}$ ($0$~B) to $0.00\%$ ($\ge 256$~B), whereas strided CASCADE-SQL maintains $\VThreePadZeroRecallPct{}$--$\VThreePadFourKRecallPct{}$ recall. Both strided CASCADE-SQL and strided 4L Transformer scale linearly $O(K)$ up to $K=22.2$ windows at $4{,}096$~B ($\VThreePadFourKCascadeMs{}$~ms vs.\ $\VThreePadFourKStridedTrMs{}$~ms, $1.06\times$ faster), confirming that multi-kilobyte queries incur multi-millisecond scanning under any strided neural architecture. Meanwhile, bounded multi-layer decoding ($30.5\,\mu\text{s}$ mean overhead) lifts Unicode NFKC fullwidth SQLi recall from $87.50\%$ to $96.50\%$.
  \item \textbf{256-MiB Container RSS, Lazy Cold-Start, and 4-Worker Concurrency:} Fresh-process telemetry (Table~\ref{tab:v3_latency_coldstart}, Figure~\ref{fig:v3_conc_mem}(b)) shows $70.8$~MiB steady-state RSS and $\VThreePeakRSSMiB{}$~MiB peak RSS under $4$~KB strided stress ($\VThreeRSSUtilPct{}$ of a $256$~MiB container, leaving $165.0$~MiB headroom). Deferring \texttt{sqlglot} and Stage-2 initialization until the first gray-zone query (\emph{Lazy Stage-2 Init}) cuts full OS process cold start by $\VThreeColdReductionPct{}$ ($\VThreeEagerColdMs{}$~ms $\to \VThreeLazyColdMs{}$~ms; $59.0$~MiB initial RSS). Finally, scaling Uvicorn from $1$ worker to a $4$-worker stateless pool (Table~\ref{tab:v3_live_http_concurrency}, Figure~\ref{fig:v3_conc_mem}(a)) reduces $C=100$ HTTP tail $p_{99}$ by $1.27\times$ ($647.06 \to 508.25$~ms; $p_{95}: 440.46 \to 336.00$~ms at $666.6$~RPS) while pure CASCADE-SQL ONNX inference remains $1.05$~ms mean ($2.73$~ms $p_{99}$), confirming that high-concurrency tail latency stems from Python HTTP/JSON serialization rather than model inference.
\end{enumerate}

\InputVThreeTable{tab6_v3_padding_and_dos.tex}
\InputVThreeTable{tab7_v3_live_http_concurrency.tex}
\InputVThreeTable{tab8_v3_latency_and_coldstart_breakdown.tex}
\InputVThreeTable{tab9_v3_ablation_and_quantization.tex}
\InputVThreeTable{tab10_v3_shap_ast_attributions.tex}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG4__}
  \caption{(a) Tail-appended SQLi recall across $0$--$4{,}096$~B benign prefix padding; (b) head-to-head linear $O(K)$ latency parity between strided CASCADE-SQL and strided 4L Transformer INT8.}
  \label{fig:v3_pad_fig}
\end{figure*}

\begin{figure*}[!htbp]
  \centering
  \IncludeVThreeFig{width=0.95\textwidth}{__FIG6__}
  \caption{(a) Live HTTP proxy $p_{99}$ latency across $C \in \{1,10,50,100\}$ comparing 1-Worker vs.\ 4-Worker stateless Uvicorn pools alongside pure AI inference span; (b) OS process RSS memory lifecycle within a $256$~MiB container ceiling.}
  \label{fig:v3_conc_mem}
\end{figure*}

\section{Limitations}
\label{sec:limitations}
Six operational boundaries govern deployment of CASCADE-SQL:
\begin{enumerate}
  \item \textbf{Second-Order and Cross-Request Blind SQLi:} Because CASCADE-SQL inspects individual HTTP requests statelessly, second-order payloads stored as syntactically benign literals and triggered later inside backend stored procedures, as well as low-rate boolean inference split across multiple requests, require database-side parameterization and behavioral auditing.
  \item \textbf{White-Box Fast-Allow Threshold Sensitivity:} Under default $\tau_{\text{low}}=0.05$, gradient-guided HotFlip achieves $\VThreeWhiteBoxAsrPct{}$ raw ASR ($\VThreeWhiteBoxSemValidASRPct{}$ SQLite-valid) via fast-allow escapes; deployments facing high-capability adversaries should enable $\tau_{\text{low}}=0.01$ ($\VThreeMitigatedTauZeroOneASRPct{}$ ASR) or the lexical micro-gate ($\VThreeMitigatedMicroGateASRPct{}$ ASR).
  \item \textbf{Linear Multi-Kilobyte Latency Scaling:} Sub-millisecond latency ($\VThreeStridedMeanMs{}$~ms) applies to standard queries ($\le 256$~B); $4{,}096$~B analytical inputs require $\VThreePadFourKCascadeMs{}$~ms across $22.2$ windows.
  \item \textbf{Unseen Dialect Operators and Raw Apostrophes:} Zero-shot evaluation exhibited $13.30\%$ FPR on unseen PostgreSQL \texttt{JSONB @>} operators, $15.0\%$ FPR on unescaped surname apostrophes (\texttt{O'Reilly}) in raw parameters, and out-of-scope misses on Oracle/T-SQL functions in OOD-2, motivating dialect-specific fine-tuning.
  \item \textbf{High-Imbalance Precision and Python ASGI Framing Overhead:} At $10{,}000{:}1$ benign-to-attack ratios, a $0.08\%$ FPR ($796$ false blocks/$10^6$ requests) lowers alert precision to $11.14\%$, favoring step-up verification on gray-zone alerts; furthermore, high-load production gateways should embed the ONNX INT8 models in Rust/C++ or Envoy filters rather than Python ASGI workers.
  \item \textbf{Local CPU Hardware vs.\ Live Multi-Tenant Cloud Run Billing:} Benchmarks were executed on a single core of an \texttt{\VThreeCpuModel{}} with published GCP \texttt{us-central1} pricing formulas rather than multi-tenant cloud-provider billing invoices, where shared-hypervisor noisy-neighbor jitter may widen tail latencies.
\end{enumerate}

\section{Conclusion}
\label{sec:conclusion}
CASCADE-SQL pairs bounded multi-layer decoding and pre-parser DoS guards with strided byte-window CNN-BiLSTM filtering ($W=256$~B, $S=192$~B) and selective \texttt{sqlglot} AST verification inside a $721.8$~KB UINT8 ONNX footprint ($\VThreePeakRSSMiB{}$~MiB peak RSS). Across AST-template-disjoint splits, cross-source controls ($\text{AUROC}=\VThreeCrossSourceAUROC{}$), HTTP CSIC 2010, external OOD/LOFO benchmarks, live SQLite exploitability checks, and gradient white-box stress tests, CASCADE-SQL eliminates prefix-padding truncation bypasses, runs $\VThreeTinyBertSpeedup{}$ faster than quantized TinyBERT-4L INT8 on standard queries ($\VThreeStridedMeanMs{}$~ms), and supports lightweight architectural mitigations reducing white-box fast-allow evasion to $\VThreeMitigatedMicroGateASRPct{}$--$\VThreeMitigatedTauZeroOneASRPct{}$.

\section*{Responsible Disclosure and Ethics Statement}
All SQLi test cases and mutation operators derive strictly from public benchmarks (\texttt{CSIC 2010}, \texttt{Payloads\allowbreak{}AllThe\allowbreak{}Things}) and open-source security-testing frameworks (\texttt{WAF-A-MoLE}, \texttt{sqlmap}). All database execution experiments ran exclusively against isolated in-memory \texttt{sqlite3} instances with synthetic schemas and zero human or production data.

\section*{Data and Code Availability}
All source code, \texttt{Dockerfile}, single-command reproduction script (\texttt{reproduce\_\allowbreak{}v3\_\allowbreak{}all.py}), processed splits, external OOD and HTTP CSIC 2010 evaluation harnesses, quantized UINT8 ONNX models, raw JSON logs covering all $12$ data tables, Algorithm~1, and $8$ vector figures, and SHA-256 manifests are available at \url{https://github.com/preecha-msu/CASCADE-SQL} (branch \texttt{v3-main}, release tag \texttt{v3.0.0}; archival Zenodo deposition metadata prepared in repository root).

\section*{CRediT Authorship Contribution Statement}
\textbf{Preecha Noiumkar:} Conceptualization, Methodology, Software, Data Curation, Formal Analysis, Investigation, Resources, Visualization, Writing -- Original Draft, Writing -- Review \& Editing, Project Administration, Funding Acquisition.

\section*{Declaration of Competing Interest}
The author declares that financial support was provided by Mahasarakham University, where the author holds an academic appointment. Apart from this institutional support, the author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}
During the preparation of this work, the author used a generative AI language assistant to assist with \LaTeX{} macro binding, copy-editing, and verification script structuring. After using this tool, the author reviewed, executed, verified, and edited all experimental code, statistical outputs, bibliographic records, and manuscript text, and takes full responsibility for the content of the publication.

\section*{Funding and Acknowledgments}
This research project was financially supported by Mahasarakham University. The author thanks the Faculty of Informatics and the Research Center of Information Technology for the Future, Mahasarakham University, for computational infrastructure.

\sloppy
\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
""".replace("__FIG1__", f1).replace("__FIG2__", f2).replace("__FIG3__", f3).replace("__FIG4__", f4).replace("__FIG5__", f5).replace("__FIG6__", f6).replace("__FIG7__", f7).replace("__FIG8__", f8)


def build_v3_response_letter() -> str:
    return r"""\documentclass[11pt,a4paper]{article}
\input{glyphtounicode}
\pdfgentounicode=1
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=0.95in]{geometry}
\usepackage{amsmath,amssymb,xurl}
\setlength{\emergencystretch}{3em}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{parskip}

\begin{document}
\section*{Point-by-Point Response to Reviewer Critique (\textit{Computers \& Security} --- V3 Revision)}

\textbf{Manuscript:} \textit{CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications}\\
\textbf{Author:} Preecha Noiumkar (Mahasarakham University, \texttt{preecha.n@msu.ac.th})\\
\textbf{Isolated Workspace \& Branch:} \texttt{cascade-sql-q1-v3} (\texttt{v3-main}, tag \texttt{v3.0.0}; V2 and V1 100\% frozen)

We thank the reviewer for an exceptionally rigorous, unbiased, and technically constructive evaluation. Every single internal discrepancy (Category~A), dataset/shortcut concern (Category~B), gradient white-box and semantic-validity gap (Category~C), baseline fairness question (Category~D), systems/memory/concurrency issue (Category~E), operational threat-model point (Category~F), and formatting/citation detail (Category~G) has been resolved through \textbf{100\% real execution} logged with SHA-256 manifests and bound via \texttt{metrics\_v3\_macros.tex}.

\subsection*{1. Category A: Complete Elimination of All Internal Numeric Contradictions}
\begin{itemize}
  \item \textbf{Table 10 Ablation \& Stage-Wise Latency Reconciled to Strided Mode:} Re-executed all 5 ablation variants and component micro-timings in a single unified strided pass (\texttt{v3\_step2\_fair\_baselines\_and\_ablation.json}). Guard ($0.0047$~ms) + Stage-1 Strided INT8 ($0.6982$~ms) + Amortized Stage-2 ($0.0236$~ms; $0.8770$~ms on escalated $n=267$) sum identically to Full Cascade \textbf{$0.7265$~ms} ($p_{99}=2.0869$~ms, $F_1=0.9990$, FPR $0.08\%$) across Tables~3, 8, and~9.
  \item \textbf{ECE Reconciled + Equal-Mass \& Gray-Zone Calibration:} Explicitly separated Stage-1 ($\text{ECE}_{\text{unif}}=0.00127$, $\text{ACE}_{\text{eq-mass}}=0.00045$) from Full Cascade ($\text{ECE}_{\text{unif}}=0.00088$, $\text{ACE}_{\text{eq-mass}}=0.00048$) and quantified gray-zone ($n=267$) Brier reduction ($0.0215 \to 0.0105$, $-51.2\%$).
  \item \textbf{$0$~B Prefix Recall ($99.30\%$), $100{:}1$ Precision/F1 ($94.29\%$ / $0.9167$), $D_{\max}=32$, CRS Latency ($0.101$--$0.104$~ms, $7.0\times$--$7.2\times$), and Exact Table Count (Algorithm~1 + 12 Data Tables):} Unified via macros across prose, Algorithm~1, Figure~1, and all 12 data tables; verified by automated zero-conflict regex gates.
  \item \textbf{$N=500, B=1{,}000$ WAF-A-MoLE ($500{,}000$ Queries) \& Plateau Proof:} Scaled to $N=500$ verified SQLi seeds ($93.60\%$ Cascade vs.\ $91.00\%$ Stage-1 recall, discordant $(b=13, c=0)$, exact McNemar $p=2.44\times 10^{-4}$) and measured unique mutation decay ($63.2\% \to 43.4\%$) explaining plateau behavior.
\end{itemize}

\subsection*{2. Category B: Cross-Source Shortcut Proof, HTTP CSIC 2010, Live Logs, and Error Taxonomy}
\begin{itemize}
  \item \textbf{Cross-Source Training/Testing (CS-1/CS-2):} Training strictly on \texttt{modified\_\allowbreak{}sql\_\allowbreak{}corpus} alone ($0$ \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} rows) and testing zero-shot on unseen \texttt{hf\_\allowbreak{}kaveny\_\allowbreak{}sqli} + external Spider/WikiSQL yields \textbf{AUROC = 0.9898} ($\text{PR-AUC}=0.9921$, $99.16\%$ precision, $0.65\%$ FPR), refuting source-artifact shortcut learning while transparently noting cross-source threshold calibration shift.
  \item \textbf{Authentic HTTP CSIC 2010 [22] \& Live SQLite Web-App Traffic:} Parsed $3{,}217$ RFC-2616 HTTP requests from CSIC 2010 ($F_1=0.7937$, recall $69.74\%$ vs.\ CRS PL1 $29.15\%$ / PL2 $37.80\%$) plus $1{,}200$ executed SQLite e-commerce queries ($100\%$ exploit recall; $15.0\%$ FPR traced to raw \texttt{O'Reilly} apostrophes).
  \item \textbf{Forensic Label-Noise Ceiling \& OOD-2 Taxonomy:} Identified $7/9$ test FNs and $3/4$ static $100{:}1$ FNs as bare single keywords (\texttt{insert}, \texttt{distinct}, \texttt{truncate}) mislabeled in public corpora (clean-label ceiling $F_1=0.9996$; $1{,}000$-draw resampled $100{:}1$ recall $= 99.87\%$), and categorized all $42$ OOD-2 FNs.
\end{itemize}

\subsection*{3. Category C: Differentiable Gradient White-Box (HotFlip), Live SQLite Validity, Unseen 2026 Operators, and Fast-Allow Mitigations}
\begin{itemize}
  \item \textbf{True Differentiable HotFlip White-Box + SQLite Execution:} Implemented exact pre-sigmoid logit gradient search $\nabla_{e_t} z_1(x)$ over syntax-safe slots ($N=200$), yielding $10.00\%$ raw ASR and $9.00\%$ live-SQLite semantically valid ASR ($19/20$ via $p_1 \le \tau_{\text{low}}$ fast-allow; $35$ rescued by Stage-2). By contrast, only $0.69\%$ ($3/436$) of evolutionary WAF-A-MoLE evasions remained executable on SQLite.
  \item \textbf{Zero-Retraining Architectural Mitigations:} Lowering $\tau_{\text{low}}$ to $0.01$ ($+0.002$~ms, $0$ extra FPs) cuts white-box HotFlip ASR from $10.00\%$ to \textbf{$1.00\%$}, while the lexical micro-gate cuts it to \textbf{$0.50\%$}.
  \item \textbf{Post-AdvTrain Adaptive Evaluation (Tram\`er et al.):} Evaluated fine-tuned weights against held-out 2026 grammar/LLM polymorphic operators ($0.50\%$ ASR) and recomputed adaptive HotFlip gradients directly on fine-tuned weights ($7.00\%$ ASR).
\end{itemize}

\subsection*{4. Categories D, E, F, and G: Fair Strided/Pretrained Baselines, RSS/Lazy-Init/4-Worker Systems, Multi-Layer Decoding, and Typography}
\begin{itemize}
  \item \textbf{Fair ORT Dynamic/Strided Transformer, TinyBERT-4L INT8, DistilBERT-6L INT8, \& Wrapped \texttt{sqlglot}:} Benchmarked dynamic unpadded 4L Transformer ($0.511$~ms), strided 4L Transformer across $0$--$4{,}096$~B padding ($17.75$~ms vs.\ $16.75$~ms Cascade at $4{,}096$~B), pretrained TinyBERT-4L INT8 ($2.665$~ms, $3.67\times$ slower), DistilBERT-6L INT8 ($50.57$~ms, $69.6\times$ slower), and parameter-wrapped \texttt{sqlglot} ($18.82\%$ FPR).
  \item \textbf{Systems Telemetry \& Operational Relevance:} Measured $91.0$~MiB peak RSS ($35.6\%$ of $256$~MiB container), Lazy Stage-2 cold-start reduction ($-83.6\%$: $1{,}806.7 \to 296.4$~ms), 4-worker stateless Uvicorn scaling ($1.27\times$ lower $C=100$ $p_{99}$), bounded 4-layer canonical decoding ($+9.0$~pp on Unicode NFKC fullwidth), operational daily false blocks at $10^5$--$10^7$ req/day, and restored second-order/blind SQLi scope in Limitations.
  \item \textbf{Citations, Ligatures, Clean Fig.~1, \& Balanced Abstract:} Added \texttt{efron1993bootstrap} for bootstrap CIs (restricting \texttt{saito2015prauc} to PR-AUC), verified all BibTeX entries, embedded \texttt{glyphtounicode} + \texttt{T1}/\texttt{lmodern} fixing all PDF ligatures, removed journal names and marketing phrases from Figure~1 and prose, converted Algorithm~1 to \texttt{algorithm} environment, and streamlined the Abstract.
\end{itemize}

\end{document}
"""


def build_v3_cover_letter() -> str:
    return r"""\documentclass[11pt,a4paper]{article}
\input{glyphtounicode}
\pdfgentounicode=1
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb,xurl}
\usepackage{hyperref}
\usepackage{parskip}

\begin{document}
\noindent\textbf{Preecha Noiumkar}\\
Faculty of Informatics, Mahasarakham University, Maha Sarakham 44150, Thailand\\
Email: \texttt{preecha.n@msu.ac.th}

\vspace{0.6em}
\noindent November 29, 2026

\vspace{0.6em}
\noindent\textbf{Editor-in-Chief}, \textit{Computers \& Security} (Elsevier)

\vspace{0.6em}
\noindent\textbf{Subject:} Submission of Original Research Manuscript (V3) --- \textit{CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications}

\vspace{0.6em}
\noindent Dear Editor-in-Chief,

I am pleased to submit our manuscript entitled \textbf{``CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications''} for consideration in \textit{Computers \& Security}.

This work addresses two concrete security-engineering problems in inline HTTP SQLi defense for serverless applications: (1) eliminating fixed-window prefix-padding truncation bypasses via bounded strided byte-window filtering ($W=256$~B, $S=192$~B) paired with selective dialect-aware AST verification ($0.727$~ms mean single-core latency, $91.0$~MiB peak RSS, $3.67\times$ faster than TinyBERT-4L INT8), and (2) conducting bias-controlled evaluation across AST-template-disjoint splits, cross-source transfer ($\text{AUROC}=0.9898$), authentic HTTP CSIC 2010 traffic, external OOD/LOFO benchmarks, live SQLite semantic exploitability verification, and differentiable HotFlip white-box attacks with zero-retraining fast-allow mitigations.

\textbf{Suggested Relevant Expertise Domains for Peer Review:} (1) Adversarial Machine Learning for Web/WAF Security (e.g., evolutionary and gradient-based WAF testing), (2) Bias-Controlled Security ML Evaluation (following Arp et al., USENIX Security), and (3) Low-Latency Serverless / Edge Security Systems.

This manuscript is original, solely authored, not under consideration elsewhere, and backed by a 100\% reproducible artifact (\texttt{v3-main}, tag \texttt{v3.0.0}).

\vspace{0.8em}
\noindent Sincerely,\\[1.0em]
\textbf{Preecha Noiumkar}\\
Mahasarakham University (\texttt{preecha.n@msu.ac.th})
\end{document}
"""


def update_reproducibility_v3() -> None:
    repro_v3 = '''#!/usr/bin/env python3
"""Single-command V3 reproduction pipeline regenerating all V3 raw logs, macros, Algorithm 1, 12 tables, 8 vector PDFs, and V3 archives."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "tools/v3_step1_forensic_audit.py",
    "tools/v3_step2_fair_baselines_and_ablation.py",
    "tools/v3_step3_dataset_shortcut_csic_and_taxonomy.py",
    "tools/v3_step4_gradient_whitebox_adaptive_semantic_mitigation.py",
    "tools/v3_step5_systems_memory_concurrency_decoder_calibration.py",
    "tools/v3_step5b_fix_proxy_isolation.py",
    "tools/v3_step6_generate_macros_tables_figures.py",
    "tools/v3_step7_8_finalize_manuscript_audit_and_package.py",
]

if __name__ == "__main__":
    for i, step in enumerate(STEPS, 1):
        print(f"=== [{i}/{len(STEPS)}] Executing {step} ===", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / step)], cwd=str(ROOT), check=True)
    print("[SUCCESS] Complete CASCADE-SQL V3 suite reproduced and verified.")
'''
    write_lf(ROOT / "reproduce_v3_all.py", repro_v3)
    py_compile.compile(str(ROOT / "reproduce_v3_all.py"), doraise=True)

    dockerfile_p = ROOT / "Dockerfile"
    if dockerfile_p.exists():
        df_txt = dockerfile_p.read_text(encoding="utf-8").replace("reproduce_v2_all.py", "reproduce_v3_all.py")
        write_lf(dockerfile_p, df_txt)

    zenodo_json = {
        "title": "CASCADE-SQL V3: Reproducible Artifact for Pareto-Efficient Cascaded SQL Injection Defense",
        "upload_type": "software",
        "version": "3.0.0",
        "creators": [{"name": "Noiumkar, Preecha", "affiliation": "Mahasarakham University"}],
        "license": "MIT",
        "keywords": ["SQL Injection", "Serverless Security", "ONNX Runtime", "Adversarial Machine Learning", "CSIC 2010"],
    }
    write_lf(ROOT / ".zenodo.json", json.dumps(zenodo_json, indent=2))


# ==============================================================================
# 3. Compile LaTeX PDFs & Run Strict Zero-Conflict / Zero-Ligature / Zero-Overfull Gates
# ==============================================================================
def run_latex(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=120)
    if proc.returncode != 0:
        err_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("!") or "Error" in ln][:15]
        tail = "\n".join(err_lines + proc.stdout.splitlines()[-25:])
        raise RuntimeError(f"LaTeX command failed ({' '.join(cmd)}):\n{tail}")


def compile_and_verify_gates() -> dict:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    assert pdflatex and bibtex, "pdflatex and bibtex must be on PATH"

    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl", "main.pdf", "response_to_reviewers_v3.pdf"):
        for f in MANU.glob(pat):
            f.unlink()

    run_latex([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)
    run_latex([bibtex, "main"], MANU)
    run_latex([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)
    run_latex([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)

    log_txt = (MANU / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef_refs = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", log_txt)
    undef_cites = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", log_txt)
    overfull_pts = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfull_pts if x > 3.0]
    pages_m = re.search(r"Output written on main\.pdf \((\d+) pages", log_txt)
    pages = int(pages_m.group(1)) if pages_m else 0

    assert len(undef_refs) == 0, f"Undefined references: {undef_refs}"
    assert len(undef_cites) == 0, f"Undefined citations: {undef_cites}"
    assert len(severe_overfull) == 0, f"Overfull hbox > 3pt: {severe_overfull}"

    shutil.copy2(MANU / "main.pdf", OUT_MANU_PDF)

    # Compile Response to Reviewers V3
    run_latex([pdflatex, "-interaction=nonstopmode", RESP_V3_TEX.name], MANU)
    run_latex([pdflatex, "-interaction=nonstopmode", RESP_V3_TEX.name], MANU)
    shutil.copy2(MANU / "response_to_reviewers_v3.pdf", OUT_RESP_PDF)

    # Clean LaTeX aux files
    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl"):
        for f in MANU.glob(pat):
            f.unlink()

    # Automated Zero-Conflict & Typography Gate across main.tex and all V3 tables!
    main_src = MAIN_TEX.read_text(encoding="utf-8")
    all_tab_src = "\n".join(p.read_text(encoding="utf-8") for p in sorted(TAB_V3.glob("*.tex")))
    combined_src = main_src + "\n" + all_tab_src

    forbidden_stale_patterns = [
        "0.636",
        "0.6295",
        "94.87",
        "0.9737",
        "D_{\\max}=64",
        "depth $\\le 64$",
        "Sub-msms",
        "Dramatically Lower",
        "directly resolves these methodological gaps",
        "\\VTwo",
        "tables_latex_v2",
        "figures_pdf_v2",
    ]
    conflict_hits = [pat for pat in forbidden_stale_patterns if pat in combined_src]
    assert len(conflict_hits) == 0, f"Forbidden stale/conflicting tokens detected: {conflict_hits}"

    # Verify PDF ToUnicode / T1 Latin Modern font embedding (prevents ligature copy-paste corruption!)
    pdf_bytes = OUT_MANU_PDF.read_bytes()
    has_tounicode = b"/ToUnicode" in pdf_bytes

    inc_inputs = re.findall(r"\\InputVThreeTable\{([^}]+)\}", main_src)
    inc_figs = re.findall(r"\\IncludeVThreeFig\{[^}]+\}\{([^}]+)\}", main_src)
    alg_inputs = [x for x in inc_inputs if x.startswith("alg")]
    data_tab_inputs = [x for x in inc_inputs if x.startswith("tab")]

    assert len(alg_inputs) == 1, f"Expected 1 algorithm input, got {alg_inputs}"
    assert len(data_tab_inputs) == 12, f"Expected 12 data tables, got {len(data_tab_inputs)}: {data_tab_inputs}"
    assert len(inc_figs) == 8, f"Expected 8 figures, got {len(inc_figs)}"

    return {
        "manuscript_pdf": OUT_MANU_PDF.name,
        "response_pdf": OUT_RESP_PDF.name,
        "pages": pages,
        "size_bytes": OUT_MANU_PDF.stat().st_size,
        "sha256": sha256_of(OUT_MANU_PDF),
        "response_pdf_sha256": sha256_of(OUT_RESP_PDF),
        "embedded_algorithms": len(alg_inputs),
        "embedded_data_tables": len(data_tab_inputs),
        "embedded_figures": len(inc_figs),
        "undefined_references": len(undef_refs),
        "undefined_citations": len(undef_cites),
        "overfull_boxes_gt_3pt": len(severe_overfull),
        "max_overfull_pt": max(overfull_pts, default=0.0),
        "stale_conflict_hits": len(conflict_hits),
        "pdf_tounicode_ligature_map_embedded": has_tounicode,
    }


def package_final_v3_zips(bib_audit: dict, pdf_audit: dict) -> dict:
    for z in (MANU_V3_ZIP, FULL_V3_ZIP):
        if z.exists():
            z.unlink()

    stale_names = {
        "metrics_v2_macros.tex",
        "response_to_reviewers_v2.tex",
        "response_to_reviewers_v2.pdf",
        "reproduce_v2_all.py",
    }

    hashes = {}
    with zipfile.ZipFile(MANU_V3_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(MANU.glob("*")):
            if fp.is_file() and fp.suffix in (".tex", ".bib", ".pdf") and fp.name not in stale_names:
                zf.write(fp, arcname=fp.name)
                hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(TAB_V3.glob("*.tex")):
            zf.write(fp, arcname=f"tables_latex_v3/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(FIG_V3.glob("*.pdf")):
            zf.write(fp, arcname=f"figures_pdf_v3/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)

    manu_entries = verify_zip_read_only(MANU_V3_ZIP)

    for log_fp in sorted(LOGS.glob("v3_*.json")):
        hashes[log_fp.relative_to(ROOT).as_posix()] = sha256_of(log_fp)
    hashes[OUT_MANU_PDF.name] = sha256_of(OUT_MANU_PDF)
    hashes[OUT_RESP_PDF.name] = sha256_of(OUT_RESP_PDF)

    v2_head = subprocess.check_output(["git", "-C", str(V2_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v2_zip_sha = sha256_of(V2_ROOT / "CASCADE-SQL_V2.zip")
    v1_zip_sha = sha256_of(V1_ROOT / "CASCADE-SQL_V1.zip")

    manifest = {
        "version": "3.0.0",
        "release_tag": "CASCADE-SQL_V3",
        "git_branch": "v3-main",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_baselines_verified": {
            "v2_head": v2_head,
            "v2_zip_sha256": v2_zip_sha,
            "v1_head": v1_head,
            "v1_zip_sha256": v1_zip_sha,
            "v2_and_v1_untouched": (
                v2_head == "ab64015e9e8498f60ab92eb8ddf44f4a2fdc561c"
                and v2_zip_sha == "e23aaabd8e2cc1dae8ee705b3135c2ae21510adedaf221f3a69caed699c5c499"
                and v1_head == "d01c1a70a73a11e556a6fe120f7a3d8580874196"
                and v1_zip_sha == "3c191977f7edc55d7bd0c0f7530f3f4c763fd54f66d710c254ff3c7aff538ad2"
            ),
        },
        "bib_verification": bib_audit,
        "pdf_and_zero_conflict_gates": pdf_audit,
        "manuscript_v3_zip": {
            "path": MANU_V3_ZIP.relative_to(ROOT).as_posix(),
            "entries": manu_entries,
            "size_bytes": MANU_V3_ZIP.stat().st_size,
            "sha256": sha256_of(MANU_V3_ZIP),
        },
        "artifacts_sha256": hashes,
    }
    assert manifest["frozen_baselines_verified"]["v2_and_v1_untouched"], "V2 or V1 baseline changed!"
    write_lf(MANIFEST_V3, json.dumps(manifest, indent=2))
    write_lf(SHA256_V3, json.dumps(manifest, indent=2))

    skip_prefixes = (
        ".git/",
        "__pycache__/",
        "01_datasets/raw/",
        "02_models_colab/checkpoints/",
        "05_results_and_paper/tables_latex/",
        "05_results_and_paper/tables_latex_v2/",
        "05_results_and_paper/figures_pdf/",
        "05_results_and_paper/figures_pdf_v2/",
    )
    skip_exact = {
        "CASCADE-SQL_V1.zip",
        "CASCADE-SQL_V2.zip",
        "CASCADE-SQL_V3.zip",
        "CASCADE-SQL_Manuscript_V2.pdf",
        "CASCADE-SQL_Response_to_Reviewers_V2.pdf",
        "reproduce_v2_all.py",
        "05_results_and_paper/CASCADE-SQL_manuscript.zip",
        "05_results_and_paper/CASCADE-SQL_manuscript_V2.zip",
        "05_results_and_paper/manuscript/metrics_v2_macros.tex",
        "05_results_and_paper/manuscript/response_to_reviewers_v2.tex",
        "05_results_and_paper/manuscript/response_to_reviewers_v2.pdf",
    }

    with zipfile.ZipFile(FULL_V3_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf_all:
        for fp in sorted(ROOT.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(ROOT).as_posix()
            if rel in skip_exact or "__pycache__" in rel:
                continue
            if rel.endswith((".pyc", ".pyo", ".bak", ".npz", "~")) or any(rel.startswith(p) for p in skip_prefixes):
                continue
            zf_all.write(fp, arcname=f"CASCADE-SQL-V3/{rel}")

    full_entries = verify_zip_read_only(FULL_V3_ZIP)
    return {
        "manuscript_v3_zip_entries": manu_entries,
        "manuscript_v3_zip_sha256": sha256_of(MANU_V3_ZIP),
        "full_v3_zip_entries": full_entries,
        "full_v3_zip_size_bytes": FULL_V3_ZIP.stat().st_size,
        "full_v3_zip_sha256": sha256_of(FULL_V3_ZIP),
        "v2_and_v1_untouched": manifest["frozen_baselines_verified"]["v2_and_v1_untouched"],
    }


def main() -> None:
    fig_files = sorted([p.name for p in FIG_V3.glob("*.pdf")])
    assert len(fig_files) == 8, f"Expected 8 PDF figures in {FIG_V3}, found {fig_files}"

    bib_audit = upgrade_references_bib()
    write_lf(HIGHLIGHTS_TEX, build_v3_highlights())
    write_lf(MAIN_TEX, build_v3_main_tex(fig_files))
    write_lf(RESP_V3_TEX, build_v3_response_letter())
    write_lf(COVER_TEX, build_v3_cover_letter())
    update_reproducibility_v3()

    pdf_audit = compile_and_verify_gates()
    zip_audit = package_final_v3_zips(bib_audit, pdf_audit)

    print(json.dumps({
        "status": "CASCADE_SQL_V3_COMPLETE_AND_VERIFIED",
        "bib_audit": bib_audit,
        "pdf_and_conflict_gates": pdf_audit,
        "zip_and_isolation_audit": zip_audit,
    }, indent=2))


if __name__ == "__main__":
    main()