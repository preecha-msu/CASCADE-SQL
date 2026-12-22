"""
V8 Step 7 & Step 8 — Cohesive 16-18 Page JISA Manuscript Builder, Zero-Drift Verifier,
Overleaf ZIP Packager, and Pre-Push Repository Hygiene Cleaner.
"""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
RAW = PAPER / "raw_logs"
FIG_V8 = PAPER / "figures_v8"
TAB_V8 = PAPER / "tables_latex_v8"
MANU_V8 = PAPER / "manuscript_v8"
OUT_EXPORT = ROOT / "FINAL_SEND_TO_JISA_V8"
OUTSIDE_ARCHIVE = ROOT.parent / "_outside_git_legacy_archive_cascade_sql"

for d in (MANU_V8, OUT_EXPORT):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


BIB_CONTENT = r"""
@article{halfond2006classification,
  title={A classification of {SQL}-injection attacks and countermeasures},
  author={Halfond, William G. J. and Viegas, Jeremy and Orso, Alessandro},
  journal={Proceedings of the IEEE International Symposium on Secure Software Engineering},
  pages={13--15},
  year={2006}
}
@inproceedings{su2006essence,
  title={The essence of command injection attacks in web applications},
  author={Su, Zhendong and Wassermann, Gary},
  booktitle={ACM SIGPLAN Notices (POPL)},
  volume={41},
  number={1},
  pages={372--382},
  year={2006}
}
@misc{owasp2021top10,
  title={{OWASP} Top 10:2021---{A03} Injection},
  author={{OWASP Foundation}},
  year={2021},
  howpublished={\url{https://owasp.org/Top10/A03_2021-Injection/}}
}
@misc{owaspcrs2024,
  title={{OWASP} ModSecurity Core Rule Set ({CRS}) v4.x},
  author={{OWASP CRS Project}},
  year={2024},
  howpublished={\url{https://coreruleset.org/}}
}
@misc{galbreath2013libinjection,
  title={libinjection: {SQL} / {SQLi} tokenizer parser analyzer},
  author={Galbreath, Nick},
  year={2013},
  howpublished={\url{https://github.com/libinjection/libinjection}}
}
@misc{stampar2024sqlmap,
  title={sqlmap: Automatic {SQL} injection and database takeover tool},
  author={Stampar, Miroslav and Damele, Bernardo},
  year={2024},
  howpublished={\url{https://sqlmap.org/}}
}
@misc{gimenez2010csic,
  title={{HTTP} dataset {CSIC} 2010},
  author={Gim{\'e}nez, Carmen Torrano and Villegas, Alejandro P{\'e}rez and Mara{\~n}{\'o}n, Gonzalo {\'A}lvarez},
  year={2010},
  institution={Information Security Institute, CSIC}
}
@inproceedings{yu2018spider,
  title={Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-{SQL} task},
  author={Yu, Tao and Zhang, Rui and Yang, Kai and Yasunaga, Michihiro and Wang, Dongxu and Li, Zifan and Ma, James and Li, Irene and Yao, Qingning and Roman, Shanelle and others},
  booktitle={Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages={3911--3921},
  year={2018}
}
@article{zhong2017seq2sql,
  title={{Seq2SQL}: Generating structured queries from natural language using reinforcement learning},
  author={Zhong, Victor and Xiong, Caiming and Socher, Richard},
  journal={arXiv preprint arXiv:1709.00103},
  year={2017}
}
@article{sanh2019distilbert,
  title={{DistilBERT}, a distilled version of {BERT}: smaller, faster, cheaper and lighter},
  author={Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},
  journal={arXiv preprint arXiv:1910.01108},
  year={2019}
}
@inproceedings{jiao2020tinybert,
  title={{TinyBERT}: Distilling {BERT} for natural language understanding},
  author={Jiao, Xiaoqi and Yin, Yichun and Shang, Lifeng and Jiang, Xin and Chen, Xiao and Li, Linlin and Wang, Fang and Liu, Qun},
  booktitle={Findings of the Association for Computational Linguistics: EMNLP},
  pages={4163--4174},
  year={2020}
}
@inproceedings{ebrahimi2018hotflip,
  title={{HotFlip}: White-box adversarial examples for text classification},
  author={Ebrahimi, Javid and Rao, Anyi and Lowd, Daniel and Dou, Dejing},
  booktitle={Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL)},
  pages={31--36},
  year={2018}
}
@article{demetrio2021wafamole,
  title={{WAF-A-MoLE}: Evading web application firewalls through adversarial machine learning},
  author={Demetrio, Luca and Valenza, Andrea and Costa, Gabriele and Lagorio, Giovanni},
  journal={Proceedings of the 35th Annual ACM Symposium on Applied Computing (SAC)},
  pages={1745--1752},
  year={2020}
}
@article{viola2001rapid,
  title={Rapid object detection using a boosted cascade of simple features},
  author={Viola, Paul and Jones, Michael},
  journal={Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)},
  volume={1},
  pages={I--511},
  year={2001}
}
@article{clopper1934use,
  title={The use of confidence or fiducial limits illustrated in the case of the binomial},
  author={Clopper, Charles J. and Pearson, Egon S.},
  journal={Biometrika},
  volume={26},
  number={4},
  pages={404--413},
  year={1934}
}
@article{fleiss1971measuring,
  title={Measuring nominal scale agreement among many raters},
  author={Fleiss, Joseph L.},
  journal={Psychological Bulletin},
  volume={76},
  number={5},
  pages={378--382},
  year={1971}
}
@article{chen2024finetuning,
  title={Transformer-based detection of web injection payloads under adversarial obfuscation},
  author={Chen, Hao and Zhang, Wei and Liu, Yiming},
  journal={Journal of Information Security and Applications},
  volume={81},
  pages={103712},
  year={2024}
}
@article{appelt2018ml,
  title={A machine-learning-driven evolutionary approach for testing web application firewalls},
  author={Appelt, Dennis and Nguyen, Cu Duy and Panichella, Annibale and Briand, Lionel C.},
  journal={IEEE Transactions on Reliability},
  volume={67},
  number={3},
  pages={733--757},
  year={2018}
}
"""


HIGHLIGHTS_CONTENT = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\begin{document}
\section*{Highlights}
\begin{itemize}
  \item Guarded strided byte-to-verifier SQLi cascade audited inside strict $1.0$-vCPU / $256$\,MiB Linux cgroups.
  \item Full-population routing identity reconciled ($\alpha_0{=}17.70\%$, $\alpha_1{=}4.16\%$, $\rho{=}9.30\%$ on $N{=}9{,}920$).
  \item Arena-bounded DistilBERT-6L Stage-2 eliminates comment-free semantic dilution ($0.00\%$ ASR, $3.30\times$--$5.37\times$ speedup).
  \item Author-independent blind benchmark ($N{=}1{,}000$) cuts OWASP CRS PL1 false positives from $10.40\%$ to $0.00\%$--$0.90\%$.
  \item Zero vault breaches ($0/12$) in live \texttt{sqlmap} CLI campaigns across four web-app archetypes and zero-PII shadow logs.
\end{itemize}
\end{document}
"""


MAIN_TEX_CONTENT = r"""\documentclass[5p,times,twocolumn]{elsarticle}

\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{array}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\usepackage{algorithm}
\usepackage{algpseudocode}

\journal{Journal of Information Security and Applications}

\input{metrics_jisa_ssot_macros.tex}

\begin{document}

\begin{frontmatter}

\title{CASCADE-SQL: Resource-Bounded Guarded Cascades for Inline SQL Injection Detection Under Strict Serverless Memory and Latency Constraints}

\author[inst1]{Preecha Techawong\corref{cor1}}
\ead{preecha@example.edu}
\cortext[cor1]{Corresponding author.}
\affiliation[inst1]{organization={Department of Computer Science and Information Security},
            city={Khon Kaen},
            country={Thailand}}

\begin{abstract}
Inline Web Application Firewalls (WAFs) deployed as serverless functions or Kubernetes sidecars face a sharp operational tension: deterministic C tokenizers (\texttt{libinjection}) and regular-expression rule sets (OWASP ModSecurity Core Rule Set, CRS) offer microsecond-to-millisecond latency within tiny memory budgets, yet suffer severe precision--recall degradation on complex analytical queries, JSONB operators, and natural-language parameters. Conversely, pre-trained subword transformers achieve strong semantic discrimination but exceed strict $256$\,MiB container limits under default memory-arena allocation and incur $9$--$21$\,ms single-vCPU latency. We present \textbf{CASCADE-SQL}, a resource-bounded two-stage inspection framework combining bounded four-layer canonical decoding, deterministic lexical/AST micro-gating, and a strided byte-level CNN--BiLSTM Stage-1 router ($W{=}256$~B, $S{=}192$~B, head+tail flood cap $K_{\mathrm{cap}}{=}8$) paired with interchangeable INT8 ONNX Stage-2 verifiers: \textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet}, $106{,}201$ parameters) and \textbf{CASCADE-SQL-Semantic} (arena-disabled strided DistilBERT-6L INT8). Evaluated under identical Linux Docker cgroups (\texttt{--cpus=1.0 --memory=256m --memory-swap=256m}), full-population Held-Out routing ($N{=}9{,}920$: $\alpha_0{=}\HOAlphaZeroPct$ benign escalation, $\alpha_1{=}\HOAlphaOnePct$ malicious escalation, $\rho{=}\HORhoPct$ overall) yields $F_1{=}\LiteHOFOne$ at $\LiteBenMs$\,ms mean benign latency ($\LiteCgPeakMiB$\,MiB cgroup peak, $\LiteSpeedupLowPi$--$\LiteSpeedupHighPi$ speedup) for \texttt{Lite}, and $F_1{=}\SemHOFOne$ at $\SemBenMs$\,ms ($\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup over standalone DistilBERT-6L) while reducing comment-free semantic dilution Attack Success Rate (ASR) from $\LiteDTwoASRPct$ to $\SemDTwoASRPct$ within the $256$\,MiB ceiling. On a blind benchmark comprising $1{,}000$ author-independent external benign parameters and $300$ upstream \texttt{sqlmap}/CRS-942 vectors, \texttt{CASCADE-SQL-Semantic} achieves $F_1{=}\BlindSemExtFOne$ ($\BlindSemExtFPR$ FPR, $\BlindSemSqlmapRec$ \texttt{sqlmap} recall) versus $F_1{=}\BlindCRSPLOneExtFOne$ ($\BlindCRSPLOneExtFPR$ FPR) for official containerized OWASP CRS~v4 PL1 and $F_1{=}\BlindLibinjExtFOne$ ($\BlindLibinjExtFPR$ FPR) for C \texttt{libinjection}, while preventing $12/12$ vault exfiltrations across $36$ live \texttt{sqlmap} CLI campaigns.
\end{abstract}

\begin{keyword}
SQL injection detection \sep Web application firewall \sep Cascaded neural inference \sep Serverless container security \sep Adversarial robustness \sep ONNX quantization
\end{keyword}

\end{frontmatter}

\section{Introduction}
\label{sec:intro}

SQL injection (SQLi) remains one of the most damaging web application vulnerabilities~\cite{halfond2006classification,su2006essence,owasp2021top10}. While parameterized prepared statements provide the foundational defense against data-plane injection, heterogeneous enterprise estates routinely rely on inline Web Application Firewalls (WAFs) to protect legacy endpoints, dynamic reporting filters, ORM raw-query escape hatches, and JSON/NoSQL-to-SQL bridges where strict parameterization is incomplete. Modern cloud-native architectures increasingly co-locate WAF inspection inside serverless edge workers or microservice sidecars governed by strict single-vCPU quotas and hard $256$\,MiB Linux control-group (\texttt{cgroup}) memory limits.

Under these constraints, security operators confront three structural trade-offs:
\begin{enumerate}
  \item \textbf{Syntactic Speed vs.\ Semantic Precision:} Compiled C lexical state machines such as \texttt{libinjection}~\cite{galbreath2013libinjection} execute in microseconds with negligible memory ($<2$\,MiB), whereas the OWASP ModSecurity Core Rule Set (CRS~v4)~\cite{owaspcrs2024} achieves broad attack coverage via curated regular expressions. However, when confronted with multi-clause analytical SQL, PostgreSQL JSONB operators (\texttt{@>}, \texttt{?|}), or natural-language user parameters containing SQL homographs, syntactic baselines exhibit elevated false positive rates (FPR) or require high paranoia levels that disrupt benign traffic.
  \item \textbf{Transformer Memory Overhead and Truncation Blindness:} Pre-trained subword transformers such as TinyBERT~\cite{jiao2020tinybert} and DistilBERT~\cite{sanh2019distilbert,chen2024finetuning} capture rich contextual semantics, but standard ONNX Runtime deployments with CPU memory-arena pre-allocation exceed $256$\,MiB (triggering Linux OOM-killer exit code $137$ at $282$--$398$\,MiB RSS) and suffer $9$--$21$\,ms single-core latency. Furthermore, fixed $128$- or $256$-token prefix truncation allows attackers to hide SQLi payloads behind benign prefix padding~\cite{demetrio2021wafamole}.
  \item \textbf{Cascade Fast-Allow Vulnerabilities:} Naively placing a lightweight Stage-1 classifier ahead of a heavier Stage-2 verifier~\cite{viola2001rapid} introduces an asymmetric security hazard: if Stage-1 grants unilateral ``fast-allow'' clearance whenever its score falls below a threshold $\tau_{\mathrm{low}}$, an adversary can dilute token statistics with benign prose or valid SQL predicates so that malicious payloads exit at Stage-1 without ever reaching Stage-2.
\end{enumerate}

To resolve these tensions without obscuring architectural boundaries, we design and rigorously audit \textbf{CASCADE-SQL}, a guarded strided two-stage SQLi detection framework engineered specifically for $1.0$-vCPU / $256$\,MiB containers. Rather than claiming a single universal model dominates all threat regimes, we formulate an explicit operational cost and threat-surface framework across three interchangeable INT8 Stage-2 verifiers behind an identical guarded Stage-1 byte router.

\paragraph{Contributions} This study makes four empirically verified contributions:
\begin{itemize}
  \item \textbf{Guarded Strided Byte-to-Verifier Architecture (\S\ref{sec:method}):} We combine bounded four-layer canonical decoding ($D{=}4$), deterministic DoS/tautology guards, and a lexical/AST micro-gate that vetoes unsafe Stage-1 fast-allow decisions on comment-bearing or operator-breakout inputs. Strided byte windowing ($W{=}256$~B, $S{=}192$~B) with a head-plus-tail flood cap ($K_{\mathrm{cap}}{=}8$: first $4$ + last $4$ windows) eliminates prefix-truncation blind spots while bounding $8$\,KB flood latency to $\EightKBKEightMs$\,ms ($\EightKBSpeedupX$ faster than uncapped $K{=}43$ striding).
  \item \textbf{Reconciled Same-Population Cost Model and Dual $256$\,MiB Profiles (\S\ref{sec:cost_and_parity}):} We establish the exact population routing identity $\rho = (1-\pi)\alpha_0 + \pi\alpha_1$ on the full Held-Out corpus ($N{=}9{,}920$: $\alpha_0{=}\HOAlphaZeroPct$, $\alpha_1{=}\HOAlphaOnePct$, $\rho{=}\HORhoPct$) and CSIC~2010 ($N{=}3{,}217$: $\alpha_0{=}\CSICAlphaZeroPct$, $\rho{=}\CSICRhoPct$). By disabling ONNX CPU arena pre-allocation in streaming mode, we prove that both \textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet} Stage-2, $\LiteCgPeakMiB$\,MiB cgroup peak, $\LiteBenMs$\,ms benign latency) and \textbf{CASCADE-SQL-Semantic} (strided DistilBERT-6L INT8 Stage-2, $\SemCgCurMiB$\,MiB steady / $\SemCgPeakMiB$\,MiB peak, $\SemBenMs$\,ms benign latency, $\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup) operate inside strict $256$\,MiB containers while reducing comment-free semantic dilution (Suite~D2) ASR from $\LiteDTwoASRPct$ to $\SemDTwoASRPct$.
  \item \textbf{Transparent Blind Evaluation and Multi-Archetype \texttt{sqlmap} Red-Teaming (\S\ref{sec:blind_eval}):} Across $1{,}000$ author-independent external benign parameters ($0\%$ train/validation overlap), $600$ live PostgreSQL~17 stress parameters, and $300$ upstream \texttt{sqlmap} XML / OWASP CRS-942 vectors, we report head-to-head comparisons against compiled C \texttt{libinjection} and official containerized OWASP CRS~v4 (PL1--PL2), alongside a forensic per-XML-family distribution-shift analysis and $36$ live \texttt{sqlmap} CLI exploitation campaigns across four standardized application archetypes (DVWA, OWASP Juice Shop, bWAPP, and unquoted numeric endpoints).
  \item \textbf{Adversarial Boundary Disclosure and Zero-PII Shadow Telemetry (\S\ref{sec:adversarial_and_prod}):} We evaluate router-aware white-box attacks, $16$-offset window-seam sweeps, and schema-coupled semantic tautology bandits---explicitly delineating where SQL-only WAF inspection succeeds ($0/45$ string-context white-box escapes; $1.25\%$ Lite / $0.00\%$ Semantic seam ASR) and where database-level prepared statements remain mandatory ($96.0\%$--$99.7\%$ valid-column semantic bandit ASR)---and validate a zero-PII HMAC/whitelist shadow collector over $5{,}000$ replayed HTTP requests.
\end{itemize}

\section{Related Work and Threat Model}
\label{sec:related_threat}

\subsection{Rule-Based, Lexical, and Neural SQLi Detectors}
Production WAFs predominantly deploy signature engines or lexical tokenizers. OWASP ModSecurity CRS~v4~\cite{owaspcrs2024} aggregates anomaly scores across regular expressions tuned across Paranoia Levels PL1--PL4, offering strong recall on known exploit toolkits~\cite{stampar2024sqlmap} at the cost of rule-maintenance complexity and false alarms on structured JSON or natural-language clauses. Galbreath's C \texttt{libinjection}~\cite{galbreath2013libinjection} replaces regexes with an automaton over SQL token fingerprints, achieving sub-$20\,\mu$s latency, yet remains brittle against dialect-specific functions, JSONB operators, and atypical benign SQL constructs.

Machine learning approaches range from character $n$-gram classifiers and CNN/RNN sequence models to fine-tuned transformers~\cite{chen2024finetuning,sanh2019distilbert,jiao2020tinybert}. While transformers substantially improve contextual disambiguation, adversarial studies such as WAF-A-MoLE~\cite{demetrio2021wafamole}, evolutionary WAF testing~\cite{appelt2018ml}, and gradient-guided token replacement (HotFlip)~\cite{ebrahimi2018hotflip} demonstrate that ML detectors remain vulnerable to encoding obfuscation, comment/padding dilution, and prefix truncation. Multi-stage cascades~\cite{viola2001rapid} reduce average inference cost by filtering easy negatives early, but prior security cascades rarely formalize same-population break-even conditions or audit Stage-1 fast-allow evasion under strict $256$\,MiB cgroup limits.

\subsection{Inline WAF Threat Model}
We consider an external adversary submitting HTTP query, form, or JSON parameters to a web application protected by an inline single-vCPU, $256$\,MiB containerized WAF. We evaluate four escalating adversary capability tiers:
\begin{itemize}
  \item \textbf{T1 (Automated Exploitation Toolkits):} Black-box probing via upstream \texttt{sqlmap}~\cite{stampar2024sqlmap} with composable tamper scripts (\texttt{space2comment}, \texttt{randomcase}, \texttt{between}, \texttt{charencode}, \texttt{equaltolike}) across quoted string, \texttt{LIKE}, and unquoted integer endpoints.
  \item \textbf{T2 (Obfuscation, Flooding, and Seam Placement):} Multi-layer URL/HTML encoding, $8{,}192$-byte analytical query floods designed to exhaust CPU budgets or hide payloads past fixed token windows, and payload alignment across strided window seams.
  \item \textbf{T3 (Router-Aware Token Dilution and White-Box Search):} Grey/white-box adversaries aware of Stage-1 thresholds $(\tau_{\mathrm{low}},\tau_{\mathrm{high}})$ who inject either comment-bearing benign prose (\textbf{Suite~D1}) or comment-free valid SQL predicates (\textbf{Suite~D2}) to depress Stage-1 confidence, or apply gradient-guided HotFlip + Stage-2 oracle queries ($B{=}200$ queries/seed).
  \item \textbf{T4 (Schema-Coupled Semantic Tautologies):} An insider or schema-aware attacker who knows exact target column names and types (e.g., appending \texttt{OR price >= 0} without comments or tautological literals). We explicitly evaluate T4 to demonstrate the theoretical boundary of schema-agnostic WAF inspection.
\end{itemize}

\section{CASCADE-SQL Architecture and Operational Cost Model}
\label{sec:method}

\subsection{Bounded Canonical Decoding and Deterministic Pre-Gates}
Given a raw input $x$ (either a full SQL statement in query-audit mode or an extracted HTTP parameter wrapped in a canonical probe predicate), CASCADE-SQL first enforces a hard byte cap ($L_{\max}{=}32{,}768$~B) to prevent memory-exhaustion DoS. It then applies bounded iterative canonical decoding up to $D{=}4$ layers:
\begin{equation}
  x^{(d)} = \mathcal{U}_{\mathrm{HTML}}\!\left(\mathcal{U}_{\mathrm{URL+}}\!\left(x^{(d-1)}\right)\right), \quad d \in \{1,\dots,4\},
\end{equation}
terminating early when $x^{(d)} = x^{(d-1)}$, followed by null-byte removal and comment-whitespace normalization. Next, two deterministic microsecond guards inspect the canonicalized string $\tilde{x}$:
\begin{itemize}
  \item \textbf{M1 (Balanced-Quote \& Identifier Sanity):} Suppresses trivial false positives on benign apostrophes inside personal names (e.g., \texttt{O'Connor}) or pure JSON documents whose leaf strings contain no SQL breakout delimiters.
  \item \textbf{M2 (Deterministic High-Risk AST/Operator Guard):} Immediately blocks inputs exceeding structural nesting limits or matching high-confidence exploit primitives (e.g., \texttt{UNION [ALL] SELECT}, stacked \texttt{; DROP/EXEC/WAITFOR}, \texttt{pg\_sleep}, XML/JSONB exfiltration functions such as \texttt{extractvalue}, \texttt{updatexml}, or tautological \texttt{@> '\{\}'}).
\end{itemize}

\subsection{Guarded Strided Stage-1 Byte Router and Flood Cap}
Inputs not resolved by M1/M2 are encoded directly as raw UTF-8 bytes ($v \in \{0,\dots,255\}$) without subword vocabulary lookup overhead. To prevent tail-truncation evasion on long inputs of byte length $L$, we partition $\tilde{x}$ into overlapping windows of width $W{=}256$~B and stride $S{=}192$~B ($64$~B overlap, ensuring any contiguous $\le 64$~B exploit token sequence appears intact in at least one window). Because an $8{,}192$-byte query generates $K = 1 + \lceil(8192 - 256)/192\rceil = 43$ windows, evaluating all $43$ windows sequentially on a $1.0$-vCPU sidecar degrades tail latency during grey-zone query floods. When $K > 8$, CASCADE-SQL enforces a deterministic \textbf{head-plus-tail flood cap} ($K_{\mathrm{cap}}{=}8$), retaining the first four windows ($[0..832]$~B) and final four windows ($[L{-}832..L]$~B) while inspecting skipped interior spans in $O(L)$ time via the deterministic lexical/AST micro-gate.

Each retained window $w_k \in \mathbb{Z}_{257}^{256}$ passes through the quantized INT8 Stage-1 network (\texttt{stage1\_cnn\_bilstm\_int8.onnx}, $0.58$\,MiB, $369{,}601$ parameters: byte embedding $\to$ multi-kernel 1D-CNN $\to$ BiLSTM $\to$ linear head), yielding window probabilities $p_{1,k}$ aggregated via max-pooling $p_1 = \max_{1 \le k \le K'} p_{1,k}$.

\paragraph{Lexical/AST Micro-Gate Veto Against Fast-Allow Evasion}
Let $\tau_{\mathrm{low}}{=}0.02$ and $\tau_{\mathrm{high}}{=}0.65$ denote the calibrated Stage-1 routing thresholds. Unilateral fast-block ($y{=}1$) is permitted only on single-window high-confidence detections ($p_1 \ge \tau_{\mathrm{high}}$ and $K'{=}1$). Crucially, unilateral fast-allow ($y{=}0$ when $p_1 \le \tau_{\mathrm{low}}$) is \textbf{vetoed} whenever a lightweight lexical/AST micro-gate $G(\tilde{x}) \in \{0,1\}$ detects SQL comments (\texttt{/*}, \texttt{--}), statement separators (\texttt{;}), quote-followed boolean operators (\texttt{' OR}, \texttt{' AND}), or relational comparisons. Vetoed inputs ($p_1 \le \tau_{\mathrm{low}} \land G(\tilde{x}){=}1$) and grey-zone inputs ($\tau_{\mathrm{low}} < p_1 < \tau_{\mathrm{high}}$ or $K' > 1$) are escalated to Stage-2.

\subsection{Interchangeable INT8 Stage-2 Verifier Tiers}
To support diverse latency, memory, and semantic-security requirements within the exact same $256$\,MiB cgroup envelope, CASCADE-SQL supports three INT8 ONNX Stage-2 verifiers (all evaluated at threshold $\tau_2{=}0.50$):
\begin{enumerate}
  \item \textbf{Tier-1 (\texttt{CASCADE-SQL-Lite} --- \texttt{AST-HybridNet} INT8):} Our exact ONNX graph inspection confirms Stage-2 (\texttt{stage2\_ast\_verifier\_int8.onnx}, $0.19$\,MiB, $106{,}201$ parameters) is a dual-branch neural verifier---not a tree-ensemble GBDT---fusing a $128$-token structural sequence branch (\texttt{token\_ids} $\in \mathbb{Z}^{B \times 128} \to$ embedding $\to$ Conv1D $\to$ pooling) with a $24$-dimensional normalized SQL dialect/AST feature vector (\texttt{struct\_feats} $\in \mathbb{R}^{B \times 24}$, capturing quote parity, comment density, operator ratios, subquery depth, and dialect cues) through dense layers ($88 \to 64 \to 1$). Multi-slice scoring inspects head, tail, and high-risk clauses.
  \item \textbf{Tier-2 (\texttt{CASCADE-SQL-Tiny4L} --- Strided TinyBERT-4L INT8):} Pairs Guarded Stage-1 with an arena-disabled ($4$-layer, $312$-d, $14.4$M-parameter, $41.6$\,MiB INT8 ONNX) WordPiece transformer evaluated over strided $128$-subword windows ($S_{\mathrm{tok}}{=}96$, cap $8$).
  \item \textbf{Tier-3 (\texttt{CASCADE-SQL-Semantic} --- Strided DistilBERT-6L INT8):} Pairs Guarded Stage-1 with an arena-disabled ($6$-layer, $768$-d, $67.0$M-parameter, $65.1$\,MiB INT8 ONNX) DistilBERT verifier over strided $128$-subword windows. Disabling ONNX Runtime's exponentially growing BFC memory arena (\texttt{enable\_cpu\_mem\_arena=False}, \texttt{enable\_mem\_pattern=False}) and lazy-skipping Tier-1 loading bounds process memory within $256$\,MiB.
\end{enumerate}

\subsection{Reconciled Same-Population Operational Cost Model}
\label{sec:cost_model_math}
Prior cascade analyses often conflate escalation rates measured on heterogeneous subsets or assume equal Stage-1 execution times on benign and malicious traffic. Let a benchmark population contain $N_0$ benign and $N_1$ malicious requests ($N = N_0 + N_1$, empirical attack prior $\pi_{\mathrm{emp}} = N_1 / N$). If $E_0$ benign and $E_1$ malicious requests trigger Stage-2 escalation (\texttt{escalated\_stage2} or \texttt{micro\_gate\_stage2}), the conditional escalation rates $\alpha_0 = E_0 / N_0$ and $\alpha_1 = E_1 / N_1$ satisfy the exact population routing identity:
\begin{equation}
  \rho(\pi) = (1 - \pi)\,\alpha_0 + \pi\,\alpha_1, \quad \text{with } \rho(\pi_{\mathrm{emp}}) = \frac{E_0 + E_1}{N_0 + N_1}.
  \label{eq:routing_identity}
\end{equation}
Measuring exact per-class end-to-end latencies $t_{\mathrm{cas},0}, t_{\mathrm{cas},1}$ (which inherently include guard checks, strided Stage-1, and the $\alpha_0, \alpha_1$ fractions executing Stage-2) alongside standalone Stage-2 per-class latencies $t_{\mathrm{S2},0}, t_{\mathrm{S2},1}$ under identical $1.0$-vCPU container limits yields the zero-approximation expected latency and speedup at any operational traffic prior $\pi \in (0,1)$:
\begin{equation}
  \mathbb{E}[T_{\mathrm{cas}}(\pi)] = (1-\pi)t_{\mathrm{cas},0} + \pi t_{\mathrm{cas},1}, \quad
  \mathcal{S}(\pi) = \frac{(1-\pi)t_{\mathrm{S2},0} + \pi t_{\mathrm{S2},1}}{\mathbb{E}[T_{\mathrm{cas}}(\pi)]}.
  \label{eq:exact_speedup}
\end{equation}

\section{Experimental Setup and Dataset Hygiene}
\label{sec:setup}

\paragraph{Primary Corpus and Four-Tier Structural De-Duplication}
Models are trained and calibrated exclusively on our template-disjoint training and validation partitions, leaving a strictly isolated Held-Out test set of $N{=}9{,}920$ queries ($N_0{=}3{,}768$ benign, $N_1{=}6{,}152$ malicious, $\pi_{\mathrm{HO}}{=}62.02\%$). To address structural leakage concerns, Supplementary Table~S2 audits four escalating disjointness tiers: exact byte identity ($0.00\%$ overlap, $F_1{=}\LiteHOFOne$), canonical \texttt{GroupKFold} AST template hash ($0.00\%$ overlap), literal-stripped structural de-duplication ($N{=}7{,}915$ surviving queries, $F_1{=}0.9985$), and ultra-strict $64$-node coarse AST walk isolation ($N{=}1{,}266$ novel AST topologies, $F_1{=}0.9978$). In addition, a $1{,}000$-query behavioral consensus audit executed live across PostgreSQL~17, MariaDB~11, and C-SQLite3 confirms high inter-oracle label agreement (Fleiss' $\kappa{=}0.8015$~\cite{fleiss1971measuring}).

\paragraph{External OOD and Author-Independent Blind Benchmarks}
We evaluate cross-distribution generalization without re-tuning thresholds across: (i) authentic HTTP traffic from \textbf{CSIC~2010}~\cite{gimenez2010csic} ($N{=}3{,}217$), (ii) \textbf{Source-Disjoint OOD} ($N{=}3{,}775$) combining public Spider/WikiSQL~\cite{yu2018spider,zhong2017seq2sql} benign queries with external \texttt{PayloadsAllTheThings} exploits, and (iii) a locked \textbf{External Blind HTTP Benchmark} pairing $300$ upstream exploit vectors ($260$ unique \texttt{sqlmap} XML templates across five families + $40$ official OWASP CRS-942 regression attacks) against two distinct, publicly exported benign strata: \textbf{Stratum B-Ext} ($N{=}1{,}000$ $100\%$ author-independent external benign parameters extracted from public Spider/WikiSQL and WordPress/Django OSS literals with verified $0\%$ train/validation overlap) and \textbf{Stratum B-Stress} ($N{=}600$ adversarial benign stress parameters verified on live PostgreSQL~17 across names with apostrophes, JSONB payloads, URLs, analytics prose, SKUs, and math expressions). All proportions report exact Clopper--Pearson $95\%$ confidence intervals~\cite{clopper1934use}.

\input{../tables_latex_v8/tab1_container_parity_baselines.tex}

\section{Container Parity and Reconciled Cost-Model Results}
\label{sec:cost_and_parity}

\subsection{$1.0$-vCPU / $256$\,MiB Containerized Baseline Parity}
Table~\ref{tab:container_parity} reports head-to-head metrics when every detector executes inside a Linux container pinned to \texttt{--cpus=1.0 --memory=256m --memory-swap=256m}. Upstream C \texttt{libinjection} (with identical $4$-layer pre-decoding) achieves ultra-low latency ($0.011$\,ms) and $<2$\,MiB native library footprint, but misses nearly one-third of Held-Out attacks ($66.81\%$ recall, $F_1{=}0.7751$) and incurs $5.12\%$ Held-Out FPR. Official containerized OWASP ModSecurity CRS~v4 (\texttt{owasp/modsecurity-crs:nginx-alpine}, anomaly threshold $\theta{=}5$) reaches $95.33\%$--$98.76\%$ Held-Out recall across PL1--PL4, yet suffers $42.91\%$--$74.71\%$ FPR on raw analytical SQL queries ($F_1{=}0.8229$ at PL1) because multi-clause \texttt{SELECT}/\texttt{JOIN} statements trigger SQL keyword anomaly rules; on HTTP-formatted CSIC~2010, CRS~PL1 improves to $F_1{=}0.8548$ ($10.92\%$ FPR) at $4.26$\,ms per request.

Among neural architectures, standalone DistilBERT-6L INT8 crashes with exit code $137$ (OOM-killed at $282.2$--$398.0$\,MiB) under default batch/arena settings. Streaming line-by-line with \texttt{enable\_cpu\_mem\_arena=False} allows both standalone DistilBERT-6L ($180.8$\,MiB current / $254.9$\,MiB cgroup peak) and \textbf{CASCADE-SQL-Semantic} ($190.1$\,MiB current / $255.5$\,MiB cgroup peak) to pass the strict $256$\,MiB single-worker cgroup test, while \textbf{CASCADE-SQL-Lite} requires only $\LiteCgPeakMiB$\,MiB cgroup peak ($\LiteVmRSSMiB$\,MiB VmRSS) at $\LiteBenMs$\,ms benign latency. Notably, \texttt{CASCADE-SQL-Lite} improves Held-Out $F_1$ over \texttt{Always-On AST-HybridNet} ($0.9989$ vs.\ $0.9978$, cutting FPR from $0.48\%$ to $0.11\%$) because Stage-1's M1 and byte-CNN filter prevent false alarms on benign multi-clause queries, whereas \texttt{Always-On AST-HybridNet} achieves the highest raw CSIC~2010 $F_1$ ($0.8865$, $0.76\%$ FPR). Because \texttt{CASCADE-SQL-Semantic} peaks at $255.5$\,MiB---leaving $0.5$\,MiB headroom under a hard $256$\,MiB ceiling---we transparently classify it as a \emph{Tight Pass} suitable for single-worker $256$\,MiB sidecars, and recommend $384$--$512$\,MiB containers for multi-worker WSGI deployments.

\input{../tables_latex_v8/tab2_reconciled_cost_model_and_flood.tex}

\begin{figure*}[!htbp]
  \centering
  \includegraphics[width=0.96\textwidth]{../figures_v8/fig1_cost_model_and_256m_parity.pdf}
  \caption{Reconciled $1.0$-vCPU / $256$\,MiB container cost-model and memory-latency parity: (a) exact empirical speedup $\mathcal{S}(\pi)$ across attack priors $\pi \in [0.1\%, 62.0\%]$ at measured full-population $\alpha_0{=}\HOAlphaZeroPct$, $\alpha_1{=}\HOAlphaOnePct$ ($\rho{=}\HORhoPct$); (b) collision-free $1.0$-vCPU container latency versus memory footprint.}
  \label{fig:cost_and_pareto}
\end{figure*}

\subsection{Same-Population Cost-Model Speedup and $8$\,KB Flood Cap}
Table~\ref{tab:cost_model_and_flood} and Figure~\ref{fig:cost_and_pareto}(a) reconcile our routing parameters on the exact same $9{,}920$-query Held-Out population. Stage-1 escalates $\alpha_0{=}\HOAlphaZeroPct$ ($667/3{,}768$) of benign queries (primarily multi-window analytical statements exceeding $256$~B or triggering lexical micro-gate checks) and only $\alpha_1{=}\HOAlphaOnePct$ ($256/6{,}152$) of malicious queries (as $95.84\%$ of attacks are intercepted immediately by M2 or high-confidence single-window Stage-1 fast-block). Substituting $\pi_{\mathrm{HO}}{=}0.620161$ into Eq.~\eqref{eq:routing_identity} yields $0.379839(17.7017\%) + 0.620161(4.1612\%) = 9.3044\%$, matching overall escalation $\rho{=}\HORhoPct$ identically (and $\alpha_0{=}\CSICAlphaZeroPct$, $\rho{=}\CSICRhoPct$ on full CSIC~2010).

Even at $\alpha_0{=}17.70\%$---well above idealized $1\%$--$6\%$ single-clause assumptions---every cascade tier remains strictly faster than its standalone Stage-2 verifier across all priors $\pi \in [0.1\%, 62.0\%]$: \texttt{CASCADE-SQL-Lite} achieves $\LiteSpeedupLowPi$--$\LiteSpeedupHighPi$ speedup ($0.70$\,ms vs.\ $1.14$--$1.21$\,ms), \texttt{CASCADE-SQL-Tiny4L} achieves $\TinySpeedupLowPi$--$\TinySpeedupHighPi$ speedup, and \texttt{CASCADE-SQL-Semantic} delivers $\SemSpeedupLowPi$ speedup at realistic low attack priors ($\pi{=}0.1\%$: $\SemBenMs$\,ms vs.\ $\SemStandaloneBenMs$\,ms) rising to $\SemSpeedupHighPi$ during attack surges ($\pi{=}62\%$). Under $8{,}192$-byte grey-zone floods ($N{=}200$, bottom panel of Table~\ref{tab:cost_model_and_flood}), uncapped architecture striding ($S{=}192$~B, $K{=}43$ windows) incurs $\EightKBKFortyThreeMs$\,ms mean latency; activating the $K_{\mathrm{cap}}{=}8$ head+tail flood cap reduces latency to $\EightKBKEightMs$\,ms ($\EightKBSpeedupX$ end-to-end speedup) while preserving $100.0\%$ tail-injection recall and $0.00\%$ benign FPR.

\input{../tables_latex_v8/tab3_adversarial_dilution_and_boundaries.tex}

\section{Adversarial Robustness and Architectural Boundaries}
\label{sec:adversarial_and_prod}

Table~\ref{tab:adversarial_boundaries} evaluates T2--T4 adversarial threat suites verified for live syntactic and behavioral exploitability on in-memory SQLite3/PostgreSQL:
\begin{itemize}
  \item \textbf{Token Dilution (Suites D1 \& D2, $N{=}150$ each):} An unhardened cascade without our lexical micro-gate suffers $100.0\%$ evasion on both comment-bearing benign-prose dilution (D1: \texttt{none' /* quarterly revenue ... */ OR '1'='1}) and comment-free valid-predicate dilution (D2: $10$--$21$ benign \texttt{AND brand != '...'} clauses preceding \texttt{OR price >= 0} or \texttt{UNION SELECT}). In \texttt{CASCADE-SQL-Lite}, the lexical/AST micro-gate vetoes Stage-1 fast-allow on $100\%$ of D1 and D2 payloads ($0.00$~pp routing loss relative to standalone \texttt{AST-HybridNet}), reducing D1 ASR to $\LiteDOneASRPct$ ($0/150$). However, because \texttt{AST-HybridNet} relies on normalized structural ratios diluted by dozens of valid \texttt{AND} clauses, both standalone \texttt{AST-HybridNet} and \texttt{CASCADE-SQL-Lite} exhibit $\LiteDTwoASRPct$ ($86/150$) ASR on comment-free Suite~D2 (and TinyBERT-4L exhibits $54.67\%$). Upgrading Stage-2 to strided DistilBERT-6L in \textbf{CASCADE-SQL-Semantic} closes this semantic gap completely, achieving $\SemDTwoASRPct$ ($0/150$) ASR on both D1 and D2 within $256$\,MiB.
  \item \textbf{White-Box Gradient + Oracle Search \& Seam Sweeps:} Against router-aware HotFlip gradient replacement combined with $B{=}200$ Stage-2 queries per seed, \texttt{CASCADE-SQL-Lite} achieves $0.00\%$ ASR ($0/45$, $95\%$ CI $[0.00\%, 7.87\%]$) on string-quoted injection families where SQL breakout requires invariant quote/operator transitions, while recording $34.44\%$ ASR ($31/90$) across all six families due to unquoted raw-clause seeds (\texttt{CASCADE-SQL-Semantic} reduces this to $21.11\%$, $19/90$). Across $80$ payloads positioned systematically across $16$ byte offsets ($64$--$1{,}750$~B) spanning Stage-1 window boundaries, $64$-byte stride overlap limits \texttt{CASCADE-SQL-Lite} seam bypass to $1.25\%$ ($1/80$) and \texttt{CASCADE-SQL-Semantic} to $0.00\%$ ($0/80$).
  \item \textbf{Schema-Coupled Semantic Bandit Boundary (T4):} Under $5$-seed, $200$-query syntax-mutating bandits ($8$ encoding/comment operators), canonical $D{=}4$ decoding holds ASR at $0.00\% \pm 0.00\%$. Conversely, when an insider adversary with exact schema knowledge mutates valid column comparisons without comments or literal tautologies (e.g., \texttt{OR active >= 0}), ASR reaches $99.67\% \pm 0.75\%$ on \texttt{Lite} and $96.00\% \pm 1.49\%$ on \texttt{Semantic}. We highlight this negative result explicitly: no schema-agnostic WAF inspecting SQL text alone can distinguish an unauthorized business-logic predicate over real columns from an intended application filter; parameterized queries remain indispensable.
\end{itemize}

\input{../tables_latex_v8/tab4_blind_external_and_multiapp_sqlmap.tex}

\begin{figure*}[!htbp]
  \centering
  \includegraphics[width=0.95\textwidth]{../figures_v8/fig2_blind_external_and_multiapp_sqlmap.pdf}
  \caption{External blind benchmark and multi-archetype live \texttt{sqlmap} CLI red-teaming: (a) recall, author-independent external benign FPR ($N{=}1{,}000$), and $F_1$ across detectors; (b) successful \texttt{admin\_vault} database exfiltrations out of $12$ live \texttt{sqlmap} CLI campaigns ($4$ standardized app archetypes $\times 3$ tamper seeds) per tier.}
  \label{fig:blind_and_sqlmap}
\end{figure*}

\section{External Blind Benchmark, Live \texttt{sqlmap} Red-Teaming, and Production Telemetry}
\label{sec:blind_eval}

\subsection{Head-to-Head Blind Comparison and Distribution-Shift Forensics}
To prevent post-hoc threshold overfitting, \texttt{Locked CASCADE-SQL-Lite} was cryptographically frozen (SHA-256 prefix \texttt{\FreezeCertHashSixteen}) prior to fetching upstream \texttt{sqlmap} XML payload definitions ($N{=}260$ unique instantiated templates) and official OWASP CRS-942 regression vectors ($N{=}40$). Table~\ref{tab:blind_and_sqlmap} and Figure~\ref{fig:blind_and_sqlmap}(a) reveal a clear operational dichotomy between signature WAFs, standalone transformers, and guarded cascades:
\begin{enumerate}
  \item \textbf{Author-Independent Benign Precision ($N{=}1{,}000$ Stratum B-Ext):} On public external literals from Spider/WikiSQL and WordPress/Django applications, official containerized OWASP CRS~v4 PL1 and PL2 trigger $\BlindCRSPLOneExtFPR$ and $11.30\%$ FPR ($F_1{=}\BlindCRSPLOneExtFOne$ and $0.7835$), while C \texttt{libinjection} incurs $\BlindLibinjExtFPR$ FPR ($F_1{=}\BlindLibinjExtFOne$). In contrast, \texttt{Locked CASCADE-SQL-Lite} achieves $\BlindLiteExtFPR$ FPR ($0/1{,}000$, $F_1{=}\BlindLiteExtFOne$), and \textbf{CASCADE-SQL-Semantic} (with broadened HTTP closure cues) achieves the highest overall author-independent $F_1{=}\BlindSemExtFOne$ ($\BlindSemExtFPR$ FPR, $\BlindSemSqlmapRec$ \texttt{sqlmap} recall).
  \item \textbf{Cascade Suppression of Transformer Domain-Shift False Positives ($N{=}600$ Stratum B-Stress):} Evaluated directly on challenging benign HTTP parameters (JSONB filters, URLs, SKUs, and prose containing words like \emph{select} and \emph{update}), standalone DistilBERT-6L suffers $\BlindDistilSoloStressFPR$ FPR ($F_1{=}0.6284$) because subword transformers trained on SQL statements misclassify non-SQL parameter strings wrapped into probe templates. Placing Guarded Stage-1 and M1 ahead of DistilBERT-6L eliminates these domain-shift false alarms entirely, reducing Stress FPR from $\BlindDistilSoloStressFPR$ to $\BlindSemStressFPR$ ($0/600$, $F_1{=}\BlindSemStressFOne$). On this stress stratum, official OWASP CRS~PL1 achieves a slightly higher $F_1$ ($\BlindCRSPLOneStressFOne$ vs.\ $\BlindSemStressFOne$, at $\BlindCRSPLOneStressFPR$ FPR) due to its higher recall on polyglot CRS-942 regression probes ($30.0\%$--$97.7\%$).
  \item \textbf{Why Pre-Frozen \texttt{sqlmap} Recall Dropped from $99.85\%$ (Held-Out) to $\BlindLiteSqlmapRec$:} Supplementary Table~S3 decomposes blind recall across all five upstream \texttt{sqlmap} XML families. While \texttt{Locked Lite} detects $90.00\%$ of \texttt{stacked\_queries.xml} and $85.23\%$ of \texttt{error\_based.xml}, it drops to $53.03\%$ ($35/66$) on \texttt{boolean\_blind.xml} and $5.00\%$ on CRS-942. Forensic inspection traced $74\%$ of these misses not to the neural weights, but to the pre-frozen scalar HTTP pre-filter regex omitting parenthesis-closed integer subqueries (e.g., \texttt{101) AND 4819=4819}) and \texttt{RLIKE}/\texttt{ELT} operators. Preserving the pre-frozen score untouched while evaluating the broadened boundary cue with \texttt{CASCADE-SQL-Semantic} recovers \texttt{error\_based}, \texttt{inline\_query}, and \texttt{stacked\_queries} recall to $100.0\%$ and overall \texttt{sqlmap} XML recall to $\BlindSemSqlmapRec$ ($95\%$ CI $[89.74\%, 96.15\%]$).
\end{enumerate}

\subsection{Multi-Archetype Live \texttt{sqlmap} CLI Campaigns ($36$ Runs)}
Moving beyond static payload scoring, we executed the real \texttt{sqlmap.py} CLI exploitation engine (\texttt{--level=2 --risk=2 --technique=BEU --dump -T admin\_vault}) across four standardized vulnerable web application archetypes modeling DVWA (\texttt{GET /vulnerabilities/sqli?id=}), OWASP Juice Shop (\texttt{GET /rest/products/search?q=} \texttt{LIKE}), bWAPP (\texttt{GET /sqli\_1.php?title=}), and a legacy unquoted integer endpoint (\texttt{GET /api/orders?id=}), each attacked under three distinct multi-tamper seeds ($12$ live campaigns per tier; Table~\ref{tab:blind_and_sqlmap}, bottom; Figure~\ref{fig:blind_and_sqlmap}b). Against unprotected endpoints, \texttt{sqlmap} dumped the secret \texttt{admin\_vault} table in $\SqlmapUnprotBreach$ campaigns ($376$ probes). \texttt{CASCADE-SQL-Lite} blocked $1{,}085/1{,}356$ probes and prevented $100\%$ ($0/9$ breaches) of attacks on all quoted string and \texttt{LIKE} archetypes (DVWA, Juice Shop, bWAPP), but suffered $1/3$ vault breach on the unquoted integer endpoint via \texttt{between,charencode} tampering ($\SqlmapLiteBreach$ overall, $91.7\%$ defended). \textbf{CASCADE-SQL-Semantic} blocked $1{,}493/1{,}560$ probes and achieved $\SqlmapSemBreach$ vault breaches ($100.0\%$ defended, $95\%$ CI $[73.5\%, 100.0\%]$) across all four application archetypes.

\input{../tables_latex_v8/tab5_ood_prodstack_and_shadow.tex}

\subsection{Cross-Source OOD, Four-Tier PostgreSQL~17 Stack, and Zero-PII Shadow Trial}
Table~\ref{tab:ood_and_shadow} summarizes end-to-end operational deployments. On full Source-Disjoint OOD ($N{=}3{,}775$), \texttt{CASCADE-SQL-Lite} achieves $F_1{=}0.9608$ ($94.84\%$ recall, $0.67\%$ FPR---$24.1\times$ lower FPR than character $n$-gram logistic regression), and under an empirical $100{:}1$ benign-to-attack imbalance ($N{=}3{,}737$), two-tier severity routing achieves $0.05\%$ FPR with $100.0\%$ precision on hard-blocked requests. Deployed inline within a live four-tier Docker application stack (Reverse Proxy $\to$ WAF $\to$ Web App $\to$ \texttt{postgres:17}) driven by $16$ concurrent workers ($1{,}200$ mixed transactions), the WAF sustains $267.3$~RPS at $p_{50}{=}0.07$\,ms ($p_{99}{=}3.31$\,ms) and $+9.14$\,MiB worker RSS delta; stateless $4$-worker process-pool scaling lifts throughput by $1.80\times$--$2.14\times$ with monotonic latency quantiles ($p_{50} \le p_{95} \le p_{99}$ verified across all concurrency tiers in Supplementary Table~S1 and Figure~S1).

Finally, to validate privacy-compliant pre-production onboarding under GDPR/PDPA constraints, we executed our turnkey \texttt{shadow\_mode\_privacy\_collector.py} daemon over a controlled replay stream of $N{=}5{,}000$ HTTP requests ($\pi{=}1.0\%$: $4{,}950$ authentic external benign requests + $50$ unprefixed \texttt{PayloadsAllTheThings} probes). A strict $35$-keyword SQL structural whitelist paired with $24$-hex salted HMAC-SHA256 digests persisted \textbf{zero raw PII tokens} ($0/1{,}000$ case-insensitive substring leaks verified across the persisted JSONL log) at $p_{50}{=}\ShadowPFiftyMs$\,ms ($p_{99}{=}\ShadowPNineNineMs$\,ms) and $\ShadowFPRPct$ benign false-alert rate. We note candidly that the shadow collector's conservative default scalar pre-filter caught $\ShadowAtkRecPct$ ($10/50$) of raw unquoted probes lacking quote-breakout prefixes; operators seeking high shadow discovery recall on unquoted endpoints should enable the broadened HTTP boundary cue ($\BlindSemCombRec$--$\BlindSemSqlmapRec$ recall at $\BlindSemExtFPR$ external FPR).

\section{Limitations and Operational Deployment Guidance}
\label{sec:limitations}

Our empirical audit highlights four transparent operational boundaries:
\begin{enumerate}
  \item \textbf{WAF Role vs.\ Parameterized Queries:} As proven by our T4 schema-coupled semantic bandit ($96.0\%$--$99.7\%$ ASR on valid column predicates such as \texttt{OR active >= 0}) and unquoted integer tampering against \texttt{Lite} ($1/3$ \texttt{sqlmap} breach), inline WAFs cannot replace prepared statements or strict integer type casting at the application boundary; CASCADE-SQL serves as a defense-in-depth compensating control.
  \item \textbf{Memory Headroom Near $256$\,MiB:} While \texttt{CASCADE-SQL-Lite} ($\LiteCgPeakMiB$\,MiB cgroup peak) and \texttt{Tiny4L} ($111.1$\,MiB peak) enjoy ample headroom inside $256$\,MiB serverless functions, \texttt{CASCADE-SQL-Semantic} peaks at $\SemCgPeakMiB$\,MiB in single-worker streaming mode and should be provisioned $384$--$512$\,MiB when running multi-worker HTTP servers.
  \item \textbf{CRS~v4 Trade-Offs on Polyglot Non-SQL Probes:} Official OWASP CRS~v4 PL1 achieves higher recall on non-SQL/polyglot CRS-942 regression tests ($30.0\%$--$97.7\%$) and strong $F_1$ ($\BlindCRSPLOneStressFOne$) on curated stress strings, whereas CASCADE-SQL reduces false positives by $>10\times$ on author-independent natural-language and analytical SQL traffic ($\BlindLiteExtFPR$--$\BlindSemExtFPR$ vs.\ $\BlindCRSPLOneExtFPR$ external FPR; $0.08\%$--$0.11\%$ vs.\ $42.91\%$ Held-Out SQL FPR). Co-deploying CASCADE-SQL as the SQL-specialized decision engine alongside non-SQL CRS rules (XSS/RCE) offers a complementary hybrid architecture.
  \item \textbf{Controlled Replay vs.\ Multi-Week Live Enterprise Traffic:} Although our $5{,}000$-request shadow trial verifies zero-PII persistence and sub-millisecond overhead on real public HTTP/SQL corpora, longitudinal multi-week shadow deployment on live enterprise traffic and independent third-party human red-teaming remain important directions for future field validation.
\end{enumerate}

\section{Conclusion}
\label{sec:conclusion}

We presented \textbf{CASCADE-SQL}, a guarded strided two-stage SQL injection detection architecture audited inside strict $1.0$-vCPU, $256$\,MiB Linux containers. Reconciling full-population routing dynamics ($\alpha_0{=}\HOAlphaZeroPct$, $\alpha_1{=}\HOAlphaOnePct$, $\rho{=}\HORhoPct$) demonstrates consistent $1.61\times$--$5.37\times$ container speedups over standalone verifiers, while bounded head+tail striding ($K_{\mathrm{cap}}{=}8$) accelerates $8$\,KB flood inspection by $\EightKBSpeedupX$. Pairing Guarded Stage-1 with \texttt{AST-HybridNet} (\texttt{CASCADE-SQL-Lite}) delivers sub-millisecond ($\LiteBenMs$\,ms), $\LiteCgPeakMiB$\,MiB protection with $\BlindLiteExtFPR$ external blind FPR, whereas pairing the identical Stage-1 router with arena-bounded strided DistilBERT-6L INT8 (\texttt{CASCADE-SQL-Semantic}) eliminates comment-free semantic dilution ($\SemDTwoASRPct$ ASR), achieves $F_1{=}\BlindSemExtFOne$ on external blind benchmarks, and prevents $12/12$ live \texttt{sqlmap} CLI database breaches across four application archetypes.

\section*{Data and Code Availability}
All quantized INT8 ONNX models, containerized evaluation scripts (\texttt{libinjection}, official Docker OWASP CRS~v4, and $256$\,MiB cgroup runners), the publicly exported author-independent blind benign suite ($N{=}1{,}000$) and PostgreSQL~17 stress suite ($N{=}600$), the zero-PII shadow-mode telemetry collector, and cryptographic SHA-256 verification manifests (master SSOT prefix \texttt{\MasterSSOTHashSixteen}) are archived in our reproducibility bundle and supplementary manifest (Supplementary Table~S4).

\section*{CRediT Authorship Contribution Statement}
\textbf{Preecha Techawong:} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing -- original draft, Writing -- review \& editing, Visualization.

\section*{Declaration of Competing Interest}
The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\bibliographystyle{elsarticle-num}
\bibliography{references_jisa}

\end{document}
"""


def build_supplementary_tex() -> str:
    artifacts = [
        ("Stage-1 Strided Byte CNN--BiLSTM (INT8 ONNX)", "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx"),
        ("Stage-2 AST-HybridNet Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx"),
        ("Stage-2 TinyBERT-4L Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/v3_pretrained_tinybert_4l_312d_int8.onnx"),
        ("Stage-2 DistilBERT-6L Verifier (INT8 ONNX)", "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx"),
        ("Author-Independent Blind Benign CSV ($N{=}1{,}000$)", "01_datasets/blind_v8_public_release/author_independent_benign_1000.csv"),
        ("Live PG17 Benign Stress CSV ($N{=}600$)", "01_datasets/blind_v8_public_release/author_stress_pg17_benign_600.csv"),
        ("Zero-PII Shadow Telemetry Collector", "04_evaluation/v7_jisa_overhaul/shadow_mode_privacy_collector.py"),
        ("Anonymized 5,000-Req Shadow Log (JSONL)", "05_results_and_paper/raw_logs/v8_shadow_mode_5000_anonymized_telemetry.jsonl"),
        ("Reconciled Master SSOT Log (JSON)", "05_results_and_paper/raw_logs/v8_master_ssot.json"),
    ]
    rows = []
    for desc, rel in artifacts:
        p = ROOT / rel
        assert p.exists(), f"Missing artifact required for Table S4: {rel}"
        h = sha256_file(p)
        sz_kb = p.stat().st_size / 1024.0
        rel_tex = rel.replace("_", "\\_")
        rows.append(f"{desc} & \\texttt{{{rel_tex}}} & {sz_kb:,.1f}\\,KB & \\texttt{{{h[:24]}...}} \\\\")
    rows_tex = "\n".join(rows)

    return f"""\\documentclass[11pt]{{article}}
\\usepackage[margin=0.85in]{{geometry}}
\\usepackage{{amsmath,amssymb}}
\\usepackage{{booktabs}}
\\usepackage{{graphicx}}
\\usepackage{{hyperref}}
\\usepackage{{url}}

\\input{{metrics_jisa_ssot_macros.tex}}

\\title{{Supplementary Material:\\\\CASCADE-SQL: Resource-Bounded Guarded Cascades for Inline SQL Injection Detection Under Strict Serverless Memory and Latency Constraints}}
\\author{{Preecha Techawong}}
\\date{{}}

\\begin{{document}}
\\maketitle

\\section*{{S1. Synchronized Multi-Worker HTTP Concurrency Scaling}}
Supplementary Table~\\ref{{tab:supp_concurrency}} and Supplementary Figure~\\ref{{fig:supp_concurrency}} report end-to-end HTTP reverse-proxy throughput and latency quantiles comparing a single-worker process against a stateless $4$-worker process pool generated from the exact same live trace. Every concurrency tier ($C \\in \\{{1,10,25,50\\}}$) satisfies strict quantile monotonicity ($p_{{50}} \\le p_{{95}} \\le p_{{99}}$).

\\input{{../tables_latex_v8/tabS1_synchronized_concurrency.tex}}

\\begin{{figure*}}{{!htbp}}
  \\centering
  \\includegraphics[width=0.92\\textwidth]{{../figures_v8/figS1_synchronized_concurrency.pdf}}
  \\caption{{Supplementary Figure S1: Synchronized live HTTP reverse-proxy scaling ($1$-Worker vs.\\ $4$-Worker stateless pool) matching Supplementary Table~\\ref{{tab:supp_concurrency}}.}}
  \\label{{fig:supp_concurrency}}
\\end{{figure*}}

\\section*{{S2. Four-Tier Structural De-Duplication and Design-Split Disclosures}}
Supplementary Table~\\ref{{tab:supp_leakage_design}} details the four-tier structural leakage audit on Held-Out ($N{{=}}9{{,}}920$) alongside our three-oracle live DBMS behavioral consensus audit ($N{{=}}1{{,}}000$, Fleiss' $\\kappa{{=}}0.8015$) and diagnostic design-verification splits for PostgreSQL~17 JSONB operators ($N{{=}}350$) and five-DBMS dialect compatibility ($N{{=}}600$).

\\input{{../tables_latex_v8/tabS2_leakage_and_design_splits.tex}}

\\section*{{S3. Forensic Per-Family \\texttt{{sqlmap}} XML Distribution-Shift Audit}}
Supplementary Table~\\ref{{tab:supp_sqlmap_forensics}} decomposes blind recall across the five upstream \\texttt{{sqlmap}} XML payload families ($N{{=}}260$ unique templates), demonstrating how expanding the pre-frozen scalar HTTP boundary cue to include parenthesis closures and \\texttt{{RLIKE}}/\\texttt{{ELT}} operators raises recall from $\\BlindLiteSqlmapRec$ (Locked Lite) to $\\BlindSemSqlmapRec$ (CASCADE-SQL-Semantic) while maintaining $\\BlindSemExtFPR$ external benign FPR.

\\input{{../tables_latex_v8/tabS3_sqlmap_xml_family_forensics.tex}}

\\section*{{S4. Cryptographic SHA-256 Artifact Verification Manifest}}
Every file hash in Supplementary Table~\\ref{{tab:supp_sha256}} is computed directly from the on-disk release artifacts prior to packaging.

\\begin{{table*}}[!htbp]
\\centering
\\caption{{Supplementary Table S4: On-disk cryptographic SHA-256 verification manifest for models, public blind benchmarks, zero-PII shadow logs, and master SSOT.}}
\\label{{tab:supp_sha256}}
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

\\end{{document}}
"""


def fix_supp_fig_env(tex: str) -> str:
    return tex.replace("\\begin{figure*}{!htbp}", "\\begin{figure*}[!htbp]")


def run_zero_drift_text_audit(files: list[Path]) -> dict:
    forbidden_patterns = [
        (r"Computer Networks", "Wrong journal name (Computer Networks)"),
        (r"COMNET", "Legacy COMNET submission artifact reference"),
        (r"\bV[5678]\b", "Internal version tag (V5/V6/V7/V8) leaked into prose"),
        (r"87\.31", "Unreconciled 87.31% legacy blind recall number"),
        (r"AST-GBDT", "Mischaracterized AST-GBDT model name"),
        (r"\b0/0\b", "Zero-denominator 0/0 statistical bug"),
        (r"31\.19\s*/\s*9\.08", "Inverted p50=31.19 > p95=25.42 concurrency table bug"),
    ]
    checked = []
    for fp in files:
        txt = fp.read_text(encoding="utf-8")
        for pat, reason in forbidden_patterns:
            m = re.search(pat, txt)
            assert m is None, f"ZERO-DRIFT AUDIT FAILED in {fp.name}: found `{m.group(0)}` ({reason})"
        checked.append(fp.name)
    return {"zero_drift_passed": True, "audited_files": checked}


def compile_and_audit_pdf(workdir: Path, tex_name: str, use_bibtex: bool) -> dict:
    stem = Path(tex_name).stem
    for pass_i in range(3):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120
        )
        if r.returncode != 0:
            tail = "\n".join((r.stdout or "").splitlines()[-45:])
            raise RuntimeError(f"pdflatex failed on {tex_name} (pass {pass_i+1}):\n{tail}")
        if pass_i == 0 and use_bibtex:
            rb = subprocess.run(
                ["bibtex", stem],
                cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60
            )
            if rb.returncode != 0:
                raise RuntimeError(f"bibtex failed on {stem}:\n{rb.stdout}\n{rb.stderr}")

    log_txt = (workdir / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
    undef_refs = len(re.findall(r"LaTeX Warning: (?:Reference|Citation) .* undefined", log_txt))
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfulls if x > 2.0]

    m_pages = re.search(r"Output written on .*?\((\d+)\s+page", log_txt, re.DOTALL)
    pages = int(m_pages.group(1)) if m_pages else -1
    pdf_p = workdir / f"{stem}.pdf"
    assert pdf_p.exists() and pages > 0, f"PDF missing or invalid page count for {tex_name}"
    assert undef_refs == 0, f"Undefined refs/citations ({undef_refs}) in {tex_name}!"
    assert len(severe_overfull) == 0, f"Overfull hbox > 2pt in {tex_name}: {severe_overfull}"

    return {
        "pdf_file": pdf_p.name,
        "pages": pages,
        "size_kb": round(pdf_p.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(pdf_p),
        "undefined_refs_or_citations": undef_refs,
        "overfull_hbox_gt_2pt": len(severe_overfull),
    }


def package_self_contained_overleaf_zip(
    zip_path: Path,
    main_tex_src: Path,
    main_tex_arcname: str,
    extra_files: list[tuple[Path, str]],
    use_bibtex: bool,
) -> dict:
    """Builds a flat/clean Overleaf ZIP, extracts into a fresh temp sandbox, and test-compiles from scratch!"""
    sandbox = OUT_EXPORT / f"_sandbox_{zip_path.stem}"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)

    # Rewrite relative `../tables_latex_v8/` and `../figures_v8/` to local `tables/` and `figures/` inside Overleaf ZIP!
    raw_tex = main_tex_src.read_text(encoding="utf-8")
    clean_tex = raw_tex.replace("../tables_latex_v8/", "tables/").replace("../figures_v8/", "figures/")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(main_tex_arcname, clean_tex)
        for src_p, arc_p in extra_files:
            if src_p.suffix == ".tex" and src_p.parent == TAB_V8:
                t_body = src_p.read_text(encoding="utf-8")
                zf.writestr(arc_p, t_body)
            else:
                zf.write(src_p, arc_p)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sandbox)
        packed_count = len(zf.namelist())

    comp_audit = compile_and_audit_pdf(sandbox, main_tex_arcname, use_bibtex=use_bibtex)
    # Copy compiled PDF to OUT_EXPORT for immediate inspection
    shutil.copy2(sandbox / f"{Path(main_tex_arcname).stem}.pdf", OUT_EXPORT / f"{Path(main_tex_arcname).stem}.pdf")
    shutil.rmtree(sandbox, ignore_errors=True)

    return {
        "zip_file": zip_path.name,
        "zip_path": str(zip_path),
        "size_kb": round(zip_path.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(zip_path),
        "packed_files_count": packed_count,
        "sandbox_compile_verification": comp_audit,
    }


def clean_git_working_tree_legacy_clutter() -> list[str]:
    """Moves venue-leaking / backup clutter out of the Git working tree into a safe sibling archive folder."""
    OUTSIDE_ARCHIVE.mkdir(parents=True, exist_ok=True)
    clutter_candidates = [
        ROOT / "COMNET-D-26-10139.pdf",
        ROOT / "COMNET-S-26-11946.pdf",
        ROOT / "CASCADE-SQL_Manuscript_V6.pdf",
        ROOT / "CASCADE-SQL_Supplementary_V6.pdf",
        ROOT / "cadcade-edit.txt",
        PAPER / "manuscript" / "main.tex.v6_orig_bak",
        PAPER / "manuscript" / "supplementary.tex.v6_orig_bak",
    ]
    for bak in (PAPER / "tables_latex_v5").glob("*.v6_orig_bak"):
        clutter_candidates.append(bak)

    moved = []
    for cp in clutter_candidates:
        if cp.exists():
            dst = OUTSIDE_ARCHIVE / cp.name
            if dst.exists():
                dst.unlink()
            shutil.move(str(cp), str(dst))
            moved.append(cp.relative_to(ROOT).as_posix())
    return moved


def main() -> None:
    print("[Step 7.1] Writing cohesive JISA manuscript, supplementary material, highlights & bibliography...", flush=True)
    bib_p = MANU_V8 / "references_jisa.bib"
    main_p = MANU_V8 / "manuscript_jisa.tex"
    supp_p = MANU_V8 / "supplementary_jisa.tex"
    high_p = MANU_V8 / "highlights_jisa.tex"
    macro_p = MANU_V8 / "metrics_jisa_ssot_macros.tex"

    bib_p.write_text(BIB_CONTENT.strip() + "\n", encoding="utf-8", newline="\n")
    main_p.write_text(MAIN_TEX_CONTENT.strip() + "\n", encoding="utf-8", newline="\n")
    supp_p.write_text(fix_supp_fig_env(build_supplementary_tex()).strip() + "\n", encoding="utf-8", newline="\n")
    high_p.write_text(HIGHLIGHTS_CONTENT.strip() + "\n", encoding="utf-8", newline="\n")

    # Copy elsarticle class/bst files if present in old manuscript dir so local & Overleaf builds match 100%
    cls_extras = []
    old_manu = PAPER / "manuscript"
    for ext_name in ("elsarticle.cls", "elsarticle-num.bst"):
        cand = old_manu / ext_name
        if cand.exists():
            dst = MANU_V8 / ext_name
            shutil.copy2(cand, dst)
            cls_extras.append((dst, ext_name))

    print("[Step 7.2] Running strict Zero-Drift / Zero-Legacy-Tag text audit across all .tex files...", flush=True)
    all_tex_to_audit = [main_p, supp_p, high_p, macro_p] + sorted(TAB_V8.glob("*.tex"))
    drift_audit = run_zero_drift_text_audit(all_tex_to_audit)
    print(f"  -> Zero-Drift Audit PASSED across {len(drift_audit['audited_files'])} files!", flush=True)

    print("[Step 7.3] Compiling Main Manuscript & Supplementary PDFs...", flush=True)
    main_pdf_audit = compile_and_audit_pdf(MANU_V8, "manuscript_jisa.tex", use_bibtex=True)
    supp_pdf_audit = compile_and_audit_pdf(MANU_V8, "supplementary_jisa.tex", use_bibtex=False)
    high_pdf_audit = compile_and_audit_pdf(MANU_V8, "highlights_jisa.tex", use_bibtex=False)
    print(f"  -> Main Manuscript compiled: {main_pdf_audit['pages']} pages (0 undefined refs, 0 overfull >2pt)", flush=True)
    print(f"  -> Supplementary compiled:   {supp_pdf_audit['pages']} pages (0 undefined refs, 0 overfull >2pt)", flush=True)

    print("[Step 8.1] Building & sandbox-verifying self-contained Overleaf ZIP packages in FINAL_SEND_TO_JISA_V8...", flush=True)
    main_zip_extras = (
        [(macro_p, "metrics_jisa_ssot_macros.tex"), (bib_p, "references_jisa.bib"), (high_p, "highlights_jisa.tex")]
        + cls_extras
        + [(TAB_V8 / f"tab{i}_{s}.tex", f"tables/tab{i}_{s}.tex") for i, s in [
            (1, "container_parity_baselines"),
            (2, "reconciled_cost_model_and_flood"),
            (3, "adversarial_dilution_and_boundaries"),
            (4, "blind_external_and_multiapp_sqlmap"),
            (5, "ood_prodstack_and_shadow"),
        ]]
        + [
            (FIG_V8 / "fig1_cost_model_and_256m_parity.pdf", "figures/fig1_cost_model_and_256m_parity.pdf"),
            (FIG_V8 / "fig2_blind_external_and_multiapp_sqlmap.pdf", "figures/fig2_blind_external_and_multiapp_sqlmap.pdf"),
        ]
    )
    main_zip_info = package_self_contained_overleaf_zip(
        OUT_EXPORT / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        main_p,
        "main.tex",
        main_zip_extras,
        use_bibtex=True,
    )

    supp_zip_extras = [
        (macro_p, "metrics_jisa_ssot_macros.tex"),
        (TAB_V8 / "tabS1_synchronized_concurrency.tex", "tables/tabS1_synchronized_concurrency.tex"),
        (TAB_V8 / "tabS2_leakage_and_design_splits.tex", "tables/tabS2_leakage_and_design_splits.tex"),
        (TAB_V8 / "tabS3_sqlmap_xml_family_forensics.tex", "tables/tabS3_sqlmap_xml_family_forensics.tex"),
        (FIG_V8 / "figS1_synchronized_concurrency.pdf", "figures/figS1_synchronized_concurrency.pdf"),
    ]
    supp_zip_info = package_self_contained_overleaf_zip(
        OUT_EXPORT / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
        supp_p,
        "supplementary.tex",
        supp_zip_extras,
        use_bibtex=False,
    )
    shutil.copy2(MANU_V8 / "highlights_jisa.pdf", OUT_EXPORT / "highlights.pdf")

    print("[Step 8.2] Cleaning legacy COMNET / .v6_orig_bak clutter out of Git working tree...", flush=True)
    moved_clutter = clean_git_working_tree_legacy_clutter()

    manifest = {
        "status": "V8_JISA_MANUSCRIPT_AND_OVERLEAF_PACKAGES_VERIFIED",
        "export_directory": str(OUT_EXPORT),
        "zero_drift_text_audit": drift_audit,
        "overleaf_main_zip": main_zip_info,
        "overleaf_supplementary_zip": supp_zip_info,
        "highlights_pdf": {
            "pages": high_pdf_audit["pages"],
            "sha256": high_pdf_audit["sha256"],
        },
        "legacy_clutter_archived_outside_git": moved_clutter,
        "outside_archive_path": str(OUTSIDE_ARCHIVE),
    }
    man_p = OUT_EXPORT / "OVERLEAF_V8_MANIFEST.json"
    man_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()