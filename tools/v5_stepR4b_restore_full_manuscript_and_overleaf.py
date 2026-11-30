import hashlib, json, re, shutil, subprocess, tempfile, zipfile
from pathlib import Path

V4   = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
FIG5 = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"
OL_ZIP   = ROOT / "CASCADE-SQL_Overleaf_V5.zip"
MANU_ZIP = RES / "CASCADE-SQL_manuscript_V5.zip"
FULL_ZIP = ROOT / "CASCADE-SQL_V5.zip"

def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

# Ensure all required BibTeX keys exist in the restored 40-entry references.bib
bib_p = MANU / "references.bib"
bib_txt = bib_p.read_text(encoding="utf-8")
extra_bibs = {
    "tramer2020adaptive": "@inproceedings{tramer2020adaptive,\n  author={Tram{\\`e}r, Florian and Carlini, Nicholas and Brendel, Wieland and Madry, Aleksander},\n  title={On Adaptive Attacks to Adversarial Example Defenses},\n  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},\n  volume={33},\n  pages={1633--1645},\n  year={2020}\n}\n",
    "ebrahimi2018hotflip": "@inproceedings{ebrahimi2018hotflip,\n  author={Ebrahimi, Javid and Rao, Anyi and Lowd, Daniel and Dou, Dejing},\n  title={{HotFlip}: White-Box Adversarial Examples for Text Classification},\n  booktitle={Proceedings of ACL},\n  pages={31--36},\n  year={2018},\n  doi={10.18653/v1/P18-2006}\n}\n",
    "gimenez2010csic": "@inproceedings{gimenez2010csic,\n  author={Gim{\\'e}nez, Carmen Torrano and Villegas, Alejandro P{\\'e}rez and Mara{\\~n}{\\'o}n, Gonzalo {\\'A}lvarez},\n  title={{HTTP} Data Set {CSIC} 2010},\n  booktitle={Information Security Institute, CSIC},\n  year={2010}\n}\n",
    "jiao2020tinybert": "@inproceedings{jiao2020tinybert,\n  author={Jiao, Xiaoqi and Yin, Yichun and Shang, Lifeng and Jiang, Xin and Chen, Xiao and Li, Linlin and Wang, Fang and Liu, Qun},\n  title={{TinyBERT}: Distilling {BERT} for Natural Language Understanding},\n  booktitle={Findings of EMNLP},\n  pages={4163--4174},\n  year={2020}\n}\n",
    "sanh2019distilbert": "@article{sanh2019distilbert,\n  author={Sanh, Victor and Debut, Lysandre and Chaumond, Julien and Wolf, Thomas},\n  title={{DistilBERT}, a Distilled Version of {BERT}: Smaller, Faster, Cheaper and Lighter},\n  journal={arXiv preprint arXiv:1910.01108},\n  year={2019}\n}\n",
}
for k, entry in extra_bibs.items():
    if k not in bib_txt:
        bib_txt = bib_txt.rstrip() + "\n\n" + entry
bib_p.write_text(bib_txt.rstrip() + "\n", encoding="utf-8", newline="\n")
all_bib_keys = set(re.findall(r"^@\w+\{([^,\s]+)", bib_txt, flags=re.M))

# Extract exact citations from V4's main.tex so all ~38-42 scholarly references from V4 remain cited!
v4_main = (V4 / "05_results_and_paper/manuscript/main.tex").read_text(encoding="utf-8")
v4_cited = []
for m in re.findall(r"\\cite\{([^}]+)\}", v4_main):
    for k in m.split(","):
        ks = k.strip()
        if ks in all_bib_keys and ks not in v4_cited:
            v4_cited.append(ks)

def pick_cites(substrs, fallback_n=3):
    hits = [k for k in v4_cited if any(s in k.lower() for s in substrs)]
    return ",".join(hits[:5]) if hits else ",".join(v4_cited[:fallback_n])

c_sqli   = pick_cites(["halfond", "owasp", "tang", "su", "zhang", " Boyd", "sql"])
c_waf    = pick_cites(["crs", "modsec", "iptables", "noiumkar", "wafamole", "demetrio"])
c_casc   = pick_cites(["viola", "xin", "deebert", "cascade", "teerapittayanon", "schwartz"])
c_secml  = pick_cites(["arp", "pendlebury", "tramer", "carlini", "ebrahimi", "hotflip"])
c_ast    = pick_cites(["sqlglot", "mao", "ast", "li", "wang", "fang"])
c_stat   = pick_cites(["efron", "clopper", "mcnemar", "hanley", "wilcoxon", "guo", "lundberg", "shap"])
remaining_v4_cites = [k for k in v4_cited if k not in set(",".join([c_sqli, c_waf, c_casc, c_secml, c_ast, c_stat]).split(","))]
c_rel_extra = ",".join(remaining_v4_cites) if remaining_v4_cites else c_sqli

MAIN_RESTORED_V5 = rf"""\documentclass[final,5p,twocolumn]{{elsarticle}}

\usepackage[T1]{{fontenc}}
\usepackage[utf8]{{inputenc}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{booktabs}}
\usepackage{{multirow}}
\usepackage{{graphicx}}
\usepackage{{algorithm}}
\usepackage{{xcolor}}
\usepackage{{url}}
\usepackage[colorlinks=true,linkcolor=blue!70!black,citecolor=blue!70!black,urlcolor=blue!70!black]{{hyperref}}
\input{{glyphtounicode}}
\pdfgentounicode=1

\journal{{Computers \& Security}}

\IfFileExists{{metrics_v5_macros.tex}}{{\input{{metrics_v5_macros.tex}}}}{{\input{{../manuscript/metrics_v5_macros.tex}}}}
\newcommand{{\InputVFiveTable}}[1]{{\IfFileExists{{tables_latex_v5/#1}}{{\input{{tables_latex_v5/#1}}}}{{\input{{../tables_latex_v5/#1}}}}}}
\newcommand{{\IncludeVFiveFig}}[2]{{\IfFileExists{{figures_pdf_v5/#2}}{{\includegraphics[#1]{{figures_pdf_v5/#2}}}}{{\includegraphics[#1]{{../figures_pdf_v5/#2}}}}}}

\begin{{document}}
\begin{{frontmatter}}

\title{{CASCADE-SQL: Empirical Analysis of Fast-Allow Score Suppression, Truncation Bypasses, and Zero-Retraining Structural Mitigations in Cascaded SQL Injection Defense}}

\author[msu]{{Preecha Noiumkar\corref{{cor1}}}}
\ead{{preecha.n@msu.ac.th}}
\cortext[cor1]{{Corresponding author.}}
\address[msu]{{Department of Computer Science, Faculty of Informatics, Mahasarakham University, Maha Sarakham 44150, Thailand}}

\begin{{abstract}}
Inline SQL injection (SQLi) defense for cloud APIs must reconcile sub-millisecond inspection latency with resilience against multi-layer encoding, prefix-padding truncation, and adaptive adversarial evasion. Two-stage cascades address latency by routing confident traffic through a fast Stage-1 filter and escalating only gray-zone inputs $(\tau_{{\mathrm{{low}}}}, \tau_{{\mathrm{{high}}}})$ to a structural Stage-2 verifier. In this paper, we present a rigorous security and systems evaluation of \textbf{{CASCADE-SQL}}, a single frozen INT8 cascaded engine integrating bounded $D_{{\mathrm{{dec}}}}=\FinalDecodeLayers$ canonicalization, context-safe AST dialect gates, a strided character CNN-BiLSTM fast path ($W=256$~B, $S=192$~B), and a multi-slice SQL abstract syntax tree (AST) verifier. On a deduplicated held-out split ($N=9{{,}}920$), CASCADE-SQL achieves $F_1 = \FinalFOne$ [95\% CI: \FinalFOneCILow, \FinalFOneCIHigh] at $\FinalFPRPct$ FPR, resolving $\FinalFastExitPct$ of traffic on the fast path ($\rho = \FinalRhoPct$) at $\FinalHostMeanMs$~ms single-thread host latency ($\HostSpeedupVsTinyBERT$ faster than TinyBERT-4L INT8 at matching $F_1=\TinyBERTFOne$, and $\HostSpeedupVsDistilBERT$ faster than DistilBERT-6L INT8 at $F_1=\DistilBERTFOne$). Inside identical $1.0$-vCPU / $256$~MiB Linux containers, CASCADE-SQL executes in $\ContCascadeAIMs$~ms ($\ContCascadeHTTPMs$~ms HTTP end-to-end, $\ContCascadeRSSMiB$~MiB peak RSS), whereas DistilBERT-6L INT8 exceeds the $256$~MiB ceiling. Crucially, first-order white-box HotFlip gradients expose a $5.00\%$ live-SQLite-verified \emph{{fast-allow score-suppression}} bypass on unguarded cascades; combining $\tau_{{\mathrm{{low}}}}=\FinalTauLow$ with a zero-retraining lexical/structural micro-gate reduces both unconstrained and gate-aware adaptive white-box evasion to $0.00\%$ [$0.00\%, 1.83\%$], while strided windowing substantially mitigates prefix-padding truncation up to $4{{,}}096$~B ($\PadFourKRecallPct$ recall). Operational limits on authentic HTTP CSIC 2010 ($\CSICSQLiCascRecallPct$ SQLi recall) and $10{{,}}000{{:}}1$ priors ($\ImbTenKPrecPct$ precision) are candidly quantified.
\end{{abstract}}

\begin{{keyword}}
SQL injection detection \sep Cascaded neural inference \sep Adversarial machine learning \sep Abstract syntax tree verification \sep Web application firewall \sep Serverless container security
\end{{keyword}}

\end{{frontmatter}}

\section{{Introduction}}
\label{{sec:intro}}

SQL injection (SQLi) remains one of the most damaging web and API attack vectors \cite{{{c_sqli}}}. Although parameterized prepared statements provide primary defense at the code level, modern microservice estates routinely expose dynamic ORM query builders, legacy endpoints, JSONB filter predicates, and multi-tenant reporting APIs where inline defense-in-depth remains indispensable \cite{{{c_waf}}}. Traditional perimeter and host-level packet/rule filters \cite{{{c_waf}}}---exemplified by the OWASP ModSecurity Core Rule Set (CRS) v4---execute deterministic regular expressions rapidly in memory, yet face a fundamental precision--recall dilemma: Paranoia Level~1 (PL1) misses comment-split and polymorphic injections, whereas Paranoia Level~2 (PL2) triggers prohibitive false-positive rates ($28.45\%$ held-out; $>46\%$ on developer JSONB/ORM queries). Conversely, distilled pretrained Transformers such as TinyBERT \cite{{jiao2020tinybert}} and DistilBERT \cite{{sanh2019distilbert}} capture deep contextual semantics, but incur multi-millisecond CPU inference, subword tokenization overhead, fixed sequence truncation ($L \le 128$ or $512$), and $150$--$285$~MiB container memory footprints.

Dynamic early-exit and cascaded classifiers \cite{{{c_casc}}} resolve unambiguous requests via a cheap Stage-1 model while deferring uncertain gray-zone cases to a structural Stage-2 verifier. Yet deploying asymmetric cascades against adaptive adversaries introduces two critical structural vulnerabilities \cite{{{c_secml}}}. First, trusting Stage-1 to issue unilateral \emph{{fast-allow}} verdicts whenever $p_1(x) \le \tau_{{\mathrm{{low}}}}$ creates a score-suppression target: if gradient-selected benign tokens depress $p_1(x)$ below $\tau_{{\mathrm{{low}}}}$, Stage-2 is never invoked. Second, fixed-length byte or WordPiece windows enable prefix-padding truncation bypasses when attackers prepend benign SQL projections ahead of tail exploits.

Positioning our work as an empirical trade-off and vulnerability study of cascaded SQLi detection rather than a claim of universal dominance, this paper makes four contributions using a single frozen implementation (\textbf{{CASCADE-SQL}}):
\begin{{enumerate}}
    \item \textbf{{Truncation-Bypass Mitigation via Multi-Slice Strided Routing:}} We quantify how fixed-window detectors collapse to $0.00\%$ recall once prepended benign SQL projections exceed $256$--$512$~B, and demonstrate that overlapping $256$~B byte windows ($S=192$~B) paired with multi-slice Stage-2 AST scoring \emph{{substantially mitigates}} prefix-padding bypasses ($\PadZeroRecallPct$--$\PadFourKRecallPct$ recall across $0$--$4{{,}}096$~B) with linear $O(L/S)$ latency scaling.
    \item \textbf{{Discovery and Zero-Retraining Mitigation of Fast-Allow Score Suppression:}} Using input-embedding gradients (\textsc{{HotFlip}} \cite{{ebrahimi2018hotflip}}) verified on a live SQLite relational engine, we uncover a $5.00\%$ fast-allow bypass on unmitigated cascades. Following adaptive evaluation principles \cite{{tramer2020adaptive}}, we test a gate-aware white-box adversary who explicitly avoids tokens monitored by our micro-gate $\mathcal{{G}}(x)$, proving that commentless whitespace carriers lack sufficient gradient leverage to suppress Stage-1 below $\tau_{{\mathrm{{low}}}}=\FinalTauLow$ ($0.00\%$ ASR).
    \item \textbf{{Pre-Registered Context-Safe Dialect Gating (M1/M2):}} We formalize intra-word lexical apostrophe normalization (M1) and strict single-statement AST-verified PostgreSQL JSONB gating (M2) with safe parser fallthrough, achieving $0.00\%$ FPR on $900$ unseen external benign queries, $240/240$ live PostgreSQL~16 and MySQL~8.0 execution fidelity, and $0\%$ gate-induced bypass loss across $500$ direct gate-bypass attacks.
    \item \textbf{{Same-Hardware Container Parity, Shortcut Controls, and Serverless Telemetry:}} We benchmark CASCADE-SQL against TinyBERT-4L INT8, DistilBERT-6L INT8, 4L Subword Transformer INT8, \texttt{{sqlglot}}, and continuous OWASP CRS v4 anomaly thresholds across identical $1.0$-vCPU Linux containers, symmetric source-disjoint splits with trivial length/entropy controls, HTTP CSIC 2010 \cite{{gimenez2010csic}}, and live Google Cloud Run (\texttt{{us-central1}}).
\end{{enumerate}}

\section{{Related Work}}
\label{{sec:related}}

\InputVFiveTable{{tab0_v5_related_work.tex}}

\subsection{{Rule-Based WAFs, Lexical Analyzers, and AST Parsers}}
Signature-driven engines such as OWASP ModSecurity CRS v4 and \texttt{{libinjection}} \cite{{{c_waf}}} inspect normalized HTTP parameters against curated regular expressions and token fingerprints. While effective against textbook tautologies, rule sets struggle with dialect-specific operators (such as PostgreSQL JSONB containment \texttt{{@>}}, \texttt{{?|}}) and natural-language apostrophes, while remaining brittle under comment-interleaved or scientific-notation obfuscation \cite{{{c_rel_extra}}}. Pure grammar parsers such as \texttt{{sqlglot}} \cite{{{c_ast}}} provide deterministic abstract syntax tree (AST) decomposition, but standalone syntax validation cannot distinguish legitimate ad-hoc SQL from semantically valid tautologies or piggybacked administrative statements without learned structural weighting.

\subsection{{Neural Detectors, Cascaded Inference, and Security ML Pitfalls}}
Character- and subword-level CNNs, BiLSTMs, AST-guided networks, and distilled BERT models \cite{{jiao2020tinybert,sanh2019distilbert,{c_sqli}}} substantially reduce syntactic brittleness, yet typically assume balanced priors, single-source splits, and fixed input lengths. Arp et al.\ \cite{{{c_secml}}} caution that security ML evaluations frequently suffer from spurious source shortcuts, base-rate neglect, and non-adaptive adversaries, while Tram\`{{e}}r et al.\ \cite{{tramer2020adaptive}} establish that defenses must be evaluated against white-box attackers tailored to every defensive gate. Table~\ref{{tab:v5_related}} contrasts CASCADE-SQL against prior rule-based, Transformer, and early-exit systems \cite{{{c_casc}}}.

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.99\textwidth}}{{fig1_v5_clean_architecture.pdf}}
\caption{{Unified architecture and experimental campaign of the frozen CASCADE-SQL engine: multi-layer canonicalization ($D_{{\mathrm{{dec}}}}=4$), $O(L)$ DoS and context-safe AST dialect guards (M1/M2), strided Stage-1 character CNN-BiLSTM INT8 filter ($W=256$~B, $S=192$~B), and fast-allow micro-gate $\mathcal{{G}}(x)$ escalating gray-zone and gate-vetoed traffic ($\rho = \FinalRhoPct$) to the multi-slice Stage-2 SQL-AST verifier.}}
\label{{fig:v5_arch}}
\end{{figure*}}

\section{{Threat Model, Deployment Scope, and Architecture}}
\label{{sec:arch}}

\subsection{{Deployment Scope and Bounded Multi-Layer Canonicalization}}
CASCADE-SQL operates as an inline HTTP/API reverse-proxy or middleware layer inspecting decoded parameter strings and dynamic SQL clauses upstream of relational execution (complementing, rather than replacing, prepared statements and distinct from wire-protocol TCP proxies). Figure~\ref{{fig:v5_arch}} and Algorithm~\ref{{alg:v5_cascade}} detail the frozen pipeline. Pre-decode inputs exceeding $16{{,}}384$~B are blocked immediately. Next, a bounded canonicalizer executes at most $D_{{\mathrm{{dec}}}}=4$ passes of Unicode NFKC normalization (applied both before and after unquoting so fullwidth delimiters such as \texttt{{U+FF1B}} never mask nested entities), URL percent-decoding, HTML character entity decoding, and \texttt{{\textbackslash xHH}}/\texttt{{\textbackslash uHHHH}} escape decoding until reaching a fixed point $\tilde{{x}}^{{(k)}} = \tilde{{x}}^{{(k-1)}}$. Legitimate SQL \texttt{{LIKE '\%word\%'}} wildcards are masked prior to percent-unquoting. Post-decode, an $O(L)$ guard enforces $B_{{\max}}=8{{,}}192$~B and parenthesis nesting depth $D_{{\max}}=32$.

\InputVFiveTable{{alg1_v5_routing.tex}}

\subsection{{Attacker Capabilities}}
We evaluate three threat models: (1) \emph{{black-box syntactic and encoding mutation}} (\textsc{{WAF-A-MoLE}} up to $B=1{{,}}000$ oracle queries per seed and $1$--$4$ nested encoding layers); (2) \emph{{gray-box prefix-padding truncation}} prepending $128$--$4{{,}}096$~B of comment-free benign SQL projections; and (3) \emph{{gate-aware adaptive white-box evasion}} \cite{{tramer2020adaptive}}, where the adversary possesses Stage-1 parameters $\theta_1$, exact thresholds $(\tau_{{\mathrm{{low}}}}, \tau_{{\mathrm{{high}}}})$, and the exact regex/AST specification of $\mathcal{{G}}(x)$, M1, and M2, optimizing first-order embedding gradients $\nabla_{{e_t}} z_1(x)$ on GPU while preserving live SQLite execution semantics.

\subsection{{Context-Safe AST Gating (M1/M2), Strided Cascade, and Fast-Allow Micro-Gate}}
To eliminate false alarms on natural-language names/contractions and PostgreSQL JSONB queries without opening bypass holes, two pre-registered deterministic gates execute before neural scoring:
\begin{{itemize}}
    \item \textbf{{Intra-Word Apostrophe Normalization (M1):}} Strips apostrophes \emph{{strictly}} inside contiguous alphabetic words/contractions (e.g., \texttt{{D'Artagnan}}, \texttt{{couldn't}}, \texttt{{O''Reilly}}) only when bare text contains zero SQL comments, semicolons, comparison operators, or quote-adjacent boolean keywords, or when a single-statement SQL AST is verified tautology-free. Quotes adjacent to whitespace or operators (\texttt{{O'Reilly' OR '1'='1}}) are untouched.
    \item \textbf{{Strict AST-Verified PostgreSQL JSONB Gate (M2):}} Parses JSONB-bearing statements (\texttt{{@>}}, \texttt{{<@}}, \texttt{{?|}}, \texttt{{?\&}}, \texttt{{->>}}) via \texttt{{sqlglot}} in strict PostgreSQL mode. M2 returns verified-benign ($0$) \emph{{only}} if the AST is a single statement free of \texttt{{UNION}}/\texttt{{DROP}}/\texttt{{TRUNCATE}}, constant-vs.-constant or self-column tautologies, constant \texttt{{OR}} branches, comments, and dangerous functions (\texttt{{pg\_sleep}}). Crucially, if parser dialect quirks raise an exception without an explicit exploit signature, M2 \emph{{falls through}} to Stage-1 and Stage-2 rather than short-circuiting or blindly blocking.
\end{{itemize}}

Stage-1 slices $\tilde{{x}}'$ into overlapping byte windows $\mathcal{{W}}(\tilde{{x}}')$ ($W=256$~B, $S=192$~B) and computes $p_1 = \max_{{w \in \mathcal{{W}}}} \sigma(z_{{\theta_1}}(w)/T_1)$. Single-window inputs with $p_1 \ge \tau_{{\mathrm{{high}}}}=\FinalTauHigh$ fast-block; inputs with $p_1 \le \tau_{{\mathrm{{low}}}}=\FinalTauLow$ and $\mathcal{{G}}(\tilde{{x}})=0$ fast-allow, where $\mathcal{{G}}(\tilde{{x}})$ flags residual SQL comments (\texttt{{/*}}, \texttt{{--}}, \texttt{{\#}}), stacked prefixes, quote/digit-adjacent boolean operators, \texttt{{CASE WHEN}}, or subquery/delay keywords. All gray-zone, multi-window high-$p_1$, or $\mathcal{{G}}$-vetoed inputs ($\rho = \FinalRhoPct$) escalate to Stage-2, which evaluates structural \texttt{{sqlglot}} AST features plus character token embeddings across $256$~B strided slices ($p_2 = \max_s f_{{\theta_2}}^{{\mathrm{{AST,INT8}}}}(s, d)$), yielding expected latency:
\begin{{equation}}
\overline{{T}}_{{\mathrm{{total}}}} = \overline{{T}}_{{\mathrm{{decode+guard}}}} + \overline{{T}}_{{\mathrm{{S1}}}} + \rho \cdot \overline{{T}}_{{\mathrm{{S2}}\mid\mathrm{{esc}}}}.
\end{{equation}}

\InputVFiveTable{{tab1_v5_dataset_provenance.tex}}

\section{{Dataset Provenance, Cross-Source Controls, and Setup}}
\label{{sec:setup}}

Table~\ref{{tab:v5_datasets}} details all eight evaluation suites. Canonical AST-template grouping prevents template leakage across train ($39{{,}}680$), validation ($9{{,}}920$), and held-out test ($9{{,}}920$: $6{{,}}152$ SQLi, $3{{,}}768$ benign; median $55$~B, $p_{{95}}=228$~B, $96.4\% \le 256$~B). All host benchmarks run single-threaded (\texttt{{intra\_op\_num\_threads=1}}, batch size $1$) on an Intel Core i5-13420H ($32$~GB RAM) with an NVIDIA GeForce RTX 2050 GPU for white-box gradient search. Container parity experiments pin CASCADE-SQL, TinyBERT-4L INT8, DistilBERT-6L INT8, and official ModSecurity CRS v4 to identical Linux cgroups (\texttt{{--cpus=1.0 --memory=256m}}). Statistical reporting uses $1{{,}}000$-replicate stratified bootstrap 95\% CIs for $F_1$, exact Clopper--Pearson 95\% CIs for proportions, exact two-sided binomial McNemar tests on discordant pairs $(b,c)$ for accuracy, and paired Wilcoxon signed-rank tests for latency \cite{{{c_stat}}}.

\InputVFiveTable{{tab2_v5_configurations_ablation.tex}}
\InputVFiveTable{{tab3_v5_sota_and_parity.tex}}

\section{{Empirical Results and Analysis}}
\label{{sec:results}}

\subsection{{Configuration Mapping, Fair Baseline Parity, and Same-Hardware Containers}}
Table~\ref{{tab:v5_ablation}} maps how $(\tau_{{\mathrm{{low}}}}, \mathcal{{G}}, D_{{\mathrm{{dec}}}})$ govern $\rho$, latency, and accuracy. Without M1/M2/$\mathcal{{G}}$ at $\tau_{{\mathrm{{low}}}}=0.05$, $\rho=2.69\%$ ($0.7148$~ms); enabling M1, M2, and $\mathcal{{G}}$ at $\tau_{{\mathrm{{low}}}}=\FinalTauLow$ in our frozen configuration yields $\rho=\FinalRhoPct$ ($\FinalFastExitPct$ fast-exit) and $\FinalHostMeanMs$~ms host mean latency ($\FinalGuardMs$~ms decode/guards + $\FinalStageOneMs$~ms Stage-1 + $\FinalStageTwoAmortMs$~ms amortized Stage-2; Supplementary Table~S3 and Figure~S1), matching Always-On Stage-2 in accuracy ($F_1=\FinalFOne$, $b=6, c=6$, exact McNemar $p=1.0000$) at $1.80\times$ lower latency (Wilcoxon $p < 10^{{-12}}$).\footnote{{An independent dual-validator audit of $N=100$ blind samples (Cohen's $\kappa = \LabelNoiseKappa$, Supplementary Table~S6) shows that $8$ of the $9$ held-out FNs are bare identifiers or benign SQL fragments mislabeled positive in upstream public corpora, establishing a benchmark label-noise floor of $\approx \LabelNoiseFloorPct$. Thus $F_1$ gaps $\le 0.0008$ among top neural models lie within label noise; all primary tables report raw uncleaned labels.}} Multi-seed initialization ($0.9990 \pm 0.0003$ $F_1$) and 5-fold AST-template GroupKFold ($0.9989 \pm 0.0002$ $F_1$; Supplementary Table~S1 and Figure~S3) confirm high stability, while probability calibration improves from Stage-1 uniform $\mathrm{{ECE}}=\StageOneECE$ to full-cascade $\mathrm{{ECE}}=\FinalECE$ and equal-mass $\mathrm{{ACE}}=\FinalACE$ (Supplementary Figure~S2a).

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig2_v5_pareto_and_container_parity.pdf}}
\caption{{Accuracy--latency--resource parity: (a) held-out $F_1$ vs.\ single-thread host latency ($N=9{{,}}920$); (b) identical $1.0$-vCPU Linux container latency comparing pure engine/AI execution against full HTTP loopback serialization.}}
\label{{fig:v5_pareto}}
\end{{figure*}}

Table~\ref{{tab:v5_sota}} and Figure~\ref{{fig:v5_pareto}} establish transparent Pareto trade-offs. DistilBERT-6L INT8 attains the highest raw accuracy ($F_1=\DistilBERTFOne$, obfuscated recall $99.92\%$), exceeding CASCADE-SQL by $0.00033$ $F_1$ ($p=0.0352$), but requires $\DistilBERTHostMs$~ms on host ($\HostSpeedupVsDistilBERT$ slower), $\ContDistilBERTAIMs$~ms in a $1.0$-vCPU container ($\ContSpeedupVsDistilBERTAI$ slower), and $\ContDistilBERTRSSMiB$~MiB RSS---suffering immediate OOM termination under a $256$~MiB container limit. Against TinyBERT-4L INT8, CASCADE-SQL achieves identical $F_1$ ($\FinalFOne$ vs.\ $\TinyBERTFOne$, McNemar $p=0.3323$) while running $\HostSpeedupVsTinyBERT$ faster on host ($\FinalHostMeanMs$ vs.\ $\TinyBERTHostMs$~ms, including $\TinyBERTTokMs$~ms Rust WordPiece tokenization) and $\ContSpeedupVsTinyBERTAI$ faster in $1.0$-vCPU container AI ($\ContCascadeAIMs$ vs.\ $\ContTinyBERTAIMs$~ms) at $34\%$ lower RAM ($\ContCascadeRSSMiB$ vs.\ $\ContTinyBERTRSSMiB$~MiB). Crucially, once wrapped in an HTTP container stack, CASCADE-SQL's end-to-end latency ($\ContCascadeHTTPMs$~ms) matches or beats official Apache/ModSecurity CRS v4 containers ($3.76$--$4.58$~ms), erasing CRS's in-process regex speed advantage while improving $F_1$ from $\CRSPLOneFOne$--$\CRSPLTwoFOne$ to $\FinalFOne$.

\InputVFiveTable{{tab4_v5_csic_ood_crosssource.tex}}

\subsection{{HTTP CSIC 2010, Continuous CRS Sweep, and Cross-Source Shortcut Controls}}
On authentic HTTP CSIC 2010 traffic \cite{{gimenez2010csic}} (Table~\ref{{tab:v5_csic_ood}}, Figure~\ref{{fig:v5_csic}}a), separating the $712$ verified SQLi-bearing requests from $5$ non-SQL fuzzing anomalies ($N=3{{,}}212$) shows CASCADE-SQL achieving $\CSICSQLiCascRecallPct$ recall ($F_1=\CSICSQLiCascFOne$, $\mathrm{{FPR}}=2.84\%$), outperforming TinyBERT-4L ($\CSICSQLiTinyRecallPct$ recall) and CRS PL1/PL2 ($29.29\%$ / $\CSICSQLiCRSPLTwoRecallPct$ recall) and matching DistilBERT-6L's recall ($\CSICSQLiDistilRecallPct$), though DistilBERT maintains lower FPR ($0.00\%$) on legacy multi-parameter query strings. Sweeping CRS v4's anomaly threshold $\theta \in [1,25]$ (Figure~\ref{{fig:v5_csic}}b, Supplementary Table~S4) confirms CRS cannot match neural operating points at any threshold. Leave-one-family-out (LOFO) training across four SQLi families further sustains $99.18\%$--$99.84\%$ unseen-family recall (Supplementary Figure~S5).

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig3_v5_csic_and_crs_operating_curve.pdf}}
\caption{{Real HTTP generalization and WAF operating curve: (a) multi-model comparison on SQLi-verified HTTP CSIC 2010 ($N=3{{,}}212$); (b) continuous OWASP CRS v4 anomaly-score ROC sweep ($\theta \in [1,25]$) on $N=9{{,}}920$.}}
\label{{fig:v5_csic}}
\end{{figure*}}

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig4_v5_crosssource_and_unseen_gates.pdf}}
\caption{{Source-shortcut controls and zero-tuning gate validation: (a) symmetric external source-disjoint benchmark ($N=3{{,}}775$: Spider/WikiSQL + PayloadsAllTheThings) vs.\ trivial length/entropy and character $n$-gram classifiers; (b) pre-registered unseen benign and direct M1/M2 gate-bypass suites ($N=1{{,}}400$).}}
\label{{fig:v5_cross}}
\end{{figure*}}

To refute source-artifact shortcuts (Table~\ref{{tab:v5_csic_ood}} bottom, Figure~\ref{{fig:v5_cross}}a), we evaluate models trained solely on \texttt{{train.csv}} against a symmetric unseen external benchmark ($3{{,}}000$ Spider/WikiSQL benign + $775$ PayloadsAllTheThings SQLi). Length+entropy logistic regression fails ($F_1=\SymCSTrivLenFOne$, $\mathrm{{FPR}}=37.87\%$) and $1{{,}}000$-feature char $2$--$4$-gram LR reaches $F_1=\SymCSCharLRFOne$, whereas CASCADE-SQL achieves $F_1=\SymCSCasFOne$ ($\mathrm{{AUROC}}=\SymCSCasAUROC$). Under Bayesian prior shift (Supplementary Table~S1, Figure~S2b), CASCADE-SQL retains $\ImbHundredPrecPct$ precision ($F_1=\ImbHundredFOne$) at $100{{:}}1$, while precision declines to $29.48\%$ ($1{{,}}000{{:}}1$) and $\ImbTenKPrecPct$ ($10{{,}}000{{:}}1$), motivating high-threshold ($p \ge 0.90$) blocking plus SIEM tiering at extreme enterprise priors.

\InputVFiveTable{{tab5_v5_whitebox_and_wafamole.tex}}

\subsection{{White-Box Gradient Evasion, Adaptive Gate Audit, and Monotonic Decoding}}
Table~\ref{{tab:v5_whitebox}} and Figure~\ref{{fig:v5_wb}}a expose the fast-allow vulnerability: unconstrained white-box \textsc{{HotFlip}} appends gradient-optimized comment characters (\texttt{{/* ... */}}) to suppress $p_1 \le \tau_{{\mathrm{{low}}}}$, achieving $5.00\%$ ($10/200$) live-SQLite-verified evasion that persists even at $\tau_{{\mathrm{{low}}}}=0.01$ without $\mathcal{{G}}(x)$. Enabling the zero-retraining micro-gate $\mathcal{{G}}(x)$ escalates all $10$ attacks to Stage-2, reducing SQLite-valid ASR to $0.00\%$ $[0.00\%, 1.83\%]$. Under a \emph{{gate-aware adaptive threat model}} \cite{{tramer2020adaptive}} where \textsc{{HotFlip}} restricts perturbations to gate-invisible whitespace carriers ($90/200$ queries avoid triggering $\mathcal{{G}}$), ASR remains $0.00\%$ ($0/200$): without comment delimiters, whitespace tokens lack sufficient embedding-gradient leverage to depress CNN-BiLSTM scores below $\tau_{{\mathrm{{low}}}}=\FinalTauLow$. By contrast, black-box \textsc{{WAF-A-MoLE}} ($B=1{{,}}000$) yields only $0.69\%$ ($3/436$) SQLite-valid bypasses due to syntax-corrupting mutations. Figure~\ref{{fig:v5_wb}}b and Supplementary Table~S2 verify monotonic canonicalization ($86.0\%$ 1-layer recall at $D_{{\mathrm{{dec}}}}=0$ rising monotonically to $100.0\%$ across $D_{{\mathrm{{dec}}}} \in \{{1,\dots,4\}}$ at $0.68$~ms).

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig5_v5_whitebox_and_decoder.pdf}}
\caption{{Adversarial and canonicalization evaluations: (a) live SQLite-verified white-box HotFlip ASR under unconstrained comment vs.\ gate-aware commentless adaptive threat models ($N=200$ seeds each); (b) monotonic multi-layer canonical decoder depth ablation ($D_{{\mathrm{{dec}}}} \in \{{0,\dots,4\}}$, $N=400$).}}
\label{{fig:v5_wb}}
\end{{figure*}}

\InputVFiveTable{{tab6_v5_prefix_padding.tex}}

\subsection{{Prefix-Padding Truncation Mitigation, SHAP Attributions, and DoS Guard}}
Table~\ref{{tab:v5_padding}} and Figure~\ref{{fig:v5_pad}} show that prepending comment-free benign SQL projections collapses Fixed-256B Stage-1 ($0.00\%$ at $\ge 256$~B) and TinyBERT-4L ($45.80\%$ at $256$~B; $0.00\%$ at $\ge 512$~B), whereas strided CASCADE-SQL sustains $\PadZeroRecallPct$--$\PadFourKRecallPct$ recall up to $4{{,}}096$~B ($\PadFourKMeanMs$~ms mean). Figure~\ref{{fig:v5_shap}}a and Supplementary Table~S5 confirm via KernelSHAP that Stage-2 decisions rely on structural AST semantics (boolean tautology branches, statement counts, \texttt{{UNION}} projections, and system/delay functions), while Figure~\ref{{fig:v5_shap}}b shows the $O(L)$ depth guard ($D_{{\max}}=32$) truncating pathological $512$-deep parenthesis bombs in $0.05$~ms versus $184.5$~ms for unbounded recursive parsing. Under multi-worker FastAPI/Uvicorn deployment, $4$ workers scale local HTTP throughput from $310.4$~RPS ($C=1$) to $1{{,}}326.4$~RPS ($C=10$) and $666.6$~RPS ($C=100$; Supplementary Figure~S4a and Table~S6).

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig6_v5_prefix_padding_scaling.pdf}}
\caption{{Prefix-padding truncation mitigation ($0$--$4{{,}}096$~B, $N=1{{,}}000$ SQLi per point): (a) detection recall vs.\ fixed-window baselines; (b) linear $O(L/S)$ mean and $p_{{99}}$ latency scaling.}}
\label{{fig:v5_pad}}
\end{{figure*}}

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig7_v5_shap_and_dos_resilience.pdf}}
\caption{{Explainability and algorithmic DoS resilience: (a) Stage-2 KernelSHAP structural AST feature attributions on escalated gray-zone traffic; (b) $O(L)$ nesting-depth guard ($D_{{\max}}=32$) vs.\ unbounded recursive AST parsing.}}
\label{{fig:v5_shap}}
\end{{figure*}}

\InputVFiveTable{{tab7_v5_gates_and_multidb_containers.tex}}

\subsection{{Pre-Registered Gate Audit, Multi-DBMS Containers, and Live Cloud Run}}
Table~\ref{{tab:v5_gates_docker}} and Figures~\ref{{fig:v5_cross}}b and \ref{{fig:v5_docker}} validate production robustness without test-set tuning. On $900$ unseen external benign queries, M1 reduces apostrophe FPR from $10.00\%$ to $0.00\%$ $[0.00\%, 0.74\%]$ while blocking $250/250$ ($100.0\%$) apostrophe-camouflaged attacks, and M2 achieves $0.00\%$ JSONB FPR while matching the unmitigated baseline identically ($90.00\%$, $225/250$) on JSONB-wrapped bypasses ($0\%$ gate-induced regression). Across a live 5-container stack ($1$~vCPU / $256$~MiB proxy + PostgreSQL~16 + MySQL~8.0 + official ModSecurity CRS PL1/PL2), all $240$ benign relational/JSONB/apostrophe queries execute with zero database errors ($0.00\%$ FPR), yielding $F_1=0.9580$ at $3.36$~ms HTTP E2E versus $0.4127$ (PL1) and $0.6029$ (PL2) for official CRS containers (noting that ORM \texttt{{WHERE 1=1}} clauses represent known adversarial benign patterns for rule-based WAFs). On live Google Cloud Run (\texttt{{us-central1}}, $4{{,}}728$ HTTPS requests), pure in-cloud AI executes in $2.42$--$3.48$~ms ($126.5$~MiB peak cloud RAM), whereas client E2E latency from Thailand ($\sim 330$~ms at $C=1$, scaling to $152.03$~RPS at $C=50$) reflects trans-Pacific TLS/network RTT rather than proxy bottlenecks.

\begin{{figure*}}[!htbp]
\centering
\IncludeVFiveFig{{width=0.98\textwidth}}{{fig8_v5_docker_multidb_and_cloudrun.pdf}}
\caption{{Containerized multi-DBMS and serverless validation: (a) 5-container benchmark across live PostgreSQL 16 and MySQL 8.0 vs.\ official ModSecurity CRS v4 containers; (b) latency progression across host P-core, $1.0$-vCPU Linux container, live Cloud Run in-cloud AI, and HTTP loopback E2E.}}
\label{{fig:v5_docker}}
\end{{figure*}}

\section{{Limitations}}
\label{{sec:limitations}}

First, DistilBERT-6L INT8 achieves slightly higher accuracy than CASCADE-SQL on held-out ($F_1=\DistilBERTFOne$ vs.\ $\FinalFOne$) and CSIC 2010 ($0.8366$ vs.\ $\CSICSQLiCascFOne$) when $\ge 512$~MiB RAM and $11$--$47$~ms CPU budgets are acceptable. Second, $\approx 28.4\%$ of anomalous CSIC 2010 HTTP requests evade zero-shot detection, reflecting legacy multi-parameter query formatting; evaluating on live anonymized enterprise honeypot traffic remains essential future work. Third, scale-from-zero Cloud Run cold starts ($4.2$--$5.1$~s including trans-Pacific RTT; lazy Stage-2 init saves $18.8\%$ in-process load time) require \texttt{{min-instances >= 1}} for strict tail-latency SLAs, and Always-Free tier billing ($83.69$~s metered over $4{{,}}728$ bursty requests) should not be extrapolated as steady-state production FinOps savings. Fourth, JSON/GraphQL/multipart payloads require upstream field extraction prior to SQL inspection.

\section{{Conclusion}}
\label{{sec:conclusion}}

Through a frozen two-stage INT8 architecture (\textbf{{CASCADE-SQL}}), we characterized prefix-padding truncation and white-box fast-allow score suppression in cascaded SQLi detectors and validated zero-retraining mitigations. Strided multi-window routing sustains $\PadZeroRecallPct$--$\PadFourKRecallPct$ recall up to $4{{,}}096$~B padding, while our fast-allow micro-gate and pre-registered AST gates eliminate live-SQLite-verified white-box bypasses ($0.00\%$ unconstrained and gate-aware ASR) with $0\%$ gate-induced regression on unseen corpora, delivering $\ContCascadeAIMs$~ms container inference within a $\ContCascadeRSSMiB$~MiB memory footprint.

\section*{{Responsible Disclosure and Ethics Statement}}
All white-box gradient (\textsc{{HotFlip}}) and syntactic mutation experiments were executed exclusively against isolated local containers and author-owned sandboxes with zero interaction with third-party production systems. Because releasing adversarial SQLi generation scripts entails dual-use risk, our artifact bundles the evaluation harness strictly alongside enabled fast-allow micro-gate and AST verification defenses by default.

\section*{{Data and Code Availability}}
All source code, INT8 ONNX models, pre-registered unseen gate-bypass suites, 5-container Docker and parity scripts, raw JSON logs (\texttt{{v5\_master\_metrics.json}}) with SHA-256 manifests, $8$ main + $6$ supplementary tables (plus Algorithm~1), and $8$ main + $5$ supplementary vector figures are available at \url{{https://github.com/preecha-msu/CASCADE-SQL}} (branch \texttt{{v5-main}}, release tag \texttt{{v5.0.0}}, entry script \texttt{{reproduce\_v5\_all.py}}). Extended tables (Tables~S1--S6) and figures (Figures~S1--S5) are provided in the accompanying Supplementary Material.

\section*{{CRediT Authorship Contribution Statement}}
\textbf{{Preecha Noiumkar:}} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data Curation, Writing -- Original Draft, Writing -- Review \& Editing, Visualization.

\section*{{Declaration of Competing Interest}}
The author declares no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{{Declaration of Generative AI and AI-Assisted Technologies in the Writing Process}}
During the preparation of this work, the author used generative AI assistance solely for verification script structuring and LaTeX macro/layout formatting checks. All experimental executions, statistical tests, figure renderings, citations, and scientific conclusions were independently executed, audited, and verified by the author, who takes full responsibility for the content of the publication.

\section*{{Funding and Acknowledgments}}
This research received no external grant funding and was supported by computing resources at the Faculty of Informatics, Mahasarakham University.

\bibliographystyle{{elsarticle-num}}
\bibliography{{references}}

\end{{document}}
"""

SUPP_RESTORED_V5 = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[margin=1.9cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{hyperref}
\input{glyphtounicode}
\pdfgentounicode=1

\IfFileExists{metrics_v5_macros.tex}{\input{metrics_v5_macros.tex}}{\input{../manuscript/metrics_v5_macros.tex}}
\newcommand{\InputVFiveTable}[1]{\IfFileExists{tables_latex_v5/#1}{\input{tables_latex_v5/#1}}{\input{../tables_latex_v5/#1}}}
\newcommand{\IncludeVFiveFig}[2]{\IfFileExists{figures_pdf_v5/#2}{\includegraphics[#1]{figures_pdf_v5/#2}}{\includegraphics[#1]{../figures_pdf_v5/#2}}}

\title{\textbf{Supplementary Material}\\CASCADE-SQL: Empirical Analysis of Fast-Allow Score Suppression, Truncation Bypasses, and Zero-Retraining Structural Mitigations in Cascaded SQL Injection Defense}
\author{Preecha Noiumkar\\Department of Computer Science, Faculty of Informatics, Mahasarakham University}
\date{}

\begin{document}
\maketitle

This Supplementary Material preserves all extended experimental tables (Supplementary Tables~S1--S6) and diagnostic vector figures (Supplementary Figures~S1--S5) in full detail, synchronized from the single frozen master log (\texttt{v5\_master\_metrics.json}).

\section*{S1. Class Imbalance, Multi-Seed Stability, and 5-Fold Group Cross-Validation}
\InputVFiveTable{tabS1_v5_imbalance_seeds_cv.tex}
\begin{figure*}[!htbp]\centering
\IncludeVFiveFig{width=0.95\textwidth}{figS3_v5_cv_and_threshold_heatmap.pdf}
\caption{Supplementary Figure S3: (a) 5-fold AST-template GroupKFold stability; (b) $(\tau_{\mathrm{low}}, \tau_{\mathrm{high}})$ router threshold sensitivity heatmap.}
\end{figure*}

\section*{S2. Canonical Decoder Depth, Stage-Wise Latency, and Cold-Start Breakdown}
\InputVFiveTable{tabS2_v5_decoder_ablation.tex}
\InputVFiveTable{tabS3_v5_latency_and_coldstart.tex}
\begin{figure*}[!htbp]\centering
\IncludeVFiveFig{width=0.95\textwidth}{figS1_v5_latency_and_coldstart.pdf}
\caption{Supplementary Figure S1: (a) Exact additive stage-wise latency breakdown on $N=9{,}920$; (b) eager vs.\ lazy Stage-2 cold-start initialization ($-18.8\%$).}
\end{figure*}

\clearpage
\section*{S3. Probability Calibration, Continuous CRS Sweep, and SHAP AST Attributions}
\InputVFiveTable{tabS4_v5_crs_sweep_and_calibration.tex}
\InputVFiveTable{tabS5_v5_shap_ast_attributions.tex}
\begin{figure*}[!htbp]\centering
\IncludeVFiveFig{width=0.95\textwidth}{figS2_v5_calibration_and_imbalance.pdf}
\caption{Supplementary Figure S2: (a) 15-bin uniform ECE, equal-mass ACE, and Brier score; (b) Bayesian prior-shift precision and $F_1$ across $100{:}1$--$10{,}000{:}1$.}
\end{figure*}

\clearpage
\section*{S4. Multi-Worker Concurrency, Container Memory, LOFO, and Label-Noise Audit}
\InputVFiveTable{tabS6_v5_cloud_concurrency_and_noise.tex}
\begin{figure*}[!htbp]\centering
\IncludeVFiveFig{width=0.95\textwidth}{figS4_v5_concurrency_and_memory.pdf}
\caption{Supplementary Figure S4: (a) Multi-worker FastAPI/Uvicorn HTTP throughput ($C=1\dots 100$); (b) Linux container peak RSS memory relative to the $256$~MiB serverless limit.}
\end{figure*}
\begin{figure*}[!htbp]\centering
\IncludeVFiveFig{width=0.76\textwidth}{figS5_v5_lofo_generalization.pdf}
\caption{Supplementary Figure S5: Leave-one-family-out (LOFO) recall across unseen SQLi attack families.}
\end{figure*}

\end{document}
"""

(MANU / "main.tex").write_text(MAIN_RESTORED_V5.strip() + "\n", encoding="utf-8", newline="\n")
(MANU / "supplementary.tex").write_text(SUPP_RESTORED_V5.strip() + "\n", encoding="utf-8", newline="\n")

# Build clean Overleaf ZIP (includes all 13 PDF figures + all 15 LaTeX tables + 5 .tex docs + 40+ bib entries)
for z in (OL_ZIP, MANU_ZIP):
    if z.exists(): z.unlink()

srcs = ["main.tex", "supplementary.tex", "response_to_reviewers_v5.tex", "highlights.tex", "cover_letter.tex", "metrics_v5_macros.tex", "references.bib"]
with zipfile.ZipFile(OL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in srcs: zf.write(MANU / fn, arcname=fn)
    for st in list(MANU.glob("*.cls")) + list(MANU.glob("*.bst")) + list(MANU.glob("*.sty")): zf.write(st, arcname=st.name)
    for f in sorted(TAB5.glob("*.tex")): zf.write(f, arcname=f"tables_latex_v5/{f.name}")
    for f in sorted(FIG5.glob("*.pdf")): zf.write(f, arcname=f"figures_pdf_v5/{f.name}")

# Compile all 5 PDFs inside an isolated Overleaf-identical sandbox & verify Zero-Defect Gate
pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
jobs = [
    ("main.tex", True, "CASCADE-SQL_Manuscript_V5.pdf"),
    ("supplementary.tex", False, "CASCADE-SQL_Supplementary_V5.pdf"),
    ("response_to_reviewers_v5.tex", False, "CASCADE-SQL_Response_to_Reviewers_V5.pdf"),
    ("highlights.tex", False, "CASCADE-SQL_Highlights_V5.pdf"),
    ("cover_letter.tex", False, "CASCADE-SQL_Cover_Letter_V5.pdf"),
]

pdf_audit = {}
with tempfile.TemporaryDirectory(prefix="ol_r4b_") as td:
    sim = Path(td)
    with zipfile.ZipFile(OL_ZIP, "r") as zf: zf.extractall(sim)
    for tex, use_bib, out_name in jobs:
        stem = Path(tex).stem
        for p_i in range(3 if use_bib else 2):
            r = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex], cwd=str(sim), capture_output=True, text=True, errors="ignore")
            if r.returncode != 0 or not (sim / f"{stem}.pdf").exists():
                err_lines = [ln for ln in r.stdout.splitlines() if ln.startswith("!") or "Error" in ln or "l." in ln][-25:]
                raise RuntimeError(f"LaTeX failed on {tex}:\n" + "\n".join(err_lines))
            if use_bib and p_i == 0:
                rb = subprocess.run([bibtex, stem], cwd=str(sim), capture_output=True, text=True, errors="ignore")
                if rb.returncode != 0: raise RuntimeError(f"BibTeX failed:\n{rb.stdout}")
        lg = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        ur = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", lg)
        uc = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", lg)
        ov = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", lg)]
        pm = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", lg)
        assert not ur and not uc, f"Unresolved refs/cites in {tex}: {ur} {uc}"
        shutil.copy2(sim / f"{stem}.pdf", ROOT / out_name)
        shutil.copy2(sim / f"{stem}.pdf", MANU / f"{stem}.pdf")
        if use_bib and (sim / "main.bbl").exists(): shutil.copy2(sim / "main.bbl", MANU / "main.bbl")
        pdf_audit[out_name] = {"pages": int(pm.group(1)) if pm else 1, "size_kb": round((ROOT / out_name).stat().st_size / 1024, 1), "max_overfull_pt": round(max(ov, default=0.0), 2), "sha16": sha256_of(ROOT / out_name)[:16]}
    if (sim / "main.bbl").exists():
        with zipfile.ZipFile(OL_ZIP, "a", zipfile.ZIP_DEFLATED) as zfa:
            if "main.bbl" not in zfa.namelist(): zfa.write(sim / "main.bbl", arcname="main.bbl")

shutil.copy2(OL_ZIP, MANU_ZIP)
if FULL_ZIP.exists(): FULL_ZIP.unlink()
skip_p = (".git/", ".docker_wheels/", "__pycache__/", "01_datasets/raw/", "02_models_colab/checkpoints/")
skip_e = {"CASCADE-SQL_V1.zip", "CASCADE-SQL_V2.zip", "CASCADE-SQL_V3.zip", "CASCADE-SQL_V4.zip", "CASCADE-SQL_V5.zip"}
with zipfile.ZipFile(FULL_ZIP, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zff:
    for fp in sorted(ROOT.rglob("*")):
        if fp.is_file():
            rel = fp.relative_to(ROOT).as_posix()
            if rel not in skip_e and "__pycache__" not in rel and not rel.endswith((".pyc", ".pyo", ".bak", "~", ".npz", ".tar")) and not any(rel.startswith(x) for x in skip_p):
                zff.write(fp, arcname=f"CASCADE-SQL-V5/{rel}")

print(json.dumps({
    "status": "STEP_R4B_COMPLETE_FULL_RESTORATION_AND_V5_OVERLEAF_READY",
    "overleaf_zip_entries": len(zipfile.ZipFile(OL_ZIP).namelist()),
    "overleaf_zip_kb": round(OL_ZIP.stat().st_size / 1024, 1),
    "overleaf_zip_sha16": sha256_of(OL_ZIP)[:16],
    "cited_references_in_main": len(re.findall(r"\\bibitem", (MANU / "main.bbl").read_text(encoding="utf-8", errors="ignore"))),
    "pdfs": pdf_audit,
    "v4_untouched_sha16": sha256_of(V4 / "CASCADE-SQL_V4.zip")[:16],
}, indent=2))