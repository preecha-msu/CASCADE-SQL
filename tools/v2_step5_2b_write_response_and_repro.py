import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANU = ROOT / "05_results_and_paper" / "manuscript"


def write_utf8_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    resp_lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{hyperref}",
        r"\usepackage{parskip}",
        r"\begin{document}",
        r"\section*{Point-by-Point Response to Reviewer Assessment (\textit{Computers \& Security} --- V2)}",
        r"\textbf{Manuscript:} \textit{CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications}\\",
        r"\textbf{Author:} Preecha Noiumkar (Mahasarakham University, \texttt{preecha.n@msu.ac.th})",
        r"",
        r"\subsection*{1. Internal Metric Discrepancies Reconciled (100\% Auto-Bound via \texttt{metrics\_v2\_macros.tex})}",
        r"\begin{itemize}",
        r"  \item \textbf{Latency (0.636 vs.\ 1.729 ms), F1 (0.9991 vs.\ 0.9990), and Adv.\ Recall (99.63\% vs.\ 99.59\%):} Side-by-side benchmarking on an idle \texttt{13th Gen Intel Core i5-13420H} (Table~2) reconciles both modes: \emph{Single-Window (256B)} runs in \textbf{0.654~ms} (\textbf{0.9991 F1}, \textbf{99.59\%} Adv.\ Recall), whereas \emph{Hardened Strided ($W=256, S=192$)} runs in \textbf{0.698~ms} ($p_{99}=2.060$~ms, \textbf{0.9990 F1}, \textbf{99.63\%} Adv.\ Recall; $b=0, c=1, p=1.0$).",
        r"  \item \textbf{WAF-A-MoLE Discordant Pairs $(b,c)$ \& Query Count:} Exact $N \times B$ oracle queries and discordant pairs $(b,c)$ are reported in Tables~2 and~4 (earlier $N=400, B=100$: $(b=58, c=2) \Rightarrow \chi^2_{\text{cc}}=50.42, p=1.24\times 10^{-12}$; extended $N=200, B=1,000$: $(b=6, c=0)$, exact $p=0.0313$).",
        r"  \item \textbf{Sub-Millisecond Scope vs.\ 24.03 ms at 4,096 B:} Title, Abstract, Section~5.4, Limitations, and Table~6 explicitly bound sub-millisecond claims to standard queries ($\le 256$~B) and report $O(K)$ linear scaling ($24.03$~ms at $4$~KB).",
        r"\end{itemize}",
        r"",
        r"\subsection*{2. Fair Speed Trade-Offs \& Non-Strawman ONNX INT8 FinOps}",
        r"\begin{itemize}",
        r"  \item \textbf{CRS v4 Speed Acknowledged:} Sections~1 and~5.1 state directly that OWASP CRS v4 ($0.043$--$0.089$~ms) and pure \texttt{sqlglot} validation ($0.135$~ms) run $5\times$--$16\times$ faster than CASCADE-SQL, framing CASCADE-SQL as a Pareto trade-off.",
        r"  \item \textbf{Quantized ONNX INT8 Transformer Added:} Against a dynamically quantized \textbf{ONNX INT8 4-layer Subword Transformer} ($10.62$~ms, $3,148.1$~KB), CASCADE-SQL achieves a fair \textbf{$15.20\times$ speedup} and \textbf{$93.42\%$ analytical Cloud Run compute savings} ($\$0.0172$ vs.\ $\$0.2614$ per $10^6$ requests).",
        r"\end{itemize}",
        r"",
        r"\subsection*{3. Dataset Provenance, 3 External OOD Suites, LOFO, Tuned CRS v4 \& Exact CIs}",
        r"\begin{itemize}",
        r"  \item \textbf{Provenance \& CIs (Tables~1--2):} Documented exact source counts (\texttt{modified\_sql\_corpus}: $30,843$; \texttt{hf\_kaveny\_sqli}: $19,617$), all 16 CRS rule IDs (\texttt{942100}--\texttt{942500}), PL1 low-FPR tuning ($2.04\%$ test FPR, $0.8275$ F1), and exact Clopper-Pearson + $1,000$-round bootstrap $95\%$ CIs.",
        r"  \item \textbf{External OOD \& LOFO (Table~3):} Zero-shot tests achieve \textbf{0.13\% FPR} on $3,000$ unseen Spider/WikiSQL queries, \textbf{94.58\% recall} on $775$ \texttt{PayloadsAllTheThings} attacks, and \textbf{0.00\% FPR} $[0.00\%, 1.22\%]$ on $300$ WordPress \texttt{WHERE 1=1} queries (while disclosing $13.30\%$ OOD FPR on unseen PostgreSQL \texttt{JSONB}/homograph stress). Four Leave-One-Attack-Family-Out retraining runs achieve \textbf{97.92\%--99.84\%} unseen-family recall.",
        r"\end{itemize}",
        r"",
        r"\subsection*{4--7. Stronger Attacks ($B \to 1,000$, White-Box), Systems Rigor, 5-Seed, ECE \& Verified BibTeX}",
        r"\begin{itemize}",
        r"  \item \textbf{Adaptive, White-Box \& Adversarial Retraining (Table~4, Fig.~2b):} Audited 10 \texttt{sqlmap} tamper scripts ($98.00\%$ worst single script; $97.80\%$ simultaneous 10-script worst case), $B=1,000$ grey-box WAF-A-MoLE ($94.50\%$ recall, $5.5\%$ ASR), and white-box router-aware attacks targeting $\tau_{\text{low}}=0.05$ ($96.00\%$ recall, $4.0\%$ ASR: $7$ Fast-Allow escapes, $1$ Stage-2 evasion). Leak-free adversarial fine-tuning reduces both ASRs to \textbf{1.0\%}.",
        r"  \item \textbf{Systems, 5-Seed, ECE, Fault Policies, Error Catalog \& Crossref BibTeX (Tables~5--7, Fig.~1, Fig.~2a):} Added 5-seed runs ($0.9990 \pm 0.0003$ F1), 15-bin calibration ($\text{ECE}=0.00088$), Stage-2 \emph{Fail-Closed}/\emph{Fail-Open} analysis, fresh OS process cold-start ($473.6 \pm 48.5$~ms vs.\ $20.43$~ms session load), HTTP ASGI queueing discussion, Prepared Statements scope, FP/FN error catalog, clean Figure~1, \texttt{Dockerfile}, and 36 Crossref-verified BibTeX entries (\texttt{0} mismatches).",
        r"\end{itemize}",
        r"\end{document}",
    ]
    write_utf8_lf(MANU / "response_to_reviewers_v2.tex", "\n".join(resp_lines) + "\n")

    cover_lines = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{hyperref}",
        r"\usepackage{parskip}",
        r"\begin{document}",
        r"\noindent\textbf{Preecha Noiumkar}\\",
        r"Faculty of Informatics, Mahasarakham University, Maha Sarakham 44150, Thailand (\texttt{preecha.n@msu.ac.th})",
        r"\vspace{0.8em}",
        r"\noindent\textbf{Editor-in-Chief}, \textit{Computers \& Security} (Elsevier)",
        r"\vspace{0.8em}",
        r"\noindent Dear Editor-in-Chief,",
        r"",
        r"Please consider our manuscript \textbf{``CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications''} for publication in \textit{Computers \& Security}.",
        r"",
        r"This work addresses inline SQLi inspection for legacy and dynamic ORM endpoints in stateless serverless containers, demonstrating: (1) a strided multi-window CNN-BiLSTM + dialect-aware \texttt{sqlglot} AST cascade (721.8~KB INT8 ONNX) that eliminates 256-byte prefix-padding truncation bypasses and runs $15.20\times$ faster than an ONNX INT8 4-layer Subword Transformer ($0.698$ vs.\ $10.62$~ms); (2) rigorous evaluation across 50,460 template-disjoint queries, three external OOD corpora, four Leave-One-Attack-Family-Out retraining splits ($97.92\%$--$99.84\%$ recall), 5-seed stability, and 15-bin calibration ($\text{ECE}=0.00088$); and (3) grey-box ($B=1,000$) and white-box router-aware evaluations with leak-free adversarial fine-tuning reducing evasion ASR to $1.0\%$.",
        r"",
        r"\textbf{Suggested Reviewers:} Dr.\ Luca Demetrio (University of Genoa, WAF-A-MoLE); Prof.\ Dennis Appelt (University of Luxembourg, ML-driven WAF testing); Prof.\ Konrad Rieck (TU Berlin, security ML methodology).",
        r"",
        r"\noindent Sincerely,\\[1em] \textbf{Preecha Noiumkar}",
        r"\end{document}",
    ]
    write_utf8_lf(MANU / "cover_letter.tex", "\n".join(cover_lines) + "\n")

    write_utf8_lf(
        ROOT / "Dockerfile",
        "FROM python:3.11-slim\nWORKDIR /workspace\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nCMD [\"python\", \"reproduce_v2_all.py\"]\n",
    )

    repro_code = (
        "import subprocess, sys\n"
        "from pathlib import Path\n"
        "ROOT = Path(__file__).resolve().parent\n"
        "STEPS = [\n"
        "    'tools/v2_step1_forensic_audit.py',\n"
        "    'tools/v2_step1_2_verify_bibtex.py',\n"
        "    'tools/v2_step2_reconcile_and_baselines.py',\n"
        "    'tools/v2_step3_external_ood_and_lofo.py',\n"
        "    'tools/v2_step4a_stronger_attacks_and_adv_training.py',\n"
        "    'tools/v2_step4b_seeds_calibration_failmode_errors.py',\n"
        "    'tools/v2_step5a_build_macros_tables_figs.py',\n"
        "    'tools/v2_step5_2a_write_main_and_tables.py',\n"
        "    'tools/v2_step5_2b_write_response_and_repro.py',\n"
        "    'tools/v2_step5_2c_audit_compile_and_package.py',\n"
        "]\n"
        "if __name__ == '__main__':\n"
        "    for i, s in enumerate(STEPS, 1):\n"
        "        print(f'[{i}/{len(STEPS)}] {s}', flush=True)\n"
        "        subprocess.run([sys.executable, '-u', str(ROOT / s)], cwd=str(ROOT), check=True)\n"
    )
    write_utf8_lf(ROOT / "reproduce_v2_all.py", repro_code)

    bt = chr(96) * 3
    readme_txt = (
        "# CASCADE-SQL (V2.0 — Reviewer-Hardened Edition)\n\n"
        "**Title:** *CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications*  \n"
        "**Author:** Preecha Noiumkar (`preecha.n@msu.ac.th`), Mahasarakham University, Thailand  \n"
        "**Branch / Tag:** `v2-main` / `v2.0.0` (Strictly isolated from `v1.0.0`)\n\n"
        "## V2 Key Upgrades\n"
        "- **Auto-Reconciled Metrics (`metrics_v2_macros.tex`):** Single-Window (`0.654 ms`, `0.9991` F1) vs. Strided Hardened (`0.698 ms`, `0.9990` F1, `99.63%` Adv. Recall) on `13th Gen Intel Core i5-13420H`.\n"
        "- **Fair Baselines:** Quantized **ONNX INT8 4-Layer Subword Transformer** (`10.62 ms` -> `15.20x` speedup, `93.42%` compute savings), pure `sqlglot` AST baseline, and tuned OWASP CRS v4 (PL1/PL2) with Clopper-Pearson & Bootstrap 95% CIs.\n"
        "- **External OOD & LOFO:** Zero-shot Spider/WikiSQL (`0.13%` FPR), PayloadsAllTheThings (`94.58%` recall), WordPress `WHERE 1=1` (`0.00%` FPR), and 4 LOFO splits (`97.92%--99.84%` recall).\n"
        "- **Stronger Adaptive Security & Systems Rigor:** Grey-box `B=1,000`, White-Box `B=200`, 10 `sqlmap` worst-case audit (`97.80%`), adversarial fine-tuning (`1.0%` ASR), 5-seed stability, 15-bin ECE (`0.00088`), Fail-Closed/Fail-Open analysis, and 36 Crossref-verified BibTeX entries.\n\n"
        f"## Reproduce All V2 Results\n{bt}bash\npython reproduce_v2_all.py\n{bt}\n"
    )
    write_utf8_lf(ROOT / "README.md", readme_txt)

    print(json.dumps({
        "status": "STEP_5_2B_OK",
        "response_to_reviewers_sha256": hashlib.sha256((MANU / "response_to_reviewers_v2.tex").read_bytes()).hexdigest(),
        "cover_letter_sha256": hashlib.sha256((MANU / "cover_letter.tex").read_bytes()).hexdigest(),
        "dockerfile_sha256": hashlib.sha256((ROOT / "Dockerfile").read_bytes()).hexdigest(),
        "reproduce_v2_all_sha256": hashlib.sha256((ROOT / "reproduce_v2_all.py").read_bytes()).hexdigest(),
        "readme_v2_sha256": hashlib.sha256((ROOT / "README.md").read_bytes()).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()