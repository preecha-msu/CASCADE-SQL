import hashlib, json, pathlib, re, shutil, subprocess, zipfile
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANU = ROOT / "05_results_and_paper" / "manuscript"
TAB5 = ROOT / "05_results_and_paper" / "tables_latex_v5"
FIG5 = ROOT / "05_results_and_paper" / "figures_pdf_v5"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Write SSOT-bound Cover Letter (`cover_letter.tex`) so zero stale \VFive* macros remain anywhere
cover_tex = r"""\documentclass[11pt,a4paper]{article}
\input{glyphtounicode}
\pdfgentounicode=1
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{xurl}
\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{6pt}
\hfuzz=0.0pt

\IfFileExists{metrics_v5_macros.tex}{\input{metrics_v5_macros.tex}}{\input{05_results_and_paper/manuscript/metrics_v5_macros.tex}}

\begin{document}
\textbf{Date:} November 30, 2026\\[4pt]
\textbf{To:} The Editors-in-Chief, \textit{Computers \& Security} (Elsevier)\\[4pt]
\textbf{Subject:} Submission of Revised Manuscript: \textit{``CASCADE-SQL: Mitigating Fast-Allow and Prefix-Padding Vulnerabilities in Cascaded Byte-to-AST SQL Injection Inspection Under Serverless Constraints''}

Dear Editors,

Please find enclosed our revised manuscript for consideration in \textit{Computers \& Security}. In this revision, every empirical metric, ratio, confidence interval, and test statistic across the manuscript, tables, and figures is generated from a single SHA-256-locked master log (\texttt{v6\_ssot\_master.json}) under a strict Zero-Estimation / 100\% Real Execution protocol.

Key contributions and candidly documented operational boundaries include:
\begin{itemize}
  \item \textbf{Cascade Fast-Allow Evasion \& Mitigation Analysis:} We demonstrate how comment-based HotFlip ($\SSOTWBUnmitASRPct{}$ unmitigated ASR) and comment-free syntactic dilution carriers exploit early-exit fast-allow thresholds, showing that an $O(L)$ lexical micro-gate $\mathcal{G}(x)$ eliminates comment HotFlip ($\SSOTWBFrozenASRPct{}$ ASR) and cuts worst-case non-comment dilution from $\SSOTNCJointUnguardedASRPct{}$ to $\SSOTNCJointFrozenASRPct{}$ raw ($\le \SSOTNCCOneValidASRPct{}$ live SQLite-executable ASR).
  \item \textbf{Dual-Protocol Prefix-Padding Parity:} Across $0$--$4{,}096$~B prefixes under both block-comment and benign SQL projection protocols, we restore head-to-head Strided 4L Subword Transformer parity, explain the $128$~B single-window dilution dip ($\SSOTPadOneTwoEightRecPct{}$), and verify $\SSOTPadFourKRecPct{}$ recall at $4{,}096$~B ($\SSOTPadFourKCasMs{}$~ms).
  \item \textbf{Same-Hardware Serverless Container Parity:} On $\SSOTHeldOutN{}$ AST-template-disjoint queries, CASCADE-SQL achieves $F_1=\SSOTFrozenFOne{}$ ($\SSOTFrozenFPRPct{}$ FPR) in $\SSOTLatMeanMs{}$~ms on host and $\SSOTContCascadeAIMs{}$~ms pure AI ($\SSOTContCascadeHTTPMs{}$~ms HTTP; $\SSOTContCascadeRSSMiB{}$~MiB RSS) inside an identical $1.0$-vCPU / $256$~MiB Linux container where DistilBERT-6L INT8 ($\SSOTContDistilRSSMiB{}$~MiB) is OOM-terminated.
\end{itemize}

This work is original, has not been published elsewhere, and is not under consideration by any other venue. All code, quantized ONNX models, and SHA-256 manifests are publicly archived at \url{https://github.com/preecha-msu/CASCADE-SQL}.

Sincerely,\\[8pt]
\textbf{Preecha Noiumkar}\\
Department of Information Technology, Faculty of Informatics\\
Mahasarakham University, Maha Sarakham 44150, Thailand\\
Email: \texttt{preecha.n@msu.ac.th} \quad ORCID: \texttt{0009-0000-5964-4896}
\end{document}
"""
(MANU / "cover_letter.tex").write_text(cover_tex, encoding="utf-8")

# 2. Update `reproduce_v5_all.py` to orchestrate the verified SSOT pipeline cleanly
repro_py = r'''#!/usr/bin/env python3
"""Single-command Zero-Estimation SSOT reproduction & multi-gate verification pipeline for CASCADE-SQL."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Step 1: Core Boundary Ablations, Gray-Zone (N=923), & Stage-2 Shapley Audit", "tools/v6_step1_core_recompute.py"),
    ("Step 2: CSIC 2010 CRS Sweep, Strided Transformer, & Dual-Protocol Padding", "tools/v6_step2_padding_crs_wafamole.py"),
    ("Step 3: Non-Comment Adaptive Carriers, Stage-2 Comment-Zeroing, & 10-Trial Latency", "tools/v6_step3_adaptive_and_latency_verified.py" if (ROOT / "tools/v6_step3_adaptive_and_latency_verified.py").exists() else "tools/v6_step3_adaptive_and_interleaved_latency.py"),
    ("Step 4A: Build Single-Source-of-Truth JSON, LaTeX Macros, Figures, & Tables", "tools/v6_step4a_build_ssot_assets.py"),
    ("Step 4B: Compile Manuscript, Supplement, Highlights, Response, & Multi-Gate Audit", "tools/v6_step4b_write_compile_and_audit.py"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    verify_only = "--verify-only" in sys.argv
    if not verify_only:
        for title, rel_script in STEPS:
            print(f"\n[RUN] {title} -> {rel_script}")
            subprocess.run([sys.executable, str(ROOT / rel_script)], cwd=ROOT, check=True)
    else:
        for rel_script in ("tools/v6_step4a_build_ssot_assets.py", "tools/v6_step4b_write_compile_and_audit.py"):
            subprocess.run([sys.executable, str(ROOT / rel_script)], cwd=ROOT, check=True)

    manifest_p = ROOT / "05_results_and_paper" / "raw_logs" / "v6_final_sha256_manifest.json"
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    print("\n[VERIFIED SSOT MANIFEST SHA-256]", sha256_file(manifest_p))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
'''
(ROOT / "reproduce_v5_all.py").write_text(repro_py, encoding="utf-8")

# 3. Re-run `v6_step4b_write_compile_and_audit.py` (now with clean `cover_letter.tex`)
subprocess.run(["python", str(ROOT / "tools" / "v6_step4b_write_compile_and_audit.py")], cwd=ROOT, check=True)

# 4. Detailed Log Inspection for Overfull hbox / vbox / Page Counts across all 5 PDFs
detailed = {}
for stem in ["main", "supplementary", "highlights", "response_to_reviewers_v5", "cover_letter"]:
    lg_p = MANU / f"{stem}.log"
    if not lg_p.exists():
        continue
    lg = lg_p.read_text("utf-8", errors="ignore")
    mp = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", lg)
    pages = int(mp.group(1)) if mp else -1
    oh = [(float(m.group(1)), m.group(2)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\) in paragraph at lines (\d+--\d+)", lg)]
    ov = [float(x) for x in re.findall(r"Overfull \\vbox \(([0-9.]+)pt too high\)", lg)]
    undef = re.findall(r"LaTeX Warning: (?:Reference|Citation) .*? undefined", lg)
    detailed[stem] = {
        "pages": pages,
        "overfull_hbox_count": len(oh),
        "max_overfull_hbox_pt": round(max((x[0] for x in oh), default=0.0), 2),
        "overfull_hbox_locations": oh[:10],
        "overfull_vbox_count": len(ov),
        "max_overfull_vbox_pt": round(max(ov, default=0.0), 2),
        "undefined_warnings": undef,
    }

print("\n=== DETAILED PDF LAYOUT & OVERFULL AUDIT ===")
print(json.dumps(detailed, indent=2))
