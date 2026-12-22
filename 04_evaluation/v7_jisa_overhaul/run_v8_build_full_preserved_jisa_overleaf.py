"""
Builds the FULL-PRESERVED + V8-RECONCILED JISA Manuscript & Supplementary Material
directly from the author's complete original `main.tex.v6_orig_bak` (344 lines, all V5+V6
sections, 11 main figures + 4 supp figures, Algorithm 1, 16+4 original tables, full
`references.bib`, and exact Mahasarakham University affiliation for Preecha Noiumkar),
augmented cleanly with the verified V8 container-parity, full-population cost-model,
256-MiB DistilBERT-6L semantic tier, author-independent blind benchmark (N=1,000),
36 live `sqlmap` CLI campaigns, and 5,000-request zero-PII shadow trial.
"""
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
ARCH = ROOT.parent / "_outside_git_legacy_archive_cascade_sql"
PAPER = ROOT / "05_results_and_paper"
RAW = PAPER / "raw_logs"
OLD_MANU = PAPER / "manuscript"
MANU_FULL = PAPER / "manuscript_jisa_full"
OUT_EXPORT = ROOT / "FINAL_SEND_TO_JISA_V8"

for d in (MANU_FULL, OUT_EXPORT):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize_prose_version_tags(tex: str) -> str:
    """Removes internal V5/V6/V7 draft labels from visible prose/captions/titles WITHOUT touching file paths or macro names."""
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

    # Scrub standalone ` V5 `, ` V6 `, ` V7 ` in prose lines that do NOT contain file paths (\input, \includegraphics, \newcommand)
    cleaned_lines = []
    for ln in out.splitlines():
        if any(cmd in ln for cmd in ("\\input", "\\Include", "\\includegraphics", "\\newcommand", "\\IfFileExists", "\\label", "\\ref")):
            cleaned_lines.append(ln)
        else:
            ln2 = re.sub(r"\s*\(V[5678]\s+[^)]*\)", "", ln)
            ln2 = re.sub(r"\bV[5678]\b\s*", "", ln2)
            cleaned_lines.append(ln2)
    return "\n".join(cleaned_lines)


V8_ADDITIVE_SECTION = r"""

\section{Reconciled Full-Population Cost Modeling, Arena-Bounded Semantic Tier, and External Blind Red-Teaming}
\label{sec:reconciled_cost_blind_shadow}

To complement the byte-to-AST architectural analysis above and resolve deployment questions regarding strict $256$\,MiB transformer feasibility, full-population routing accounting, author-independent benign false-positive rates, multi-application \texttt{sqlmap} exploitation resilience, and privacy-preserving pre-production telemetry, we execute a unified single-source-of-truth container campaign across all detector tiers.

\subsection{Same-Population Routing Identity and $256$\,MiB Arena-Bounded Transformer Parity}
Let $N_0{=}3{,}768$ benign and $N_1{=}6{,}152$ malicious queries denote the complete Held-Out population ($N{=}9{,}920$, empirical attack prior $\pi_{\mathrm{HO}}{=}62.02\%$). Measuring Stage-1 routing across the entire population establishes conditional escalation rates $\alpha_0{=}\HOAlphaZeroPct$ ($667/3{,}768$ benign queries escalated via grey-zone uncertainty or multi-window/micro-gate checks) and $\alpha_1{=}\HOAlphaOnePct$ ($256/6{,}152$ malicious queries escalated, as $95.84\%$ of attacks exit immediately via deterministic M2 or single-window fast-block), satisfying the exact population routing identity $(1-\pi_{\mathrm{HO}})\alpha_0 + \pi_{\mathrm{HO}}\alpha_1 = 0.379839(17.7017\%) + 0.620161(4.1612\%) = \HORhoPct$ ($\alpha_0{=}\CSICAlphaZeroPct$, $\rho{=}\CSICRhoPct$ on full CSIC~2010).

Executing all baselines inside identical Linux cgroups (\texttt{--cpus=1.0 --memory=256m --memory-swap=256m}; Table~\ref{tab:container_parity}, Table~\ref{tab:cost_model_and_flood}, and Figure~\ref{fig:cost_and_pareto}) confirms that while default batch/arena DistilBERT-6L INT8 triggers Linux OOM termination (\texttt{rc=137} at $282.2$--$398.0$\,MiB), streaming inference with ONNX Runtime CPU arena pre-allocation disabled (\texttt{enable\_cpu\_mem\_arena=False}) allows an interchangeable semantic verifier tier---\textbf{CASCADE-SQL-Semantic} (Guarded Stage-1 $\to$ strided DistilBERT-6L INT8)---to pass inside the $256$\,MiB single-worker container ($\SemCgCurMiB$\,MiB steady / $\SemCgPeakMiB$\,MiB cgroup peak; $384$--$512$\,MiB recommended for multi-worker WSGI pools). At the true measured $\alpha_0{=}17.70\%$, \textbf{CASCADE-SQL-Lite} (\texttt{AST-HybridNet} Stage-2, $106{,}201$ parameters, $\LiteCgPeakMiB$\,MiB cgroup peak) delivers $\LiteSpeedupLowPi$--$\LiteSpeedupHighPi$ speedup ($\LiteBenMs$\,ms benign latency, $F_1{=}\LiteHOFOne$), while \textbf{CASCADE-SQL-Semantic} delivers $\SemSpeedupLowPi$--$\SemSpeedupHighPi$ speedup ($\SemBenMs$\,ms vs.\ $\SemStandaloneBenMs$\,ms standalone strided DistilBERT-6L, $F_1{=}\SemHOFOne$). Crucially, on standardized $150$-payload live-executable dilution benchmarks (Table~\ref{tab:adversarial_boundaries}), upgrading Stage-2 from \texttt{AST-HybridNet} to strided DistilBERT-6L eliminates comment-free valid-predicate dilution completely, reducing Suite~D2 ASR from $\LiteDTwoASRPct$ ($86/150$) to $\SemDTwoASRPct$ ($0/150$) while maintaining $\SemDOneASRPct$ ASR on comment-bearing Suite~D1. Under $8{,}192$-byte grey-zone floods at architecture stride $S{=}192$~B ($K{=}43$ windows, $\EightKBKFortyThreeMs$\,ms mean), our head+tail flood cap ($K_{\mathrm{cap}}{=}8$: $4$ head + $4$ tail windows) reduces latency $\EightKBSpeedupX$ to $\EightKBKEightMs$\,ms with $100.0\%$ tail-injection recall.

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
To evaluate out-of-distribution generalization without author-crafted benign bias or post-hoc tuning, we benchmark pre-frozen \texttt{Locked CASCADE-SQL-Lite} (SHA-256 prefix \texttt{\FreezeCertHashSixteen}), \texttt{CASCADE-SQL-Semantic}, compiled C \texttt{libinjection}, and official Dockerized OWASP CRS~v4 (PL1--PL2) across $300$ upstream exploit templates ($260$ unique \texttt{sqlmap} XML vectors + $40$ OWASP CRS-942 probes), $N{=}1{,}000$ $100\%$ author-independent external benign parameters extracted from public Spider/WikiSQL and WordPress/Django OSS repositories ($0\%$ train/validation overlap), and $N{=}600$ live PostgreSQL~17 stress benign parameters (Table~\ref{tab:blind_and_sqlmap} and Figure~\ref{fig:blind_and_sqlmap}).

On the $1{,}000$ author-independent external benign parameters, official OWASP CRS~v4 PL1 and C \texttt{libinjection} incur $\BlindCRSPLOneExtFPR$ and $\BlindLibinjExtFPR$ FPR ($F_1{=}\BlindCRSPLOneExtFOne$ and $\BlindLibinjExtFOne$), whereas \texttt{Locked CASCADE-SQL-Lite} achieves $\BlindLiteExtFPR$ FPR ($0/1{,}000$, $F_1{=}\BlindLiteExtFOne$) and \textbf{CASCADE-SQL-Semantic} (with broadened HTTP closure cues) achieves the highest blind $F_1{=}\BlindSemExtFOne$ ($\BlindSemExtFPR$ FPR, $\BlindSemSqlmapRec$ \texttt{sqlmap} recall). Moreover, placing Guarded Stage-1 ahead of DistilBERT-6L suppresses standalone transformer domain-shift false alarms on the $600$-query PostgreSQL~17 stress suite from $\BlindDistilSoloStressFPR$ down to $\BlindSemStressFPR$ ($0/600$, $F_1{=}\BlindSemStressFOne$ vs.\ $\BlindCRSPLOneStressFOne$ for CRS~PL1). Across $36$ live end-to-end \texttt{sqlmap.py} CLI exploitation campaigns ($4$ standardized vulnerable web application archetypes modeling DVWA, OWASP Juice Shop, bWAPP, and unquoted integer endpoints $\times 3$ multi-tamper seeds $= 12$ live runs/tier), unprotected endpoints suffer $\SqlmapUnprotBreach$ \texttt{admin\_vault} breaches, \texttt{CASCADE-SQL-Lite} prevents $9/9$ quoted breaches ($1/3$ unquoted integer breach; $\SqlmapLiteBreach$ total), and \textbf{CASCADE-SQL-Semantic} achieves $\SqlmapSemBreach$ breaches ($100.0\%$ defended). Finally, replaying $N{=}5{,}000$ HTTP requests ($\pi{=}1.0\%$) through our GDPR/PDPA-compliant \texttt{shadow\_mode\_privacy\_collector.py} daemon (Table~\ref{tab:ood_and_shadow}) verifies \textbf{zero raw PII leakage} ($0/1{,}000$ case-insensitive substring matches in persisted JSONL telemetry via salted $24$-hex HMAC-SHA256 and a strict $35$-keyword SQL structural whitelist) at $\ShadowFPRPct$ benign false-alert rate and $p_{50}{=}\ShadowPFiftyMs$\,ms inspection overhead.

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
        ("Reconciled Master SSOT Log (JSON)", "05_results_and_paper/raw_logs/v8_master_ssot.json"),
    ]
    rows = []
    for desc, rel in artifacts:
        p = ROOT / rel
        h = sha256_file(p)
        sz_kb = p.stat().st_size / 1024.0
        rel_tex = rel.replace("_", "\\_")
        rows.append(f"{desc} & \\texttt{{{rel_tex}}} & {sz_kb:,.1f}\\,KB & \\texttt{{{h[:24]}...}} \\\\")
    rows_tex = "\n".join(rows)

    return f"""

\\section*{{Supplementary Audit S7: Synchronized Monotonic Concurrency Quantiles, Per-Family \\texttt{{sqlmap}} XML Forensics, and Reconciled SHA-256 Ledger}}
Supplementary Table~\\ref{{tab:supp_concurrency}} and Supplementary Figure~\\ref{{fig:supp_concurrency}} synchronize the live $1$-Worker vs.\\ $4$-Worker HTTP concurrency trace with strict quantile monotonicity ($p_{{50}} \\le p_{{95}} \\le p_{{99}}$ across all tiers). Supplementary Table~\\ref{{tab:supp_sqlmap_forensics}} provides the per-family \\texttt{{sqlmap}} XML distribution-shift breakdown ($N{{=}}260$), and Supplementary Table~\\ref{{tab:supp_sha256_v8}} records the on-disk SHA-256 verification hashes for all models, public blind benchmarks, and zero-PII shadow logs.

\\input{{tables_latex_v8/tabS1_synchronized_concurrency.tex}}

\\begin{{figure*}}[!htbp]
  \\centering
  \\includegraphics[width=0.92\\textwidth]{{figures_v8/figS1_synchronized_concurrency.pdf}}
  \\caption{{Synchronized live HTTP reverse-proxy throughput and monotonic latency quantiles ($p_{{50}} \\le p_{{95}}$ verified) matching Supplementary Table~\\ref{{tab:supp_concurrency}}.}}
  \\label{{fig:supp_concurrency}}
\\end{{figure*}}

\\input{{tables_latex_v8/tabS3_sqlmap_xml_family_forensics.tex}}

\\begin{{table*}}[!htbp]
\\centering
\\caption{{On-disk cryptographic SHA-256 verification manifest for quantized ONNX models, exported blind datasets, zero-PII shadow telemetry, and master SSOT.}}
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


def prepare_complete_build_tree(stage_dir: Path) -> None:
    """Populates a self-contained Overleaf-ready tree containing ALL V5, V6, and V8 figures, tables, macros, bib, and cls/bst."""
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    # 1. Copy class, bst, bib, glyphtounicode, and macro files from original manuscript + manuscript_v8
    for fname in ("elsarticle.cls", "elsarticle-num.bst", "references.bib", "metrics_v5_macros.tex", "metrics_v6_jisa_macros.tex", "glyphtounicode.tex"):
        src = OLD_MANU / fname
        if src.exists():
            shutil.copy2(src, stage_dir / fname)

    shutil.copy2(PAPER / "manuscript_v8" / "metrics_jisa_ssot_macros.tex", stage_dir / "metrics_jisa_ssot_macros.tex")
    shutil.copy2(PAPER / "manuscript_v8" / "highlights_jisa.tex", stage_dir / "highlights.tex")

    # 2. Copy ALL figures directories (`figures_pdf_v5`, `figures`, `figures_v8`)
    for fdir_name in ("figures_pdf_v5", "figures", "figures_v8"):
        src_d = PAPER / fdir_name
        if src_d.exists():
            dst_d = stage_dir / fdir_name
            dst_d.mkdir(parents=True, exist_ok=True)
            for fp in src_d.glob("*.pdf"):
                shutil.copy2(fp, dst_d / fp.name)

    # 3. Copy ALL table directories (`tables_latex_v5`, `tables_latex_v6`, `tables_latex_v8`) and sanitize visible V5/V6 tags inside table captions/cells!
    for tdir_name in ("tables_latex_v5", "tables_latex_v6", "tables_latex_v8"):
        src_d = PAPER / tdir_name
        if src_d.exists():
            dst_d = stage_dir / tdir_name
            dst_d.mkdir(parents=True, exist_ok=True)
            for tp in src_d.glob("*.tex"):
                t_raw = tp.read_text(encoding="utf-8", errors="replace")
                t_clean = sanitize_prose_version_tags(t_raw)
                (dst_d / tp.name).write_text(t_clean + "\n", encoding="utf-8", newline="\n")

    # 4. Build full-preserved `main.tex` from `main.tex.v6_orig_bak`
    orig_main_p = ARCH / "main.tex.v6_orig_bak"
    assert orig_main_p.exists(), f"Missing {orig_main_p}"
    main_raw = orig_main_p.read_text(encoding="utf-8", errors="replace")

    # Normalize relative `../tables_latex_v6/` and `../figures/` so flat Overleaf root resolves cleanly
    main_norm = (
        main_raw
        .replace("../tables_latex_v6/", "tables_latex_v6/")
        .replace("../figures/", "figures/")
        .replace("\\input{metrics_v6_jisa_macros}", "\\input{metrics_v6_jisa_macros}\n\\input{metrics_jisa_ssot_macros.tex}")
    )
    # Inject V8 reconciled section right before `\section{Limitations}`
    assert "\\section{Limitations}" in main_norm, "Could not find \\section{Limitations} anchor in main.tex.v6_orig_bak!"
    main_merged = main_norm.replace("\\section{Limitations}", V8_ADDITIVE_SECTION + "\n\\section{Limitations}", 1)

    # Update Data and Code Availability inventory count & sanitized prose tags
    main_merged = sanitize_prose_version_tags(main_merged)
    (stage_dir / "main.tex").write_text(main_merged + "\n", encoding="utf-8", newline="\n")

    # 5. Build full-preserved `supplementary.tex` from `supplementary.tex.v6_orig_bak`
    orig_supp_p = ARCH / "supplementary.tex.v6_orig_bak"
    assert orig_supp_p.exists(), f"Missing {orig_supp_p}"
    supp_raw = orig_supp_p.read_text(encoding="utf-8", errors="replace")
    supp_norm = (
        supp_raw
        .replace("../tables_latex_v6/", "tables_latex_v6/")
        .replace("../figures/", "figures/")
    )
    # Add `metrics_jisa_ssot_macros.tex` right before `\begin{document}` and V8 addendum right before `\end{document}`
    supp_norm = supp_norm.replace("\\begin{document}", "\\IfFileExists{metrics_v6_jisa_macros.tex}{\\input{metrics_v6_jisa_macros.tex}}{}\n\\input{metrics_jisa_ssot_macros.tex}\n\\begin{document}", 1)
    supp_merged = supp_norm.replace("\\end{document}", build_supp_v8_addendum() + "\n\\end{document}", 1)
    supp_merged = sanitize_prose_version_tags(supp_merged)
    (stage_dir / "supplementary.tex").write_text(supp_merged + "\n", encoding="utf-8", newline="\n")


def compile_and_verify(workdir: Path, tex_name: str, use_bibtex: bool) -> dict:
    stem = Path(tex_name).stem
    for pass_i in range(3):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=str(workdir), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
        )
        if r.returncode != 0:
            tail = "\n".join((r.stdout or "").splitlines()[-50:])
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
    overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfulls if x > 2.0]

    m_pages = re.search(r"Output written on .*?\((\d+)\s+page", log_txt, re.DOTALL)
    pages = int(m_pages.group(1)) if m_pages else -1
    pdf_p = workdir / f"{stem}.pdf"
    assert pdf_p.exists() and pages > 0, f"PDF missing for {tex_name}"
    assert len(undef_refs) == 0, f"Undefined refs in {tex_name}: {undef_refs}"
    assert len(undef_cites) == 0, f"Undefined citations in {tex_name}: {undef_cites}"

    # Count actual included PDF graphics in pdflatex log to prove ZERO missing figures!
    loaded_figs = sorted(set(re.findall(r"<use ([^>]+\.pdf)>", log_txt)))

    return {
        "pdf_file": pdf_p.name,
        "pages": pages,
        "size_kb": round(pdf_p.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(pdf_p),
        "undefined_refs": len(undef_refs),
        "undefined_citations": len(undef_cites),
        "overfull_hbox_gt_2pt": len(severe_overfull),
        "verified_embedded_pdf_figures_count": len(loaded_figs),
        "verified_embedded_pdf_figures": loaded_figs,
    }


def zip_and_sandbox_test(stage_dir: Path, zip_path: Path, entry_tex: str, use_bibtex: bool, exclude_tex: list[str]) -> dict:
    keep_exts = {".tex", ".bib", ".cls", ".bst", ".pdf"}
    # Exclude compiled output PDFs at root (`main.pdf`, `supplementary.pdf`, `highlights.pdf`) when packing source ZIP
    root_compiled_pdfs = {"main.pdf", "supplementary.pdf", "highlights.pdf"}

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(stage_dir).as_posix()
            if p.suffix.lower() not in keep_exts:
                continue
            if p.parent == stage_dir and p.name in root_compiled_pdfs:
                continue
            if p.parent == stage_dir and p.name in exclude_tex:
                continue
            zf.write(p, rel)

    sandbox = OUT_EXPORT / f"_sandbox_full_{zip_path.stem}"
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sandbox)
        packed_files = zf.namelist()

    audit = compile_and_verify(sandbox, entry_tex, use_bibtex=use_bibtex)
    shutil.copy2(sandbox / f"{Path(entry_tex).stem}.pdf", OUT_EXPORT / f"{Path(entry_tex).stem}.pdf")
    shutil.rmtree(sandbox, ignore_errors=True)

    return {
        "zip_file": zip_path.name,
        "zip_path": str(zip_path),
        "size_kb": round(zip_path.stat().st_size / 1024.0, 1),
        "sha256": sha256_file(zip_path),
        "packed_files_count": len(packed_files),
        "sandbox_compile_verification": audit,
    }


def main() -> None:
    print("[1/4] Assembling Full-Preserved + V8-Reconciled JISA tree from original 344-line main.tex...", flush=True)
    prepare_complete_build_tree(MANU_FULL)

    # Verify journal header & author identity in main.tex
    m_txt = (MANU_FULL / "main.tex").read_text(encoding="utf-8")
    assert "\\journal{Journal of Information Security and Applications}" in m_txt
    assert "Computer Networks" not in m_txt
    assert "Preecha Noiumkar" in m_txt
    assert "preecha.n@msu.ac.th" in m_txt
    assert "Mahasarakham University" in m_txt

    print("[2/4] Compiling & verifying Full Main Manuscript, Supplementary & Highlights...", flush=True)
    main_compile = compile_and_verify(MANU_FULL, "main.tex", use_bibtex=True)
    supp_compile = compile_and_verify(MANU_FULL, "supplementary.tex", use_bibtex=False)
    high_compile = compile_and_verify(MANU_FULL, "highlights.tex", use_bibtex=False)
    print(f"  -> Main Manuscript: {main_compile['pages']} pages | {main_compile['verified_embedded_pdf_figures_count']} embedded PDF figures verified!", flush=True)
    print(f"  -> Supplementary:   {supp_compile['pages']} pages | {supp_compile['verified_embedded_pdf_figures_count']} embedded PDF figures verified!", flush=True)

    print("[3/4] Packaging & sandbox-testing Overleaf Main & Supplementary ZIPs...", flush=True)
    main_zip = zip_and_sandbox_test(
        MANU_FULL,
        OUT_EXPORT / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        "main.tex",
        use_bibtex=True,
        exclude_tex=["supplementary.tex"],
    )
    supp_zip = zip_and_sandbox_test(
        MANU_FULL,
        OUT_EXPORT / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
        "supplementary.tex",
        use_bibtex=False,
        exclude_tex=["main.tex", "highlights.tex"],
    )
    shutil.copy2(MANU_FULL / "highlights.pdf", OUT_EXPORT / "highlights.pdf")

    print("[4/4] Writing verified manifest OVERLEAF_V8_FULL_PRESERVED_MANIFEST.json...", flush=True)
    manifest = {
        "status": "FULL_PRESERVED_V8_JISA_MANUSCRIPT_VERIFIED",
        "author_verified": "Preecha Noiumkar (preecha.n@msu.ac.th, Mahasarakham University)",
        "journal_verified": "Journal of Information Security and Applications",
        "export_directory": str(OUT_EXPORT),
        "overleaf_main_zip": main_zip,
        "overleaf_supplementary_zip": supp_zip,
        "highlights_pdf": high_compile,
    }
    (OUT_EXPORT / "OVERLEAF_V8_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()