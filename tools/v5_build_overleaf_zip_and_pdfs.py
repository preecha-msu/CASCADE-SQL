import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("E:/TeachPree/Research_Academic_Services/cascade-sql-q1-v5")
RES = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB_V5 = RES / "tables_latex_v5"
FIG_V5 = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"

OVERLEAF_ZIP = ROOT / "CASCADE-SQL_Overleaf_V5.zip"
MANU_V5_ZIP = RES / "CASCADE-SQL_manuscript_V5.zip"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# 1. Ensure Overleaf dual-path macros in main.tex & supplementary.tex (works BOTH at Overleaf ZIP root and in 05_results_and_paper/manuscript/)
for tex_file in (MANU / "main.tex", MANU / "supplementary.tex"):
    assert tex_file.exists(), f"Missing {tex_file}"
    txt = tex_file.read_text(encoding="utf-8")
    txt = txt.replace("whereAlways-Free", "where Always-Free")

    # Replace macro block cleanly whether it was single-path or dual-path
    txt = re.sub(
        r"(\\IfFileExists\{metrics_v5_macros\.tex\}[^\n]*\n|\\input\{metrics_v5_macros\.tex\}\n)",
        r"\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}\n",
        txt,
    )
    txt = re.sub(
        r"\\newcommand\{\\InputVFiveTable\}\[1\]\{[^\n]+\}",
        r"\\newcommand{\\InputVFiveTable}[1]{\\IfFileExists{tables_latex_v5/#1}{\\input{tables_latex_v5/#1}}{\\input{../tables_latex_v5/#1}}}",
        txt,
    )
    txt = re.sub(
        r"\\newcommand\{\\IncludeVFiveFig\}\[2\]\{[^\n]+\}",
        r"\\newcommand{\\IncludeVFiveFig}[2]{\\IfFileExists{figures_pdf_v5/#2}{\\includegraphics[#1]{figures_pdf_v5/#2}}{\\includegraphics[#1]{../figures_pdf_v5/#2}}}",
        txt,
    )
    tex_file.write_text(txt, encoding="utf-8", newline="\n")

# 2. Ensure highlights.tex (<= 85 chars per bullet) and cover_letter.tex exist and match V5 macros
bullets_v5 = [
    "Strided 256-B windows mitigate SQLi prefix-padding truncation up to 4,096 B.",
    "Uncovers a 5.0% white-box HotFlip fast-allow bypass in cascaded SQLi models.",
    "Zero-retraining micro-gate cuts unconstrained and adaptive HotFlip ASR to 0%.",
    "Pre-registered AST gates hit 0% unseen benign FPR with 0% gate-bypass loss.",
    "Runs in 0.77 ms on host (1.11 ms in 1-vCPU container, 99.4 MiB peak RSS).",
]
for b in bullets_v5:
    assert len(b) <= 85, f"Highlight > 85 chars: {b}"

(MANU / "highlights.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n"
    "\\usepackage[T1]{fontenc}\n"
    "\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[margin=1in]{geometry}\n"
    "\\input{glyphtounicode}\n"
    "\\pdfgentounicode=1\n"
    "\\begin{document}\n"
    "\\section*{Highlights}\n"
    "\\begin{itemize}\n"
    + "\n".join("  \\item " + b.replace("%", "\\%") for b in bullets_v5)
    + "\n\\end{itemize}\n"
    "\\end{document}\n",
    encoding="utf-8",
    newline="\n",
)

if not (MANU / "cover_letter.tex").exists() or "metrics_v5_macros.tex" not in (MANU / "cover_letter.tex").read_text(encoding="utf-8", errors="ignore"):
    (MANU / "cover_letter.tex").write_text(
        "\\documentclass[11pt,a4paper]{article}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage{amsmath,amssymb,hyperref,parskip}\n"
        "\\input{glyphtounicode}\n"
        "\\pdfgentounicode=1\n"
        "\\input{metrics_v5_macros.tex}\n"
        "\\begin{document}\n"
        "\\noindent\\textbf{Preecha Noiumkar}\\\\\n"
        "Department of Computer Science, Faculty of Informatics, Mahasarakham University\\\\\n"
        "Email: \\texttt{preecha.n@msu.ac.th}\\par\\vspace{0.6em}\n"
        "\\noindent\\textbf{Editor-in-Chief}, \\textit{Computers \\& Security} (Elsevier)\\par\\vspace{0.6em}\n"
        "\\noindent Dear Editor-in-Chief,\\par\n"
        "Please find enclosed our manuscript entitled \\textbf{``Fast-Allow Score Suppression and Truncation Bypasses in Cascaded SQL Injection Detectors: Empirical Analysis and Zero-Retraining Structural Mitigations''} for consideration in \\textit{Computers \\& Security}. "
        "On the held-out benchmark ($N=9{,}920$), our frozen \\textbf{CASCADE-SQL} system achieves $F_1 = \\FinalFOne$ ($\\mathrm{FPR} = \\FinalFPRPct$) at $\\FinalHostMeanMs$~ms host mean latency ($\\ContCascadeAIMs$~ms pure AI latency and $\\ContCascadeRSSMiB$~MiB peak RSS inside a $1.0$-vCPU / $256$~MiB Linux container), while eliminating live-SQLite-verified white-box HotFlip fast-allow bypasses ($0.00\\%$ ASR under both unconstrained and gate-aware adaptive threat models).\\par\\vspace{0.8em}\n"
        "\\noindent Sincerely,\\\\\\textbf{Preecha Noiumkar}\n"
        "\\end{document}\n",
        encoding="utf-8",
        newline="\n",
    )

# 3. Build clean Overleaf ZIP first
if OVERLEAF_ZIP.exists():
    OVERLEAF_ZIP.unlink()

tex_sources = [
    "main.tex",
    "supplementary.tex",
    "response_to_reviewers_v5.tex",
    "highlights.tex",
    "cover_letter.tex",
    "metrics_v5_macros.tex",
    "references.bib",
]

with zipfile.ZipFile(OVERLEAF_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in tex_sources:
        fp = MANU / fn
        assert fp.exists(), f"Missing {fp}"
        zf.write(fp, arcname=fn)
    for st in sorted(MANU.glob("*.cls")) + sorted(MANU.glob("*.bst")) + sorted(MANU.glob("*.sty")):
        zf.write(st, arcname=st.name)
    for tf in sorted(TAB_V5.glob("*.tex")):
        zf.write(tf, arcname=f"tables_latex_v5/{tf.name}")
    for ff in sorted(FIG_V5.glob("*.pdf")):
        zf.write(ff, arcname=f"figures_pdf_v5/{ff.name}")

# 4. Extract `CASCADE-SQL_Overleaf_V5.zip` into an isolated folder (exact Overleaf root layout) & compile all 5 PDFs!
pdflatex = shutil.which("pdflatex")
bibtex = shutil.which("bibtex")
assert pdflatex and bibtex, "pdflatex or bibtex not found on PATH!"

targets = [
    ("main.tex", True, ROOT / "CASCADE-SQL_Manuscript_V5.pdf"),
    ("supplementary.tex", False, ROOT / "CASCADE-SQL_Supplementary_V5.pdf"),
    ("response_to_reviewers_v5.tex", False, ROOT / "CASCADE-SQL_Response_to_Reviewers_V5.pdf"),
    ("highlights.tex", False, ROOT / "CASCADE-SQL_Highlights_V5.pdf"),
    ("cover_letter.tex", False, ROOT / "CASCADE-SQL_Cover_Letter_V5.pdf"),
]

pdf_summary = {}
with tempfile.TemporaryDirectory(prefix="v5_overleaf_verify_") as tmpd:
    sim = Path(tmpd)
    with zipfile.ZipFile(OVERLEAF_ZIP, mode="r") as zchk:
        assert zchk.testzip() is None, "CRC error in CASCADE-SQL_Overleaf_V5.zip"
        zchk.extractall(sim)

    for tex_name, use_bib, out_pdf in targets:
        stem = Path(tex_name).stem
        print(f"[*] Compiling {tex_name} -> {out_pdf.name} ...", flush=True)

        for pass_idx in range(3 if use_bib else 2):
            proc = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", tex_name],
                cwd=str(sim),
                capture_output=True,
                text=True,
                errors="ignore",
                timeout=120,
            )
            if not (sim / f"{stem}.pdf").exists():
                log_tail = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")[-2000:] if (sim / f"{stem}.log").exists() else proc.stdout[-2000:]
                raise RuntimeError(f"Failed to produce PDF for {tex_name}:\n{log_tail}")
            if use_bib and pass_idx == 0:
                bproc = subprocess.run([bibtex, stem], cwd=str(sim), capture_output=True, text=True, errors="ignore", timeout=60)
                if bproc.returncode != 0:
                    raise RuntimeError(f"BibTeX failed on {stem}:\n{bproc.stdout}\n{bproc.stderr}")

        log_txt = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        undef_r = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", log_txt)
        undef_c = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", log_txt)
        overfulls = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
        pm = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", log_txt)
        pages = int(pm.group(1)) if pm else 1

        assert not undef_r, f"Undefined references in {tex_name}: {undef_r}"
        assert not undef_c, f"Undefined citations in {tex_name}: {undef_c}"

        shutil.copy2(sim / f"{stem}.pdf", out_pdf)
        shutil.copy2(sim / f"{stem}.pdf", MANU / f"{stem}.pdf")
        if use_bib and (sim / f"{stem}.bbl").exists():
            shutil.copy2(sim / f"{stem}.bbl", MANU / f"{stem}.bbl")

        pdf_summary[out_pdf.name] = {
            "exists_on_disk": out_pdf.exists(),
            "pages": pages,
            "size_kb": round(out_pdf.stat().st_size / 1024.0, 1),
            "max_overfull_pt": round(max(overfulls, default=0.0), 2),
            "sha256": sha256_of(out_pdf),
        }

    # Add compiled main.bbl into Overleaf ZIP (avoid duplicate name)
    if (sim / "main.bbl").exists():
        with zipfile.ZipFile(OVERLEAF_ZIP, mode="a", compression=zipfile.ZIP_DEFLATED) as zfa:
            if "main.bbl" not in zfa.namelist():
                zfa.write(sim / "main.bbl", arcname="main.bbl")

shutil.copy2(OVERLEAF_ZIP, MANU_V5_ZIP)

with zipfile.ZipFile(OVERLEAF_ZIP, mode="r") as zfinal:
    assert zfinal.testzip() is None
    ol_entries = zfinal.namelist()
    assert len(ol_entries) == len(set(ol_entries)), "Duplicate ZIP entries!"

out_report = {
    "status": "SUCCESS_OVERLEAF_ZIP_AND_5_PDFS_READY",
    "overleaf_zip": {
        "file": str(OVERLEAF_ZIP),
        "entries": len(ol_entries),
        "size_kb": round(OVERLEAF_ZIP.stat().st_size / 1024.0, 1),
        "sha256": sha256_of(OVERLEAF_ZIP),
    },
    "pdfs_created": pdf_summary,
}
(LOGS / "v5_overleaf_package_audit.json").write_text(json.dumps(out_report, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out_report, indent=2))