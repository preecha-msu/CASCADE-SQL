import json, re, shutil, subprocess, tempfile, zipfile
from pathlib import Path
ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB  = RES / "tables_latex_v5"
FIG  = RES / "figures_pdf_v5"
OL_ZIP = ROOT / "CASCADE-SQL_Overleaf_V5.zip"
for tf in (MANU / "main.tex", MANU / "supplementary.tex"):
    s = tf.read_text(encoding="utf-8").replace("whereAlways-Free", "where Always-Free")
    s = re.sub(r"(\\IfFileExists\{metrics_v5_macros\.tex\}[^\n]*\n|\\input\{metrics_v5_macros\.tex\}\n)",
               r"\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}\n", s)
    s = re.sub(r"\\newcommand\{\\InputVFiveTable\}\[1\]\{[^\n]+\}",
               r"\\newcommand{\\InputVFiveTable}[1]{\\IfFileExists{tables_latex_v5/#1}{\\input{tables_latex_v5/#1}}{\\input{../tables_latex_v5/#1}}}", s)
    s = re.sub(r"\\newcommand\{\\IncludeVFiveFig\}\[2\]\{[^\n]+\}",
               r"\\newcommand{\\IncludeVFiveFig}[2]{\\IfFileExists{figures_pdf_v5/#2}{\\includegraphics[#1]{figures_pdf_v5/#2}}{\\includegraphics[#1]{../figures_pdf_v5/#2}}}", s)
    tf.write_text(s, encoding="utf-8", newline="\n")
bullets = [
    "Strided 256-B windows mitigate SQLi prefix-padding truncation up to 4,096 B.",
    "Uncovers a 5.0% white-box HotFlip fast-allow bypass in cascaded SQLi models.",
    "Zero-retraining micro-gate cuts unconstrained and adaptive HotFlip ASR to 0%.",
    "Pre-registered AST gates hit 0% unseen benign FPR with 0% gate-bypass loss.",
    "Runs in 0.77 ms on host (1.11 ms in 1-vCPU container, 99.4 MiB peak RSS).",
]
(MANU / "highlights.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage[margin=1in]{geometry}\n\\begin{document}\n\\section*{Highlights}\n\\begin{itemize}\n"
    + "\n".join("  \\item " + b.replace("%", "\\%") for b in bullets) + "\n\\end{itemize}\n\\end{document}\n", encoding="utf-8", newline="\n")
(MANU / "cover_letter.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n\\usepackage[margin=1in]{geometry}\n\\usepackage{hyperref,parskip}\n\\input{metrics_v5_macros.tex}\n\\begin{document}\n"
    "\\textbf{Preecha Noiumkar} (Mahasarakham University, \\texttt{preecha.n@msu.ac.th})\\par\\vspace{0.6em}\n"
    "\\textbf{Editor-in-Chief}, \\textit{Computers \\& Security}\\par\\vspace{0.6em}\n"
    "Dear Editor-in-Chief,\\par Please find enclosed our manuscript on \\textbf{CASCADE-SQL} ($F_1=\\FinalFOne$, $\\mathrm{FPR}=\\FinalFPRPct$, $\\FinalHostMeanMs$~ms host / $\\ContCascadeAIMs$~ms 1-vCPU container latency, $\\ContCascadeRSSMiB$~MiB RSS, and $0.00\\%$ adaptive white-box HotFlip ASR).\\par\\vspace{0.8em}Sincerely,\\\\\\textbf{Preecha Noiumkar}\n\\end{document}\n",
    encoding="utf-8", newline="\n")
if OL_ZIP.exists(): OL_ZIP.unlink()
srcs = ["main.tex", "supplementary.tex", "response_to_reviewers_v5.tex", "highlights.tex", "cover_letter.tex", "metrics_v5_macros.tex", "references.bib"]
with zipfile.ZipFile(OL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in srcs: zf.write(MANU / fn, arcname=fn)
    for st in list(MANU.glob("*.cls")) + list(MANU.glob("*.bst")) + list(MANU.glob("*.sty")): zf.write(st, arcname=st.name)
    for f in sorted(TAB.glob("*.tex")): zf.write(f, arcname=f"tables_latex_v5/{f.name}")
    for f in sorted(FIG.glob("*.pdf")): zf.write(f, arcname=f"figures_pdf_v5/{f.name}")
pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
jobs = [("main.tex", True, "CASCADE-SQL_Manuscript_V5.pdf"), ("supplementary.tex", False, "CASCADE-SQL_Supplementary_V5.pdf"), ("response_to_reviewers_v5.tex", False, "CASCADE-SQL_Response_to_Reviewers_V5.pdf"), ("highlights.tex", False, "CASCADE-SQL_Highlights_V5.pdf"), ("cover_letter.tex", False, "CASCADE-SQL_Cover_Letter_V5.pdf")]
with tempfile.TemporaryDirectory() as td:
    sim = Path(td)
    with zipfile.ZipFile(OL_ZIP, "r") as zf: zf.extractall(sim)
    for tex, use_bib, out_name in jobs:
        stem = Path(tex).stem
        print(f"Compiling {tex} -> {out_name} ...", flush=True)
        for i in range(3 if use_bib else 2):
            subprocess.run([pdflatex, "-interaction=nonstopmode", tex], cwd=str(sim), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if use_bib and i == 0: subprocess.run([bibtex, stem], cwd=str(sim), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert (sim / f"{stem}.pdf").exists(), f"Failed compiling {tex}"
        shutil.copy2(sim / f"{stem}.pdf", ROOT / out_name)
    if (sim / "main.bbl").exists():
        with zipfile.ZipFile(OL_ZIP, "a", zipfile.ZIP_DEFLATED) as zfa:
            if "main.bbl" not in zfa.namelist(): zfa.write(sim / "main.bbl", arcname="main.bbl")
shutil.copy2(OL_ZIP, RES / "CASCADE-SQL_manuscript_V5.zip")
print("ALL_OVERLEAF_ZIP_AND_PDFS_DONE")
