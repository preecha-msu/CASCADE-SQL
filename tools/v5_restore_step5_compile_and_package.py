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

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
crs_sw = master["phase3_csic_ood_crosssource_noise"]["csic_and_ood_multi_model_evaluation"]["crs_anomaly_threshold_sweep_on_test_9920"]["operating_points"]
dec_ab = master["phase3_csic_ood_crosssource_noise"]["reverified_monotonic_decoder_ablation"]

# 1. Sync Supplementary Appendix & Cover Letter affiliation with exact MSU Research Center affiliation
crs_rows = "\n".join(
    f"OWASP CRS v4 ($\\theta = {p['anomaly_threshold']}$) & {p['recall_pct']:.2f}\\% & {p['fpr_pct']:.2f}\\% & {p['precision_pct']:.2f}\\% & {p['f1']:.4f} \\\\"
    for p in crs_sw
)
dec_rows = "\n".join(
    f"$D_{{\\mathrm{{dec}}}} = {k}$ & {dec_ab[f'D_dec_{k}']['depth_1_encoded_100']['recall_pct']:.1f}\\% & "
    f"{dec_ab[f'D_dec_{k}']['depth_2_encoded_100']['recall_pct']:.1f}\\% & "
    f"{dec_ab[f'D_dec_{k}']['depth_3_encoded_100']['recall_pct']:.1f}\\% & "
    f"{dec_ab[f'D_dec_{k}']['depth_4_encoded_100']['recall_pct']:.1f}\\% & "
    f"{dec_ab[f'D_dec_{k}']['overall_400_encoded_recall_pct']:.2f}\\% & {dec_ab[f'D_dec_{k}']['mean_total_ms']:.4f} \\\\"
    for k in range(5)
)

(MANU / "supplementary.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n"
    "\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[margin=2.0cm]{geometry}\n\\usepackage{amsmath,amssymb,booktabs,xurl,hyperref}\n"
    "\\input{glyphtounicode}\n\\pdfgentounicode=1\n"
    "\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}\n"
    "\\title{\\textbf{Supplementary Reproducibility Appendix}\\\\CASCADE-SQL: Complete CRS Threshold Sweep and Canonical Decoder Depth Audit}\n"
    "\\author{Preecha Noiumkar\\\\Research Center of Information Technology for the Future,\\\\Department of Information Technology, Faculty of Informatics, Mahasarakham University}\n"
    "\\date{}\n\\begin{document}\n\\sloppy\\setlength{\\emergencystretch}{4em}\n\\maketitle\n"
    "All 14 primary tables (Algorithm~1 and Tables~0--12) and all 10 vector figures (Figures~1--10) are embedded directly in the full-length main manuscript. "
    "This appendix provides the complete 13-point continuous OWASP CRS v4 anomaly-threshold sweep ($\\theta \\in [1,25]$) and the 5-level canonical decoder depth table ($D_{\\mathrm{dec}} \\in \\{0,\\dots,4\\}$).\n\n"
    "\\section*{S1. Complete 13-Point OWASP CRS v4 Anomaly Threshold Sweep ($N=9{,}920$)}\n"
    "\\begin{table}[!htbp]\\centering\\small\n"
    "\\begin{tabular}{lcccc}\\toprule\\textbf{Operating Point} & \\textbf{Recall (TPR)} & \\textbf{FPR} & \\textbf{Precision} & $\\boldsymbol{F_1}$ \\\\\\midrule\n"
    + crs_rows + "\n\\midrule\n"
    "\\textbf{CASCADE-SQL (Frozen Final)} & \\textbf{\\VFiveStridedRecallPct} & \\textbf{\\VFiveStridedFPRPct} & \\textbf{99.93\\%} & \\textbf{\\VFiveStridedFOne} \\\\\n"
    "\\bottomrule\\end{tabular}\\end{table}\n\n"
    "\\section*{S2. Monotonic Multi-Layer Canonical Decoder Depth Sweep ($N=400$)}\n"
    "\\begin{table}[!htbp]\\centering\\small\n"
    "\\begin{tabular}{lcccccc}\\toprule\\textbf{Depth} & \\textbf{1-Layer} & \\textbf{2-Layer} & \\textbf{3-Layer} & \\textbf{4-Layer} & \\textbf{Overall Recall} & \\textbf{Mean (ms)} \\\\\\midrule\n"
    + dec_rows + "\n\\bottomrule\\end{tabular}\\end{table}\n"
    "\\end{document}\n",
    encoding="utf-8", newline="\n"
)

cl_p = MANU / "cover_letter.tex"
if cl_p.exists():
    cl_p.write_text(
        cl_p.read_text(encoding="utf-8").replace(
            "Department of Computer Science, Faculty of Informatics, Mahasarakham University",
            "Research Center of Information Technology for the Future, Department of Information Technology, Faculty of Informatics, Mahasarakham University"
        ),
        encoding="utf-8", newline="\n"
    )

m_p = MANU / "main.tex"
m_p.write_text(
    m_p.read_text(encoding="utf-8").replace("\\setlength{\\emergencystretch}{3em}", "\\setlength{\\emergencystretch}{5em}"),
    encoding="utf-8", newline="\n"
)

# 2. Pack clean `CASCADE-SQL_Overleaf_V5.zip` (exact Overleaf root layout)
for z in (OL_ZIP, MANU_ZIP):
    if z.exists(): z.unlink()

srcs = ["main.tex", "supplementary.tex", "response_to_reviewers_v5.tex", "highlights.tex", "cover_letter.tex", "metrics_v5_macros.tex", "references.bib"]
with zipfile.ZipFile(OL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in srcs: zf.write(MANU / fn, arcname=fn)
    for st in list(MANU.glob("*.cls")) + list(MANU.glob("*.bst")) + list(MANU.glob("*.sty")): zf.write(st, arcname=st.name)
    for f in sorted(TAB5.glob("*.tex")): zf.write(f, arcname=f"tables_latex_v5/{f.name}")
    for f in sorted(FIG5.glob("*.pdf")): zf.write(f, arcname=f"figures_pdf_v5/{f.name}")

# 3. Extract `CASCADE-SQL_Overleaf_V5.zip` into isolated Overleaf sandbox & compile ALL 5 PDFs
pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
jobs = [
    ("main.tex", True, "CASCADE-SQL_Manuscript_V5.pdf"),
    ("supplementary.tex", False, "CASCADE-SQL_Supplementary_V5.pdf"),
    ("response_to_reviewers_v5.tex", False, "CASCADE-SQL_Response_to_Reviewers_V5.pdf"),
    ("highlights.tex", False, "CASCADE-SQL_Highlights_V5.pdf"),
    ("cover_letter.tex", False, "CASCADE-SQL_Cover_Letter_V5.pdf"),
]

pdf_results = {}
with tempfile.TemporaryDirectory(prefix="v5_ol_step5_") as td:
    sim = Path(td)
    with zipfile.ZipFile(OL_ZIP, "r") as zf:
        assert zf.testzip() is None
        zf.extractall(sim)
    for tex_name, use_bib, out_pdf_name in jobs:
        stem = Path(tex_name).stem
        for p_idx in range(3 if use_bib else 2):
            r = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name], cwd=str(sim), capture_output=True, text=True, errors="ignore")
            if r.returncode != 0 or not (sim / f"{stem}.pdf").exists():
                lg_e = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore") if (sim / f"{stem}.log").exists() else r.stdout
                m_err = re.search(r"(! .*?(?:\n.*){0,10})", lg_e)
                raise RuntimeError(f"LaTeX failed on {tex_name}:\n" + (m_err.group(1) if m_err else lg_e[-1500:]))
            if use_bib and p_idx == 0:
                rb = subprocess.run([bibtex, stem], cwd=str(sim), capture_output=True, text=True, errors="ignore")
                if rb.returncode != 0: raise RuntimeError(f"BibTeX failed:\n{rb.stdout}")
        lg = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        ur = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", lg)
        uc = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", lg)
        ov = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", lg)]
        pm = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", lg)
        pages = int(pm.group(1)) if pm else 1
        assert not ur and not uc, f"Unresolved refs/cites in {tex_name}: {ur} {uc}"
        shutil.copy2(sim / f"{stem}.pdf", ROOT / out_pdf_name)
        shutil.copy2(sim / f"{stem}.pdf", MANU / f"{stem}.pdf")
        if use_bib and (sim / "main.bbl").exists(): shutil.copy2(sim / "main.bbl", MANU / "main.bbl")
        pdf_results[out_pdf_name] = {
            "pages": pages,
            "size_kb": round((ROOT / out_pdf_name).stat().st_size / 1024, 1),
            "max_overfull_pt": round(max(overfulls := ov, default=0.0), 2),
            "tounicode": (b"/ToUnicode" in (ROOT / out_pdf_name).read_bytes()),
            "sha16": sha256_of(ROOT / out_pdf_name)[:16],
        }
    if (sim / "main.bbl").exists():
        with zipfile.ZipFile(OL_ZIP, "a", zipfile.ZIP_DEFLATED) as zfa:
            if "main.bbl" not in zfa.namelist(): zfa.write(sim / "main.bbl", arcname="main.bbl")

assert pdf_results["CASCADE-SQL_Manuscript_V5.pdf"]["pages"] >= 27, f"Expected >=27 pages, got {pdf_results['CASCADE-SQL_Manuscript_V5.pdf']['pages']}"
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

out = {
    "step": "STEP_5_FULL_27PLUS_PAGE_MANUSCRIPT_AND_OVERLEAF_ZIP_COMPLETE",
    "overleaf_zip_entries": len(zipfile.ZipFile(OL_ZIP).namelist()),
    "overleaf_zip_kb": round(OL_ZIP.stat().st_size / 1024, 1),
    "overleaf_zip_sha16": sha256_of(OL_ZIP)[:16],
    "full_v5_zip_mb": round(FULL_ZIP.stat().st_size / (1024*1024), 2),
    "pdfs": pdf_results,
    "v4_untouched_sha16": sha256_of(V4 / "CASCADE-SQL_V4.zip")[:16],
}
(LOGS / "v5_step5_final_restoration_audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out, indent=2))