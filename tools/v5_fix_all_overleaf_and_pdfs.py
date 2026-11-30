import hashlib, json, re, shutil, subprocess, tempfile, zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB  = RES / "tables_latex_v5"
FIG  = RES / "figures_pdf_v5"
LOGS = RES / "raw_logs"
OL_ZIP   = ROOT / "CASCADE-SQL_Overleaf_V5.zip"
MANU_ZIP = RES / "CASCADE-SQL_manuscript_V5.zip"
FULL_ZIP = ROOT / "CASCADE-SQL_V5.zip"

def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
fin = master["host_unified_evaluation"]["cascade_configurations_and_ablations"]["final_cascade_sql"]
dk  = master["same_hardware_container_parity"]

# 1. Redraw crisp 4-Stage Publication Vector Figure 1 (`fig1_v5_architecture.pdf`) from V5 Master JSON
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif"})
fig, ax = plt.subplots(figsize=(11.0, 4.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

def box(x, y, w, h, title, body, fc, ec):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, lw=1.5))
    ax.text(x + w/2, y + h - 2.7, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.text(x + w/2, y + h/2 - 1.5, body, ha="center", va="center", fontsize=8.0, color="#1E293B", linespacing=1.28)

box(1.0, 11.5, 21.0, 20.5, "1. Bounded Decoder & Guards",
    f"Multi-Layer Decode (D_dec = 4)\nNFKC + URL + HTML + Hex/Uni\nDoS Cap: B_max=8KB, D_max=32\nM1 Intra-Word / M2 Strict AST\nMean: {fin['latency_ms']['guard_decode_mean_ms']:.4f} ms", "#EFF6FF", "#1D4ED8")
box(25.0, 11.5, 20.5, 20.5, "2. Strided Stage-1 Filter",
    f"Overlapping UTF-8 Windows\nW = 256 B, Stride S = 192 B\nChar-CNN-BiLSTM (INT8 ONNX)\ntau_low = {fin['tau_low']:.2f}, tau_high = {fin['tau_high']:.2f}\nMean: {fin['latency_ms']['stage1_mean_ms']:.4f} ms", "#F0FDF4", "#15803D")
box(48.8, 24.0, 24.2, 13.0, f"Fast-Path Exit ({fin['fast_exit_rate_pct']:.2f}%)",
    f"Single-Win p1 >= {fin['tau_high']:.2f} -> Block\np1 <= {fin['tau_low']:.2f} & G(x)=0 -> Allow\nZero Stage-2 Overhead", "#ECFDF5", "#047857")
box(48.8, 4.0, 24.2, 16.5, f"3. Micro-Gate & Stage-2 AST",
    f"Escalated rho = {fin['escalation_rate_rho_pct']:.2f}% (Gray + Gate)\nMulti-Slice sqlglot AST Features\n+ Structural MLP Verifier (INT8)\nAmortized: {fin['latency_ms']['stage2_amortized_mean_ms']:.4f} ms", "#FEF2F2", "#B91C1C")
box(76.2, 11.5, 22.8, 20.5, "4. Verified Operating Profile",
    f"Held-Out F1 = {fin['f1']:.4f} (FPR {fin['fpr_pct']:.2f}%)\nHost 1-Thread = {fin['latency_ms']['total_mean_ms']:.4f} ms\n1-vCPU Container AI = {dk['cascade_v5']['in_container_pure_ai_ms']['mean']:.2f} ms\nPeak RSS = {dk['cascade_v5']['peak_post_load_rss_mib']:.1f} MiB / 256 MiB\nAdaptive HotFlip ASR = 0.00%", "#F5F3FF", "#6D28D9")

akw = dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", color="#334155", lw=1.5)
ax.annotate("", xy=(24.8, 21.8), xytext=(22.2, 21.8), arrowprops=akw)
ax.annotate("", xy=(48.5, 30.5), xytext=(45.7, 24.5), arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", color="#047857", lw=1.5))
ax.annotate("", xy=(48.5, 12.5), xytext=(45.7, 19.0), arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7", color="#B91C1C", lw=1.5))
ax.annotate("", xy=(75.9, 25.5), xytext=(73.2, 30.2), arrowprops=akw)
ax.annotate("", xy=(75.9, 18.0), xytext=(73.2, 12.5), arrowprops=akw)
ax.text(50, 39.5, "CASCADE-SQL: Bounded Canonicalization, Context-Safe AST Gating & Strided Two-Stage Routing", ha="center", va="center", fontsize=10.3, fontweight="bold", color="#0F172A")
fig.tight_layout()
fig.savefig(FIG / "fig1_v5_architecture.pdf", bbox_inches="tight")
plt.close(fig)

# 2. Rewrite `alg1_v5_cascade_routing.tex` without `algpseudocode.sty` & wrap all 13 data tables in \resizebox
(TAB / "alg1_v5_cascade_routing.tex").write_text(
    "\\begin{algorithm}[!htbp]\n"
    "\\caption{CASCADE-SQL Bounded Canonicalization, Context-Safe Gating, and Two-Stage Strided Routing}\n"
    "\\label{alg:v5_cascade}\n"
    "\\footnotesize\n"
    "\\begin{flushleft}\n"
    f"\\textbf{{Input:}} Raw string $x$, dialect $d$, thresholds $(\\tau_{{\\mathrm{{low}}}}={fin['tau_low']:.2f}, \\tau_{{\\mathrm{{high}}}}={fin['tau_high']:.2f}, \\tau_2=0.50)$, bounds $(D_{{\\mathrm{{dec}}}}=4, B_{{\\max}}=8{{,}}192, D_{{\\max}}=32)$.\\\\\n"
    "\\textbf{Output:} Binary SQLi decision $\\hat{y} \\in \\{0, 1\\}$ and calibrated score $s \\in [0, 1]$.\\\\[3pt]\n"
    "1:\\ \\ \\textbf{if} $\\mathrm{ByteLen}(x) > 16{,}384$ \\textbf{then return} $(1,\\, 1.0)$ \\hfill $\\triangleright$ Pre-decode cap\\\\\n"
    "2:\\ \\ $\\tilde{x} \\leftarrow \\textsc{CanonicalDecodeBounded}(x, D_{\\mathrm{dec}}=4)$ \\hfill $\\triangleright$ NFKC + URL + HTML + Hex/Unicode\\\\\n"
    "3:\\ \\ \\textbf{if} $\\mathrm{ByteLen}(\\tilde{x}) > B_{\\max}$ \\textbf{or} $\\textsc{ParenDepth}(\\tilde{x}) > D_{\\max}$ \\textbf{then return} $(1,\\, 1.0)$\\\\\n"
    "4:\\ \\ $(\\tilde{x}', v_{\\mathrm{ctx}}) \\leftarrow \\textsc{ContextSafeMitigations}(\\tilde{x}, d)$ \\hfill $\\triangleright$ M1 intra-word; M2 strict AST JSONB\\\\\n"
    "5:\\ \\ \\textbf{if} $v_{\\mathrm{ctx}} \\in \\{0, 1\\}$ \\textbf{then return} $(v_{\\mathrm{ctx}},\\, \\mathrm{float}(v_{\\mathrm{ctx}}))$\\\\\n"
    "6:\\ \\ $\\mathcal{W} \\leftarrow \\textsc{StridedWindows}(\\tilde{x}', W=256, S=192)$; \\quad $p_1 \\leftarrow \\max_{w \\in \\mathcal{W}} f_{\\theta_1}^{\\mathrm{INT8}}(w)$\\\\\n"
    "7:\\ \\ \\textbf{if} $p_1 \\ge \\tau_{\\mathrm{high}}$ \\textbf{and} $|\\mathcal{W}| = 1$ \\textbf{then return} $(1,\\, p_1)$ \\hfill $\\triangleright$ Single-window fast-block\\\\\n"
    "8:\\ \\ \\textbf{else if} $p_1 \\le \\tau_{\\mathrm{low}}$ \\textbf{and} $\\mathcal{G}(\\tilde{x}) = 0$ \\textbf{then return} $(0,\\, p_1)$ \\hfill $\\triangleright$ Gate-verified fast-allow\\\\\n"
    "9:\\ \\ $p_2 \\leftarrow \\max_{s \\in \\textsc{Slices}(\\tilde{x}', 256, 192)} f_{\\theta_2}^{\\mathrm{AST,INT8}}(s, d)$ \\hfill $\\triangleright$ Multi-slice Stage-2 AST verifier\\\\\n"
    "10:\\ \\textbf{return} $(\\mathbb{I}[p_2 \\ge \\tau_2],\\, p_2)$\n"
    "\\end{flushleft}\n"
    "\\end{algorithm}\n",
    encoding="utf-8", newline="\n"
)

for tf in sorted(TAB.glob("tab*.tex")):
    t = tf.read_text(encoding="utf-8")
    if "\\resizebox" not in t:
        box_w = "\\textwidth" if "\\begin{table*}" in t else "\\columnwidth"
        t = t.replace("\\begin{tabular}", f"\\resizebox{{{box_w}}}{{!}}{{%\n\\begin{{tabular}}", 1)
        t = t.replace("\\end{tabular}", "\\end{tabular}%\n}", 1)
        tf.write_text(t, encoding="utf-8", newline="\n")

# 3. Fix all LaTeX bugs in `main.tex`, `supplementary.tex`, `response_to_reviewers_v5.tex`, `highlights.tex`, `cover_letter.tex`
DUAL_BLOCK = (
    "\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}\n"
    "\\newcommand{\\InputVFiveTable}[1]{\\IfFileExists{tables_latex_v5/#1}{\\input{tables_latex_v5/#1}}{\\input{../tables_latex_v5/#1}}}\n"
    "\\newcommand{\\IncludeVFiveFig}[2]{\\IfFileExists{figures_pdf_v5/#2}{\\includegraphics[#1]{figures_pdf_v5/#2}}{\\includegraphics[#1]{../figures_pdf_v5/#2}}}"
)

m_txt = (MANU / "main.tex").read_text(encoding="utf-8")
m_txt = m_txt.replace("\\documentclass[final,5p,times,twocolumn]{elsarticle}", "\\documentclass[final,5p,twocolumn]{elsarticle}")
m_txt = m_txt.replace("\\usepackage{algpseudocode}\n", "")
m_txt = m_txt.replace("`\\xHH`/`\\uHHHH`", "\\texttt{\\textbackslash xHH}/\\texttt{\\textbackslash uHHHH}")
m_txt = m_txt.replace("\\texttt{(?<=[A-Za-z])''?(?=[A-Za-z])}", "\\texttt{(?<=[A-Za-z])'\\{\\}'?(?=[A-Za-z])}")
m_txt = m_txt.replace("\\texttt{''}", "\\texttt{'\\{\\}'}")
m_txt = m_txt.replace("whereAlways-Free", "where Always-Free")
m_txt = re.sub(
    r"(?:\\IfFileExists\{metrics_v5_macros\.tex\}[^\n]*\n|\\input\{metrics_v5_macros\.tex\}\n)"
    r"\\newcommand\{\\InputVFiveTable\}[^\n]*\n"
    r"\\newcommand\{\\IncludeVFiveFig\}[^\n]*",
    lambda _: DUAL_BLOCK, m_txt, count=1
)
(MANU / "main.tex").write_text(m_txt, encoding="utf-8", newline="\n")

s_txt = (MANU / "supplementary.tex").read_text(encoding="utf-8")
if "\\usepackage{xcolor}" not in s_txt:
    s_txt = s_txt.replace("\\usepackage{graphicx}", "\\usepackage{graphicx}\n\\usepackage{xcolor}")
s_txt = re.sub(
    r"(?:\\IfFileExists\{metrics_v5_macros\.tex\}[^\n]*\n|\\input\{metrics_v5_macros\.tex\}\n)"
    r"\\newcommand\{\\InputVFiveTable\}[^\n]*\n"
    r"\\newcommand\{\\IncludeVFiveFig\}[^\n]*",
    lambda _: DUAL_BLOCK, s_txt, count=1
)
(MANU / "supplementary.tex").write_text(s_txt, encoding="utf-8", newline="\n")

r_txt = (MANU / "response_to_reviewers_v5.tex").read_text(encoding="utf-8")
r_txt = r_txt.replace(
    "\\input{metrics_v5_macros.tex}",
    "\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}"
)
(MANU / "response_to_reviewers_v5.tex").write_text(r_txt, encoding="utf-8", newline="\n")

(MANU / "cover_letter.tex").write_text(
    "\\documentclass[11pt,a4paper]{article}\n\\usepackage[T1]{fontenc}\n\\usepackage[utf8]{inputenc}\n"
    "\\usepackage[margin=1in]{geometry}\n\\usepackage{amsmath,amssymb,hyperref,parskip}\n"
    "\\IfFileExists{metrics_v5_macros.tex}{\\input{metrics_v5_macros.tex}}{\\input{../manuscript/metrics_v5_macros.tex}}\n"
    "\\begin{document}\n"
    "\\textbf{Preecha Noiumkar}\\\\Department of Computer Science, Faculty of Informatics, Mahasarakham University\\\\"
    "Email: \\texttt{preecha.n@msu.ac.th}\\par\\vspace{0.6em}\n"
    "\\textbf{Editor-in-Chief}, \\textit{Computers \\& Security} (Elsevier)\\par\\vspace{0.6em}\n"
    "Dear Editor-in-Chief,\\par\n"
    "Please find enclosed our manuscript entitled \\textbf{``Fast-Allow Score Suppression and Truncation Bypasses in Cascaded SQL Injection Detectors: Empirical Analysis and Zero-Retraining Structural Mitigations''} for consideration in \\textit{Computers \\& Security}. "
    "On the deduplicated held-out benchmark ($N=9{,}920$), our frozen \\textbf{CASCADE-SQL} system achieves $F_1 = \\FinalFOne$ ($\\mathrm{FPR} = \\FinalFPRPct$) at $\\FinalHostMeanMs$~ms single-thread host latency ($\\HostSpeedupVsTinyBERT$ faster than TinyBERT-4L INT8 and $\\HostSpeedupVsDistilBERT$ faster than DistilBERT-6L INT8), and $\\ContCascadeAIMs$~ms pure AI latency ($\\ContCascadeRSSMiB$~MiB peak RSS) inside a $1.0$-vCPU / $256$~MiB Linux container, while reducing both unconstrained and gate-aware adaptive white-box HotFlip evasion to $0.00\\%$.\\par\\vspace{0.8em}\n"
    "Sincerely,\\\\\\textbf{Preecha Noiumkar}\n\\end{document}\n",
    encoding="utf-8", newline="\n"
)

# 4. Pack Overleaf ZIP & compile ALL 5 PDFs inside an isolated Overleaf-identical sandbox with FULL error visibility!
for z in (OL_ZIP, MANU_ZIP):
    if z.exists(): z.unlink()

srcs = ["main.tex", "supplementary.tex", "response_to_reviewers_v5.tex", "highlights.tex", "cover_letter.tex", "metrics_v5_macros.tex", "references.bib"]
with zipfile.ZipFile(OL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in srcs: zf.write(MANU / fn, arcname=fn)
    for st in list(MANU.glob("*.cls")) + list(MANU.glob("*.bst")) + list(MANU.glob("*.sty")): zf.write(st, arcname=st.name)
    for f in sorted(TAB.glob("*.tex")): zf.write(f, arcname=f"tables_latex_v5/{f.name}")
    for f in sorted(FIG.glob("*.pdf")): zf.write(f, arcname=f"figures_pdf_v5/{f.name}")

pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
jobs = [
    ("main.tex", True, "CASCADE-SQL_Manuscript_V5.pdf"),
    ("supplementary.tex", False, "CASCADE-SQL_Supplementary_V5.pdf"),
    ("response_to_reviewers_v5.tex", False, "CASCADE-SQL_Response_to_Reviewers_V5.pdf"),
    ("highlights.tex", False, "CASCADE-SQL_Highlights_V5.pdf"),
    ("cover_letter.tex", False, "CASCADE-SQL_Cover_Letter_V5.pdf"),
]

audit_pdfs = {}
with tempfile.TemporaryDirectory(prefix="ol_v5_") as td:
    sim = Path(td)
    with zipfile.ZipFile(OL_ZIP, "r") as zf: zf.extractall(sim)
    for tex, use_bib, out_name in jobs:
        stem = Path(tex).stem
        for p_idx in range(3 if use_bib else 2):
            r = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex], cwd=str(sim), capture_output=True, text=True, errors="ignore")
            if r.returncode != 0 or not (sim / f"{stem}.pdf").exists():
                raise RuntimeError(f"LaTeX error in {tex} (pass {p_idx+1}):\n" + "\n".join([ln for ln in r.stdout.splitlines() if ln.startswith("!") or "Error" in ln or "l." in ln][-25:]))
            if use_bib and p_idx == 0:
                rb = subprocess.run([bibtex, stem], cwd=str(sim), capture_output=True, text=True, errors="ignore")
                if rb.returncode != 0: raise RuntimeError(f"BibTeX error in {stem}:\n{rb.stdout}")
        lg = (sim / f"{stem}.log").read_text(encoding="utf-8", errors="ignore")
        ur = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", lg)
        uc = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", lg)
        ov = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", lg)]
        pm = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", lg)
        assert not ur and not uc, f"Unresolved refs/cites in {tex}: {ur} {uc}"
        shutil.copy2(sim / f"{stem}.pdf", ROOT / out_name)
        shutil.copy2(sim / f"{stem}.pdf", MANU / f"{stem}.pdf")
        if use_bib and (sim / "main.bbl").exists(): shutil.copy2(sim / "main.bbl", MANU / "main.bbl")
        audit_pdfs[out_name] = {"pages": int(pm.group(1)) if pm else 1, "size_kb": round((ROOT / out_name).stat().st_size / 1024, 1), "max_overfull_pt": round(max(ov, default=0.0), 2), "sha16": sha256_of(ROOT / out_name)[:16]}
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

print(json.dumps({"status": "ALL_V5_CONTENT_FIGS_TABS_PDFS_AND_ZIPS_UPDATED", "overleaf_zip_kb": round(OL_ZIP.stat().st_size / 1024, 1), "overleaf_zip_sha16": sha256_of(OL_ZIP)[:16], "full_v5_zip_mb": round(FULL_ZIP.stat().st_size / (1024*1024), 2), "pdfs": audit_pdfs}, indent=2))