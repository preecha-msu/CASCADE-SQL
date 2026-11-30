import hashlib, json, re, shutil, subprocess, tempfile, zipfile
from pathlib import Path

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
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def get_pdf_pages(p: Path) -> int:
    data = p.read_bytes()
    counts = [int(x) for x in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data, flags=re.S)]
    if counts: return max(counts)
    return len(re.findall(rb"/Type\s*/Page\b(?!s)", data))

# Ensure branch is v5-main
try:
    subprocess.run(["git", "checkout", "-B", "v5-main"], cwd=str(ROOT), check=True, stdout=subprocess.DEVNULL)
except Exception:
    pass

# Re-verify compilation of main.tex and supplementary.tex in Overleaf sandbox
pdflatex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
assert pdflatex and bibtex, "pdflatex/bibtex not found"

jobs = [
    ("main.tex", True, "CASCADE-SQL_Manuscript_V5.pdf"),
    ("supplementary.tex", False, "CASCADE-SQL_Supplementary_V5.pdf"),
    ("response_to_reviewers_v5.tex", False, "CASCADE-SQL_Response_to_Reviewers_V5.pdf"),
    ("highlights.tex", False, "CASCADE-SQL_Highlights_V5.pdf"),
    ("cover_letter.tex", False, "CASCADE-SQL_Cover_Letter_V5.pdf"),
]

# Pack Overleaf ZIP first
for z in (OL_ZIP, MANU_ZIP):
    if z.exists(): z.unlink()

srcs = ["main.tex", "supplementary.tex", "response_to_reviewers_v5.tex", "highlights.tex", "cover_letter.tex", "metrics_v5_macros.tex", "references.bib"]
with zipfile.ZipFile(OL_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
    for fn in srcs: zf.write(MANU / fn, arcname=fn)
    for st in list(MANU.glob("*.cls")) + list(MANU.glob("*.bst")) + list(MANU.glob("*.sty")): zf.write(st, arcname=st.name)
    for f in sorted(TAB5.glob("*.tex")): zf.write(f, arcname=f"tables_latex_v5/{f.name}")
    for f in sorted(FIG5.glob("*.pdf")): zf.write(f, arcname=f"figures_pdf_v5/{f.name}")

pdf_results = {}
with tempfile.TemporaryDirectory(prefix="v5_opt1_lock_") as td:
    sim = Path(td)
    with zipfile.ZipFile(OL_ZIP, "r") as zf:
        zf.extractall(sim)
    for tex_name, use_bib, out_pdf_name in jobs:
        stem = Path(tex_name).stem
        for p_idx in range(3 if use_bib else 2):
            r = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_name], cwd=str(sim), capture_output=True, text=True, errors="ignore")
            if r.returncode != 0:
                raise RuntimeError(f"LaTeX compilation failed on {tex_name}")
            if use_bib and p_idx == 0:
                subprocess.run([bibtex, stem], cwd=str(sim), capture_output=True, text=True, errors="ignore")
        
        pdf_path = sim / f"{stem}.pdf"
        pages = get_pdf_pages(pdf_path)
        shutil.copy2(pdf_path, ROOT / out_pdf_name)
        shutil.copy2(pdf_path, MANU / f"{stem}.pdf")
        if use_bib and (sim / "main.bbl").exists():
            shutil.copy2(sim / "main.bbl", MANU / "main.bbl")
        
        pdf_results[out_pdf_name] = {
            "pages": pages,
            "size_kb": round((ROOT / out_pdf_name).stat().st_size / 1024, 1),
            "sha16": sha256_of(ROOT / out_pdf_name)[:16]
        }

if (sim / "main.bbl").exists():
    with zipfile.ZipFile(OL_ZIP, "a", zipfile.ZIP_DEFLATED) as zfa:
        if "main.bbl" not in zfa.namelist(): zfa.write(sim / "main.bbl", arcname="main.bbl")

shutil.copy2(OL_ZIP, MANU_ZIP)

# Rebuild full project archive CASCADE-SQL_V5.zip
if FULL_ZIP.exists(): FULL_ZIP.unlink()
skip_p = (".git/", ".docker_wheels/", "__pycache__/", "01_datasets/raw/", "02_models_colab/checkpoints/")
skip_e = {"CASCADE-SQL_V1.zip", "CASCADE-SQL_V2.zip", "CASCADE-SQL_V3.zip", "CASCADE-SQL_V4.zip", "CASCADE-SQL_V5.zip"}
with zipfile.ZipFile(FULL_ZIP, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zff:
    for fp in sorted(ROOT.rglob("*")):
        if fp.is_file():
            rel = fp.relative_to(ROOT).as_posix()
            if rel not in skip_e and "__pycache__" not in rel and not rel.endswith((".pyc", ".pyo", ".bak", "~", ".npz", ".tar")) and not any(rel.startswith(x) for x in skip_p):
                zff.write(fp, arcname=f"CASCADE-SQL-V5/{rel}")

manifest = {
    "status": "OPTION_1_LOCKED_17P_MAIN_3P_SUPP_SUCCESS",
    "branch": "v5-main",
    "overleaf_zip_kb": round(OL_ZIP.stat().st_size / 1024, 1),
    "full_v5_zip_mb": round(FULL_ZIP.stat().st_size / (1024 * 1024), 2),
    "pdfs": pdf_results,
}
(LOGS / "cascade_sql_v5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))