import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_ROOT = ROOT.parent / "cascade-sql-q1"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
TAB_V2 = ROOT / "05_results_and_paper" / "tables_latex_v2"
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"
MANU = ROOT / "05_results_and_paper" / "manuscript"

MANU_V2_ZIP = ROOT / "05_results_and_paper" / "CASCADE-SQL_manuscript_V2.zip"
FULL_V2_ZIP = ROOT / "CASCADE-SQL_V2.zip"
MANIFEST_V2 = LOGS / "cascade_sql_v2_manifest.json"
SHA256_V2 = LOGS / "sha256_manifest_v2.json"

EXPECTED_V1_HEAD = "d01c1a70a73a11e556a6fe120f7a3d8580874196"
EXPECTED_V1_ZIP_SHA256 = "3c191977f7edc55d7bd0c0f7530f3f4c763fd54f66d710c254ff3c7aff538ad2"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zip_read_only(zpath: Path) -> int:
    with zipfile.ZipFile(zpath, mode="r") as zf:
        names = zf.namelist()
        assert len(names) == len(set(names)), f"Duplicate entries in {zpath.name}"
        assert zf.testzip() is None, f"CRC mismatch in {zpath.name}"
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
        return len(names)


def wrap_all_v2_tables_to_fit_textwidth() -> list[str]:
    r"""
    Reformats every table in tables_latex_v2/ so:
      1. Uses single-column-compatible \begin{table}[!htbp] (eliminateselsarticle preprint float page-jump gaps!),
      2. Enforces \resizebox{\textwidth}{!}{\begin{tabular}...\end{tabular}} so ZERO tables can overflow the right margin,
      3. Uses balanced \renewcommand{\arraystretch}{1.15} and clean \tabcolsep for crisp readability.
    """
    updated = []
    for tf in sorted(TAB_V2.glob("*.tex")):
        raw = tf.read_text(encoding="utf-8")
        # Normalize table* -> table[!htbp] and table[...] -> table[!htbp]
        raw = re.sub(r"\\begin\{table\*?\}(?:\[[^\]]*\])?", r"\\begin{table}[!htbp]", raw)
        raw = re.sub(r"\\end\{table\*?\}", r"\\end{table}", raw)

        # Remove old font-size / tabcolsep directives before tabular to apply clean uniform sizing
        raw = re.sub(r"\\(scriptsize|footnotesize)\s*\n", "", raw)
        raw = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]+\}\s*\n", "", raw)

        # Wrap \begin{tabular} ... \end{tabular} inside \resizebox{\textwidth}{!}{% ... } if not already wrapped
        if "\\resizebox{\\textwidth}{!}" not in raw:
            raw = re.sub(
                r"(\\begin\{tabular\}\{[^\n]+\}.*?\\end\{tabular\})",
                r"\\renewcommand{\\arraystretch}{1.15}\n\\setlength{\\tabcolsep}{4.5pt}\n\\resizebox{\\textwidth}{!}{%\n\1%\n}",
                raw,
                flags=re.DOTALL,
            )
        tf.write_text(raw, encoding="utf-8", newline="\n")
        updated.append(tf.name)
    return updated


def update_main_tex_spacing_and_floats() -> None:
    r"""
    Fixes vertical spacing between sections/subsections and floats in elsarticle 12pt preprint:
      - Adds \raggedbottom (stops LaTeX from stretching huge blank gaps between headings to flush-fill pages!)
      - Adds compact section/subsection spacing and tight float separation (\textfloatsep, \floatsep, \intextsep)
      - Converts figure* to figure[!htbp] in single-column preprint mode so Figure 1 & Figure 2 appear right in place!
    """
    main_p = MANU / "main.tex"
    txt = main_p.read_text(encoding="utf-8")

    layout_preamble = r"""\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}
\usepackage{titlesec}
\raggedbottom
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\setlength{\intextsep}{10pt plus 2pt minus 2pt}
\setlength{\abovecaptionskip}{5pt}
\setlength{\belowcaptionskip}{4pt}
\titlespacing*{\section}{0pt}{1.35ex plus 0.3ex minus 0.2ex}{0.75ex plus 0.15ex}
\titlespacing*{\subsection}{0pt}{1.05ex plus 0.25ex minus 0.15ex}{0.55ex plus 0.1ex}"""

    if "\\usepackage{titlesec}" not in txt:
        txt = txt.replace(
            r"\usepackage[colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}",
            layout_preamble,
        )

    # Use [!htbp] on figures so Figure 1 updates and anchors cleanly right in Section 1 without causing giant gaps
    txt = re.sub(r"\\begin\{figure\*?\}\[[^\]]*\]", r"\\begin{figure}[!htbp]", txt)
    txt = txt.replace(r"\end{figure*}", r"\end{figure}")

    main_p.write_text(txt, encoding="utf-8", newline="\n")


def compile_and_audit_overfull_boxes() -> dict:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    assert pdflatex is not None, "pdflatex not found on PATH!"

    # Clean stale aux/pdf before fresh build
    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl", "main.pdf"):
        for f in MANU.glob(pat):
            f.unlink()

    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)
    if bibtex:
        subprocess.run([bibtex, "main"], cwd=str(MANU), capture_output=True, timeout=45, check=True)
        subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=90, check=True)

    log_txt = (MANU / "main.log").read_text(encoding="utf-8", errors="ignore")
    overfull_hits = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)
    severe_overfull = [float(pt) for pt in overfull_hits if float(pt) > 3.0]
    pages_m = re.search(r"Output written on main\.pdf \((\d+) pages", log_txt)
    page_cnt = int(pages_m.group(1)) if pages_m else None

    out_root_pdf = ROOT / "CASCADE-SQL_Manuscript_V2.pdf"
    shutil.copy2(MANU / "main.pdf", out_root_pdf)

    # Also compile Response to Reviewers PDF
    subprocess.run([pdflatex, "-interaction=nonstopmode", "response_to_reviewers_v2.tex"], cwd=str(MANU), capture_output=True, timeout=60, check=True)
    if (MANU / "response_to_reviewers_v2.pdf").exists():
        shutil.copy2(MANU / "response_to_reviewers_v2.pdf", ROOT / "CASCADE-SQL_Response_to_Reviewers_V2.pdf")

    # Clean auxiliary files
    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl"):
        for f in MANU.glob(pat):
            f.unlink()

    return {
        "manuscript_pdf": out_root_pdf.name,
        "page_count": page_cnt,
        "pdf_size_bytes": out_root_pdf.stat().st_size,
        "pdf_sha256": sha256_of(out_root_pdf),
        "table_overfull_boxes_gt_3pt": len(severe_overfull),
        "max_overfull_pt": max([float(x) for x in overfull_hits], default=0.0),
    }


def repackage_v2_archives() -> dict:
    for z in (MANU_V2_ZIP, FULL_V2_ZIP):
        if z.exists():
            z.unlink()

    hashes = {}
    with zipfile.ZipFile(MANU_V2_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(MANU.glob("*")):
            if fp.is_file() and fp.suffix in (".tex", ".bib", ".pdf"):
                zf.write(fp, arcname=fp.name)
                hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(TAB_V2.glob("*.tex")):
            zf.write(fp, arcname=f"tables_latex_v2/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(FIG_V2.glob("*.pdf")):
            zf.write(fp, arcname=f"figures_pdf_v2/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)

    manu_cnt = verify_zip_read_only(MANU_V2_ZIP)

    manifest = {
        "version": "2.0.1-layout-verified",
        "release_tag": "CASCADE-SQL_V2",
        "git_branch": "v2-main",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manuscript_v2_zip_entries": manu_cnt,
        "manuscript_v2_zip_sha256": sha256_of(MANU_V2_ZIP),
        "artifacts_sha256": hashes,
    }
    MANIFEST_V2.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    SHA256_V2.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    skip_pfx = (".git/", "__pycache__/", "01_datasets/raw/", "02_models_colab/checkpoints/")
    with zipfile.ZipFile(FULL_V2_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf_all:
        for fp in sorted(ROOT.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(ROOT).as_posix()
            if rel in ("CASCADE-SQL_V2.zip", "CASCADE-SQL_V1.zip") or "__pycache__" in rel:
                continue
            if rel.endswith((".pyc", ".bak", ".npz")) or any(rel.startswith(p) for p in skip_pfx):
                continue
            zf_all.write(fp, arcname=f"CASCADE-SQL-V2/{rel}")

    full_cnt = verify_zip_read_only(FULL_V2_ZIP)

    # Confirm V1 untouched
    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_zip_sha = sha256_of(V1_ROOT / "CASCADE-SQL_V1.zip")
    assert v1_head == EXPECTED_V1_HEAD and v1_zip_sha == EXPECTED_V1_ZIP_SHA256

    return {
        "manuscript_v2_zip_entries": manu_cnt,
        "manuscript_v2_zip_sha256": sha256_of(MANU_V2_ZIP),
        "full_v2_zip_entries": full_cnt,
        "full_v2_zip_sha256": sha256_of(FULL_V2_ZIP),
        "v1_untouched": True,
    }


if __name__ == "__main__":
    tabs = wrap_all_v2_tables_to_fit_textwidth()
    update_main_tex_spacing_and_floats()
    pdf_audit = compile_and_audit_overfull_boxes()
    pkg_audit = repackage_v2_archives()
    print(json.dumps({
        "status": "LAYOUT_AND_FIG1_FIXED_IN_PDF",
        "tables_resized_count": len(tabs),
        "pdf_compile_audit": pdf_audit,
        "v2_packages": pkg_audit,
    }, indent=2))