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
V2_ROOT = ROOT.parent / "cascade-sql-q1-v2"

RES = ROOT / "05_results_and_paper"
LOGS = RES / "raw_logs"
TAB_V2 = RES / "tables_latex_v2"
FIG_V2 = RES / "figures_pdf_v2"
TAB_V3 = RES / "tables_latex_v3"
FIG_V3 = RES / "figures_pdf_v3"
MANU = RES / "manuscript"

MACROS_V3 = MANU / "metrics_v3_macros.tex"
MAIN_TEX = MANU / "main.tex"
RESP_V3_TEX = MANU / "response_to_reviewers_v3.tex"

OUT_MANU_PDF = ROOT / "CASCADE-SQL_Manuscript_V3.pdf"
OUT_RESP_PDF = ROOT / "CASCADE-SQL_Response_to_Reviewers_V3.pdf"
MANU_V3_ZIP = RES / "CASCADE-SQL_manuscript_V3.zip"
FULL_V3_ZIP = ROOT / "CASCADE-SQL_V3.zip"
MANIFEST_V3 = LOGS / "cascade_sql_v3_manifest.json"
SHA256_V3 = LOGS / "sha256_manifest_v3.json"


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


def ensure_and_migrate_v3_sources() -> dict:
    assert ROOT.name == "cascade-sql-q1-v3", f"Refusing to run outside cascade-sql-q1-v3: {ROOT}"

    # Ensure V3 folders/files exist (if missing, seed locally within V3 from V2 copies)
    TAB_V3.mkdir(parents=True, exist_ok=True)
    FIG_V3.mkdir(parents=True, exist_ok=True)

    if not any(TAB_V3.glob("*.tex")) and TAB_V2.exists():
        for fp in sorted(TAB_V2.glob("*.tex")):
            shutil.copy2(fp, TAB_V3 / fp.name.replace("_v2_", "_v3_"))

    if not any(FIG_V3.glob("*.pdf")) and FIG_V2.exists():
        for fp in sorted(FIG_V2.glob("*.pdf")):
            shutil.copy2(fp, FIG_V3 / fp.name.replace("_v2_", "_v3_"))

    if not MACROS_V3.exists() and (MANU / "metrics_v2_macros.tex").exists():
        shutil.copy2(MANU / "metrics_v2_macros.tex", MACROS_V3)

    if not RESP_V3_TEX.exists() and (MANU / "response_to_reviewers_v2.tex").exists():
        shutil.copy2(MANU / "response_to_reviewers_v2.tex", RESP_V3_TEX)

    # Also ensure reproduce_v3_all.py exists if reproduce_v2_all.py is present in V3
    for cand_dir in (ROOT, ROOT / "tools"):
        r_v2 = cand_dir / "reproduce_v2_all.py"
        r_v3 = cand_dir / "reproduce_v3_all.py"
        if r_v2.exists() and not r_v3.exists():
            shutil.copy2(r_v2, r_v3)

    # 1. Upgrade metrics_v3_macros.tex (\VTwo* -> \VThree*)
    assert MACROS_V3.exists(), f"Missing {MACROS_V3}"
    m_txt = MACROS_V3.read_text(encoding="utf-8")
    m_txt = m_txt.replace("RAW V2 EXECUTION LOGS", "V3 WORKSPACE (SEEDED FROM VERIFIED V2 EXECUTION LOGS)")
    m_txt = m_txt.replace("\\VTwo", "\\VThree")
    MACROS_V3.write_text(m_txt, encoding="utf-8", newline="\n")

    # 2. Upgrade all tables in tables_latex_v3/*.tex (\VTwo* -> \VThree*, tab:v2_ -> tab:v3_)
    v3_tables = sorted(TAB_V3.glob("*.tex"))
    for tf in v3_tables:
        t_txt = tf.read_text(encoding="utf-8")
        t_txt = t_txt.replace("\\VTwo", "\\VThree").replace("tab:v2_", "tab:v3_")
        tf.write_text(t_txt, encoding="utf-8", newline="\n")

    # 3. Upgrade main.tex to point strictly to tables_latex_v3, figures_pdf_v3, metrics_v3_macros.tex
    assert MAIN_TEX.exists(), f"Missing {MAIN_TEX}"
    tex = MAIN_TEX.read_text(encoding="utf-8")
    tex = tex.replace("metrics_v2_macros.tex", "metrics_v3_macros.tex")
    tex = tex.replace("tables_latex_v2", "tables_latex_v3")
    tex = tex.replace("figures_pdf_v2", "figures_pdf_v3")
    tex = tex.replace("\\InputVTwoTable", "\\InputVThreeTable")
    tex = tex.replace("\\IncludeVTwoFig", "\\IncludeVThreeFig")
    tex = re.sub(
        r"(\\InputVThreeTable\{[^}]*?)_v2_([^}]*\})",
        r"\1_v3_\2",
        tex,
    )
    tex = re.sub(
        r"(\\IncludeVThreeFig\{[^}]+\}\{[^}]*?)_v2_([^}]*\})",
        r"\1_v3_\2",
        tex,
    )
    tex = tex.replace("\\VTwo", "\\VThree")
    tex = tex.replace("tab:v2_", "tab:v3_").replace("fig:v2_", "fig:v3_")
    tex = tex.replace("V2 Pareto evaluation campaign", "V3 Pareto evaluation campaign")
    tex = tex.replace(
        r"reproduce\_\allowbreak{}v2\_\allowbreak{}all.py",
        r"reproduce\_\allowbreak{}v3\_\allowbreak{}all.py",
    ).replace("reproduce_v2_all.py", "reproduce_v3_all.py")
    tex = tex.replace(r"branch \texttt{v2-main}", r"branch \texttt{v3-main}")
    tex = tex.replace(r"tag \texttt{v2.0.0}", r"tag \texttt{v3.0.0}")
    MAIN_TEX.write_text(tex, encoding="utf-8", newline="\n")

    # 4. Upgrade response_to_reviewers_v3.tex if present
    if RESP_V3_TEX.exists():
        r_txt = RESP_V3_TEX.read_text(encoding="utf-8")
        r_txt = r_txt.replace("metrics_v2_macros.tex", "metrics_v3_macros.tex")
        r_txt = r_txt.replace("tables_latex_v2", "tables_latex_v3")
        r_txt = r_txt.replace("figures_pdf_v2", "figures_pdf_v3")
        r_txt = r_txt.replace("\\VTwo", "\\VThree")
        r_txt = r_txt.replace("tab:v2_", "tab:v3_").replace("fig:v2_", "fig:v3_")
        r_txt = r_txt.replace("CASCADE-SQL_Manuscript_V2.pdf", "CASCADE-SQL_Manuscript_V3.pdf")
        r_txt = r_txt.replace("v2-main", "v3-main").replace("v2.0.0", "v3.0.0")
        RESP_V3_TEX.write_text(r_txt, encoding="utf-8", newline="\n")

    # Strict sanity checks on migrated main.tex
    forbidden_v2_tokens = (
        "metrics_v2_macros",
        "tables_latex_v2",
        "figures_pdf_v2",
        "\\InputVTwoTable",
        "\\IncludeVTwoFig",
        "\\VTwo",
        "tab:v2_",
        "fig:v2_",
    )
    leftovers = [tok for tok in forbidden_v2_tokens if tok in tex]
    assert not leftovers, f"Leftover V2 tokens found in main.tex: {leftovers}"

    inc_tabs = re.findall(r"\\InputVThreeTable\{([^}]+)\}", tex)
    inc_figs = re.findall(r"\\IncludeVThreeFig\{[^}]+\}\{([^}]+)\}", tex)
    for t_name in inc_tabs:
        assert (TAB_V3 / t_name).exists(), f"Missing V3 table referenced by main.tex: {TAB_V3 / t_name}"
    for f_name in inc_figs:
        assert (FIG_V3 / f_name).exists(), f"Missing V3 figure referenced by main.tex: {FIG_V3 / f_name}"

    return {
        "v3_tables_on_disk": len(v3_tables),
        "v3_figures_on_disk": len(list(FIG_V3.glob("*.pdf"))),
        "embedded_v3_tables_in_main": len(set(inc_tabs)),
        "embedded_v3_figures_in_main": len(set(inc_figs)),
    }


def run_latex_pass(cmd: list[str], cwd: Path) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=120)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-35:])
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{tail}")


def compile_and_audit_v3_pdfs() -> dict:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    assert pdflatex is not None, "pdflatex not found on PATH!"

    # Clean old auxiliary artifacts before fresh V3 compile
    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl", "main.pdf", "response_to_reviewers_v3.pdf"):
        for f in MANU.glob(pat):
            f.unlink()

    run_latex_pass([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)
    if bibtex:
        run_latex_pass([bibtex, "main"], MANU)
        run_latex_pass([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)
    run_latex_pass([pdflatex, "-interaction=nonstopmode", "main.tex"], MANU)

    log_txt = (MANU / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef_refs = re.findall(r"LaTeX Warning: Reference `([^']+)' on page", log_txt)
    undef_cites = re.findall(r"LaTeX Warning: Citation `([^']+)' on page", log_txt)
    overfull_pts = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    severe_overfull = [x for x in overfull_pts if x > 3.0]
    pages_m = re.search(r"Output written on main\.pdf \((\d+) pages", log_txt)
    pages = int(pages_m.group(1)) if pages_m else 0

    assert len(undef_refs) == 0, f"Undefined LaTeX references in V3 main.tex: {undef_refs}"
    assert len(undef_cites) == 0, f"Undefined LaTeX citations in V3 main.tex: {undef_cites}"
    assert len(severe_overfull) == 0, f"Overfull hbox > 3pt detected in V3 main.tex: {severe_overfull}"

    try:
        shutil.copy2(MANU / "main.pdf", OUT_MANU_PDF)
    except PermissionError as exc:
        raise PermissionError(
            f"ไม่สามารถเขียนทับ {OUT_MANU_PDF.name} ได้ กรุณาปิดโปรแกรมอ่านไฟล์ PDF ที่เปิดค้างไว้แล้วรันใหม่ครับ"
        ) from exc

    compiled_files = [OUT_MANU_PDF.name]

    # Compile Response to Reviewers V3 if present
    if RESP_V3_TEX.exists():
        r_src = RESP_V3_TEX.read_text(encoding="utf-8")
        run_latex_pass([pdflatex, "-interaction=nonstopmode", RESP_V3_TEX.name], MANU)
        if bibtex and "\\bibliography{" in r_src:
            run_latex_pass([bibtex, RESP_V3_TEX.stem], MANU)
            run_latex_pass([pdflatex, "-interaction=nonstopmode", RESP_V3_TEX.name], MANU)
        run_latex_pass([pdflatex, "-interaction=nonstopmode", RESP_V3_TEX.name], MANU)
        resp_built = MANU / "response_to_reviewers_v3.pdf"
        if resp_built.exists():
            shutil.copy2(resp_built, OUT_RESP_PDF)
            compiled_files.append(OUT_RESP_PDF.name)

    # Clean auxiliary LaTeX files
    for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl"):
        for f in MANU.glob(pat):
            f.unlink()

    return {
        "compiled_pdfs": compiled_files,
        "manuscript_pdf": OUT_MANU_PDF.name,
        "pages": pages,
        "size_bytes": OUT_MANU_PDF.stat().st_size,
        "sha256": sha256_of(OUT_MANU_PDF),
        "undefined_references": len(undef_refs),
        "undefined_citations": len(undef_cites),
        "overfull_boxes_gt_3pt": len(severe_overfull),
        "max_overfull_pt": max(overfull_pts, default=0.0),
    }


def package_v3_archives(src_audit: dict, pdf_audit: dict) -> dict:
    for z in (MANU_V3_ZIP, FULL_V3_ZIP):
        if z.exists():
            z.unlink()

    stale_manu_names = {
        "metrics_v2_macros.tex",
        "response_to_reviewers_v2.tex",
        "response_to_reviewers_v2.pdf",
    }

    hashes = {}
    with zipfile.ZipFile(MANU_V3_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(MANU.glob("*")):
            if fp.is_file() and fp.suffix in (".tex", ".bib", ".pdf") and fp.name not in stale_manu_names:
                zf.write(fp, arcname=fp.name)
                hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(TAB_V3.glob("*.tex")):
            zf.write(fp, arcname=f"tables_latex_v3/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
        for fp in sorted(FIG_V3.glob("*.pdf")):
            zf.write(fp, arcname=f"figures_pdf_v3/{fp.name}")
            hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)

    manu_entries = verify_zip_read_only(MANU_V3_ZIP)
    hashes[OUT_MANU_PDF.name] = sha256_of(OUT_MANU_PDF)
    if OUT_RESP_PDF.exists():
        hashes[OUT_RESP_PDF.name] = sha256_of(OUT_RESP_PDF)

    v2_head = subprocess.check_output(["git", "-C", str(V2_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()

    manifest = {
        "version": "3.0.0",
        "release_tag": "CASCADE-SQL_V3",
        "git_branch": "v3-main",
        "branched_from_v2_commit": v2_head,
        "frozen_v1_commit": v1_head,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_migration": src_audit,
        "pdf_verification": pdf_audit,
        "manuscript_v3_zip": {
            "path": MANU_V3_ZIP.relative_to(ROOT).as_posix(),
            "entries": manu_entries,
            "size_bytes": MANU_V3_ZIP.stat().st_size,
            "sha256": sha256_of(MANU_V3_ZIP),
        },
        "artifacts_sha256": hashes,
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    MANIFEST_V3.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    SHA256_V3.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    skip_prefixes = (
        ".git/",
        "__pycache__/",
        "01_datasets/raw/",
        "02_models_colab/checkpoints/",
        "05_results_and_paper/tables_latex/",
        "05_results_and_paper/tables_latex_v2/",
        "05_results_and_paper/figures_pdf/",
        "05_results_and_paper/figures_pdf_v2/",
    )
    skip_exact = {
        "CASCADE-SQL_V1.zip",
        "CASCADE-SQL_V2.zip",
        "CASCADE-SQL_V3.zip",
        "CASCADE-SQL_Manuscript_V2.pdf",
        "CASCADE-SQL_Response_to_Reviewers_V2.pdf",
        "05_results_and_paper/CASCADE-SQL_manuscript.zip",
        "05_results_and_paper/CASCADE-SQL_manuscript_V2.zip",
        "05_results_and_paper/manuscript/metrics_v2_macros.tex",
        "05_results_and_paper/manuscript/response_to_reviewers_v2.tex",
        "05_results_and_paper/manuscript/response_to_reviewers_v2.pdf",
    }

    with zipfile.ZipFile(FULL_V3_ZIP, mode="w", compression=zipfile.ZIP_DEFLATED) as zf_all:
        for fp in sorted(ROOT.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(ROOT).as_posix()
            if rel in skip_exact or "__pycache__" in rel:
                continue
            if rel.endswith((".pyc", ".pyo", ".bak", ".npz", "~")) or any(rel.startswith(p) for p in skip_prefixes):
                continue
            zf_all.write(fp, arcname=f"CASCADE-SQL-V3/{rel}")

    full_entries = verify_zip_read_only(FULL_V3_ZIP)

    return {
        "manuscript_v3_zip_entries": manu_entries,
        "manuscript_v3_zip_sha256": sha256_of(MANU_V3_ZIP),
        "full_v3_zip_entries": full_entries,
        "full_v3_zip_size_bytes": FULL_V3_ZIP.stat().st_size,
        "full_v3_zip_sha256": sha256_of(FULL_V3_ZIP),
    }


def main() -> None:
    src_audit = ensure_and_migrate_v3_sources()
    pdf_audit = compile_and_audit_v3_pdfs()
    zip_audit = package_v3_archives(src_audit, pdf_audit)
    print(json.dumps({
        "status": "V3_MAIN_TEX_COMPILED_AND_PACKAGED",
        "v3_sources": src_audit,
        "pdf_audit": pdf_audit,
        "zip_audit": zip_audit,
    }, indent=2))


if __name__ == "__main__":
    main()