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
        bad = zf.testzip()
        assert bad is None, f"CRC failure in {zpath.name}: {bad}"
        with tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
        return len(names)


def run_audit_gates() -> dict:
    main_txt = (MANU / "main.tex").read_text(encoding="utf-8")
    bib_txt = (MANU / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)", bib_txt))

    cited = {k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", main_txt) for k in m.split(",")}
    missing = sorted(cited - bib_keys)
    assert not missing, f"Missing BibTeX keys: {missing}"

    banned_re = re.compile(
        r"(cryptographically audited|zero-estimation|100\\% real execution|production-ready|outperforms all)",
        flags=re.IGNORECASE,
    )
    check_list = [
        MANU / "main.tex",
        MANU / "highlights.tex",
        MANU / "cover_letter.tex",
        MANU / "response_to_reviewers_v2.tex",
    ] + sorted(TAB_V2.glob("*.tex"))
    for fp in check_list:
        hits = banned_re.findall(fp.read_text(encoding="utf-8"))
        assert not hits, f"Overclaim phrase {hits} found in {fp.name}"

    for old_val in ("0.636", "1.729", "81.13"):
        assert old_val not in main_txt, f"Legacy V1 number {old_val} found in main.tex"

    for t_name in re.findall(r"\\InputVTwoTable\{([^}]+)\}", main_txt):
        assert (TAB_V2 / t_name).exists(), f"Missing table {t_name}"
    for f_name in re.findall(r"\\IncludeVTwoFig\{[^}]+\}\{([^}]+)\}", main_txt):
        assert (FIG_V2 / f_name).exists(), f"Missing figure {f_name}"

    return {
        "citations_verified_in_main": len(cited),
        "bib_entries_total": len(bib_keys),
        "missing_citations": 0,
        "overclaim_buzzword_hits": 0,
        "legacy_number_conflicts": 0,
        "v2_tables_count": len(list(TAB_V2.glob("*.tex"))),
        "v2_figures_count": len(list(FIG_V2.glob("*.pdf"))),
    }


def optional_pdf_compile() -> list[str]:
    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    if not pdflatex:
        return []
    built = []
    try:
        subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=60, check=True)
        if bibtex:
            subprocess.run([bibtex, "main"], cwd=str(MANU), capture_output=True, timeout=30, check=True)
            subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=60, check=True)
        subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, timeout=60, check=True)
        if (MANU / "main.pdf").exists():
            shutil.copy2(MANU / "main.pdf", ROOT / "CASCADE-SQL_Manuscript_V2.pdf")
            built.append("CASCADE-SQL_Manuscript_V2.pdf")

        subprocess.run([pdflatex, "-interaction=nonstopmode", "response_to_reviewers_v2.tex"], cwd=str(MANU), capture_output=True, timeout=60, check=True)
        if (MANU / "response_to_reviewers_v2.pdf").exists():
            shutil.copy2(MANU / "response_to_reviewers_v2.pdf", ROOT / "CASCADE-SQL_Response_to_Reviewers_V2.pdf")
            built.append("CASCADE-SQL_Response_to_Reviewers_V2.pdf")
    except Exception:
        pass
    finally:
        for pat in ("*.aux", "*.bbl", "*.blg", "*.log", "*.out", "*.spl"):
            for aux in MANU.glob(pat):
                aux.unlink()
    return built


def main() -> None:
    gates = run_audit_gates()
    pdfs = optional_pdf_compile()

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

    for fp in sorted(LOGS.glob("v2_*.json")):
        hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)
    for fp in sorted((ROOT / "02_models_colab" / "exported_onnx").glob("*.onnx")):
        hashes[fp.relative_to(ROOT).as_posix()] = sha256_of(fp)

    manifest = {
        "version": "2.0.0",
        "release_tag": "CASCADE-SQL_V2",
        "git_branch": "v2-main",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sole_author": "Preecha Noiumkar (preecha.n@msu.ac.th)",
        "audit_gates": gates,
        "compiled_pdfs": pdfs,
        "manuscript_v2_zip": MANU_V2_ZIP.relative_to(ROOT).as_posix(),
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

    # Verify V1 workspace untouched 100%
    v1_head = subprocess.check_output(["git", "-C", str(V1_ROOT), "rev-parse", "HEAD"], text=True).strip()
    v1_zip = V1_ROOT / "CASCADE-SQL_V1.zip"
    v1_zip_sha = sha256_of(v1_zip) if v1_zip.exists() else "MISSING"
    assert v1_head == EXPECTED_V1_HEAD, f"V1 HEAD altered: {v1_head}"
    assert v1_zip_sha == EXPECTED_V1_ZIP_SHA256, f"V1 ZIP altered: {v1_zip_sha}"

    print(json.dumps({
        "status": "V2_COMPLETE_AND_VERIFIED",
        "audit_gates": gates,
        "compiled_pdfs": pdfs,
        "manuscript_v2_zip": {
            "path": MANU_V2_ZIP.relative_to(ROOT).as_posix(),
            "entries": manu_cnt,
            "size_bytes": MANU_V2_ZIP.stat().st_size,
            "sha256": sha256_of(MANU_V2_ZIP),
        },
        "full_v2_zip": {
            "path": FULL_V2_ZIP.name,
            "entries": full_cnt,
            "size_bytes": FULL_V2_ZIP.stat().st_size,
            "sha256": sha256_of(FULL_V2_ZIP),
        },
        "manifest_v2_sha256": sha256_of(MANIFEST_V2),
        "v1_zero_touch_verified": {
            "v1_git_head": v1_head,
            "v1_zip_sha256": v1_zip_sha,
            "untouched": True,
        },
    }, indent=2))


if __name__ == "__main__":
    main()