import hashlib, json, pathlib, re, subprocess, zipfile
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANU = ROOT / "05_results_and_paper" / "manuscript"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"

def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

# 1. Patch v6_step4b_write_compile_and_audit.py -> standard Elsevier [preprint,12pt] (~18-19 pages) + 0.00 pt Overfull
s4b = ROOT / "tools" / "v6_step4b_write_compile_and_audit.py"
txt = s4b.read_text("utf-8")
txt = txt.replace(r"\documentclass[preprint,11pt]{elsarticle}", r"\documentclass[preprint,12pt]{elsarticle}")
txt = txt.replace(r"\usepackage[margin=0.92in]{geometry}", r"\usepackage[margin=1.0in]{geometry}")
txt = txt.replace(r"\setlist[itemize]{nosep,leftmargin=1.4em}", r"\setlist[itemize]{itemsep=2pt,topsep=3pt,leftmargin=1.5em}")
txt = txt.replace(r"\setlist[enumerate]{nosep,leftmargin=1.6em}", r"\setlist[enumerate]{itemsep=2pt,topsep=3pt,leftmargin=1.7em}")
txt = txt.replace(
    r"(\texttt{--cpus=1.0 --memory=256m})",
    r"(\texttt{--cpus=1.0} \texttt{--memory=256m})"
)
txt = txt.replace(
    r"\texttt{\textbackslash uXXXX}/\texttt{\textbackslash xXX}",
    r"\texttt{\textbackslash uXXXX}/\allowbreak\texttt{\textbackslash xXX}"
)
txt = txt.replace(
    r"\texttt{owasp/modsecurity-crs:nginx-alpine}",
    r"\texttt{owasp/\allowbreak{}modsecurity-crs:\allowbreak{}nginx-alpine}"
)
txt = txt.replace(
    r"\texttt{sqlglot\_ast\_token\_sequence}",
    r"\texttt{sqlglot\_\allowbreak{}ast\_\allowbreak{}token\_\allowbreak{}sequence}"
)
txt = txt.replace(
    r"\texttt{Intel(R) Core(TM) i5-\allowbreak{}13420H}",
    r"{\small\texttt{\SSOTCpuModel{}}}"
)
txt = txt.replace(
    r"on an \texttt{\SSOTCpuModel{}}",
    r"on an {\small\texttt{\SSOTCpuModel{}}}"
)
s4b.write_text(txt, encoding="utf-8")

# 2. Patch cover_letter.tex for 0.00 pt Overfull (\sloppy + allowbreak on long tokens)
cov_p = MANU / "cover_letter.tex"
cov_txt = cov_p.read_text("utf-8")
cov_txt = cov_txt.replace(r"\begin{document}", "\\begin{document}\n\\sloppy\n\\setlength{\\emergencystretch}{4em}")
cov_txt = cov_txt.replace(r"\texttt{v6\_ssot\_master.json}", r"\texttt{v6\_\allowbreak{}ssot\_\allowbreak{}master.json}")
cov_p.write_text(cov_txt, encoding="utf-8")

# 3. Recompile all PDFs + Overleaf ZIP via step4b
subprocess.run(["python", str(s4b)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)

# 4. Also refresh master archival CASCADE-SQL_V5.zip cleanly
arch_zip = ROOT / "CASCADE-SQL_V5.zip"
with zipfile.ZipFile(arch_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for rel_dir in ["01_datasets/processed", "02_models_colab", "04_evaluation", "05_results_and_paper", "tools"]:
        base = ROOT / rel_dir
        if base.exists():
            for fp in sorted(base.rglob("*")):
                if fp.is_file() and "__pycache__" not in str(fp) and fp.suffix not in (".aux", ".bbl", ".blg", ".out"):
                    zf.write(fp, arcname=str(fp.relative_to(ROOT)))
    for root_f in ["README.md", "requirements.txt", "reproduce_v5_all.py", ".zenodo.json",
                   "Dockerfile", "Dockerfile.local", "Dockerfile.cloudrun",
                   "CASCADE-SQL_Manuscript_V5.pdf", "CASCADE-SQL_Supplementary_V5.pdf",
                   "CASCADE-SQL_Highlights_V5.pdf", "CASCADE-SQL_Response_to_Reviewers_V5.pdf",
                   "CASCADE-SQL_Cover_Letter_V5.pdf", "CASCADE-SQL_Overleaf_V5.zip"]:
        rfp = ROOT / root_f
        if rfp.exists():
            zf.write(rfp, arcname=root_f)

# 5. Final Zero-Overfull & Macro-Binding Audit across all 5 PDFs
audit_all = {}
for stem in ["main", "supplementary", "highlights", "response_to_reviewers_v5", "cover_letter"]:
    lg = (MANU / f"{stem}.log").read_text("utf-8", errors="ignore")
    mp = re.search(rf"Output written on {re.escape(stem)}\.pdf \((\d+) pages?", lg)
    pages = int(mp.group(1)) if mp else -1
    oh = [(float(m.group(1)), m.group(2)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\) in paragraph at lines (\d+--\d+)", lg)]
    ov = [float(x) for x in re.findall(r"Overfull \\vbox \(([0-9.]+)pt too high\)", lg)]
    undef = re.findall(r"LaTeX Warning: (?:Reference|Citation) .*? undefined", lg)
    audit_all[stem] = {
        "pages": pages,
        "overfull_hbox_count": len(oh),
        "max_overfull_hbox_pt": round(max((x[0] for x in oh), default=0.0), 2),
        "overfull_locations": oh,
        "overfull_vbox_count": len(ov),
        "undefined_count": len(undef),
    }

# Count SSOT macro invocations in main.tex
main_src = (MANU / "main.tex").read_text("utf-8")
ssot_calls = re.findall(r"\\SSOT[A-Za-z]+", main_src)
old_vfive_calls = re.findall(r"\\VFive[A-Za-z]+", main_src)

final_manifest = json.loads((LOGS / "v6_final_sha256_manifest.json").read_text("utf-8"))
final_manifest["manuscript_page_count"] = audit_all["main"]["pages"]
final_manifest["supplementary_page_count"] = audit_all["supplementary"]["pages"]
final_manifest["all_5_pdfs_layout_audit"] = audit_all
final_manifest["ssot_macro_invocations_in_main_tex"] = len(ssot_calls)
final_manifest["legacy_v5_macro_invocations_remaining"] = len(old_vfive_calls)
final_manifest["sha256_artifacts"]["CASCADE_SQL_Cover_Letter_V5_pdf"] = sha256_file(ROOT / "CASCADE-SQL_Cover_Letter_V5.pdf")
final_manifest["sha256_artifacts"]["reproduce_v5_all_py"] = sha256_file(ROOT / "reproduce_v5_all.py")
final_manifest["sha256_artifacts"]["CASCADE_SQL_V5_zip"] = sha256_file(arch_zip)

manifest_p = LOGS / "v6_final_sha256_manifest.json"
manifest_p.write_text(json.dumps(final_manifest, indent=2), encoding="utf-8")
print(json.dumps(final_manifest, indent=2))
print(f"\n[LOCKED FINAL MANIFEST SHA-256] {sha256_file(manifest_p)}")
