import hashlib, json, re
from pathlib import Path

V4 = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
V5 = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")

def parse_tex_structure(tex_path: Path) -> dict:
    txt = tex_path.read_text(encoding="utf-8")
    doc_cls = re.findall(r"\\documentclass[^\n]+", txt)
    author_blk = re.findall(r"\\author[\s\S]*?(?=\\begin\{abstract\})", txt)
    sec_splits = re.split(r"(\\(?:sub)*section\*?\{[^}]+\})", txt)
    sec_sizes = []
    for i in range(1, len(sec_splits), 2):
        hdr = sec_splits[i]
        body = sec_splits[i + 1] if i + 1 < len(sec_splits) else ""
        sec_sizes.append({"heading": hdr, "chars": len(body)})
    tabs = re.findall(r"\\(?:InputV[A-Za-z]+Table|input)\{([^}]+)\}", txt)
    figs = re.findall(r"\\(?:IncludeV[A-Za-z]+Fig\{[^}]+\}|includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", txt)
    eqs  = len(re.findall(r"\\begin\{(?:equation|align|gather)", txt))
    cites = sorted({k.strip() for m in re.findall(r"\\cite\{([^}]+)\}", txt) for k in m.split(",") if k.strip()})
    return {
        "documentclass": doc_cls[0] if doc_cls else "",
        "total_chars": len(txt),
        "total_lines": len(txt.splitlines()),
        "author_and_affiliation": author_blk[0].strip() if author_blk else "",
        "equations_count": eqs,
        "unique_citations_count": len(cites),
        "embedded_tables_and_inputs": tabs,
        "embedded_figures": figs,
        "section_char_breakdown": sec_sizes,
    }

v4_info = parse_tex_structure(V4 / "05_results_and_paper/manuscript/main.tex")
v5_info = parse_tex_structure(V5 / "05_results_and_paper/manuscript/main.tex")

v4_macros_path = V4 / "05_results_and_paper/manuscript/metrics_v4_macros.tex"
v4_macro_names = re.findall(r"\\newcommand\{\\([A-Za-z0-9]+)\}", v4_macros_path.read_text(encoding="utf-8")) if v4_macros_path.exists() else []

v4_pdf = V4 / "CASCADE-SQL_Manuscript_V4.pdf"
v5_pdf = V5 / "CASCADE-SQL_Manuscript_V5.pdf"

report = {
    "step": "STEP_1_FORENSIC_DIFF_V4_VS_V5",
    "v4_pdf_size_kb": round(v4_pdf.stat().st_size / 1024, 1) if v4_pdf.exists() else 0,
    "v5_pdf_size_kb": round(v5_pdf.stat().st_size / 1024, 1) if v5_pdf.exists() else 0,
    "char_deficit_in_v5": v4_info["total_chars"] - v5_info["total_chars"],
    "v4_macro_count": len(v4_macro_names),
    "v4_macro_sample": v4_macro_names[:25],
    "v4_manuscript_blueprint": v4_info,
    "v5_current_short_state": {
        "documentclass": v5_info["documentclass"],
        "total_chars": v5_info["total_chars"],
        "equations_count": v5_info["equations_count"],
        "unique_citations_count": v5_info["unique_citations_count"],
        "embedded_tables_count": len(v5_info["embedded_tables_and_inputs"]),
        "embedded_figures_count": len(v5_info["embedded_figures"]),
    },
    "v4_zip_untouched_sha16": hashlib.sha256((V4 / "CASCADE-SQL_V4.zip").read_bytes()).hexdigest()[:16],
}

out_p = V5 / "05_results_and_paper/raw_logs/v5_step1_full_restoration_blueprint.json"
out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(report, indent=2, ensure_ascii=False))