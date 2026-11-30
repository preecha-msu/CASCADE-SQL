import json, re
from pathlib import Path

V4 = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4")
V5 = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")

def inspect_manu(root: Path, ver: str) -> dict:
    m_tex = (root / "05_results_and_paper/manuscript/main.tex").read_text(encoding="utf-8", errors="ignore")
    bib   = (root / "05_results_and_paper/manuscript/references.bib").read_text(encoding="utf-8", errors="ignore")
    fig_d = root / f"05_results_and_paper/figures_pdf_{ver}"
    tab_d = root / f"05_results_and_paper/tables_latex_{ver}"
    return {
        "main_tex_chars": len(m_tex),
        "main_tex_lines": len(m_tex.splitlines()),
        "sections": re.findall(r"\\((?:sub)*section\*?)\{([^}]+)\}", m_tex),
        "bib_entries_count": len(re.findall(r"^@\w+\{", bib, flags=re.M)),
        "figures_files": sorted(p.name for p in fig_d.glob("*.pdf")) if fig_d.exists() else [],
        "tables_files": sorted(p.name for p in tab_d.glob("*.tex")) if tab_d.exists() else [],
    }

v4_tools = sorted(p.name for p in (V4 / "tools").glob("*.py"))
fig1_scripts = [
    p.name for p in (V4 / "tools").glob("*.py")
    if "fig1" in p.name.lower() or "architecture" in p.read_text(encoding="utf-8", errors="ignore").lower()
]

print(json.dumps({
    "v4_tools_scripts": v4_tools,
    "v4_fig1_candidate_scripts": fig1_scripts,
    "v4_original_inventory": inspect_manu(V4, "v4"),
    "v5_current_inventory": inspect_manu(V5, "v5"),
}, indent=2, ensure_ascii=False))