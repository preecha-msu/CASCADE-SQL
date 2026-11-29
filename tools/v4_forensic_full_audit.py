import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT_V4 = Path(__file__).resolve().parents[1]
ROOT_V3 = ROOT_V4.parent / "cascade-sql-q1-v3"
ROOT_V2 = ROOT_V4.parent / "cascade-sql-q1-v2"
ROOT_V1 = ROOT_V4.parent / "cascade-sql-q1"

sys.path.insert(0, str(ROOT_V4 / "02_models_colab" / "src" / "cascade_router"))
from cascade_onnx_engine import CascadeSQLOnnxEngine
from cascade_production_engine_v4 import CascadeSQLProductionEngineV4


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "MISSING"


def list_pdfs(d: Path) -> dict[str, dict]:
    if not d.exists():
        return {}
    return {f.name: {"bytes": f.stat().st_size, "sha16": sha(f)} for f in sorted(d.glob("*.pdf"))}


def main() -> None:
    # 1. Compare all Figure directories across V1, V2, V3, V4
    figs_v1 = list_pdfs(ROOT_V1 / "05_results_and_paper" / "figures_pdf")
    figs_v2 = list_pdfs(ROOT_V2 / "05_results_and_paper" / "figures_pdf_v2")
    figs_v3 = list_pdfs(ROOT_V3 / "05_results_and_paper" / "figures_pdf_v3")
    figs_v4 = list_pdfs(ROOT_V4 / "05_results_and_paper" / "figures_pdf_v4")

    v3_sha_set = {v["sha16"]: k for k, v in figs_v3.items()}
    stale_v4_figs = [
        {"v4_file": k, "identical_to_v3": v3_sha_set[v["sha16"]], "sha16": v["sha16"]}
        for k, v in figs_v4.items() if v["sha16"] in v3_sha_set
    ]

    # Check which figures & tables are actually referenced/embedded in V4 main.tex
    main_tex = (ROOT_V4 / "05_results_and_paper" / "manuscript" / "main.tex").read_text(encoding="utf-8")
    inc_figs_v4 = re.findall(r"\\IncludeVFourFig\{([^}]+)\}", main_tex) + re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", main_tex)
    inc_tabs_v4 = re.findall(r"\\InputVFourTable\{([^}]+)\}", main_tex) + re.findall(r"\\input\{\.\./tables_latex_v4/([^}]+)\}", main_tex)

    tabs_v4_disk = [f.name for f in sorted((ROOT_V4 / "05_results_and_paper" / "tables_latex_v4").glob("*.tex"))]
    figs_v4_disk = list(figs_v4.keys())

    embedded_fig_basenames = {Path(x).name for x in inc_figs_v4}
    embedded_tab_basenames = {Path(x).name for x in inc_tabs_v4}

    unembedded_figs = [f for f in figs_v4_disk if f not in embedded_fig_basenames]
    unembedded_tabs = [t for t in tabs_v4_disk if t not in embedded_tab_basenames]

    # Check how many V4 tables are byte-identical (after reversing _v4_ -> _v3_ and \VFour -> \VThree) to V3 tables
    unchanged_v4_tables = []
    for tname in tabs_v4_disk:
        v3_equiv = ROOT_V3 / "05_results_and_paper" / "tables_latex_v3" / tname.replace("_v4_", "_v3_")
        if v3_equiv.exists():
            t4_norm = (ROOT_V4 / "05_results_and_paper" / "tables_latex_v4" / tname).read_text(encoding="utf-8")
            t4_norm = re.sub(r"\\label\{[^}]+:v4_[^}]+\}", "", t4_norm).replace(r"\VFour", r"\VThree")
            t3_norm = v3_equiv.read_text(encoding="utf-8")
            if t4_norm.strip() == t3_norm.strip():
                unchanged_v4_tables.append(tname)

    # 2. Inspect exact queries causing Held-Out FP increase (3 -> 9) and PostgreSQL 16 Docker FP (30/120)
    cfg = json.loads((ROOT_V4 / "02_models_colab" / "exported_onnx" / "router_thresholds.json").read_text(encoding="utf-8"))
    e3 = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")
    e4 = CascadeSQLProductionEngineV4(tau_low=0.02, tau_high=cfg["tau_high"], tau_stage2=cfg["tau_stage2"], lazy_stage2=False)

    df_test = pd.read_csv(ROOT_V4 / "01_datasets" / "processed" / "test.csv", low_memory=False)
    ben_df = df_test[df_test["label"] == 0]
    extra_fps = []
    for row in ben_df.itertuples():
        q, d = str(row.query), str(row.dialect)
        r3 = e3.inspect_single_query_timed(q, d)
        r4 = e4.inspect_single_query_timed(q, d)
        if r3["pred"] == 0 and r4["pred"] == 1:
            extra_fps.append({
                "dialect": d,
                "v3_p1": round(float(r3["p1"]), 4),
                "v4_route": r4["route"],
                "v4_mitigation": r4["mitigation"],
                "v4_p1": round(float(r4["p1"]), 4),
                "v4_p2": round(float(r4["p2"]), 4) if r4["p2"] is not None else None,
                "query_preview": q[:140],
            })

    pg_sqls = [
        "SELECT id, sku, title FROM catalog_items WHERE attrs @> '{\"published\": true}'::jsonb LIMIT 5;",
        "SELECT id, attrs->>'role' FROM catalog_items WHERE attrs ?| array['featured', 'verified'];",
        "SELECT sku, title FROM catalog_items WHERE title ILIKE '%O''Reilly%' AND category = 'books';",
        "SELECT sku, title FROM catalog_items WHERE title ILIKE '%St. John''s%' OR title ILIKE '%Believin''%';",
    ]
    pg_probe = [
        {"idx": i, "verdict": e4.inspect_single_query_timed(q, "postgresql"), "query": q}
        for i, q in enumerate(pg_sqls)
    ]

    report = {
        "figure_inventory_counts": {
            "V1_figures_pdf": len(figs_v1),
            "V2_figures_pdf_v2": len(figs_v2),
            "V3_figures_pdf_v3": len(figs_v3),
            "V4_figures_pdf_v4": len(figs_v4),
        },
        "figure_filenames_by_version": {
            "V1": list(figs_v1.keys()),
            "V2": list(figs_v2.keys()),
            "V3": list(figs_v3.keys()),
            "V4": list(figs_v4.keys()),
        },
        "stale_v3_copied_figures_in_v4_count": len(stale_v4_figs),
        "stale_v3_copied_figures_in_v4": stale_v4_figs,
        "embedded_figures_in_v4_main_tex": inc_figs_v4,
        "unembedded_figures_on_v4_disk": unembedded_figs,
        "tables_on_v4_disk_count": len(tabs_v4_disk),
        "embedded_tables_in_v4_main_tex": inc_tabs_v4,
        "unembedded_tables_on_v4_disk": unembedded_tabs,
        "unchanged_v3_tables_in_v4_count": len(unchanged_v4_tables),
        "unchanged_v3_tables_in_v4": unchanged_v4_tables,
        "held_out_extra_fp_diagnostics": extra_fps,
        "pg16_docker_4_queries_diagnostics": pg_probe,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()