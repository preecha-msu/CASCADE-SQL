import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
V1_LOGS = ROOT.parent / "cascade-sql-q1" / "05_results_and_paper" / "raw_logs"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"

sys.path.insert(0, str(ROOT / "tools"))
from v2_step6_1_generate_all_8_figures import (
    COLORS,
    load_json,
    make_fig2_latency_quantiles_and_coldstart,
    make_fig3_pareto_and_finops,
    make_fig4_prefix_padding_bypass,
    make_fig6_live_http_concurrency,
    make_fig7_shap_and_dos_guard,
)


def find_exp6_json() -> dict:
    # Search in V2 logs first, then read-only fallback to V1 logs if needed
    for folder in (LOGS, V1_LOGS):
        if folder.exists():
            for p in sorted(folder.glob("*5fold*.json")) + sorted(folder.glob("*exp6*.json")):
                return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError("No 5-fold CV JSON log found in V2 or V1 raw_logs!")


def get_threshold_surface() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Use recorded exp6_threshold_surface.npz if present in V2 or V1 (strictly read-only on V1)
    for folder in (LOGS, V1_LOGS):
        npz_p = folder / "exp6_threshold_surface.npz"
        if npz_p.exists():
            surf = np.load(npz_p)
            return surf["tau_low_grid"], surf["tau_high_grid"], surf["f1_surface"]

    # Otherwise compute real 10x10 validation surface directly from CascadeSQLOnnxEngine on val.csv
    sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
    from cascade_onnx_engine import CascadeSQLOnnxEngine

    df_val = pd.read_csv(ROOT / "01_datasets" / "processed" / "val.csv", low_memory=False)
    eng = CascadeSQLOnnxEngine(0.05, 0.65, 0.50, window_mode="strided_multi_window")
    y = df_val["label"].to_numpy(dtype=np.int64)
    p1 = np.zeros(len(y), dtype=np.float32)
    p2 = np.zeros(len(y), dtype=np.float32)
    for i, r in enumerate(df_val.itertuples(index=False)):
        out = eng.inspect_single_query_timed(str(r.query), str(r.dialect))
        p1[i] = float(out["p1"])
        p2[i] = float(out["p2"] if out["p2"] is not None else out["p1"])

    tl_grid = np.linspace(0.01, 0.20, 10)
    th_grid = np.linspace(0.50, 0.90, 10)
    f1_mat = np.zeros((10, 10), dtype=np.float64)
    for i, tl in enumerate(tl_grid):
        for j, th in enumerate(th_grid):
            esc = (p1 > tl) & (p1 < th)
            pr = np.where(p1 >= th, 1, np.where(esc, (p2 >= 0.50).astype(int), 0))
            tp = int(np.sum((y == 1) & (pr == 1)))
            fp = int(np.sum((y == 0) & (pr == 1)))
            fn = int(np.sum((y == 1) & (pr == 0)))
            f1_mat[i, j] = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    return tl_grid, th_grid, f1_mat


def build_fig8_verified() -> Path:
    exp6 = find_exp6_json()
    folds = exp6["folds"]
    tl_g, th_g, f1_s = get_threshold_surface()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    f_ids = [f"Fold {r['fold']}" for r in folds]
    f1s = [r["f1_score"] for r in folds]
    recs = [r["recall"] for r in folds]
    aucs = [r["roc_auc"] for r in folds]

    x = np.arange(len(folds))
    w = 0.26
    ax1.bar(x - w, f1s, width=w, color=COLORS["blue"], label="F1-Score")
    ax1.bar(x, recs, width=w, color=COLORS["teal"], label="Recall")
    ax1.bar(x + w, aucs, width=w, color=COLORS["amber"], label="ROC-AUC")
    ax1.set_ylim(0.995, 1.0004)
    ax1.set_xticks(x)
    ax1.set_xticklabels(f_ids, fontsize=8.5)
    ax1.set_ylabel("Out-of-Fold Metric", fontsize=9)
    ax1.set_title("(a) 5-Fold Group-Isolated CV ($N=50,460$)", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.8, loc="lower right")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    im = ax2.imshow(
        f1_s, origin="lower", aspect="auto", cmap="YlGnBu",
        extent=[float(th_g[0]), float(th_g[-1]), float(tl_g[0]), float(tl_g[-1])]
    )
    ax2.scatter([0.65], [0.05], color=COLORS["red"], marker="*", s=140, label="Operating Point (0.05, 0.65)")
    ax2.set_xlabel("Upper Router Threshold $\\tau_{\\mathrm{high}}$", fontsize=9)
    ax2.set_ylabel("Lower Router Threshold $\\tau_{\\mathrm{low}}$", fontsize=9)
    ax2.set_title("(b) Router $(\\tau_{\\mathrm{low}}, \\tau_{\\mathrm{high}})$ F1 Surface", fontsize=9.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.6)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out = FIG_V2 / "fig8_v2_cv_and_threshold_heatmap.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    s2 = load_json("v2_step2_reconciled_baselines_ci.json")
    s4b = load_json("v2_step4b_seeds_calibration_failmode_errors.json")

    old_fig2 = FIG_V2 / "fig2_v2_calibration_and_adaptive_b1000.pdf"
    fig5_target = FIG_V2 / "fig5_v2_calibration_and_adaptive_b1000.pdf"
    if old_fig2.exists() and not fig5_target.exists():
        fig5_target.write_bytes(old_fig2.read_bytes())
    if old_fig2.exists():
        old_fig2.unlink()  # Remove old duplicate name so figures_pdf_v2 has cleanly numbered fig1..fig8!

    generated = [
        FIG_V2 / "fig1_v2_clean_architecture.pdf",
        make_fig2_latency_quantiles_and_coldstart(s2, s4b),
        make_fig3_pareto_and_finops(s2),
        make_fig4_prefix_padding_bypass(),
        fig5_target,
        make_fig6_live_http_concurrency(),
        make_fig7_shap_and_dos_guard(),
        build_fig8_verified(),
    ]

    for p in generated:
        assert p.exists() and p.stat().st_size > 2000, f"Missing/empty figure: {p}"

    print(json.dumps({
        "status": "ALL_8_V2_VECTOR_FIGURES_COMPLETE",
        "count": len(generated),
        "figures": {p.name: {"size_bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in generated},
    }, indent=2))


if __name__ == "__main__":
    main()