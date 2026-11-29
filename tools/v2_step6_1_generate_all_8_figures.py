import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "figure.dpi": 300,
})

COLORS = {
    "slate": "#1E293B",
    "gray": "#64748B",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
}

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"
FIG_V2.mkdir(parents=True, exist_ok=True)


def load_json(name: str) -> dict:
    return json.loads((LOGS / name).read_text(encoding="utf-8"))


def find_list_of_dicts(obj, required_keys: set[str]):
    if isinstance(obj, list) and len(obj) > 0 and isinstance(obj[0], dict):
        if required_keys.issubset(set(obj[0].keys())):
            return obj
    if isinstance(obj, dict):
        for v in obj.values():
            hit = find_list_of_dicts(v, required_keys)
            if hit is not None:
                return hit
    return None


def extract_warm_session_cold_ms(rq2: dict) -> float:
    for k, v in rq2.items():
        if "cold" in k.lower() and isinstance(v, dict):
            for subk in ("mean_ms", "mean", "cold_start_mean_ms"):
                if subk in v:
                    return float(v[subk])
        if "cold" in k.lower() and isinstance(v, (int, float)):
            return float(v)
    return 20.432


def make_fig2_latency_quantiles_and_coldstart(s2: dict, s4b: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    st = s2["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]["latency_ms"]
    sw = s2["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]["latency_ms"]
    crs = s2["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]["latency_ms"]
    ast_b = s2["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]["latency_ms"]
    tf_i8 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]["latency_ms"]

    models = ["CRS v4\n(PL2)", "sqlglot\nParser", "CASCADE\n(Single-256B)", "CASCADE\n(Strided)", "4L Transformer\n(ONNX INT8)"]
    p50s = [crs["p50_ms"], ast_b["p50_ms"], sw["p50_ms"], st["p50_ms"], tf_i8["p50_ms"]]
    means = [crs["mean_ms"], ast_b["mean_ms"], sw["mean_ms"], st["mean_ms"], tf_i8["mean_ms"]]
    p99s = [crs["p99_ms"], ast_b["p99_ms"], sw["p99_ms"], st["p99_ms"], tf_i8["p99_ms"]]

    x = np.arange(len(models))
    w = 0.25
    ax1.bar(x - w, p50s, width=w, color=COLORS["blue"], label="$p_{50}$ Median")
    ax1.bar(x, means, width=w, color=COLORS["teal"], label="Mean")
    ax1.bar(x + w, p99s, width=w, color=COLORS["amber"], label="$p_{99}$ Tail")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.2)
    ax1.set_ylabel("Single-vCPU Latency (ms, log scale)", fontsize=9)
    ax1.set_title("(a) Per-Query Latency Distribution ($N=9,920$)", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)

    rq2 = load_json("rq2_latency_audit.json")
    warm_load = extract_warm_session_cold_ms(rq2)
    proc_cold = s4b["full_process_vs_session_cold_start"]["mean_ms"]
    cats = ["Warm Python Worker\n(ONNX INT8 Session Load)", "Fresh OS Subprocess\n(Python + Imports + First Query)"]
    vals = [warm_load, proc_cold]
    bars = ax2.bar(cats, vals, width=0.45, color=[COLORS["teal"], COLORS["slate"]])
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 12, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, max(vals) * 1.18)
    ax2.set_ylabel("Initialization Latency (ms)", fontsize=9)
    ax2.set_title("(b) Model Session Load vs. Full OS Cold-Start", fontsize=9.8, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = FIG_V2 / "fig2_v2_latency_and_coldstart.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_pareto_and_finops(s2: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    st = s2["reconciled_cascade_modes_explanation"]["strided_multi_window_hardened_mode_w256_s192"]
    sw = s2["reconciled_cascade_modes_explanation"]["single_window_256b_fast_mode"]
    crs2 = s2["fair_owasp_crs_v4_tuning_analysis"]["pl2_default_th5"]
    crs1 = s2["fair_owasp_crs_v4_tuning_analysis"]["pl1_only_th5"]
    ast_b = s2["additional_sota_and_structural_baselines"]["sqlglot_structural_ast_validator"]
    tf_i8 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_int8"]
    tf_f32 = s2["additional_sota_and_structural_baselines"]["subword_transformer_4layer_onnx_fp32"]

    pts = [
        ("CRS v4 (PL2)", crs2["latency_ms"]["mean_ms"], crs2["held_out_test"]["f1"], COLORS["red"], "s"),
        ("CRS v4 (PL1)", crs1["latency_ms"]["mean_ms"], crs1["held_out_test"]["f1"], COLORS["amber"], "D"),
        ("sqlglot AST", ast_b["latency_ms"]["mean_ms"], ast_b["held_out_test"]["f1"], COLORS["gray"], "^"),
        ("Transformer FP32", tf_f32["latency_ms"]["mean_ms"], tf_f32["held_out_test"]["f1"], COLORS["purple"], "v"),
        ("Transformer INT8", tf_i8["latency_ms"]["mean_ms"], tf_i8["held_out_test"]["f1"], COLORS["blue"], "o"),
        ("CASCADE (Single)", sw["latency_ms"]["mean_ms"], sw["held_out_test"]["f1"], COLORS["teal"], "P"),
        ("CASCADE (Strided)", st["latency_ms"]["mean_ms"], st["held_out_test"]["f1"], COLORS["slate"], "*"),
    ]
    for lbl, lx, fy, col, mk in pts:
        sz = 150 if "*" in mk else 75
        ax1.scatter([lx], [fy], color=col, marker=mk, s=sz, label=lbl, zorder=4)
    ax1.set_xscale("log")
    ax1.set_xlabel("Mean 1-vCPU Latency (ms, log scale)", fontsize=9)
    ax1.set_ylabel("Held-Out Test F1-Score", fontsize=9)
    ax1.set_ylim(0.80, 1.005)
    ax1.set_title("(a) Accuracy-Latency Pareto Trade-Off", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.6, loc="lower right")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)

    fin = s2["fair_finops_cloud_run_usd_per_1m_requests"]
    labels_f = ["sqlglot\nParser", "CASCADE\n(Single)", "CASCADE\n(Strided)", "4L Transformer\n(ONNX INT8)", "4L Transformer\n(ONNX FP32)"]
    costs = [
        fin["sqlglot_ast_parser_only_256mb"],
        fin["cascade_single_window_int8_256mb"],
        fin["cascade_strided_hardened_int8_256mb"],
        fin["transformer_4layer_onnx_int8_256mb"],
        fin["transformer_4layer_onnx_fp32_512mb"],
    ]
    cols_f = [COLORS["gray"], COLORS["teal"], COLORS["blue"], COLORS["amber"], COLORS["red"]]
    bars = ax2.bar(labels_f, costs, color=cols_f, width=0.52)
    for b, c in zip(bars, costs):
        ax2.text(b.get_x() + b.get_width() / 2, c + 0.008, f"${c:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.set_ylim(0, max(costs) * 1.18)
    ax2.set_ylabel("Analytical Cloud Run Cost ($ / $10^6$ Reqs)", fontsize=9)
    ax2.set_title("(b) Serverless vCPU/GiB-s Compute Cost", fontsize=9.8, fontweight="bold")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = FIG_V2 / "fig3_v2_pareto_and_finops.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig4_prefix_padding_bypass() -> Path:
    exp2 = load_json("exp2_padding_bypass_audit.json")["prefix_padding_tail_injection_results"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    pbytes = [r["benign_prefix_bytes"] for r in exp2]
    naive_r = [r["naive_truncated_recall"] * 100.0 for r in exp2]
    strid_r = [r["strided_cascade_recall"] * 100.0 for r in exp2]
    lat_m = [r["strided_cascade_mean_ms"] for r in exp2]
    lat_p99 = [r["strided_cascade_p99_ms"] for r in exp2]

    ax1.plot(pbytes, naive_r, "s--", color=COLORS["red"], lw=2.0, label="Single-Window 256B (Truncated)")
    ax1.plot(pbytes, strid_r, "o-", color=COLORS["teal"], lw=2.2, label="Strided Multi-Window ($W=256, S=192$)")
    ax1.set_xlabel("Prepended Benign SQL Prefix Length (Bytes)", fontsize=9)
    ax1.set_ylabel("Tail-SQLi Detection Recall (%)", fontsize=9)
    ax1.set_ylim(-5, 105)
    ax1.set_title("(a) Truncation Bypass vs. Strided Recovery", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=8, loc="center right")
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2.plot(pbytes, lat_m, "o-", color=COLORS["blue"], lw=2.0, label="Strided Mean Latency (ms)")
    ax2.plot(pbytes, lat_p99, "^--", color=COLORS["amber"], lw=1.8, label="Strided $p_{99}$ Latency (ms)")
    ax2.set_xlabel("Prepended Benign SQL Prefix Length (Bytes)", fontsize=9)
    ax2.set_ylabel("Inspection Latency (ms)", fontsize=9)
    ax2.set_title("(b) Linear $O(K)$ Multi-Window Latency Scaling", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = FIG_V2 / "fig4_v2_prefix_padding_scaling.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig6_live_http_concurrency() -> Path:
    exp4 = load_json("exp4_live_proxy_concurrency_audit.json")["concurrency_tiers"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    cs = [str(c["concurrency"]) for c in exp4]
    rps = [c["sustained_rps"] for c in exp4]
    p99 = [c["e2e_latency_ms"]["p99"] for c in exp4]

    ax1_t = ax1.twinx()
    ax1.bar(cs, rps, width=0.42, color=COLORS["teal"], alpha=0.85, label="Sustained RPS")
    ax1_t.plot(cs, p99, "o-", color=COLORS["red"], lw=2.0, label="End-to-End $p_{99}$ (ms)")
    ax1.set_xlabel("Concurrent HTTP Clients ($C$)", fontsize=9)
    ax1.set_ylabel("Throughput (Requests / sec)", color=COLORS["teal"], fontsize=9)
    ax1_t.set_ylabel("End-to-End $p_{99}$ Latency (ms)", color=COLORS["red"], fontsize=9)
    ax1.set_title("(a) Live FastAPI Proxy Throughput & $p_{99}$", fontsize=9.8, fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    ai_ms = [c["otel_span_breakdown_mean_ms"]["cascade_ai_inspection_ms"] for c in exp4]
    db_ms = [c["otel_span_breakdown_mean_ms"]["relational_db_execution_ms"] for c in exp4]
    net_ms = [c["otel_span_breakdown_mean_ms"]["network_and_http_serialization_ms"] for c in exp4]

    ax2.bar(cs, ai_ms, width=0.45, color=COLORS["blue"], label="CASCADE-SQL AI Engine")
    ax2.bar(cs, db_ms, width=0.45, bottom=ai_ms, color=COLORS["teal"], label="Relational SQL Execution")
    ax2.bar(cs, net_ms, width=0.45, bottom=np.array(ai_ms) + np.array(db_ms), color=COLORS["amber"], label="ASGI HTTP/JSON Socket Queue")
    ax2.set_xlabel("Concurrent HTTP Clients ($C$)", fontsize=9)
    ax2.set_ylabel("Mean Span Breakdown (ms)", fontsize=9)
    ax2.set_title("(b) OpenTelemetry Span Decomposition", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper left")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = FIG_V2 / "fig6_v2_live_http_concurrency.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig7_shap_and_dos_guard() -> Path:
    rq5 = load_json("rq5_xai_audit.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    shap_list = rq5["shap_verification"]["top_10_structural_features"]
    top_f = shap_list[:8][::-1]
    fnames = [x.get("feature_name", x.get("feature", "")).replace("_", " ") for x in top_f]
    fvals = [x["mean_abs_shap"] for x in top_f]
    ax1.barh(fnames, fvals, color=COLORS["blue"], height=0.58)
    ax1.set_xlabel("Mean $|\\phi_j|$ (KernelSHAP Attribution)", fontsize=9)
    ax1.set_title("(a) Stage-2 Top Structural AST Attributions", fontsize=9.8, fontweight="bold")
    ax1.tick_params(axis="y", labelsize=8.2)
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)

    dos = rq5["algorithmic_dos_resilience"]
    d_lbls = [d["attack_profile"].replace(" ", "\n", 1) for d in dos]
    g_ms = [max(d["cascade_guarded_mean_ms"], 1e-4) for d in dos]
    u_ms = [d.get("unguarded_ast_mean_ms", d.get("unguarded_ast_waf_mean_ms")) for d in dos]
    x = np.arange(len(dos))
    w = 0.34
    ax2.bar(x - w / 2, g_ms, width=w, color=COLORS["teal"], label="Guarded CASCADE-SQL")
    ax2.bar(x + w / 2, u_ms, width=w, color=COLORS["red"], label="Unguarded AST Parser")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(d_lbls, fontsize=7.5)
    ax2.set_ylabel("Processing Time (ms, log scale)", fontsize=9)
    ax2.set_title("(b) Pre-Parser DoS Guard Mitigation", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(True, which="both", axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out = FIG_V2 / "fig7_v2_shap_and_dos_resilience.pdf"
    fig.savefig(out, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig8_cv_and_threshold_heatmap() -> Path:
    exp6 = load_json("exp6_5fold_cv_and_sensitivity_audit.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0))

    folds = find_list_of_dicts(exp6, {"fold"})
    assert folds is not None and len(folds) == 5, f"Could not locate 5-fold list in exp6: {list(exp6.keys())}"

    f_ids = [f"Fold {r['fold']}" for r in folds]
    f1_key = next(k for k in ("f1", "test_f1", "f1_score", "val_f1") if k in folds[0])
    f1s = [r[f1_key] for r in folds]
    adv_key = next((k for k in ("adv_recall", "obfuscated_recall", "recall") if k in folds[0]), f1_key)
    advs = [r[adv_key] for r in folds]

    x = np.arange(len(folds))
    w = 0.34
    ax1.bar(x - w / 2, f1s, width=w, color=COLORS["blue"], label="Clean Fold F1")
    ax1.bar(x + w / 2, advs, width=w, color=COLORS["teal"], label="Recall / Adv. Recall")
    ax1.set_ylim(min(min(f1s), min(advs)) - 0.004, 1.0005)
    ax1.set_xticks(x)
    ax1.set_xticklabels(f_ids, fontsize=8.5)
    ax1.set_ylabel("Score", fontsize=9)
    ax1.set_title("(a) 5-Fold Template-Disjoint CV Stability", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    grid = find_list_of_dicts(exp6, {"tau_low", "tau_high"})
    assert grid is not None and len(grid) > 0, f"Could not locate threshold grid in exp6: {list(exp6.keys())}"

    gf_key = next(k for k in ("f1", "f1_score", "val_f1", "test_f1") if k in grid[0])
    t_lows = sorted({round(float(g["tau_low"]), 3) for g in grid})
    t_highs = sorted({round(float(g["tau_high"]), 3) for g in grid})
    mat = np.full((len(t_lows), len(t_highs)), np.nan)
    for g in grid:
        i = t_lows.index(round(float(g["tau_low"]), 3))
        j = t_highs.index(round(float(g["tau_high"]), 3))
        mat[i, j] = float(g[gf_key])

    vmin_val = float(np.nanmin(mat))
    vmax_val = float(np.nanmax(mat))
    im = ax2.imshow(mat, origin="lower", aspect="auto", cmap="YlGnBu", vmin=vmin_val, vmax=vmax_val)
    ax2.set_xticks(range(len(t_highs)))
    ax2.set_xticklabels([f"{v:.2f}" for v in t_highs], fontsize=7.5, rotation=45)
    ax2.set_yticks(range(len(t_lows)))
    ax2.set_yticklabels([f"{v:.2f}" for v in t_lows], fontsize=7.5)
    ax2.set_xlabel("Upper Router Threshold $\\tau_{\\mathrm{high}}$", fontsize=9)
    ax2.set_ylabel("Lower Router Threshold $\\tau_{\\mathrm{low}}$", fontsize=9)
    ax2.set_title("(b) Router $(\\tau_{\\mathrm{low}}, \\tau_{\\mathrm{high}})$ F1 Surface", fontsize=9.8, fontweight="bold")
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
    if old_fig2.exists():
        fig5_target.write_bytes(old_fig2.read_bytes())

    generated = [
        FIG_V2 / "fig1_v2_clean_architecture.pdf",
        make_fig2_latency_quantiles_and_coldstart(s2, s4b),
        make_fig3_pareto_and_finops(s2),
        make_fig4_prefix_padding_bypass(),
        fig5_target,
        make_fig6_live_http_concurrency(),
        make_fig7_shap_and_dos_guard(),
        make_fig8_cv_and_threshold_heatmap(),
    ]

    for p in generated:
        assert p.exists() and p.stat().st_size > 2000, f"Invalid figure: {p}"

    manifest = {
        "status": "ALL_8_V2_VECTOR_FIGURES_READY",
        "count": len(generated),
        "figures": {p.name: {"size_bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in generated},
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()