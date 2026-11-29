import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

PALETTE = {
    "slate_dark": "#1E293B",
    "slate_border": "#64748B",
    "slate_fill": "#F1F5F9",
    "slate_header": "#E2E8F0",
    "blue_border": "#2563EB",
    "blue_fill": "#EFF6FF",
    "teal_border": "#0D9488",
    "teal_fill": "#CCFBF1",
    "teal_bg": "#E6FFFA",
    "amber_border": "#D97706",
    "amber_fill": "#FFFBEB",
}

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "figure.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
FIG_V2 = ROOT / "05_results_and_paper" / "figures_pdf_v2"
FIG_V2.mkdir(parents=True, exist_ok=True)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#64748B", lw=1.4, ls="-", pad=0.006, r=0.013, zorder=2):
    patch = mpatches.FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def build_v2_unified_fig1() -> Path:
    fig, ax = plt.subplots(figsize=(13.6, 7.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # === 1. LEFT COLUMN: PHASE & LAYER LABELS ===
    phases = [
        (0.76, 0.21, "PHASE 1 & 2:\nTEMPLATE-DISJOINT\nCORPUS & OFFLINE\nINT8 TRAINING\n(5 Seeds + LOFO)"),
        (0.56, 0.17, "PRE-PARSER\nBOUNDED DoS\n& PARAMETER\nDECODING LAYER"),
        (0.28, 0.24, "PHASE 3:\nCASCADED HTTP\nINSPECTION PROXY\n(1 vCPU / ONNX INT8)"),
        (0.03, 0.21, "PHASE 3:\nDOWNSTREAM\nRELATIONAL DB\nEXECUTION LAYER"),
    ]
    for py, ph, ptxt in phases:
        ax.text(
            0.060, py + ph / 2.0, ptxt, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=PALETTE["slate_dark"], linespacing=1.25
        )

    # === 2. TIER 1 (TOP): OFFLINE TRAINING, CALIBRATION & QUANTIZATION ===
    rbox(ax, 0.122, 0.76, 0.678, 0.215, fc="#F8FAFC", ec=PALETTE["slate_border"], lw=1.5)
    ax.text(
        0.140, 0.945, "ZERO-LEAKAGE TEMPLATE ISOLATION & OFFLINE UINT8 ONNX QUANTIZATION",
        ha="left", va="center", fontsize=9.8, fontweight="bold", color=PALETTE["slate_dark"]
    )

    t1_boxes = [
        (0.136, 0.152, "Canonical AST\nGroupSplit\n(0% Overlap)", PALETTE["slate_fill"], PALETTE["slate_border"]),
        (0.298, 0.168, "Stage-1 Fast Filter:\nChar CNN-BiLSTM\n(145K Params, INT8)", PALETTE["blue_fill"], PALETTE["blue_border"]),
        (0.476, 0.162, "Stage-2 Verifier:\nsqlglot AST + Attn\n(106K Params, INT8)", "#FFFFFF", PALETTE["slate_border"]),
        (0.648, 0.138, "Validation Router\n& 15-Bin ECE\nCalibration", "#FFFFFF", PALETTE["slate_border"]),
    ]
    for bx, bw, btxt, bfc, bec in t1_boxes:
        rbox(ax, bx, 0.815, bw, 0.105, fc=bfc, ec=bec, lw=1.35)
        ax.text(bx + bw / 2.0, 0.867, btxt, ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["slate_dark"])

    ax.text(
        0.461, 0.785,
        "50,460 Primary Queries (42,667 AST Templates) | Combined Footprint: 721.8 KB UINT8 ONNX | Router: (tau_low=0.05, tau_high=0.65)",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["slate_dark"]
    )

    # === 3. TIER 2: PRE-PARSER DoS GUARD & DECODED HTTP INPUT ===
    rbox(ax, 0.122, 0.635, 0.678, 0.088, fc=PALETTE["slate_header"], ec=PALETTE["slate_dark"], lw=1.5)
    ax.text(
        0.461, 0.692, "Pre-Parser Bounded DoS Guard & Per-Parameter URL Decoder (L_max <= 8,192 B | Depth <= 64)",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["slate_dark"]
    )
    ax.text(
        0.461, 0.656, "O(1) Byte-Cap & O(L_max) Nesting Filter Blocks Megapayload / Recursion Bombs Before Neural or AST Execution",
        ha="center", va="center", fontsize=8.0, color="#334155"
    )

    ax.text(
        0.285, 0.585, "DECODED HTTP / ORM SQL STREAM\n(Legacy Endpoints & Dynamic Clauses)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["slate_dark"]
    )
    ax.text(
        0.635, 0.585, "SELECTIVE GRAY-ZONE ESCALATION\n(tau_low < max p1(w) < tau_high or Multi-Window)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F766E"
    )

    # === 4. TIER 3: 4 CASCADED PROXY MODULES ===
    rbox(ax, 0.120, 0.275, 0.682, 0.268, fc="#F8FAFC", ec="#CBD5E1", lw=1.1, pad=0.003)
    m_specs = [
        (0.131, 0.157, "Module 1:\nStrided Windows", "W=256 B, S=192 B\nOverlapping Slices", "Stops Prefix-Pad\nTruncation", "#FFFFFF", PALETTE["slate_border"], "--"),
        (0.297, 0.157, "Module 2:\nStage-1 INT8", "Multi-Scale CNN\n+ BiLSTM Pooling", "Fast Benign / SQLi\nEarly Exit", PALETTE["blue_fill"], PALETTE["blue_border"], "-"),
        (0.463, 0.157, "Module 3:\nConfidence Router", "tau_low = 0.05\ntau_high = 0.65", "Fail-Closed or\nS1 Fault Policy", "#FFFFFF", PALETTE["slate_border"], "--"),
        (0.629, 0.157, "Module 4:\nStage-2 INT8", "Dialect sqlglot AST\n24 Feats + 4H Attn", "Resolves Obfusc.\n& ORM Context", PALETTE["teal_fill"], PALETTE["teal_border"], "-"),
    ]
    for mx, mw, mtitle, mbody, mfoot, mfc, mec, mls in m_specs:
        rbox(ax, mx, 0.288, mw, 0.240, fc=mfc, ec=mec, lw=1.45, ls=mls)
        ax.text(mx + mw / 2.0, 0.482, mtitle, ha="center", va="center", fontsize=8.4, fontweight="bold", color=PALETTE["slate_dark"])
        ax.text(mx + mw / 2.0, 0.405, mbody, ha="center", va="center", fontsize=7.8, color="#334155")
        ax.plot([mx + 0.014, mx + mw - 0.014], [0.355, 0.355], color=mec, lw=0.95, ls=mls)
        ax.text(mx + mw / 2.0, 0.320, mfoot, ha="center", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["slate_dark"])

    # === 5. TIER 4 (BOTTOM): DOWNSTREAM RELATIONAL DB LAYER ===
    rbox(ax, 0.122, 0.03, 0.678, 0.212, fc=PALETTE["teal_bg"], ec=PALETTE["teal_border"], lw=1.5)
    ax.text(
        0.461, 0.212, "Downstream Relational Database Layer (Complementary to Parameterized Queries)",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["slate_dark"]
    )

    db_nodes = [
        (0.142, 0.142, "PostgreSQL\n(CTE / JSONB)"),
        (0.302, 0.142, "MySQL 8.0\n(WordPress / ORM)"),
        (0.462, 0.152, "FastAPI / Uvicorn\nASGI Telemetry"),
        (0.632, 0.148, "HTTP 403 Block\n& Rate Limiter"),
    ]
    for dx, dw, dtxt in db_nodes:
        rbox(ax, dx, 0.102, dw, 0.082, fc=PALETTE["teal_fill"], ec=PALETTE["slate_dark"], lw=1.25)
        ax.text(dx + dw / 2.0, 0.143, dtxt, ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["slate_dark"])

    ax.text(
        0.461, 0.060,
        "Pareto Design: Faster & Smaller than Quantized INT8 Transformers | Dramatically Lower FPR than Rule WAFs",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["slate_dark"]
    )

    # === 6. RIGHT SIDEBAR: V2 EXPERIMENTAL CAMPAIGN (AMBER) ===
    rbox(ax, 0.812, 0.03, 0.178, 0.945, fc="#F8FAFC", ec=PALETTE["slate_border"], lw=1.5)
    ax.text(
        0.901, 0.915, "V2 EVALUATION\nCAMPAIGN\n(PARETO AUDIT)",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["slate_dark"]
    )

    rbox(ax, 0.824, 0.165, 0.154, 0.685, fc=PALETTE["amber_fill"], ec=PALETTE["amber_border"], lw=1.5)
    ax.text(
        0.901, 0.795, "RIGOROUS SECURITY\n& SYSTEMS TESTS",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["slate_dark"]
    )

    camp_items = [
        (0.695, "1. Fair Baselines", "Tuned CRS (PL1/PL2),\nsqlglot AST, INT8 TF"),
        (0.565, "2. OOD & LOFO", "3 Unseen OOD Suites\n& 4 LOFO Retrainings"),
        (0.430, "3. Adaptive & WB", "Grey-Box B<=1,000,\nWhite-Box & AdvTrain"),
        (0.290, "4. Systems & Stats", "5-Seed, ECE, Bootstrap\n& Clopper-Pearson CI"),
    ]
    for cy, chead, csub in camp_items:
        ax.text(0.835, cy, chead, ha="left", va="center", fontsize=8.1, fontweight="bold", color=PALETTE["slate_dark"])
        ax.text(0.835, cy - 0.048, csub, ha="left", va="center", fontsize=7.4, color="#334155")

    ax.text(
        0.901, 0.095, "Auto-Macro Bound ->\nDocker Reproducible ->\nComputers & Security",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["slate_dark"]
    )

    # === 7. ORTHOGONAL CONNECTORS ===
    akw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color="#334155")
    ax.annotate("", xy=(0.461, 0.723), xytext=(0.461, 0.760), arrowprops=akw)
    ax.annotate("", xy=(0.209, 0.528), xytext=(0.209, 0.635), arrowprops=akw)
    ax.annotate("", xy=(0.375, 0.528), xytext=(0.375, 0.635), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color=PALETTE["blue_border"]))
    ax.annotate("", xy=(0.541, 0.528), xytext=(0.541, 0.635), arrowprops=akw)
    ax.annotate("", xy=(0.707, 0.528), xytext=(0.707, 0.635), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color=PALETTE["teal_border"]))

    ax.annotate("", xy=(0.375, 0.242), xytext=(0.375, 0.288), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color=PALETTE["blue_border"]))
    ax.annotate("", xy=(0.707, 0.242), xytext=(0.707, 0.288), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color=PALETTE["teal_border"]))
    ax.annotate("", xy=(0.812, 0.675), xytext=(0.800, 0.675), arrowprops=akw)
    ax.annotate("", xy=(0.812, 0.140), xytext=(0.800, 0.140), arrowprops=akw)

    out_pdf = FIG_V2 / "fig1_v2_clean_architecture.pdf"
    plt.tight_layout(pad=0.18)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return out_pdf


if __name__ == "__main__":
    p = build_v2_unified_fig1()
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    print(json.dumps({"status": "FIG1_UNIFIED_STYLE_UPDATED", "file": p.name, "size_bytes": p.stat().st_size, "sha256": sha}, indent=2))