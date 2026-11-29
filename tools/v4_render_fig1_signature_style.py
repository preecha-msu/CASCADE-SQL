import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# Exact Unified Academic Publication Palette (Locked User Reference Style)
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
    "font.size": 8.5,
    "figure.dpi": 300,
})

ROOT = Path(__file__).resolve().parents[1]
FIG_V4_DIR = ROOT / "05_results_and_paper" / "figures_pdf_v4"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec="#64748B", lw=1.3, ls="-", pad=0.008, r=0.014, zorder=2):
    patch = mpatches.FancyBboxPatch(
        (x + pad, y + pad), w - 2 * pad, h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def build_fig1_v4_exact_user_style() -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # === ZONE 1 (LEFT COLUMN): BORDERLESS BOLD PHASE & LAYER LABELS ===
    phases = [
        (0.76, 0.21, "PHASE 1 & 2:\nZERO-LEAKAGE\nCORPUS &\nOFFLINE INT8\nTRAINING\n(RTX 2050 GPU)"),
        (0.55, 0.18, "PRE-PARSER\n4-LAYER DECODE\n& BOUNDED DoS\nISOLATION\nLAYER"),
        (0.28, 0.24, "PHASE 3:\nCASCADED\nONNX PROXY\nCOMPUTE LAYER\n(1 vCPU / 256 MiB)"),
        (0.03, 0.22, "PHASE 4:\nMULTI-DBMS &\nCLOUD RUN\nDEPLOYMENT\n(Verified SQL)"),
    ]
    for py, ph, ptxt in phases:
        ax.text(
            0.060, py + ph / 2.0, ptxt,
            ha="center", va="center", fontsize=8.0, fontweight="bold",
            color=PALETTE["slate_dark"], linespacing=1.22,
        )

    # === TIER 1 (TOP): OFFLINE TRAINING & QUANTIZATION PIPELINE ===
    rbox(ax, 0.125, 0.76, 0.675, 0.215, fc="#F8FAFC", ec=PALETTE["slate_border"], lw=1.5)
    ax.text(
        0.145, 0.945, "ZERO-LEAKAGE SQL CORPUS & OFFLINE INT8 QUANTIZATION PIPELINE",
        ha="left", va="center", fontsize=9.3, fontweight="bold", color=PALETTE["slate_dark"],
    )

    t1_boxes = [
        (0.140, 0.146, "Canonical AST\nGroupSplit\n(0% Leakage)", PALETTE["slate_fill"], PALETTE["slate_border"]),
        (0.296, 0.174, "Stage-1 Fast Filter:\nChar CNN-BiLSTM\n(145,249 Params)", PALETTE["blue_fill"], PALETTE["blue_border"]),
        (0.480, 0.155, "Stage-2 Verifier:\nsqlglot AST + Attn\n(106,177 Params)", "#FFFFFF", PALETTE["slate_border"]),
        (0.645, 0.140, "Cloud Telemetry:\nGCP Billing API,\nSHA-256 Logs", "#FFFFFF", PALETTE["slate_border"]),
    ]
    for bx, bw, btxt, bfc, bec in t1_boxes:
        rbox(ax, bx, 0.815, bw, 0.105, fc=bfc, ec=bec, lw=1.3)
        ax.text(
            bx + bw / 2.0, 0.867, btxt,
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["slate_dark"],
        )

    ax.text(
        0.462, 0.785,
        "Multi-Suite Scale: 50,460 Queries -> 42,667 Templates | V4 Thresholds: tau_low = 0.02, tau_high = 0.65 (721.8 KB INT8)",
        ha="center", va="center", fontsize=7.7, fontweight="bold", color=PALETTE["slate_dark"],
    )

    # === TIER 2: 4-LAYER CANONICALIZER & BOUNDED DoS GUARD FABRIC ===
    rbox(ax, 0.125, 0.635, 0.675, 0.085, fc=PALETTE["slate_header"], ec=PALETTE["slate_dark"], lw=1.5)
    ax.text(
        0.462, 0.689,
        "Bounded 4-Layer Canonicalizer & DoS Guard Fabric (B_raw <= 16 KB | B_max <= 8,192 B | Depth <= 32)",
        ha="center", va="center", fontsize=8.9, fontweight="bold", color=PALETTE["slate_dark"],
    )
    ax.text(
        0.462, 0.655,
        "SQL-LIKE Safe URL/HTML/Hex/NFKC Decode (D_dec = 4) + Context-Safe M1 Apostrophe & M2 PG JSONB AST Gates",
        ha="center", va="center", fontsize=7.5, color="#334155",
    )

    ax.text(
        0.285, 0.585,
        "CLIENT / ORM / HTTP STREAM\n(JSONB, Apostrophes, Obfuscated SQLi)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=PALETTE["slate_dark"],
    )
    ax.text(
        0.635, 0.585,
        "GRAY-ZONE & MULTI-WINDOW PATH\n(0.02 < p1 < 0.65 or Slice AST L > 256 B)",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F766E",
    )

    # === TIER 3: 4 SIDE-BY-SIDE PROXY MODULE CARDS (DASHED / SOLID + DIVIDER) ===
    rbox(ax, 0.120, 0.275, 0.685, 0.265, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, pad=0.003)
    m_specs = [
        (0.132, 0.158, "Module 1:\nM1/M2 & Stride", "W=256, S=192\nApos & JSONB AST", "0.00% Benign FPR", "#FFFFFF", PALETTE["slate_border"], "--"),
        (0.298, 0.158, "Module 2:\nStage-1 INT8", "CNN-BiLSTM\nFast Exit 93.4%", "0.728 ms Mean", PALETTE["blue_fill"], PALETTE["blue_border"], "-"),
        (0.464, 0.158, "Module 3:\nCascade Router", "tau_low = 0.02\nMicro-Gate + Lazy", "-18.8% Cold Boot", "#FFFFFF", PALETTE["slate_border"], "--"),
        (0.630, 0.158, "Module 4:\nStage-2 INT8", "Lazy AST Verifier\n+ Window Slice", "100% 4KB Pad Hit", PALETTE["teal_fill"], PALETTE["teal_border"], "-"),
    ]
    for mx, mw, mtitle, mbody, mfoot, mfc, mec, mls in m_specs:
        rbox(ax, mx, 0.290, mw, 0.235, fc=mfc, ec=mec, lw=1.4, ls=mls)
        ax.text(mx + mw / 2.0, 0.478, mtitle, ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["slate_dark"])
        ax.text(mx + mw / 2.0, 0.402, mbody, ha="center", va="center", fontsize=7.3, color="#334155")
        ax.plot([mx + 0.015, mx + mw - 0.015], [0.352, 0.352], color=mec, lw=0.9, ls=mls)
        ax.text(mx + mw / 2.0, 0.322, mfoot, ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["slate_dark"])

    # === TIER 4 (BOTTOM): MULTI-DBMS DOCKER & LIVE CLOUD RUN FABRIC ===
    rbox(ax, 0.125, 0.030, 0.675, 0.215, fc=PALETTE["teal_bg"], ec=PALETTE["teal_border"], lw=1.5)
    ax.text(
        0.462, 0.215,
        "Containerized Multi-DBMS & Live Managed Google Cloud Run Fabric (Verified Benign SQL Only)",
        ha="center", va="center", fontsize=9.0, fontweight="bold", color=PALETTE["slate_dark"],
    )

    db_nodes = [
        (0.142, 0.142, "PostgreSQL 16\n(120/120 JSONB)"),
        (0.298, 0.142, "MySQL 8.0\n(120/120 WP ORM)"),
        (0.454, 0.158, "5-Container Stack\n(0.9580 vs CRS)"),
        (0.626, 0.158, "GCP Cloud Run\n(152 RPS | 127 MiB)"),
    ]
    for dx, dw, dtxt in db_nodes:
        rbox(ax, dx, 0.105, dw, 0.082, fc=PALETTE["teal_fill"], ec=PALETTE["slate_dark"], lw=1.2)
        ax.text(dx + dw / 2.0, 0.146, dtxt, ha="center", va="center", fontsize=7.4, fontweight="bold", color=PALETTE["slate_dark"])

    ax.text(
        0.462, 0.062,
        "0.00% Live PG16/MySQL8 FPR | Docker 71.7 MiB / Cloud Run 126.5 MiB | $0.4365/1M Metered ($0.00 Net)",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=PALETTE["slate_dark"],
    )

    # === ZONE 3 (RIGHT SIDEBAR): NESTED OUTER SLATE + INNER AMBER CAMPAIGN ===
    rbox(ax, 0.815, 0.030, 0.175, 0.945, fc="#F8FAFC", ec=PALETTE["slate_border"], lw=1.5)
    ax.text(
        0.9025, 0.915, "EXPERIMENTAL\nCAMPAIGN\n(V4 VERIFIED)",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color=PALETTE["slate_dark"],
    )

    rbox(ax, 0.827, 0.165, 0.151, 0.685, fc=PALETTE["amber_fill"], ec=PALETTE["amber_border"], lw=1.5)
    ax.text(
        0.9025, 0.795, "ZERO-ESTIMATION\nEVALUATION\n(HOST, DOCKER, GCP)",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color=PALETTE["slate_dark"],
    )

    camp_items = [
        (0.688, "1. Held-Out & Mitig.", "(0.9992 F1, 0.05% FPR,\n84.5% 4-Layer NFKC)"),
        (0.555, "2. 5-Container Stack", "(0.9580 F1 vs. Official\nCRS v4 PL2 0.6029)"),
        (0.420, "3. Live Cloud Run", "(4,728 HTTPS Reqs,\n$0.4365/1M Metered)"),
        (0.280, "4. Adversarial & XAI", "(B=1,000, HotFlip,\n5-Fold CV, SHAP, DoS)"),
    ]
    for cy, chead, csub in camp_items:
        ax.text(0.836, cy, chead, ha="left", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["slate_dark"])
        ax.text(0.836, cy - 0.048, csub, ha="left", va="center", fontsize=6.85, color="#334155")

    ax.text(
        0.9025, 0.095,
        "SHA-256 Logs ->\n14 Tables & 10 Figs ->\nReproducible V4 Artifact",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=PALETTE["slate_dark"],
    )

    # === STRICT 100% ORTHOGONAL ARROWS (ZERO DIAGONAL LINES) ===
    akw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.3, color="#334155")
    akw_blue = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.3, color=PALETTE["blue_border"])
    akw_teal = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.3, color=PALETTE["teal_border"])

    ax.annotate("", xy=(0.462, 0.720), xytext=(0.462, 0.760), arrowprops=akw)
    ax.annotate("", xy=(0.211, 0.525), xytext=(0.211, 0.635), arrowprops=akw)
    ax.annotate("", xy=(0.377, 0.525), xytext=(0.377, 0.635), arrowprops=akw_blue)
    ax.annotate("", xy=(0.543, 0.525), xytext=(0.543, 0.635), arrowprops=akw)
    ax.annotate("", xy=(0.709, 0.525), xytext=(0.709, 0.635), arrowprops=akw_teal)

    ax.annotate("", xy=(0.377, 0.245), xytext=(0.377, 0.290), arrowprops=akw_blue)
    ax.annotate("", xy=(0.709, 0.245), xytext=(0.709, 0.290), arrowprops=akw_teal)
    ax.annotate("", xy=(0.815, 0.675), xytext=(0.800, 0.675), arrowprops=akw)
    ax.annotate("", xy=(0.815, 0.140), xytext=(0.800, 0.140), arrowprops=akw)

    out_pdf = FIG_V4_DIR / "fig1_v4_clean_architecture.pdf"
    preview_png = Path(os.environ["TEMP"]) / "fig1_v4_signature_style_preview.png"
    plt.tight_layout(pad=0.2)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    fig.savefig(preview_png, format="png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    return out_pdf, preview_png


if __name__ == "__main__":
    pdf_p, png_p = build_fig1_v4_exact_user_style()
    h = hashlib.sha256(pdf_p.read_bytes()).hexdigest()
    print(json.dumps({
        "updated_figure": pdf_p.name,
        "size_bytes": pdf_p.stat().st_size,
        "sha256": h,
        "preview_png": str(png_p),
    }, indent=2))