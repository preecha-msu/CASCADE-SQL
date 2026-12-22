#!/usr/bin/env python3
"""Single-command Zero-Estimation SSOT reproduction & multi-gate verification pipeline for CASCADE-SQL."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("Step 1: Core Boundary Ablations, Gray-Zone (N=923), & Stage-2 Shapley Audit", "tools/v6_step1_core_recompute.py"),
    ("Step 2: CSIC 2010 CRS Sweep, Strided Transformer, & Dual-Protocol Padding", "tools/v6_step2_padding_crs_wafamole.py"),
    ("Step 3: Non-Comment Adaptive Carriers, Stage-2 Comment-Zeroing, & 10-Trial Latency", "tools/v6_step3_adaptive_and_latency_verified.py" if (ROOT / "tools/v6_step3_adaptive_and_latency_verified.py").exists() else "tools/v6_step3_adaptive_and_interleaved_latency.py"),
    ("Step 4A: Build Single-Source-of-Truth JSON, LaTeX Macros, Figures, & Tables", "tools/v6_step4a_build_ssot_assets.py"),
    ("Step 4B: Compile Manuscript, Supplement, Highlights, Response, & Multi-Gate Audit", "tools/v6_step4b_write_compile_and_audit.py"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    verify_only = "--verify-only" in sys.argv
    if not verify_only:
        for title, rel_script in STEPS:
            print(f"\n[RUN] {title} -> {rel_script}")
            subprocess.run([sys.executable, str(ROOT / rel_script)], cwd=ROOT, check=True)
    else:
        for rel_script in ("tools/v6_step4a_build_ssot_assets.py", "tools/v6_step4b_write_compile_and_audit.py"):
            subprocess.run([sys.executable, str(ROOT / rel_script)], cwd=ROOT, check=True)

    manifest_p = ROOT / "05_results_and_paper" / "raw_logs" / "v6_final_sha256_manifest.json"
    data = json.loads(manifest_p.read_text(encoding="utf-8"))
    print("\n[VERIFIED SSOT MANIFEST SHA-256]", sha256_file(manifest_p))
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
