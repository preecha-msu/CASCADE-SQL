"""Single-command reproducibility entrypoint for CASCADE-SQL V5 (branch v5-main)."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for step in (
    "tools/v5_phase2_gate_security_and_adaptive.py",
    "tools/v5_phase3_csic_ood_crosssource_and_gates.py",
    "tools/v5_phase4_master_eval_and_container_parity.py",
    "tools/v5_phase5_generate_macros_figures_tables.py",
    "tools/v5_phase6_manuscript_supplement_and_package.py",
):
    subprocess.run([sys.executable, '-W', 'error', '-u', str(ROOT / step)], check=True)
