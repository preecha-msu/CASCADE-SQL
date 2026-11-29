#!/usr/bin/env python3
"""Single-command V3 reproduction pipeline regenerating all V3 raw logs, macros, Algorithm 1, 12 tables, 8 vector PDFs, and V3 archives."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = [
    "tools/v3_step1_forensic_audit.py",
    "tools/v3_step2_fair_baselines_and_ablation.py",
    "tools/v3_step3_dataset_shortcut_csic_and_taxonomy.py",
    "tools/v3_step4_gradient_whitebox_adaptive_semantic_mitigation.py",
    "tools/v3_step5_systems_memory_concurrency_decoder_calibration.py",
    "tools/v3_step5b_fix_proxy_isolation.py",
    "tools/v3_step6_generate_macros_tables_figures.py",
    "tools/v3_step7_8_finalize_manuscript_audit_and_package.py",
]

if __name__ == "__main__":
    for i, step in enumerate(STEPS, 1):
        print(f"=== [{i}/{len(STEPS)}] Executing {step} ===", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / step)], cwd=str(ROOT), check=True)
    print("[SUCCESS] Complete CASCADE-SQL V3 suite reproduced and verified.")

# V4 Production Pipeline: tools/v4_step2_verify_production_mitigations.py -> tools/v4_step3_docker_multidb_and_crs_benchmark.py -> tools/v4_step4_gcp_cloudrun_deploy_and_billing.py
