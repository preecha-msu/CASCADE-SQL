import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
STEPS = [
    'tools/v2_step1_forensic_audit.py',
    'tools/v2_step1_2_verify_bibtex.py',
    'tools/v2_step2_reconcile_and_baselines.py',
    'tools/v2_step3_external_ood_and_lofo.py',
    'tools/v2_step4a_stronger_attacks_and_adv_training.py',
    'tools/v2_step4b_seeds_calibration_failmode_errors.py',
    'tools/v2_step5a_build_macros_tables_figs.py',
    'tools/v2_step5_2a_write_main_and_tables.py',
    'tools/v2_step5_2b_write_response_and_repro.py',
    'tools/v2_step5_2c_audit_compile_and_package.py',
]
if __name__ == '__main__':
    for i, s in enumerate(STEPS, 1):
        print(f'[{i}/{len(STEPS)}] {s}', flush=True)
        subprocess.run([sys.executable, '-u', str(ROOT / s)], cwd=str(ROOT), check=True)
