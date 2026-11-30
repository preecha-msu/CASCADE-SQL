import hashlib, json, re, subprocess, sys
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
RES  = ROOT / "05_results_and_paper"
MANU = RES / "manuscript"
TAB5 = RES / "tables_latex_v5"
LOGS = RES / "raw_logs"

master = json.loads((LOGS / "v5_master_metrics.json").read_text(encoding="utf-8"))
fin = master["host_unified_evaluation"]["cascade_configurations_and_ablations"]["final_cascade_sql"]

# 1. Ensure VFiveFastExitPct, VFiveStridedFPRPct (and all VFive* core metrics) exist in metrics_v5_macros.tex
mac_p = MANU / "metrics_v5_macros.tex"
mac_txt = mac_p.read_text(encoding="utf-8")
existing = set(re.findall(r"\\newcommand\{\\([A-Za-z0-9]+)\}", mac_txt))

must_have = {
    "VFiveFastExitPct": f"{fin['fast_exit_rate_pct']:.2f}\\%",
    "VFiveStridedFPRPct": f"{fin['fpr_pct']:.2f}\\%",
    "VFiveStridedFOne": f"{fin['f1']:.4f}",
    "VFiveStridedRecallPct": f"{fin['recall_pct']:.2f}\\%",
    "VFiveStridedMeanMs": f"{fin['latency_ms']['total_mean_ms']:.4f}",
    "VFiveEscalationPct": f"{fin['escalation_rate_rho_pct']:.2f}\\%",
}
added_macros = []
for k, v in must_have.items():
    if k not in existing:
        mac_txt = mac_txt.rstrip() + f"\n\\newcommand{{\\{k}}}{{{v}}}\n"
        added_macros.append(k)
mac_p.write_text(mac_txt.rstrip() + "\n", encoding="utf-8", newline="\n")

# 2. Align table \ref{...} names in v5_restore_step4_full_main_tex.py with exact \label{...} in tables_latex_v5/*.tex
all_tab_labels = set()
for tf in TAB5.glob("*.tex"):
    all_tab_labels.update(re.findall(r"\\label\{([^}]+)\}", tf.read_text(encoding="utf-8")))

def find_label(prefix_hint: str, file_glob: str) -> str:
    if prefix_hint in all_tab_labels:
        return prefix_hint
    for tf in sorted(TAB5.glob(file_glob)):
        lbls = [l for l in re.findall(r"\\label\{([^}]+)\}", tf.read_text(encoding="utf-8")) if ":v5_" in l]
        if lbls:
            return lbls[0]
    return prefix_hint

lbl_ablation = find_label("tab:v5_ablation", "tab9_*.tex")
lbl_whitebox = find_label("tab:v5_whitebox", "tab4_*.tex")
lbl_docker   = find_label("tab:v5_docker_cloudrun", "tab12_*.tex")

s4_py = ROOT / "tools/v5_restore_step4_full_main_tex.py"
s4_code = s4_py.read_text(encoding="utf-8")
s4_code = s4_code.replace("Table~\\\\ref{tab:v5_ablation}", f"Table~\\\\ref{{{lbl_ablation}}}")
s4_code = s4_code.replace("Table~\\\\ref{tab:v5_whitebox}", f"Table~\\\\ref{{{lbl_whitebox}}}")
s4_code = s4_code.replace("Table~\\\\ref{tab:v5_docker}", f"Table~\\\\ref{{{lbl_docker}}}")
s4_py.write_text(s4_code, encoding="utf-8", newline="\n")

# 3. Execute Step 4 & verify EVERY \ref{...} in main.tex resolves to an existing \label{...}!
proc = subprocess.run([sys.executable, "-W", "error", "-u", str(s4_py)], cwd=str(ROOT), capture_output=True, text=True)
if proc.returncode != 0:
    raise RuntimeError(f"Step 4 failed:\n{proc.stdout}\n{proc.stderr}")

main_txt = (MANU / "main.tex").read_text(encoding="utf-8")
all_labels = set(all_tab_labels) | set(re.findall(r"\\label\{([^}]+)\}", main_txt))
all_refs = set(re.findall(r"\\ref\{([^}]+)\}", main_txt))
unresolved_refs = sorted(all_refs - all_labels)
assert not unresolved_refs, f"Unresolved \\ref labels in main.tex: {unresolved_refs}"

res = json.loads(proc.stdout)
res["macros_added_in_patch"] = added_macros
res["all_refs_verified_against_labels_count"] = len(all_refs)
res["unresolved_refs_count"] = 0
print(json.dumps(res, indent=2))