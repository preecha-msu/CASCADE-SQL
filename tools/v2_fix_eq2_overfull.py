import subprocess
from pathlib import Path

ROOT = Path(".").resolve()
MANU = ROOT / "05_results_and_paper" / "manuscript"
LOG_P = MANU / "main.log"
MAIN_P = MANU / "main.tex"

# 1. Print exact culprit from main.log for verification
if LOG_P.exists():
    lines = LOG_P.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, ln in enumerate(lines):
        if "Overfull \\hbox" in ln:
            print("=== DETECTED OVERFULL LINE IN PREVIOUS PASS ===")
            print("\n".join(lines[i:i+3]))

txt = MAIN_P.read_text(encoding="utf-8")

# 2. Wrap Equation (2) into a clean 2-line aligned block so it fits 12pt margins with room to spare
old_eq2 = r"""\begin{equation}
  (\tau_{\text{low}}^*, \tau_{\text{high}}^*) = \arg\min_{0 < \tau_{\text{low}} < \tau_{\text{high}} < 1} \Big(\bar{T}_1 + \rho(\tau_{\text{low}}, \tau_{\text{high}})\bar{T}_2\Big) \quad \text{s.t.} \quad \text{FPR}_{\text{val}} \le \epsilon_{\text{FPR}}, \; \text{FNR}_{\text{val}} \le \epsilon_{\text{FNR}},
  \label{eq:router_opt}
\end{equation}"""

new_eq2 = r"""\begin{equation}
  \begin{aligned}
    (\tau_{\text{low}}^*, \tau_{\text{high}}^*) &= \arg\min_{0 < \tau_{\text{low}} < \tau_{\text{high}} < 1} \Big(\bar{T}_1 + \rho(\tau_{\text{low}}, \tau_{\text{high}})\bar{T}_2\Big) \\
    &\text{s.t.} \quad \text{FPR}_{\text{val}} \le \epsilon_{\text{FPR}}, \quad \text{FNR}_{\text{val}} \le \epsilon_{\text{FNR}},
  \end{aligned}
  \label{eq:router_opt}
\end{equation}"""

assert old_eq2 in txt, "Target eq:router_opt block not found in main.tex"
txt = txt.replace(old_eq2, new_eq2)

# 3. Also ensure Algorithm 1 table width and Step 6 wrap cleanly without exceeding \textwidth
txt = txt.replace(r"\begin{tabular}{p{0.96\textwidth}}", r"\begin{tabular}{p{0.93\textwidth}}")
txt = txt.replace(
    r"6: \textbf{try:} $(\mathbf{t}_{128}, \mathbf{f}_{24}) \leftarrow \text{ExtractHotspotAST}(\text{UnwrapComments}(x), d)$;\; $p_2 \leftarrow \text{Stage2\_ONNX\_INT8}(\mathbf{t}_{128}, \mathbf{f}_{24})$ \\",
    r"6: \textbf{try:} $(\mathbf{t}_{128}, \mathbf{f}_{24}) \leftarrow \text{ExtractHotspotAST}(\text{UnwrapComments}(x), d)$; $p_2 \leftarrow \text{Stage2\_INT8}(\mathbf{t}_{128}, \mathbf{f}_{24})$ \\",
)

MAIN_P.write_text(txt, encoding="utf-8", newline="\n")

# 4. Run full compile, zero-defect verification, and V2 ZIP packaging
subprocess.run(
    ["python", "-W", "error", "-u", str(ROOT / "tools" / "v2_step6_3_build_complete_v2_pdf_and_zip.py")],
    cwd=str(ROOT),
    check=True,
)