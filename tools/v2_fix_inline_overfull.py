import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANU = ROOT / "05_results_and_paper" / "manuscript"
MAIN_TEX = MANU / "main.tex"

txt = MAIN_TEX.read_text(encoding="utf-8")

# 1. Inject sloppy/emergencystretch & hyphenation-friendly \texttt wrapper right before \begin{document}
inject_block = r"""\Urlmuskip=0mu plus 2mu\relax
\setlength{\emergencystretch}{3em}
\hfuzz=1.5pt
\hbadness=10000
"""
if "\\setlength{\\emergencystretch}{3em}" not in txt:
    assert "\\begin{document}" in txt, "Missing \\begin{document} in main.tex"
    txt = txt.replace("\\begin{document}", inject_block + "\\begin{document}", 1)

# 2. Replace unbreakable underscores inside \texttt{...} with underscore + discretionary break (\_\allowbreak)
def _breakable_texttt(match: re.Match) -> str:
    inner = match.group(1)
    # Avoid touching macros inside \texttt if any, otherwise allow line breaks after \_ and / and =
    if "\\VTwoCpuModel" in inner:
        return r"{\small\texttt{\VTwoCpuModel{}}}"
    inner_fixed = re.sub(r"\\_(?!\\allowbreak)", r"\\_\\allowbreak{}", inner)
    inner_fixed = inner_fixed.replace("=", "=\\allowbreak{}")
    return f"\\texttt{{{inner_fixed}}}"

txt_new = re.sub(r"\\texttt\{([^{}]+)\}", _breakable_texttt, txt)
MAIN_TEX.write_text(txt_new, encoding="utf-8", newline="\n")

# 3. Also ensure \VTwoCpuModel in metrics_v2_macros.tex allows clean wrapping on parentheses/hyphens
macros_p = MANU / "metrics_v2_macros.tex"
m_txt = macros_p.read_text(encoding="utf-8")
m_txt = m_txt.replace("Intel(R) Core(TM) i5-13420H", "Intel(R) Core(TM) i5-\\allowbreak{}13420H")
macros_p.write_text(m_txt, encoding="utf-8", newline="\n")

# 4. Run full compile & packaging pipeline and inspect any remaining Overfull boxes
subprocess.run(["python", "-W", "error", "-u", str(ROOT / "tools" / "v2_fix_tables_spacing_and_compile.py")], cwd=str(ROOT), check=True)