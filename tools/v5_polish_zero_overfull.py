import py_compile, re, subprocess, sys
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")
MANU = ROOT / "05_results_and_paper/manuscript"

# 1. Fix the extra '}' on line 134 of v5_stepR4b_restore_full_manuscript_and_overleaf.py so all scripts compile cleanly
r4b = ROOT / "tools/v5_stepR4b_restore_full_manuscript_and_overleaf.py"
if r4b.exists():
    t = r4b.read_text(encoding="utf-8").replace("{{(k-1)}}}", "{{(k-1)}}")
    r4b.write_text(t, encoding="utf-8", newline="\n")
    py_compile.compile(str(r4b), doraise=True)

# 2. Fix long \texttt{...} wrapping in response_to_reviewers_v5.tex so max_overfull_pt -> 0.0 pt across ALL 5 PDFs
resp = MANU / "response_to_reviewers_v5.tex"
rt = resp.read_text(encoding="utf-8")
if "\\usepackage{xurl}" not in rt:
    rt = rt.replace("\\usepackage{hyperref}", "\\usepackage{xurl}\n\\usepackage{hyperref}")
if "\\emergencystretch" not in rt:
    rt = rt.replace("\\begin{document}", "\\begin{document}\n\\sloppy\\setlength{\\emergencystretch}{4em}")
rt = re.sub(r"\\texttt\{([^{}]+)\}", lambda m: "\\texttt{" + m.group(1).replace("\\_", "\\_\\allowbreak{}") + "}", rt)
resp.write_text(rt, encoding="utf-8", newline="\n")

# 3. Re-run final verified Overleaf ZIP + 5 PDFs builder
subprocess.run([sys.executable, "-W", "error", "-u", str(ROOT / "tools/v5_finalize_restored_overleaf.py")], cwd=str(ROOT), check=True)