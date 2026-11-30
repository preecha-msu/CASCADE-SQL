import re
from pathlib import Path

V4_TAB = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v4\05_results_and_paper\tables_latex_v4")
V5_TAB = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5\05_results_and_paper\tables_latex_v5")

restored = {}
for v4_f in sorted(V4_TAB.glob("*.tex")):
    v5_f = V5_TAB / v4_f.name.replace("_v4_", "_v5_")
    v4_lbls = [
        l.replace("tab:v4_", "tab:v5_").replace("alg:v4_", "alg:v5_").replace("tab:v3_", "tab:v5_").replace("alg:v3_", "alg:v5_")
        for l in re.findall(r"\\label\{([^}]+)\}", v4_f.read_text(encoding="utf-8"))
    ]
    txt = v5_f.read_text(encoding="utf-8")
    cur_lbls = set(re.findall(r"\\label\{([^}]+)\}", txt))
    missing = [l for l in v4_lbls if l not in cur_lbls]
    if missing:
        extra = "".join(f"\\label{{{l}}}" for l in missing)
        txt = re.sub(r"(\\label\{[^}]+\})", lambda m, ex=extra: m.group(1) + ex, txt, count=1)
        v5_f.write_text(txt, encoding="utf-8", newline="\n")
        restored[v5_f.name] = missing

print("Restored alias labels:", restored)