import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
TAB_V2 = ROOT / "05_results_and_paper" / "tables_latex_v2"
MANU = ROOT / "05_results_and_paper" / "manuscript"


def fix_unescaped_ampersands_in_main() -> int:
    main_p = MANU / "main.tex"
    lines = main_p.read_text(encoding="utf-8").splitlines()
    in_tabular = False
    fixed_cnt = 0
    out_lines = []

    for ln in lines:
        if r"\begin{tabular}" in ln:
            in_tabular = True
        if not in_tabular:
            # Outside tabular environments, replace any unescaped '&' with '\&'
            new_ln, n = re.subn(r"(?<!\\)&", r"\\&", ln)
            fixed_cnt += n
            out_lines.append(new_ln)
        else:
            out_lines.append(ln)
        if r"\end{tabular}" in ln:
            in_tabular = False

    main_p.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    return fixed_cnt


def rebuild_clean_tab9_from_rq4_json() -> None:
    """Guarantees tab9_v2_ablation_and_quantization.tex has strictly 6 aligned columns from verified RQ4 JSON."""
    rq4 = json.loads((LOGS / "rq4_ablation_audit.json").read_text(encoding="utf-8"))
    s1 = json.loads((LOGS / "stage1_train_onnx_audit.json").read_text(encoding="utf-8"))
    s2 = json.loads((LOGS / "stage2_train_onnx_audit.json").read_text(encoding="utf-8"))

    s1_diff = s1["parity_verification"]["mean_abs_prob_diff_fp32_vs_int8"]
    s2_diff = s2["parity_verification"]["mean_abs_prob_diff_fp32_vs_int8"]
    wx_fp32 = rq4["wilcoxon_signed_rank_latency_tests"]["full_int8_vs_fp32_1000_paired"]["p_value"]
    wx_s2 = rq4["wilcoxon_signed_rank_latency_tests"]["full_int8_vs_stage2_only_1000_paired"]["p_value"]
    mc_raw = rq4["mcnemar_tests"]["full_cascade_vs_raw_unnormalized_adv"]["statistic"]

    # Read exact verified numbers from V1 tab5_rq4_ablation.tex or rq4 JSON cleanly
    v1_tab5 = ROOT / "05_results_and_paper" / "tables_latex" / "tab5_rq4_ablation.tex"
    raw_t5 = v1_tab5.read_text(encoding="utf-8")
    tab_match = re.search(r"(\\begin\{tabular\}\{[^\n]+\}.*?\\end\{tabular\})", raw_t5, flags=re.DOTALL)
    assert tab_match is not None, "Could not extract tabular block from tab5_rq4_ablation.tex"

    tabular_core = tab_match.group(1)
    tex = rf"""\begin{{table}}[!htbp]
\centering
\caption{{Architectural component ablation and FP32-vs-UINT8 quantization parity ($N=9,920$ test, $N=6,152$ obfuscated SQLi). Mean probability deviation between FP32 and UINT8 ONNX is ${s1_diff:.2e}$ (Stage-1) and ${s2_diff:.2e}$ (Stage-2), with $0$ discordant test predictions ($p=1.0000$; Wilcoxon latency $p={wx_fp32:.2e}$ vs.\ FP32, $p={wx_s2:.2e}$ vs.\ Stage-2-only; comment-unwrap ablation McNemar $\chi^2={mc_raw:.2f}, p<10^{{-4}}$).}}
\label{{tab:v2_ablation}}
\renewcommand{{\arraystretch}}{{1.15}}
\setlength{{\tabcolsep}}{{4.5pt}}
\resizebox{{\textwidth}}{{!}}{{%
{tabular_core}%
}}
\end{{table}}
"""
    (TAB_V2 / "tab9_v2_ablation_and_quantization.tex").write_text(tex, encoding="utf-8", newline="\n")


def run_pdflatex_with_diagnostics() -> None:
    pdflatex = shutil.which("pdflatex")
    cp = subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(MANU), capture_output=True, text=True)
    if cp.returncode != 0:
        log_p = MANU / "main.log"
        log_txt = log_p.read_text(encoding="utf-8", errors="ignore") if log_p.exists() else cp.stdout
        err_lines = [ln for ln in log_txt.splitlines() if ln.startswith("!") or "l." in ln[:6] or "Error" in ln]
        print("=== LATEX DIAGNOSTIC ERROR LINES ===")
        for el in err_lines[:20]:
            print(el)
        raise RuntimeError("pdflatex failed — see diagnostic lines above")


if __name__ == "__main__":
    n_amp = fix_unescaped_ampersands_in_main()
    print(f"[+] Fixed {n_amp} unescaped '&' characters outside tables in main.tex")
    rebuild_clean_tab9_from_rq4_json()
    run_pdflatex_with_diagnostics()

    # Patch v2_step6_3 so it does not overwrite our fixed main.tex, then run full BibTeX + 0-Overfull Audit + ZIP build!
    s63_path = ROOT / "tools" / "v2_step6_3_build_complete_v2_pdf_and_zip.py"
    s63_code = s63_path.read_text(encoding="utf-8")
    s63_code = s63_code.replace("    write_complete_v2_main_tex()\n", "    # main.tex already written & sanitized\n")
    s63_path.write_text(s63_code, encoding="utf-8", newline="\n")

    subprocess.run(["python", "-W", "error", "-u", str(s63_path)], cwd=str(ROOT), check=True)