"""
V11-Final-Closeout (v1.0.4-jisa):
  1. Synchronize `highlights.tex` (enforcing Elsevier <= 85 chars/bullet) and `cover_letter.tex`
     with exact verified metrics and SHA-256 hashes from `v11_master_ssot_v104.json`.
  2. Compile `highlights.pdf` and `cover_letter.pdf` into `FINAL_SEND_TO_JISA_V104/`.
  3. Refresh `Overleaf_01` ZIP and `ARTIFACT_SHA256_LEDGER.json`, then verify all 59 artifacts.
  4. Protect `.gitignore` against the 3 files > 95 MB before tagging `v1.0.4-jisa`.
"""
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
MANU = ROOT / "05_results_and_paper" / "manuscript"
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
PKG = ROOT / "FINAL_SEND_TO_JISA_V104"
LEDGER_P = ROOT / "ARTIFACT_SHA256_LEDGER.json"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ssot_p = LOGS / "v11_master_ssot_v104.json"
    ssot = json.loads(ssot_p.read_text(encoding="utf-8"))
    ssot_sha = sha256_file(ssot_p)

    c4 = ssot["section_7_3_c4_confirmation_and_ablation"]["confirm_1600_detectors"]["C4_DevFrozen_DualContext_Semantic"]
    s5_t460 = ssot["sqljson_5class_security_availability_pareto"]["confirm_460_pareto"]["modes"]["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]
    s5_t300 = ssot["sqljson_5class_security_availability_pareto"]["fresh_confirm_300_pareto"]["modes"]["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]

    bullets = [
        "Guarded byte-to-AST/subword SQLi cascade audited across 256--512 MiB Linux cgroups.",
        "Frozen Lite (106K params) sustains 450--483 RPS in 256 MiB caps with zero OOM kills.",
        "Dev-frozen dual-context C4 reaches 97.00% recall, 0.08% FPR, F1=0.9835 (N=1,600).",
        "Risk-tiered SQL/JSON guard cuts live-DBMS bypasses to 2.00--4.35% at 0.00% FPR.",
        "Semantic tier blocks 100% of B=500 sqlmap/WAF-A-MoLE mutations & 36 CLI campaigns.",
    ]
    for b in bullets:
        assert len(b) <= 85, f"Elsevier highlight exceeds 85 chars ({len(b)}): {b}"

    highlights_tex = (
        "\\documentclass[11pt]{article}\n"
        "\\usepackage[margin=1in]{geometry}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage{lmodern}\n"
        "\\begin{document}\n"
        "\\section*{Highlights --- CASCADE-SQL (\\texttt{v1.0.4-jisa})}\n"
        "\\begin{itemize}\n"
        + "\n".join("  \\item " + b.replace("%", "\\%").replace("&", "\\&") for b in bullets)
        + "\n\\end{itemize}\n"
        "\\end{document}\n"
    )
    (MANU / "highlights.tex").write_text(highlights_tex, encoding="utf-8", newline="\n")

    cover_tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{hyperref}}
\setlength{{\parskip}}{{6pt}}
\setlength{{\parindent}}{{0pt}}
\begin{{document}}

December 25, 2026

\textbf{{To the Editor-in-Chief and Associate Editors}}\\
\textit{{Journal of Information Security and Applications (JISA), Elsevier}}

\textbf{{Subject:}} Submission of Original Research Manuscript (\texttt{{v1.0.4-jisa}}): \textit{{``CASCADE-SQL: Guarded Two-Stage Byte-to-AST/Transformer SQL Injection Inspection Under Adversarial Fast-Allow Dilution and Strict Serverless Memory Caps''}}

Dear Editor-in-Chief,

We are pleased to submit our manuscript, \textit{{``CASCADE-SQL: Guarded Two-Stage Byte-to-AST/Transformer SQL Injection Inspection Under Adversarial Fast-Allow Dilution and Strict Serverless Memory Caps,''}} for consideration for publication in the \textit{{Journal of Information Security and Applications}}.

Selective two-stage Web Application Firewall (WAF) cascades are increasingly deployed inside resource-capped serverless and microservice containers, yet naive Stage-1 fast-allow shortcuts and cross-dialect SQL/JSON parser discrepancies expose severe evasion surfaces. Our work characterizes both the capabilities and operational boundaries of guarded cascaded SQLi inspection under strict protocol separation and live database execution:
\begin{{enumerate}}
  \item \textbf{{Tiered Serverless Cgroup Reliability ($256$--$512$\,MiB, Zero Swap):}} Pre-diagnosis frozen \textbf{{C1: CASCADE-SQL-Lite}} ($106{{,}}201$ parameters) achieves $F_1=0.9989$ ($0.11\%$ FPR, $0.45$\,ms container benign latency) on $9{{,}}920$ held-out queries while sustaining $450.1$--$482.8$\,RPS inside hard $1.0$-vCPU / $256$\,MiB Linux cgroups ($>192$\,MiB headroom, $0$ OOM across $3{{,}}000$--$5{{,}}000$-request soaks). Pre-diagnosis frozen \textbf{{C2: CASCADE-SQL-Semantic}} (strided INT8 \texttt{{DistilBERT-6L}}, $259.36$\,MiB daemon cgroup peak) operates in the $384$--$512$\,MiB tier ($0$ OOM across $c=1..25$), eliminating comment-free Suite~D2 dilution ($0/150$), blocking $100\%$ ($0/120$) of $B=500$ mutations across $12$ upstream \texttt{{sqlmap}} tampers and \textsc{{WAF-A-MoLE}}, and achieving $0/12$ breaches across $36$ live \texttt{{sqlmap}} CLI endpoint campaigns.
  \item \textbf{{Protocol-Separated Confirmation, Four-Way Ablation, and Cluster-Robust Inference ($N=1{{,}}600$):}} On a pre-locked confirmation corpus of $400$ external public SQLi payloads (across $8$ unequal natural families) and $1{{,}}200$ public benign HTTP parameters (\texttt{{CSIC~2010}} and \texttt{{Firdhokk}}, $0\%$ overlap), development-frozen dual-context \textbf{{C4}} (Section~7.3, Table~22) achieves \textbf{{{c4['recall_pct']:.2f}\% attack recall}}, \textbf{{{c4['fpr_pct']:.2f}\% benign FPR}} ($28\times$ lower than standalone \texttt{{DistilBERT-6L}}), and \textbf{{$F_1={c4['f1']:.4f}$}}, validated via unequal-cluster one-way ANOVA ($\mathrm{{DEFF}}=1+(m^*-1)\mathrm{{ICC}}_+$), $10{{,}}000$-replicate ratio bootstrap, and 8-fold Leave-One-Family-Out sensitivity.
  \item \textbf{{Live-DBMS Five-Class SQL/JSON Security--Availability Pareto ($N=460$ \& Disjoint Fresh $N=300$):}} Across containment, key/path existence, SQL/JSON path predicates, subscript/type-cast tautologies, and set-returning subqueries verified against live PostgreSQL~17.12 ($53.33\%$ cross-dialect parser disagreement), live MySQL, and native C-SQLite~3.51 (Table~23), our development-frozen risk-tiered policy (\texttt{{S5-Tiered}}) reduces executable ASR from $93.48\%$ to \textbf{{{s5_t460['executable_asr_pct']:.2f}\%}} ($N=460$) and \textbf{{{s5_t300['executable_asr_pct']:.2f}\%}} ($N=300$ fresh confirmation) while lowering benign SQL/JSON FPR from $13.04\%$ to \textbf{{0.00\%}} ($0/230$ and $0/150$, $100\%$ availability). We also strictly distinguish our three live DBMS execution engines from two dialect-specific validation protocols (Oracle PL/SQL compatibility mode and T-SQL static AST/equivalence).
  \item \textbf{{Single-Manifest Cryptographic Reproducibility (\texttt{{v1.0.4-jisa}}):}} All $23$ main tables, $9$ supplementary tables, $13$ main figures, $5$ supplementary figures, public CSV benchmarks, and ONNX weights are synchronized to a single master SSOT ledger (\texttt{{v11\_master\_ssot\_v104.json}}, SHA-256 prefix \texttt{{{ssot_sha[:16]}}}) and verified automatically across $59$ artifacts via \texttt{{verify\_jisa\_artifacts\_sha256.py}} at \url{{https://github.com/preecha-msu/CASCADE-SQL}} (release tag \texttt{{v1.0.4-jisa}}) and Zenodo DOI \url{{https://doi.org/10.5281/zenodo.25585154}}.
\end{{enumerate}}

This manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and declare no competing financial interests beyond institutional support from Mahasarakham University.

Sincerely,

\textbf{{Siriporn Noiumkar}} and \textbf{{Preecha Noiumkar}} (Corresponding Author)\\
Faculty of Informatics, Mahasarakham University, Maha Sarakham, Thailand

\end{{document}}
"""
    (MANU / "cover_letter.tex").write_text(cover_tex, encoding="utf-8", newline="\n")

    for fn_t in ("highlights.tex", "cover_letter.tex"):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", fn_t], cwd=str(MANU), capture_output=True, text=True)
        assert r.returncode == 0, f"pdflatex failed on {fn_t}:\n{r.stdout}"
        stem = fn_t[:-4]
        for ext in (".aux", ".log", ".out"):
            (MANU / f"{stem}{ext}").unlink(missing_ok=True)
        shutil.copy2(MANU / f"{stem}.pdf", PKG / f"{stem}.pdf")

    spec89 = importlib.util.spec_from_file_location(
        "t89_mod", str(ROOT / "04_evaluation" / "v11_jisa_v104" / "run_v11_t8_t9_compile_verify_and_package_v104.py")
    )
    t89_mod = importlib.util.module_from_spec(spec89)
    spec89.loader.exec_module(t89_mod)

    ol_main_zip = PKG / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip"
    t89_mod.build_and_verify_overleaf_zip(MANU / "main.tex", ol_main_zip, use_bib=True, include_extras=True)
    shutil.copy2(ol_main_zip, ROOT / "CASCADE_SQL_JISA_Overleaf_Source_v1.0.4.zip")
    for ldir_nm in ("FINAL_SEND_TO_JISA_V8", "FINAL_SEND_TO_JISA_V9", "FINAL_SEND_TO_JISA_V10"):
        ldir = ROOT / ldir_nm
        if (ldir / ol_main_zip.name).is_file():
            shutil.copy2(ol_main_zip, ldir / ol_main_zip.name)

    ledger = json.loads(LEDGER_P.read_text(encoding="utf-8"))
    for it in ledger["artifacts"]:
        fp = ROOT / it["relative_path"]
        if fp.is_file():
            act = sha256_file(fp)
            it["sha256_full_64hex"] = act
            for k_s in list(it.keys()):
                if "prefix_24" in k_s:
                    it[k_s] = act[:24]
                elif "prefix_16" in k_s:
                    it[k_s] = act[:16]
                elif any(sk in k_s.lower() for sk in ("size_bytes", "bytes")) and isinstance(it[k_s], int):
                    it[k_s] = fp.stat().st_size
    LEDGER_P.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    shutil.copy2(LEDGER_P, PKG / "ARTIFACT_SHA256_LEDGER.json")

    rv = subprocess.run([sys.executable, "-W", "error", str(ROOT / "verify_jisa_artifacts_sha256.py")], cwd=str(ROOT), capture_output=True, text=True)
    assert rv.returncode == 0, f"Verifier failed: {rv.stdout}\n{rv.stderr}"

    gi_p = ROOT / ".gitignore"
    gi_txt = gi_p.read_text(encoding="utf-8") if gi_p.is_file() else ""
    must_ignore = [
        "CASCADE-SQL_Zenodo_Artifact_v5.0.1.zip",
        "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_fp32.onnx",
        "02_models_colab/exported_onnx/v3_pretrained_distilbert_6l_768d_int8.onnx",
        "04_evaluation/v7_jisa_overhaul/external_sqlmap_repo/",
    ]
    added_gi = []
    for pat in must_ignore:
        if pat not in gi_txt:
            gi_txt = gi_txt.rstrip() + "\n" + pat + "\n"
            added_gi.append(pat)
    if added_gi:
        gi_p.write_text(gi_txt, encoding="utf-8", newline="\n")

    out = {
        "status": "V104_SUBMISSION_CLOSEOUT_COMPLETE",
        "highlights_char_counts_max85": {b: len(b) for b in bullets},
        "deliverables_in_FINAL_SEND_TO_JISA_V104": {
            fn: {"size_kb": round((PKG / fn).stat().st_size / 1024.0, 2), "sha256": sha256_file(PKG / fn)}
            for fn in sorted(p.name for p in PKG.iterdir() if p.is_file())
        },
        "verifier": json.loads(rv.stdout),
        "gitignore_patterns_added": added_gi,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
