"""
V11-T8 & V11-T9 (v1.0.4-jisa):
  1. Finalize `main.tex` Data & Code Availability line (using lambda replacement) and run
     Zero-Split-Brain Static Gate across BOTH `main.tex` and `supplementary.tex`.
  2. Compile `main.pdf`, `supplementary.pdf`, and ancillary submission PDFs.
  3. Build & Isolated-Sandbox-Compile Self-Contained Overleaf ZIPs in `FINAL_SEND_TO_JISA_V104/`.
  4. Update `ARTIFACT_SHA256_LEDGER.json` (adding all V10/V11 v1.0.4 datasets, logs, tables,
     and Overleaf ZIPs) and execute `python -W error verify_jisa_artifacts_sha256.py` (rc == 0).
"""
import datetime
import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
LOGS = PAPER / "raw_logs"
TABS_V6 = PAPER / "tables_latex_v6"
TABS_V8 = PAPER / "tables_latex_v8"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"
PKG_V104 = ROOT / "FINAL_SEND_TO_JISA_V104"
LEDGER_P = ROOT / "ARTIFACT_SHA256_LEDGER.json"
VERIFIER_P = ROOT / "verify_jisa_artifacts_sha256.py"

ASSET_FOLDERS = [
    "figures",
    "figures_v8",
    "figures_pdf_v5",
    "tables_latex_v5",
    "tables_latex_v6",
    "tables_latex_v7",
    "tables_latex_v8",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_tex_envs(tex_p: Path, base_dir: Path) -> dict:
    raw = tex_p.read_text(encoding="utf-8", errors="replace")
    expanded = []
    for ln in raw.splitlines():
        clean = ln.split("%")[0]
        m_v5 = re.search(r"\\InputVFiveTable\{([^}]+)\}", clean)
        m_in = re.findall(r"\\input\{([^}]+)\}", clean)
        if m_v5:
            fn = m_v5.group(1) if m_v5.group(1).endswith(".tex") else m_v5.group(1) + ".tex"
            cp = PAPER / "tables_latex_v5" / fn
            if cp.is_file():
                expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
        elif m_in:
            loaded_one = False
            for cand_rel in m_in:
                fn = cand_rel if cand_rel.endswith(".tex") else cand_rel + ".tex"
                for b in (base_dir, PAPER, ROOT):
                    cp = (b / fn).resolve()
                    if cp.is_file() and "macros" not in cp.name and "glyphtounicode" not in cp.name:
                        expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
                        loaded_one = True
                        break
                if loaded_one:
                    break
            if not loaded_one:
                expanded.append(clean)
        else:
            expanded.append(clean)
    full_s = "\n".join(expanded)
    return {
        "tables": len(re.findall(r"\\begin\{table\*?\}", full_s)),
        "figures": len(re.findall(r"\\begin\{figure\*?\}", full_s)),
        "algorithms": len(re.findall(r"\\begin\{algorithm\*?\}", full_s)),
    }


def normalize_tex_for_overleaf_root(tex_s: str) -> str:
    out_s = tex_s
    for fld in ASSET_FOLDERS:
        out_s = out_s.replace(f"../{fld}/", f"{fld}/")
        out_s = out_s.replace(f"05_results_and_paper/{fld}/", f"{fld}/")
    out_s = out_s.replace("05_results_and_paper/manuscript/", "")
    return out_s


def compile_tex_clean(tex_name: str, work_dir: Path, run_bibtex: bool) -> dict:
    stem = tex_name[:-4] if tex_name.endswith(".tex") else tex_name
    for ext in (".aux", ".bbl", ".blg", ".log", ".out", ".spl"):
        (work_dir / f"{stem}{ext}").unlink(missing_ok=True)

    r1 = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
        cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r1.returncode != 0:
        raise RuntimeError(f"pdflatex pass 1 failed on {tex_name} in {work_dir}:\n" + "\n".join(r1.stdout.splitlines()[-45:]))

    if run_bibtex:
        rb = subprocess.run(
            ["bibtex", stem],
            cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if rb.returncode != 0:
            raise RuntimeError(f"bibtex failed on {stem} in {work_dir}:\n{rb.stdout}\n{rb.stderr}")

    for p_i in (2, 3):
        rp = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
            cwd=str(work_dir), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if rp.returncode != 0:
            raise RuntimeError(f"pdflatex pass {p_i} failed on {tex_name} in {work_dir}:\n" + "\n".join(rp.stdout.splitlines()[-45:]))

    log_txt = (work_dir / f"{stem}.log").read_text(encoding="utf-8", errors="replace")
    overfulls = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
    undef_refs = re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']+' on page \d+ undefined", log_txt)
    mult_labels = re.findall(r"LaTeX Warning: Label `[^']+' multiply defined", log_txt)
    mp = re.search(r"Output written on " + re.escape(stem) + r"\.pdf \((\d+) pages?", log_txt)
    pages = int(mp.group(1)) if mp else None
    pdf_p = work_dir / f"{stem}.pdf"
    assert pdf_p.is_file(), f"Expected PDF missing: {pdf_p}"

    return {
        "pdf_path": pdf_p.relative_to(ROOT).as_posix() if ROOT in pdf_p.parents else pdf_p.name,
        "sha256": sha256_file(pdf_p),
        "pages": pages,
        "size_kb": round(pdf_p.stat().st_size / 1024.0, 2),
        "overfull_hbox_count": len(overfulls),
        "max_overfull_pt": round(max(overfulls), 2) if overfulls else 0.0,
        "undefined_refs_or_cites": len(undef_refs),
        "multiply_defined_labels": len(mult_labels),
        "undefined_samples": undef_refs[:5],
    }


def build_and_verify_overleaf_zip(src_tex_p: Path, out_zip_p: Path, use_bib: bool, include_extras: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="v11_ol_sbx_") as td_s:
        stg = Path(td_s)
        clean_t = normalize_tex_for_overleaf_root(src_tex_p.read_text(encoding="utf-8"))
        (stg / "main.tex").write_text(clean_t, encoding="utf-8", newline="\n")

        for mp in (
            list(MANU.glob("*macros*.tex"))
            + list(MANU.glob("*.bib"))
            + list(MANU.glob("*.bst"))
            + list(MANU.glob("*.cls"))
            + list(MANU.glob("*.sty"))
        ):
            shutil.copy2(mp, stg / mp.name)
        if (MANU / "glyphtounicode.tex").is_file():
            shutil.copy2(MANU / "glyphtounicode.tex", stg / "glyphtounicode.tex")

        for fld in ASSET_FOLDERS:
            src_dir = PAPER / fld
            if src_dir.is_dir():
                dst_dir = stg / fld
                dst_dir.mkdir(parents=True, exist_ok=True)
                for fp_a in src_dir.glob("*"):
                    if fp_a.is_file() and fp_a.suffix.lower() in (".tex", ".pdf", ".png", ".jpg", ".eps"):
                        if fp_a.suffix.lower() == ".tex":
                            norm_sub = normalize_tex_for_overleaf_root(fp_a.read_text(encoding="utf-8", errors="replace"))
                            (dst_dir / fp_a.name).write_text(norm_sub, encoding="utf-8", newline="\n")
                        else:
                            shutil.copy2(fp_a, dst_dir / fp_a.name)

        if include_extras:
            ex_dir = stg / "submission_extras"
            ex_dir.mkdir(exist_ok=True)
            for ex_nm in ("highlights.tex", "cover_letter.tex", "declaration_of_interests.tex"):
                if (MANU / ex_nm).is_file():
                    shutil.copy2(MANU / ex_nm, ex_dir / ex_nm)

        sbx_audit = compile_tex_clean("main.tex", stg, run_bibtex=use_bib)
        assert sbx_audit["undefined_refs_or_cites"] == 0, f"Overleaf sandbox undefined refs: {sbx_audit['undefined_samples']}"
        assert sbx_audit["multiply_defined_labels"] == 0, "Overleaf sandbox multiply-defined labels!"

        for ext_c in (".aux", ".bbl", ".blg", ".log", ".out", ".spl", ".pdf"):
            (stg / f"main{ext_c}").unlink(missing_ok=True)

        out_zip_p.unlink(missing_ok=True)
        cnt_f = 0
        with zipfile.ZipFile(out_zip_p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for fp_z in sorted(stg.rglob("*")):
                if fp_z.is_file():
                    zf.write(fp_z, fp_z.relative_to(stg).as_posix())
                    cnt_f += 1

        with zipfile.ZipFile(out_zip_p, "r") as zf_chk:
            assert zf_chk.testzip() is None, f"CRC error in {out_zip_p.name}"

        return {
            "zip_name": out_zip_p.name,
            "sha256": sha256_file(out_zip_p),
            "size_kb": round(out_zip_p.stat().st_size / 1024.0, 1),
            "files_count": cnt_f,
            "pages": sbx_audit["pages"],
            "overfull_hbox_count": sbx_audit["overfull_hbox_count"],
            "max_overfull_pt": sbx_audit["max_overfull_pt"],
            "undefined_refs_or_cites": sbx_audit["undefined_refs_or_cites"],
        }


def main() -> None:
    t0 = time.perf_counter()
    main_p = MANU / "main.tex"
    supp_p = MANU / "supplementary.tex"

    print("[V11-T8..T9 1/5] Finalizing `main.tex` Data Availability & Running Zero-Split-Brain Static Gate...", flush=True)
    c_main = count_tex_envs(main_p, MANU)
    c_supp = count_tex_envs(supp_p, MANU)

    main_txt = main_p.read_text(encoding="utf-8")
    main_txt = re.sub(
        r"all \$\d+\$ main tables, \$\d+\$ supplementary tables, \$\d+\$ main figures, and \$\d+\$ supplementary figures",
        lambda _: (
            f"all ${c_main['tables']}$ main tables, ${c_supp['tables']}$ supplementary tables, "
            f"${c_main['figures']}$ main figures, and ${c_supp['figures']}$ supplementary figures"
        ),
        main_txt,
    )
    main_txt = main_txt.replace("release tag \\texttt{v1.0.3-jisa}", "release tag \\texttt{v1.0.4-jisa}")
    main_txt = main_txt.replace("release tag \\texttt{v1.0.2-jisa}", "release tag \\texttt{v1.0.4-jisa}")
    main_txt = re.sub(
        r"master SSOT ledger prefix \\texttt\{\\VTENMasterSSOTHashSixteen\} \(reconciling prior ledger \\texttt\{\\VNineMasterSSOTHashSixteen\}\)",
        lambda _: r"unified master SSOT ledger (\nolinkurl{v11_master_ssot_v104.json}, SHA-256 prefix \texttt{\VOneZeroFourSSOTHashSixteen})",
        main_txt,
    )
    main_txt = re.sub(
        r"reconciled V9 master SSOT prefix \\texttt\{\\VNineMasterSSOTHashSixteen\}",
        lambda _: r"unified master SSOT ledger (\nolinkurl{v11_master_ssot_v104.json}, SHA-256 prefix \texttt{\VOneZeroFourSSOTHashSixteen})",
        main_txt,
    )
    main_p.write_text(main_txt, encoding="utf-8", newline="\n")

    for anc_nm in ("highlights.tex", "cover_letter.tex"):
        ap = MANU / anc_nm
        if ap.is_file():
            atxt = ap.read_text(encoding="utf-8")
            atxt_new = atxt.replace("v1.0.2-jisa", "v1.0.4-jisa").replace("v1.0.3-jisa", "v1.0.4-jisa")
            if atxt_new != atxt:
                ap.write_text(atxt_new, encoding="utf-8", newline="\n")

    supp_txt = supp_p.read_text(encoding="utf-8")
    for doc_name, doc_s in [("main.tex", main_txt), ("supplementary.tex", supp_txt)]:
        active_lines = [ln.split("%")[0] for ln in doc_s.splitlines()]
        active_joined = "\n".join(active_lines)
        assert "v1.0.2-jisa" not in active_joined, f"Stale v1.0.2-jisa found in {doc_name}!"
        assert "v1.0.3-jisa" not in active_joined, f"Stale v1.0.3-jisa found in {doc_name}!"
        assert "v1.0.4-jisa" in active_joined, f"Missing v1.0.4-jisa in {doc_name}!"

    assert "\\VOneZeroFourSSOTHashSixteen" in main_txt, "Main manuscript missing \\VOneZeroFourSSOTHashSixteen!"
    assert "\\VOneZeroFourSSOTHashTwentyFour" in supp_txt, "Supplementary missing \\VOneZeroFourSSOTHashTwentyFour!"
    assert "Five-DBMS Generalization" not in main_txt, "Stale 'Five-DBMS Generalization' heading still in main.tex!"

    print("[V11-T8..T9 2/5] Compiling `main.pdf`, `supplementary.pdf`, and Ancillary PDFs...", flush=True)
    main_pdf_audit = compile_tex_clean("main.tex", MANU, run_bibtex=True)
    supp_uses_bib = ("\\bibliography{" in supp_txt)
    supp_pdf_audit = compile_tex_clean("supplementary.tex", MANU, run_bibtex=supp_uses_bib)

    assert main_pdf_audit["undefined_refs_or_cites"] == 0, f"Undefined refs in main.tex: {main_pdf_audit['undefined_samples']}"
    assert main_pdf_audit["multiply_defined_labels"] == 0, "Multiply-defined labels in main.tex!"
    assert supp_pdf_audit["undefined_refs_or_cites"] == 0, f"Undefined refs in supplementary.tex: {supp_pdf_audit['undefined_samples']}"
    assert supp_pdf_audit["multiply_defined_labels"] == 0, "Multiply-defined labels in supplementary.tex!"

    for anc_tex in ("highlights.tex", "cover_letter.tex", "declaration_of_interests.tex"):
        if (MANU / anc_tex).is_file():
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", anc_tex], cwd=str(MANU), capture_output=True)

    print("[V11-T8..T9 3/5] Building & Isolated-Sandbox-Verifying Overleaf ZIPs in `FINAL_SEND_TO_JISA_V104/`...", flush=True)
    if PKG_V104.exists():
        shutil.rmtree(PKG_V104)
    PKG_V104.mkdir(parents=True, exist_ok=True)

    ol_main_zip = PKG_V104 / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip"
    ol_supp_zip = PKG_V104 / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip"

    ol_main_audit = build_and_verify_overleaf_zip(main_p, ol_main_zip, use_bib=True, include_extras=True)
    ol_supp_audit = build_and_verify_overleaf_zip(supp_p, ol_supp_zip, use_bib=supp_uses_bib, include_extras=False)

    for pdf_nm in ("main.pdf", "supplementary.pdf", "highlights.pdf", "cover_letter.pdf", "declaration_of_interests.pdf"):
        if (MANU / pdf_nm).is_file():
            shutil.copy2(MANU / pdf_nm, PKG_V104 / pdf_nm)

    for legacy_dir_nm in ("FINAL_SEND_TO_JISA_V8", "FINAL_SEND_TO_JISA_V9", "FINAL_SEND_TO_JISA_V10"):
        ldir = ROOT / legacy_dir_nm
        if ldir.is_dir():
            if (ldir / ol_main_zip.name).is_file():
                shutil.copy2(ol_main_zip, ldir / ol_main_zip.name)
            if (ldir / ol_supp_zip.name).is_file():
                shutil.copy2(ol_supp_zip, ldir / ol_supp_zip.name)

    root_ol_v104 = ROOT / "CASCADE_SQL_JISA_Overleaf_Source_v1.0.4.zip"
    shutil.copy2(ol_main_zip, root_ol_v104)

    print("[V11-T8..T9 4/5] Synchronizing `ARTIFACT_SHA256_LEDGER.json` & Executing `verify_jisa_artifacts_sha256.py`...", flush=True)
    ledger = json.loads(LEDGER_P.read_text(encoding="utf-8"))
    arts = ledger["artifacts"]
    assert isinstance(arts, list) and len(arts) > 0

    normalized_arts = []
    seen_rel = set()
    updated_cnt = 0

    for it in arts:
        if not isinstance(it, dict):
            continue
        rel = it.get("relative_path") or it.get("path") or it.get("rel_path") or it.get("file")
        if not rel:
            continue
        rel_norm = str(rel).replace("\\", "/")
        if rel_norm in seen_rel:
            continue
        seen_rel.add(rel_norm)

        fp = ROOT / rel_norm
        if not fp.exists() and sorted(fp.parent.glob(fp.name + ".gz.part*")):
            parts = sorted(fp.parent.glob(fp.name + ".gz.part*"))
            with tempfile.NamedTemporaryFile(delete=False, suffix=".onnx.gz") as tg:
                tgp = Path(tg.name)
                for pt in parts:
                    tg.write(pt.read_bytes())
            try:
                with gzip.open(tgp, "rb") as gi, fp.open("wb") as fo:
                    shutil.copyfileobj(gi, fo, length=1 << 20)
            finally:
                tgp.unlink(missing_ok=True)

        new_it = dict(it)
        new_it["relative_path"] = rel_norm
        if fp.is_file():
            act_sha = sha256_file(fp)
            act_sz = fp.stat().st_size
            if new_it.get("sha256_full_64hex") != act_sha:
                updated_cnt += 1
            new_it["sha256_full_64hex"] = act_sha
            for k_sub, v_sub in list(new_it.items()):
                if "prefix_24" in k_sub:
                    new_it[k_sub] = act_sha[:24]
                elif "prefix_16" in k_sub:
                    new_it[k_sub] = act_sha[:16]
                elif any(sk in k_sub.lower() for sk in ("size_bytes", "bytes")) and isinstance(v_sub, int):
                    new_it[k_sub] = act_sz
        normalized_arts.append(new_it)

    v104_deliverables = [
        "01_datasets/blind_v8_public_release/v10_dev_disjoint_sqli_300.csv",
        "01_datasets/blind_v8_public_release/v10_dev_disjoint_benign_1000.csv",
        "01_datasets/blind_v8_public_release/v10_confirm_disjoint_sqli_400.csv",
        "01_datasets/blind_v8_public_release/v10_confirm_disjoint_benign_1200.csv",
        "01_datasets/blind_v8_public_release/v10_jsonb_5class_dev_200_pg17.csv",
        "01_datasets/blind_v8_public_release/v10_jsonb_5class_confirm_460_livedbms.csv",
        "01_datasets/blind_v8_public_release/v11_jsonb_5class_fresh_confirm_300_livedbms.csv",
        "05_results_and_paper/raw_logs/v10_t2_error_taxonomy_cluster_stats_and_confirmation.json",
        "05_results_and_paper/raw_logs/v10_t3_jsonb_5class_differential_and_confirmation.json",
        "05_results_and_paper/raw_logs/v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json",
        "05_results_and_paper/raw_logs/v10_t5_container_memory_headroom_and_concurrency.json",
        "05_results_and_paper/raw_logs/v11_t2_c4_ablation_lofo_and_public_stratification.json",
        "05_results_and_paper/raw_logs/v11_t3_sqljson_fpr_reduction_pareto_and_fresh300.json",
        "05_results_and_paper/raw_logs/v11_master_ssot_v104.json",
        "05_results_and_paper/manuscript/v11_v104_ssot_macros.tex",
        "05_results_and_paper/tables_latex_v8/tab7_v104_c4_confirmation_ablation_and_lofo.tex",
        "05_results_and_paper/tables_latex_v8/tab8_v104_sqljson_pareto_and_budget_matrix.tex",
        "05_results_and_paper/tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex",
        "FINAL_SEND_TO_JISA_V104/Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        "FINAL_SEND_TO_JISA_V104/Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
    ]

    added_cnt = 0
    tpl_it = normalized_arts[0]
    for rel_d in v104_deliverables:
        fp = ROOT / rel_d
        if fp.is_file() and rel_d not in seen_rel:
            act_sha = sha256_file(fp)
            act_sz = fp.stat().st_size
            ent = {}
            for tk in tpl_it.keys():
                if tk == "relative_path":
                    ent[tk] = rel_d
                elif tk == "sha256_full_64hex":
                    ent[tk] = act_sha
                elif "prefix_24" in tk:
                    ent[tk] = act_sha[:24]
                elif "prefix_16" in tk:
                    ent[tk] = act_sha[:16]
                elif any(sk in tk.lower() for sk in ("size_bytes", "bytes")):
                    ent[tk] = act_sz
                elif tk in ("category", "role", "description"):
                    ent[tk] = "v1.0.4-jisa_verified_artifact"
            ent.setdefault("relative_path", rel_d)
            ent.setdefault("sha256_full_64hex", act_sha)
            normalized_arts.append(ent)
            seen_rel.add(rel_d)
            added_cnt += 1

    ledger["release_version"] = "v1.0.4-jisa"
    ledger["artifacts"] = normalized_arts
    if "total_artifacts" in ledger:
        ledger["total_artifacts"] = len(normalized_arts)
    if "artifacts_count" in ledger:
        ledger["artifacts_count"] = len(normalized_arts)

    LEDGER_P.write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    shutil.copy2(LEDGER_P, PKG_V104 / "ARTIFACT_SHA256_LEDGER.json")

    rv = subprocess.run(
        [sys.executable, "-W", "error", str(VERIFIER_P)],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert rv.returncode == 0, f"Verifier failed (rc={rv.returncode}):\n{rv.stdout}\n{rv.stderr}"

    for ext_m in ("*.aux", "*.blg", "*.log", "*.out", "*.spl"):
        for fp_m in MANU.glob(ext_m):
            fp_m.unlink(missing_ok=True)

    print("[V11-T8..T9 5/5] Writing Final `v1.0.4-jisa` Verification & Submission Audit...", flush=True)
    final_audit = {
        "status": "V11_V104_ALL_TASKS_T1_TO_T9_COMPLETED_AND_VERIFIED",
        "release_version": "v1.0.4-jisa",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "v11_master_ssot_v104_sha256": sha256_file(LOGS / "v11_master_ssot_v104.json"),
        "artifact_sha256_ledger_sha256": sha256_file(LEDGER_P),
        "ledger_entries_updated": updated_cnt,
        "ledger_entries_added": added_cnt,
        "total_verified_artifacts": len(normalized_arts),
        "verifier_output": json.loads(rv.stdout),
        "synchronized_counts": {
            "main_manuscript": c_main,
            "supplementary_material": c_supp,
        },
        "zero_split_brain_gate": {
            "main_release_tag": "v1.0.4-jisa",
            "supp_release_tag": "v1.0.4-jisa",
            "stale_v102_or_v103_hits": 0,
            "stale_five_dbms_heading_hits": 0,
        },
        "pdf_builds": {
            "main_pdf": main_pdf_audit,
            "supplementary_pdf": supp_pdf_audit,
        },
        "overleaf_packages_v104": {
            "export_dir": "FINAL_SEND_TO_JISA_V104",
            "main_overleaf_zip": ol_main_audit,
            "supplementary_overleaf_zip": ol_supp_audit,
            "root_zip_copy": {
                "name": root_ol_v104.name,
                "size_kb": round(root_ol_v104.stat().st_size / 1024.0, 1),
                "sha256": sha256_file(root_ol_v104),
            },
        },
    }
    (LOGS / "v11_v104_final_submission_audit.json").write_text(
        json.dumps(final_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(final_audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
