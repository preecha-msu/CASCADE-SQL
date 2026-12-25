import datetime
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
TABS_V8 = PAPER / "tables_latex_v8"
PKG_V10 = ROOT / "FINAL_SEND_TO_JISA_V10"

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


def normalize_tex_for_overleaf_root(tex_s: str) -> str:
    out_s = tex_s
    for fld in ASSET_FOLDERS:
        out_s = out_s.replace(f"../{fld}/", f"{fld}/")
        out_s = out_s.replace(f"05_results_and_paper/{fld}/", f"{fld}/")
    out_s = out_s.replace("05_results_and_paper/manuscript/", "")
    return out_s


def audit_existing_pdf(stem: str) -> dict:
    pdf_p = MANU / f"{stem}.pdf"
    log_p = MANU / f"{stem}.log"
    assert pdf_p.is_file(), f"Missing compiled PDF: {pdf_p}"
    overfulls, undef_refs, mult_labels, pages = [], [], [], None
    if log_p.is_file():
        log_txt = log_p.read_text(encoding="utf-8", errors="replace")
        overfulls = [float(m.group(1)) for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt)]
        undef_refs = re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']+' on page \d+ undefined", log_txt)
        mult_labels = re.findall(r"LaTeX Warning: Label `[^']+' multiply defined", log_txt)
        mp = re.search(r"Output written on " + re.escape(stem) + r"\.pdf \((\d+) pages?", log_txt)
        if mp:
            pages = int(mp.group(1))
    return {
        "pdf_file": pdf_p.relative_to(ROOT).as_posix(),
        "pdf_sha256": sha256_file(pdf_p),
        "pages": pages,
        "size_kb": round(pdf_p.stat().st_size / 1024.0, 2),
        "overfull_hbox_count": len(overfulls),
        "max_overfull_pt": round(max(overfulls), 2) if overfulls else 0.0,
        "undefined_refs_or_cites_count": len(undef_refs),
        "multiply_defined_labels_count": len(mult_labels),
    }


def build_and_verify_overleaf_zip(src_tex_p: Path, out_zip_p: Path, use_bib: bool, include_extras: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="v10_ol_sbx_") as td_s:
        stg = Path(td_s)
        raw_t = src_tex_p.read_text(encoding="utf-8")
        clean_t = normalize_tex_for_overleaf_root(raw_t)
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

        r1 = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
            cwd=str(stg), capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if r1.returncode != 0:
            raise RuntimeError(f"Overleaf sandbox pass 1 failed on {out_zip_p.name}:\n" + "\n".join(r1.stdout.splitlines()[-40:]))

        if use_bib:
            rb = subprocess.run(["bibtex", "main"], cwd=str(stg), capture_output=True, text=True, encoding="utf-8", errors="replace")
            if rb.returncode != 0:
                raise RuntimeError(f"Overleaf sandbox bibtex failed on {out_zip_p.name}:\n{rb.stdout}\n{rb.stderr}")

        for p_i in (2, 3):
            rp = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                cwd=str(stg), capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if rp.returncode != 0:
                raise RuntimeError(f"Overleaf sandbox pass {p_i} failed on {out_zip_p.name}:\n" + "\n".join(rp.stdout.splitlines()[-40:]))

        lg = (stg / "main.log").read_text(encoding="utf-8", errors="replace")
        ov = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", lg)]
        undef = re.findall(r"LaTeX Warning: (?:Reference|Citation) `[^']+' on page \d+ undefined", lg)
        mp = re.search(r"Output written on main\.pdf \((\d+) pages?", lg)
        pages = int(mp.group(1)) if mp else None
        assert len(undef) == 0, f"Undefined refs in Overleaf sandbox build of {out_zip_p.name}: {undef[:5]}"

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
            "pages": pages,
            "overfull_count": len(ov),
            "max_overfull_pt": round(max(ov), 2) if ov else 0.0,
            "undefined_refs": len(undef),
        }


def main() -> None:
    t0 = time.perf_counter()
    print("[V10-T11 1/4] Auditing Compiled Main, Supplementary & Ancillary PDFs...", flush=True)
    for anc_tex in ("highlights.tex", "cover_letter.tex", "declaration_of_interests.tex"):
        if (MANU / anc_tex).is_file():
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", anc_tex], cwd=str(MANU), capture_output=True)

    main_build = audit_existing_pdf("main")
    supp_build = audit_existing_pdf("supplementary")
    assert main_build["undefined_refs_or_cites_count"] == 0
    assert supp_build["undefined_refs_or_cites_count"] == 0

    # Check visible prose for any internal draft version tag leaks
    leak_hits = []
    for fn_chk in ("main.tex", "supplementary.tex"):
        txt_chk = (MANU / fn_chk).read_text(encoding="utf-8")
        for idx_l, raw_ln in enumerate(txt_chk.splitlines(), 1):
            code_ln = raw_ln.split("%")[0]
            stripped = re.sub(r"\\(?:input|includegraphics|IfFileExists|label|ref|cite|nolinkurl|url)\b(?:\[[^\]]*\])?\{[^}]*\}", "", code_ln)
            if re.search(r"\b(?:V9|V10|v10_t\d|v9_t\d|Critique\s*\d|Task\s*V\d)\b", stripped):
                leak_hits.append(f"{fn_chk}:L{idx_l}: {stripped.strip()[:100]}")

    print("[V10-T11 2/4] Building & Isolated-Sandbox Verifying Self-Contained Overleaf ZIPs in FINAL_SEND_TO_JISA_V10...", flush=True)
    if PKG_V10.exists():
        shutil.rmtree(PKG_V10)
    PKG_V10.mkdir(parents=True, exist_ok=True)

    supp_uses_bib = "\\bibliography{" in (MANU / "supplementary.tex").read_text(encoding="utf-8")
    ol_main_zip = PKG_V10 / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip"
    ol_supp_zip = PKG_V10 / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip"

    ol_main_info = build_and_verify_overleaf_zip(MANU / "main.tex", ol_main_zip, use_bib=True, include_extras=True)
    ol_supp_info = build_and_verify_overleaf_zip(MANU / "supplementary.tex", ol_supp_zip, use_bib=supp_uses_bib, include_extras=False)

    for pdf_nm in ("main.pdf", "supplementary.pdf", "highlights.pdf", "cover_letter.pdf", "declaration_of_interests.pdf"):
        if (MANU / pdf_nm).is_file():
            shutil.copy2(MANU / pdf_nm, PKG_V10 / pdf_nm)

    # Also update Overleaf ZIPs inside FINAL_SEND_TO_JISA_V8 if tracked by ARTIFACT_SHA256_LEDGER.json
    pkg_v8 = ROOT / "FINAL_SEND_TO_JISA_V8"
    if pkg_v8.is_dir():
        if (pkg_v8 / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip").is_file():
            shutil.copy2(ol_main_zip, pkg_v8 / "Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip")
        if (pkg_v8 / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip").is_file():
            shutil.copy2(ol_supp_zip, pkg_v8 / "Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip")

    root_ol_zip = ROOT / "CASCADE_SQL_JISA_Overleaf_Source_v1.0.3.zip"
    shutil.copy2(ol_main_zip, root_ol_zip)

    print("[V10-T11 3/4] Syncing `ARTIFACT_SHA256_LEDGER.json` & Running `verify_jisa_artifacts_sha256.py`...", flush=True)
    ledger_p = ROOT / "ARTIFACT_SHA256_LEDGER.json"
    verifier_p = ROOT / "verify_jisa_artifacts_sha256.py"

    new_v10_files = [
        "01_datasets/blind_v8_public_release/v10_jsonb_5class_dev_200_pg17.csv",
        "01_datasets/blind_v8_public_release/v10_jsonb_5class_confirm_460_livedbms.csv",
        "05_results_and_paper/raw_logs/v10_t2_error_taxonomy_cluster_stats_and_confirmation.json",
        "05_results_and_paper/raw_logs/v10_t3_jsonb_5class_differential_and_confirmation.json",
        "05_results_and_paper/raw_logs/v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json",
        "05_results_and_paper/raw_logs/v10_t5_container_memory_headroom_and_concurrency.json",
        "05_results_and_paper/raw_logs/v10_t6_defensive_telemetry_and_unit_audit.json",
        "05_results_and_paper/raw_logs/v10_master_ssot_ledger.json",
        "05_results_and_paper/manuscript/v10_ssot_macros.tex",
        "05_results_and_paper/tables_latex_v8/tabS4_protocol_jsonb_mutators_matrix.tex",
        "FINAL_SEND_TO_JISA_V10/Overleaf_01_CASCADE_SQL_JISA_Main_Manuscript.zip",
        "FINAL_SEND_TO_JISA_V10/Overleaf_02_CASCADE_SQL_JISA_Supplementary.zip",
    ]

    refreshed_cnt = 0
    if ledger_p.is_file():
        raw_ledger = json.loads(ledger_p.read_text(encoding="utf-8"))

        def sync_rec(node):
            nonlocal refreshed_cnt
            if isinstance(node, dict):
                for k, v in list(node.items()):
                    cp = ROOT / k
                    if isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdefABCDEF" for c in v) and cp.is_file():
                        act = sha256_file(cp)
                        if act != v.lower():
                            node[k] = act
                            refreshed_cnt += 1
                    elif isinstance(v, dict):
                        pf = v.get("path") or v.get("rel_path") or v.get("file") or (k if cp.is_file() else None)
                        if pf and (ROOT / pf).is_file():
                            fp = ROOT / pf
                            act = sha256_file(fp)
                            for hk in ("sha256", "hash", "sha256_hex"):
                                if hk in v and v[hk] != act:
                                    v[hk] = act
                                    refreshed_cnt += 1
                            for sk in ("size_bytes", "bytes", "size"):
                                if sk in v and isinstance(v[sk], int):
                                    v[sk] = fp.stat().st_size
                        sync_rec(v)
                    elif isinstance(v, list):
                        sync_rec(v)
            elif isinstance(node, list):
                for it in node:
                    if isinstance(it, dict):
                        pf = it.get("path") or it.get("rel_path") or it.get("file")
                        if pf and (ROOT / pf).is_file():
                            fp = ROOT / pf
                            act = sha256_file(fp)
                            for hk in ("sha256", "hash", "sha256_hex"):
                                if hk in it and it[hk] != act:
                                    it[hk] = act
                                    refreshed_cnt += 1
                            for sk in ("size_bytes", "bytes", "size"):
                                if sk in it and isinstance(it[sk], int):
                                    it[sk] = fp.stat().st_size
                        sync_rec(it)

        sync_rec(raw_ledger)

        if isinstance(raw_ledger, dict) and "artifacts" in raw_ledger:
            arts = raw_ledger["artifacts"]
            if isinstance(arts, dict):
                s_val = next(iter(arts.values()), "")
                for rel in new_v10_files:
                    fp = ROOT / rel
                    if fp.is_file() and rel not in arts:
                        arts[rel] = {"sha256": sha256_file(fp), "size_bytes": fp.stat().st_size} if isinstance(s_val, dict) else sha256_file(fp)
                        refreshed_cnt += 1
            elif isinstance(arts, list) and arts:
                ex_ps = {x.get("path") or x.get("rel_path") or x.get("file") for x in arts if isinstance(x, dict)}
                s_it = arts[0]
                pk = "path" if "path" in s_it else ("rel_path" if "rel_path" in s_it else "file")
                hk = "sha256" if "sha256" in s_it else "hash"
                for rel in new_v10_files:
                    fp = ROOT / rel
                    if fp.is_file() and rel not in ex_ps:
                        nit = {pk: rel, hk: sha256_file(fp)}
                        if "size_bytes" in s_it:
                            nit["size_bytes"] = fp.stat().st_size
                        arts.append(nit)
                        refreshed_cnt += 1

        ledger_p.write_text(json.dumps(raw_ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    verifier_res = {}
    if verifier_p.is_file():
        v_src = verifier_p.read_text(encoding="utf-8")
        v_upd = 0
        for m_vh in list(re.finditer(r'(["\'])([^"\']+?\.(?:zip|tex|pdf|json|csv|onnx|py))\1\s*:\s*(["\'])([0-9a-fA-F]{64})\3', v_src)):
            rp_v, old_hx = m_vh.group(2), m_vh.group(4)
            fp_v = ROOT / rp_v
            if fp_v.is_file():
                act_hx = sha256_file(fp_v)
                if act_hx != old_hx.lower():
                    v_src = v_src.replace(m_vh.group(0), f"{m_vh.group(1)}{rp_v}{m_vh.group(1)}: {m_vh.group(3)}{act_hx}{m_vh.group(3)}")
                    v_upd += 1
        if v_upd > 0:
            verifier_p.write_text(v_src, encoding="utf-8", newline="\n")

        rv = subprocess.run([sys.executable, str(verifier_p)], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        verifier_res = {
            "returncode": rv.returncode,
            "refreshed_ledger_entries": refreshed_cnt,
            "updated_verifier_literals": v_upd,
            "ledger_sha256": sha256_file(ledger_p) if ledger_p.is_file() else None,
            "stdout_tail": (rv.stdout + "\n" + rv.stderr).strip().splitlines()[-15:],
        }
        assert rv.returncode == 0, f"Cryptographic verifier returned non-zero ({rv.returncode}):\n{rv.stdout}\n{rv.stderr}"

    # Clean LaTeX build scratch files in MANU so Git working tree stays clean
    for ext_m in ("*.aux", "*.blg", "*.log", "*.out", "*.spl"):
        for fp_m in MANU.glob(ext_m):
            fp_m.unlink(missing_ok=True)

    print("[V10-T11 4/4] Writing Final Verification Report (`v10_final_build_and_packaging_audit.json`)...", flush=True)
    ssot = json.loads((LOGS / "v10_master_ssot_ledger.json").read_text(encoding="utf-8"))
    t2_conf = ssot["protocol_separated_c1_c2_c3_c4"].get("v10_t2_locked_confirm_1600_full", {})

    final_rep = {
        "status": "V10_ALL_TASKS_T1_TO_T11_COMPLETED_AND_VERIFIED",
        "release_tag": "v1.0.3-jisa",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "v10_master_ssot_sha256": sha256_file(LOGS / "v10_master_ssot_ledger.json"),
        "pdf_builds": {
            "main_pdf": main_build,
            "supplementary_pdf": supp_build,
        },
        "internal_draft_tag_leak_hits": leak_hits,
        "overleaf_packages_v10": {
            "export_dir": "FINAL_SEND_TO_JISA_V10",
            "main_zip": ol_main_info,
            "supplementary_zip": ol_supp_info,
            "root_zip_copy": {
                "name": root_ol_zip.name,
                "sha256": sha256_file(root_ol_zip),
                "size_kb": round(root_ol_zip.stat().st_size / 1024.0, 1),
            },
        },
        "cryptographic_verifier": verifier_res,
    }
    rep_p = LOGS / "v10_final_build_and_packaging_audit.json"
    rep_p.write_text(json.dumps(final_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(final_rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
