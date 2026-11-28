import hashlib
import json
import os
import platform
import re
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "05_results_and_paper" / "raw_logs" / "v2_step1_forensic_audit.json"


def get_exact_hardware_specs() -> dict:
    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass

    ram_gb = None
    try:
        out_ram = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
            text=True,
            timeout=10,
        ).strip()
        if out_ram.isdigit():
            ram_gb = round(int(out_ram) / (1024 ** 3), 2)
    except Exception:
        pass

    gpu_info = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "cuda_version": torch.version.cuda,
        }

    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "cpu_model": cpu_name,
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "gpu": gpu_info,
        "pytorch_version": torch.__version__,
    }


def audit_dataset_provenance() -> dict:
    proc = ROOT / "01_datasets" / "processed"
    splits = {}
    all_dfs = []
    for s in ["train", "val", "test"]:
        p = proc / f"{s}.csv"
        df = pd.read_csv(p, low_memory=False)
        df["split"] = s
        all_dfs.append(df)
        by_src_lbl = (
            df.groupby(["source", "label"])
            .size()
            .unstack(fill_value=0)
            .rename(columns={0: "benign_0", 1: "sqli_1"})
            .to_dict(orient="index")
        )
        splits[s] = {
            "total_rows": int(len(df)),
            "unique_templates": int(df["template_hash"].nunique()),
            "full_sql_stmt_pct": round(float(df["is_full_sql"].mean() * 100.0), 2),
            "byte_len_median": float(df["query"].astype(str).str.len().median()),
            "byte_len_p95": float(df["query"].astype(str).str.len().quantile(0.95)),
            "byte_len_over_256_cnt": int((df["query"].astype(str).str.len() > 256).sum()),
            "by_source_and_label": by_src_lbl,
        }

    df_full = pd.concat(all_dfs, ignore_index=True)
    overall_src = (
        df_full.groupby(["source", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "benign_0", 1: "sqli_1"})
        .to_dict(orient="index")
    )
    return {
        "total_deduplicated_corpus": int(len(df_full)),
        "overall_by_source_and_label": overall_src,
        "per_split_detail": splits,
    }


def parse_bibtex_entries(bib_path: Path) -> list[dict]:
    if not bib_path.exists():
        return []
    text = bib_path.read_text(encoding="utf-8", errors="replace")
    raw_entries = re.split(r"(?=@\w+\s*\{)", text)
    entries = []
    for raw in raw_entries:
        raw = raw.strip()
        if not raw.startswith("@"):
            continue
        m_head = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", raw)
        if not m_head:
            continue
        etype, key = m_head.group(1).lower(), m_head.group(2).strip()

        def _get_field(fname: str) -> str:
            m = re.search(rf"\b{fname}\s*=\s*(\{{.*?\}}|\".*?\")\s*(?:,|\n|\}})", raw, flags=re.IGNORECASE | re.DOTALL)
            if not m:
                return ""
            val = m.group(1).strip()
            if (val.startswith("{") and val.endswith("}")) or (val.startswith('"') and val.endswith('"')):
                val = val[1:-1]
            return re.sub(r"\s+", " ", val).strip()

        entries.append({
            "key": key,
            "type": etype,
            "title": _get_field("title"),
            "author": _get_field("author"),
            "year": _get_field("year"),
            "journal_or_booktitle": _get_field("journal") or _get_field("booktitle"),
            "doi": _get_field("doi"),
            "url": _get_field("url"),
        })
    return entries


def verify_references_against_crossref(entries: list[dict]) -> dict:
    verified, suspicious = [], []
    headers = {"User-Agent": "CASCADE-SQL-V2-Audit/2.0 (mailto:preecha.n@msu.ac.th)"}

    for idx, ent in enumerate(entries, start=1):
        doi = ent["doi"].replace("https://doi.org/", "").replace("http://doi.org/", "").strip()
        title_clean = re.sub(r"[{}]", "", ent["title"]).strip()
        status = "UNVERIFIED"
        matched_title = ""
        matched_doi = ""

        # 1. Check exact DOI on Crossref if provided
        if doi:
            url = f"https://api.crossref.org/works/{urllib.parse.quote(doi, safe='/')}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))["message"]
                        cr_titles = data.get("title", [""])
                        matched_title = cr_titles[0] if cr_titles else ""
                        matched_doi = data.get("DOI", "")
                        # Check word overlap between claimed title and actual DOI title
                        w_claim = set(re.findall(r"[a-z0-9]{4,}", title_clean.lower()))
                        w_real = set(re.findall(r"[a-z0-9]{4,}", matched_title.lower()))
                        overlap = len(w_claim & w_real) / max(1, len(w_claim))
                        status = "VERIFIED_DOI" if overlap >= 0.4 else "DOI_TITLE_MISMATCH"
            except Exception:
                status = "DOI_NOT_FOUND"

        # 2. If no DOI or not found, search Crossref by bibliographic title
        if status in ("UNVERIFIED", "DOI_NOT_FOUND") and title_clean:
            q_url = "https://api.crossref.org/works?rows=2&query.bibliographic=" + urllib.parse.quote(title_clean)
            try:
                req = urllib.request.Request(q_url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    items = json.loads(resp.read().decode("utf-8"))["message"].get("items", [])
                    if items:
                        top = items[0]
                        cand_title = (top.get("title") or [""])[0]
                        w_claim = set(re.findall(r"[a-z0-9]{4,}", title_clean.lower()))
                        w_real = set(re.findall(r"[a-z0-9]{4,}", cand_title.lower()))
                        overlap = len(w_claim & w_real) / max(1, len(w_claim))
                        if overlap >= 0.65:
                            status = "VERIFIED_BY_TITLE_SEARCH"
                            matched_title = cand_title
                            matched_doi = top.get("DOI", "")
                        else:
                            status = "SUSPICIOUS_NO_CLOSE_MATCH"
                            matched_title = cand_title
            except Exception:
                status = "NETWORK_SKIPPED"

        record = {
            "index": idx,
            "key": ent["key"],
            "type": ent["type"],
            "claimed_title": title_clean,
            "claimed_year": ent["year"],
            "claimed_doi": doi,
            "status": status,
            "crossref_matched_title": matched_title,
            "crossref_matched_doi": matched_doi,
        }
        if status.startswith("VERIFIED"):
            verified.append(record)
        else:
            suspicious.append(record)

    return {
        "total_bib_entries": len(entries),
        "verified_count": len(verified),
        "flagged_or_non_crossref_count": len(suspicious),
        "flagged_entries": suspicious,
        "verified_entries": verified,
    }


def audit_manuscript_inconsistencies() -> dict:
    tex_dir = ROOT / "05_results_and_paper"
    tex_files = list(tex_dir.rglob("*.tex"))
    patterns = {
        "latency_0_636": r"0\.636",
        "latency_1_729": r"1\.729",
        "adv_recall_99_63": r"99\.63",
        "adv_recall_99_59": r"99\.59",
        "f1_0_9991": r"0\.9991",
        "f1_0_9990": r"0\.9990",
        "overclaim_terms": r"(cryptographically audited|zero-estimation|100\\% real execution|production-ready)",
    }
    hits = {k: [] for k in patterns}
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8", errors="replace")
        rel = tf.relative_to(ROOT).as_posix()
        for k, pat in patterns.items():
            found = re.findall(pat, txt, flags=re.IGNORECASE)
            if found:
                hits[k].append({"file": rel, "occurrences": len(found)})
    return hits


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Inspecting exact CPU/GPU/OS hardware specifications...", flush=True)
    hw = get_exact_hardware_specs()

    print("[2/4] Auditing dataset provenance and query-length distributions...", flush=True)
    ds = audit_dataset_provenance()

    bib_candidates = list((ROOT / "05_results_and_paper").rglob("*.bib"))
    bib_path = bib_candidates[0] if bib_candidates else (ROOT / "05_results_and_paper" / "references.bib")
    print(f"[3/4] Verifying all BibTeX references in {bib_path.relative_to(ROOT).as_posix()} via Crossref API...", flush=True)
    bib_entries = parse_bibtex_entries(bib_path)
    bib_report = verify_references_against_crossref(bib_entries)

    print("[4/4] Scanning manuscript .tex files for conflicting numbers & overclaim phrases...", flush=True)
    tex_audit = audit_manuscript_inconsistencies()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hardware_specs": hw,
        "dataset_provenance": ds,
        "bibtex_verification_summary": {
            "bib_file": bib_path.relative_to(ROOT).as_posix() if bib_path.exists() else None,
            "total_entries": bib_report["total_entries"] if "total_entries" in bib_report else bib_report["total_bib_entries"],
            "verified_crossref_count": bib_report["verified_count"],
            "flagged_for_manual_or_arxiv_check": bib_report["flagged_or_non_crossref_count"],
            "flagged_list": bib_report["flagged_entries"],
        },
        "manuscript_conflict_scan": tex_audit,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    # Print concise executive summary to console
    summary = {
        "hardware": hw,
        "dataset_overall_sources": ds["overall_by_source_and_label"],
        "bibtex_total": bib_report["total_bib_entries"],
        "bibtex_verified_doi_or_title": bib_report["verified_count"],
        "bibtex_flagged_count": bib_report["flagged_or_non_crossref_count"],
        "bibtex_flagged_keys": [
            {"idx": x["index"], "key": x["key"], "status": x["status"], "claimed_title": x["claimed_title"][:70]}
            for x in bib_report["flagged_entries"]
        ],
        "manuscript_conflicts_found": tex_audit,
        "audit_json_sha256": hashlib.sha256(OUT_JSON.read_bytes()).hexdigest(),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()