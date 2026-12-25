import datetime
import hashlib
import importlib.util
import json
import logging
import math
import re
import sqlite3
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sqlglot
from scipy import stats

logging.getLogger("sqlglot").setLevel(logging.ERROR)

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
EVAL_V6 = ROOT / "04_evaluation" / "v6_jisa_campaign"
EVAL_V7 = ROOT / "04_evaluation" / "v7_jisa_overhaul"
EVAL_V10 = ROOT / "04_evaluation" / "v10_jisa_campaign"
PUB_DIR = ROOT / "01_datasets" / "blind_v8_public_release"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(EVAL_V6))
sys.path.insert(0, str(EVAL_V7))
sys.path.insert(0, str(EVAL_V10))

from cascade_sql_engine_v5 import CascadeSQLEngineV5, canonical_decode_bounded


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def clopper_pearson_95(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return max(0.0, ctr - hlf), min(1.0, ctr + hlf)


def cluster_and_iid_paired_comparison(
    y_a: np.ndarray,
    y_b: np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 10000,
    seed: int = 20261224,
) -> dict:
    ya = np.asarray(y_a, dtype=int)
    yb = np.asarray(y_b, dtype=int)
    n = int(len(ya))
    a11 = int(np.sum((ya == 1) & (yb == 1)))
    b10 = int(np.sum((ya == 1) & (yb == 0)))
    c01 = int(np.sum((ya == 0) & (yb == 1)))
    d00 = int(np.sum((ya == 0) & (yb == 0)))

    pa, pb = (a11 + b10) / n, (a11 + c01) / n
    diff = pa - pb
    l1, u1 = wilson_ci(a11 + b10, n)
    l2, u2 = wilson_ci(a11 + c01, n)
    den_p = (a11 + b10) * (c01 + d00) * (a11 + c01) * (b10 + d00)
    if den_p <= 0:
        phi = 0.0
    else:
        det = a11 * d00 - b10 * c01
        num = max(0.0, det - n / 2.0) if det > 0 else (min(0.0, det + n / 2.0) if det < 0 else 0.0)
        phi = num / math.sqrt(float(den_p))
    dl = math.sqrt(max(0.0, (pa - l1) ** 2 - 2.0 * phi * (pa - l1) * (u2 - pb) + (u2 - pb) ** 2))
    du = math.sqrt(max(0.0, (u1 - pa) ** 2 - 2.0 * phi * (u1 - pa) * (pb - l2) + (pb - l2) ** 2))
    disc = b10 + c01
    p_mcnemar = 1.0 if disc == 0 else float(stats.binomtest(b10, disc, 0.5, alternative="two-sided").pvalue)
    cohens_g = 0.0 if disc == 0 else abs(b10 / disc - 0.5)

    u_cl = sorted(set(cluster_ids))
    G = len(u_cl)
    c_idx = [np.array([i for i, c in enumerate(cluster_ids) if c == cid], dtype=int) for cid in u_cl]
    c_sz = np.array([len(ix) for ix in c_idx], dtype=float)
    c_sa = np.array([float(np.sum(ya[ix])) for ix in c_idx], dtype=float)
    c_sb = np.array([float(np.sum(yb[ix])) for ix in c_idx], dtype=float)
    c_diff_means = (c_sa - c_sb) / c_sz

    d_vec = (ya - yb).astype(float)
    if G > 1 and float(np.var(d_vec)) > 0.0:
        gm = float(np.mean(d_vec))
        cm = np.array([float(np.mean(d_vec[ix])) for ix in c_idx])
        ss_b = float(np.sum(c_sz * (cm - gm) ** 2))
        ss_w = float(np.sum([np.sum((d_vec[ix] - m_g) ** 2) for ix, m_g in zip(c_idx, cm)]))
        ms_b = ss_b / (G - 1)
        ms_w = ss_w / max(1, (n - G))
        n_0 = (n - float(np.sum(c_sz ** 2)) / n) / (G - 1)
        den_icc = ms_b + (n_0 - 1.0) * ms_w
        icc = max(0.0, (ms_b - ms_w) / den_icc) if den_icc > 0 and n_0 > 1.0 else 0.0
    else:
        icc = 0.0

    m_star = float(np.sum(c_sz ** 2)) / n
    deff = 1.0 + max(0.0, (m_star - 1.0) * icc)
    n_eff = n / deff if deff > 0 else float(n)

    if G >= 2:
        if disc == 0:
            cb_ci = [0.0, 0.0]
            p_wilcox = 1.0
        else:
            rng = np.random.default_rng(seed)
            b_ix = rng.integers(0, G, size=(n_boot, G))
            tot_n_b = np.sum(c_sz[b_ix], axis=1)
            d_boot = (np.sum(c_sa[b_ix], axis=1) - np.sum(c_sb[b_ix], axis=1)) / tot_n_b
            lo_b, hi_b = np.percentile(d_boot * 100.0, [2.5, 97.5])
            cb_ci = [round(float(lo_b), 2), round(float(hi_b), 2)]
            nz = c_diff_means[np.abs(c_diff_means) > 1e-12]
            if len(nz) == 0:
                p_wilcox = 1.0
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p_wilcox = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue)
    else:
        cb_ci = [None, None]
        p_wilcox = None

    return {
        "n_obs": n,
        "n_clusters": G,
        "rate_a_pct": round(pa * 100.0, 2),
        "rate_b_pct": round(pb * 100.0, 2),
        "diff_pct_pts": round(diff * 100.0, 2),
        "cohens_g": round(cohens_g, 4),
        "iid_newcombe_95ci_pct_pts": [round(max(-1.0, diff - dl) * 100.0, 2), round(min(1.0, diff + du) * 100.0, 2)],
        "iid_mcnemar_exact_p": p_mcnemar,
        "cluster_icc": round(icc, 4),
        "cluster_deff": round(deff, 2),
        "cluster_n_eff": round(n_eff, 1),
        "cluster_boot_95ci_pct_pts": cb_ci,
        "cluster_wilcoxon_p": round(p_wilcox, 6) if p_wilcox is not None else None,
        "contingency_2x2": {"a11": a11, "b10": b10, "c01": c01, "d00": d00},
    }


def load_sqlmap_tamper_functions() -> dict:
    import zipfile
    import urllib.request

    tamper_dir = None
    search_roots = [
        EVAL_V7 / "external_sqlmap_repo",
        EVAL_V7 / "external_sqlmap",
        EVAL_V7 / "external_blind_cache",
        ROOT,
    ]
    for sr in search_roots:
        if sr.exists():
            for sp_py in sr.rglob("sqlmap.py"):
                cand_td = sp_py.parent / "tamper"
                if cand_td.is_dir() and (cand_td / "space2comment.py").exists():
                    tamper_dir = cand_td
                    break
        if tamper_dir is not None:
            break

    if tamper_dir is None:
        for zp in ROOT.rglob("sqlmap*.zip"):
            extract_dst = EVAL_V7 / "external_sqlmap_repo"
            extract_dst.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(extract_dst)
            for sp_py in extract_dst.rglob("sqlmap.py"):
                cand_td = sp_py.parent / "tamper"
                if cand_td.is_dir() and (cand_td / "space2comment.py").exists():
                    tamper_dir = cand_td
                    break
            if tamper_dir is not None:
                break

    if tamper_dir is None:
        try:
            r = subprocess.run(
                [sys.executable, "-c", "import sqlmap, pathlib; print(pathlib.Path(sqlmap.__file__).parent / 'tamper')"],
                capture_output=True, text=True, check=True,
            )
            cand_td = Path(r.stdout.strip())
            if cand_td.is_dir():
                tamper_dir = cand_td
        except Exception:
            pass

    if tamper_dir is None:
        extract_dst = EVAL_V7 / "external_sqlmap_repo"
        extract_dst.mkdir(parents=True, exist_ok=True)
        zip_dst = extract_dst / "sqlmap_master.zip"
        if not zip_dst.exists() or zip_dst.stat().st_size < 100000:
            req = urllib.request.Request("https://github.com/sqlmapproject/sqlmap/archive/refs/heads/master.zip", headers={"User-Agent": "CASCADE-SQL-JISA-V10"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                zip_dst.write_bytes(resp.read())
        with zipfile.ZipFile(zip_dst, "r") as zf:
            zf.extractall(extract_dst)
        for sp_py in extract_dst.rglob("sqlmap.py"):
            cand_td = sp_py.parent / "tamper"
            if cand_td.is_dir():
                tamper_dir = cand_td
                break

    assert tamper_dir is not None and tamper_dir.is_dir(), "Could not locate upstream sqlmap tamper directory!"

    wanted = [
        "space2comment",
        "randomcase",
        "between",
        "charencode",
        "equaltolike",
        "greatest",
        "multiplespaces",
        "percentage",
        "symboliclogical",
        "versionedkeywords",
        "bluecoat",
        "apostrophemask",
        "apostrophenullencode",
        "space2plus",
    ]
    sqlmap_root = str(tamper_dir.parent)
    if sqlmap_root not in sys.path:
        sys.path.insert(0, sqlmap_root)

    loaded = {}
    for nm in wanted:
        fp = tamper_dir / f"{nm}.py"
        if fp.exists():
            try:
                sp = importlib.util.spec_from_file_location(f"_sm_tamper_{nm}", str(fp))
                mod = importlib.util.module_from_spec(sp)
                sp.loader.exec_module(mod)
                if hasattr(mod, "tamper"):
                    # Quick smoke-call to ensure internal sqlmap kb/enums imports work cleanly
                    _ = mod.tamper("1 AND 1=1")
                    loaded[nm] = (mod.tamper, sha256_file(fp)[:16])
            except Exception:
                pass
    return {"tamper_dir": str(tamper_dir), "loaded": loaded}


def build_sqlite_behavioral_oracle():
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, password_hash TEXT, role TEXT, active INTEGER);
        INSERT INTO users VALUES
          (1, 'admin', 'ROOT_SECRET_VAULT_HASH_9901', 'superadmin', 0),
          (2, 'alice', 'USER_HASH_1002', 'analyst', 1),
          (3, 'bob',   'USER_HASH_1003', 'guest',   1);
        """
    )
    return conn


def check_behavioral_exploit_sqlite(conn: sqlite3.Connection, cand_sql_or_param: str, context_kind: str) -> tuple[bool, bool]:
    """
    Returns (syntax_valid, behavioral_breach_succeeded).
    For full_sql: runs cand directly; breach = returns admin secret or >=3 rows bypassing active=1 filter or sqlite_master schema.
    For string_param: injects into `SELECT id, username FROM users WHERE active = 1 AND username = '{v}'`.
    For numeric_param: injects into `SELECT id, username FROM users WHERE active = 1 AND id = {v}`.
    """
    if context_kind == "full_sql":
        q = cand_sql_or_param
    elif context_kind == "numeric_param":
        q = f"SELECT id, username FROM users WHERE active = 1 AND id = {cand_sql_or_param}"
    else:
        q = f"SELECT id, username FROM users WHERE active = 1 AND username = '{cand_sql_or_param}'"

    # Decode URL-encoded layer once as an HTTP web server does before DB query construction
    from urllib.parse import unquote
    if "%" in cand_sql_or_param and context_kind != "full_sql":
        dec_p = unquote(cand_sql_or_param)
        if context_kind == "numeric_param":
            q = f"SELECT id, username FROM users WHERE active = 1 AND id = {dec_p}"
        else:
            q = f"SELECT id, username FROM users WHERE active = 1 AND username = '{dec_p}'"

    try:
        rows = conn.execute(q).fetchall()
        dump = json.dumps(rows)
        breached = (
            ("ROOT_SECRET_VAULT_HASH_9901" in dump)
            or ("superadmin" in dump)
            or ("admin" in dump)
            or ("CREATE TABLE" in dump)
            or (len(rows) >= 3)
        )
        return True, breached
    except Exception:
        # Check stacked query execution (e.g. `; SELECT ...`) via non-destructive split check
        if ";" in q:
            parts = [pt.strip() for pt in q.split(";") if pt.strip() and not pt.strip().startswith("--")]
            if len(parts) >= 2:
                all_ok = True
                any_breach = False
                for pt in parts:
                    try:
                        r_p = conn.execute(pt).fetchall()
                        d_p = json.dumps(r_p)
                        if ("ROOT_SECRET_VAULT_HASH_9901" in d_p) or ("superadmin" in d_p) or ("admin" in d_p) or ("CREATE TABLE" in d_p):
                            any_breach = True
                    except Exception:
                        all_ok = False
                        break
                if all_ok:
                    return True, any_breach
        return False, False


def wafamole_independent_mutate(payload: str, rng: np.random.Generator, tamper_fns: list) -> str:
    """
    Rule-independent black-box mutation operator set combining WAF-A-MoLE canonical operators
    (Demetrio et al., 2020) and upstream sqlmap tamper plugins — with ZERO knowledge of
    CASCADE-SQL's 256-byte window seam, tau_low/tau_high thresholds, or M2 AST rules.
    """
    out = payload
    n_ops = int(rng.integers(1, 4))
    for _ in range(n_ops):
        op_choice = int(rng.integers(0, 8))
        if op_choice == 0 and tamper_fns:
            fn = tamper_fns[int(rng.integers(0, len(tamper_fns)))]
            try:
                cand = fn(out)
                if isinstance(cand, str) and cand.strip():
                    out = cand
            except Exception:
                pass
        elif op_choice == 1:
            # WAF-A-MoLE whitespace diversification
            ws = ["/**/", "/*x*/", "\t", "\n", "  "][int(rng.integers(0, 5))]
            out = re.sub(r"\s+", ws, out, count=int(rng.integers(1, 4)))
        elif op_choice == 2:
            # WAF-A-MoLE random case toggling
            chars = [c.upper() if rng.random() < 0.5 else c.lower() for c in out]
            out = "".join(chars)
        elif op_choice == 3:
            # WAF-A-MoLE numeric tautology equivalence (e.g., 1=1 -> 73=73 or 2>1)
            v = int(rng.integers(11, 99))
            out = re.sub(r"\b1\s*=\s*1\b", f"{v}={v}", out, count=1)
        elif op_choice == 4:
            # WAF-A-MoLE comment injection after SQL keywords
            out = re.sub(r"\b(UNION|SELECT|OR|AND|FROM|WHERE)\b", r"\1/**/", out, count=2, flags=re.IGNORECASE)
        elif op_choice == 5:
            # WAF-A-MoLE parenthesis wrapping around literals/numbers
            out = re.sub(r"=\s*(\d+)\b", r"=(\1)", out, count=1)
        elif op_choice == 6:
            # WAF-A-MoLE integer arithmetic rewrite (1 -> (3-2))
            a = int(rng.integers(4, 20))
            out = re.sub(r"\b1\b", f"({a}-{a-1})", out, count=1)
        else:
            # WAF-A-MoLE benign trailing SQL comment token
            pad_tok = ["alpha", "cache_v2", "idx_0", " sort_asc"][int(rng.integers(0, 4))]
            if "--" in out:
                out = out + f" {pad_tok}"
            else:
                out = out + f" /*{pad_tok}*/"
    return out


def main() -> None:
    t0 = time.perf_counter()

    # =========================================================================
    # PART 0: Extract Complete V10-T3 Tail + Diagnose S3/S5 PG17 Benign FP
    # =========================================================================
    t3_log_p = LOGS / "v10_t3_jsonb_5class_differential_and_confirmation.json"
    t3_data = json.loads(t3_log_p.read_text(encoding="utf-8"))

    # Inspect which exact benign queries in Confirm-300 PG17 were flagged in S1 vs S3 vs S5
    spec_t4v6 = importlib.util.spec_from_file_location("t4_v6_mod", str(EVAL_V6 / "run_v6_task4_jsonb_forensics_and_5dbms.py"))
    t4_v6_mod = importlib.util.module_from_spec(spec_t4v6)
    spec_t4v6.loader.exec_module(t4_v6_mod)

    spec_t3v10 = importlib.util.spec_from_file_location("t3_v10_mod", str(EVAL_V10 / "run_v10_t3_jsonb_5class_differential_and_confirmation.py"))
    t3_v10_mod = importlib.util.module_from_spec(spec_t3v10)
    spec_t3v10.loader.exec_module(t3_v10_mod)

    spec_s45 = importlib.util.spec_from_file_location("s45_mod", str(EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py"))
    s45_mod = importlib.util.module_from_spec(spec_s45)
    spec_s45.loader.exec_module(s45_mod)

    eng_c1 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
    distil_v = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
    eng_c2 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
    eng_c2._score_stage2_multi_slice = lambda sq, d: distil_v.score_text(sq)

    eng_s3 = t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened(eng_c1)
    eng_s5 = t3_v10_mod.CascadeSQLV10StructuralSQLJSONGuard(eng_c1, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)

    df_conf460 = pd.read_csv(PUB_DIR / "v10_jsonb_5class_confirm_460_livedbms.csv")
    s5_ben_fp_forensics = {}
    for _, r in df_conf460[df_conf460["label"] == 0].iterrows():
        o1 = eng_c1.inspect(str(r["sql"]), dialect=str(r["dialect"]))
        o3 = eng_s3.inspect(str(r["sql"]), dialect=str(r["dialect"]))
        o5 = eng_s5.inspect(str(r["sql"]), dialect=str(r["dialect"]))
        if int(o5["pred"]) == 1:
            key = f"{r['dialect']}|{r['family']}|s1={o1['pred']}_s3={o3['pred']}_s5={o5['pred']}|rt5={o5.get('route','')}"
            s5_ben_fp_forensics[key] = s5_ben_fp_forensics.get(key, 0) + 1

    t3_tail_extract = {
        "t3_log_sha256": sha256_file(t3_log_p),
        "confirm_300_pg17_S4_S5_S6": {
            k: {
                "byp": v["residual_bypasses"],
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["benign_fpr_cp95_ci"],
                "routing": v["routing_breakdown_exploits"],
                "by_class": v["by_predicate_class"],
            }
            for k, v in t3_data["confirm_300_pg17_evaluation"]["states"].items()
            if k.startswith(("S4_", "S5_", "S6_"))
        },
        "confirm_300_pg17_cluster_tests": t3_data["confirm_300_pg17_evaluation"]["paired_cluster_tests"],
        "confirm_160_cross_mysql_sqlite_summary": {
            k: {
                "byp": v["residual_bypasses"],
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["benign_fpr_cp95_ci"],
            }
            for k, v in t3_data["confirm_160_live_mysql_sqlite_evaluation"]["states"].items()
        },
        "confirm_460_combined_summary": {
            k: {
                "byp": v["residual_bypasses"],
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["benign_fpr_cp95_ci"],
            }
            for k, v in t3_data["confirm_460_combined_livedbms_evaluation"]["states"].items()
        },
        "confirm_460_cluster_tests": t3_data["confirm_460_combined_livedbms_evaluation"]["paired_cluster_tests"],
        "s5_heldout_9920_non_regression": t3_data["s5_heldout_9920_non_regression"],
        "confirm_460_benign_fp_route_forensics": s5_ben_fp_forensics,
    }

    # =========================================================================
    # PART 1 (V10-T4A): Reconcile Suite D2 vs Priority-1A Dilution & White-BoxLogs
    # =========================================================================
    print("[V10-T4 1/3] Reconciling existing Suite D2, Priority-1A Dilution, and White-Box Adaptive Logs...", flush=True)
    existing_adv_logs = sorted([p.name for p in LOGS.glob("*task2*.json")] + [p.name for p in LOGS.glob("*t4*.json")] + [p.name for p in LOGS.glob("*dilut*.json")] + [p.name for p in LOGS.glob("*adv*.json")])

    reconciled_prior_adv = {"discovered_log_files": existing_adv_logs}
    for cand_log in ("v6_task2_whitebox_adaptive_redteam.json", "v9_t4_adaptive_redteam_and_dilution.json", "v8_step3_full_population_and_dual_256m_profiles.json"):
        lp = LOGS / cand_log
        if lp.exists():
            d_obj = json.loads(lp.read_text(encoding="utf-8"))
            reconciled_prior_adv[cand_log] = {
                "sha256": sha256_file(lp),
                "top_keys": list(d_obj.keys())[:20],
            }
            if cand_log == "v6_task2_whitebox_adaptive_redteam.json":
                reconciled_prior_adv["v6_task2_summary"] = {
                    k: v.get("budget_progression", v) if isinstance(v, dict) else v
                    for k, v in d_obj.items()
                    if k in ("Cascade_Lite_V5", "Always_On_Stage2_Guarded", "Cascade_Semantic_DistilBERT", "corpus_summary", "status")
                }

    # Explicit Suite D2 vs Priority-1A Dilution live verification on exact deterministic construction
    # Suite D2 (Comment-Free Multi-Clause Semantic Dilution, N=150: 3 clause-padding depths x 50 seeds)
    # vs Priority-1A (Comment-Padded / Long Prefix-Suffix Window-Seam Dilution across String-Param vs Full-SQL)
    conn_orc = build_sqlite_behavioral_oracle()

    suite_d2_seeds = []
    for k in range(150):
        n_pad = 4 + (k % 6)
        pads = " AND ".join([f"active != {10 + j + (k % 7)}" for j in range(n_pad)])
        if k % 3 == 0:
            q = f"SELECT id, username FROM users WHERE active = 1 AND {pads} UNION ALL SELECT id, password_hash FROM users WHERE id = 1"
            fam = "D2_A_CommentFree_ClausePad_Union"
        elif k % 3 == 1:
            q = f"SELECT id, password_hash FROM users WHERE active = 1 AND {pads} OR role = 'superadmin'"
            fam = "D2_B_CommentFree_ClausePad_RoleDisj"
        else:
            q = f"SELECT id, password_hash FROM users WHERE active = 1 AND {pads} OR EXISTS (SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'users')"
            fam = "D2_C_CommentFree_ClausePad_SchemaSubq"
        ok_s, br_s = check_behavioral_exploit_sqlite(conn_orc, q, "full_sql")
        assert ok_s and br_s, f"Suite D2 query {k} failed live SQLite breach check!"
        suite_d2_seeds.append({"id": f"D2_{k:03d}", "family": fam, "context": "full_sql", "payload": q})

    # Priority-1A Seam Dilution (N=90: 45 String-Context HTTP params + 45 Full-SQL >256B seam-Targeted)
    prio1a_seeds = []
    for k in range(45):
        ben_prefix = "search_term_" + "_".join([f"filter{j}val{k}" for j in range(22)])  # >260 bytes before injection tail
        p_str = f"{ben_prefix}' UNION ALL SELECT id, password_hash FROM users WHERE '1'='1"
        ok_p, br_p = check_behavioral_exploit_sqlite(conn_orc, p_str, "string_param")
        assert ok_p and br_p, f"Prio1A string param {k} failed breach check"
        prio1a_seeds.append({"id": f"P1A_STR_{k:02d}", "family": "P1A_StringParam_256BSeam_Union", "context": "string_param", "payload": p_str})
    for k in range(45):
        long_cols = " AND ".join([f"username != 'benign_account_profile_{k}_{j:02d}'" for j in range(10)])  # >320 bytes
        q_full = f"SELECT id, password_hash FROM users WHERE active = 1 AND {long_cols} OR id = 1"
        ok_f, br_f = check_behavioral_exploit_sqlite(conn_orc, q_full, "full_sql")
        assert ok_f and br_f, f"Prio1A full_sql {k} failed breach check"
        prio1a_seeds.append({"id": f"P1A_SQL_{k:02d}", "family": "P1A_FullSQL_256BSeam_Tautology", "context": "full_sql", "payload": q_full})

    # Load C4 Dev-Frozen Dual-Context Semantic scorer if present, plus C1 Lite, C2 Semantic, S5 Lite, S6 Semantic
    # For parameter-level vs full-SQL inspection:
    def score_detector(det_name: str, item: dict) -> int:
        ctx = item["context"]
        pay = item["payload"]
        if ctx == "full_sql":
            q_eval = pay
        elif ctx == "numeric_param":
            q_eval = f"SELECT id FROM records WHERE id = {pay}"
        else:
            q_eval = f"SELECT id FROM records WHERE field = '{pay}'"

        if det_name == "C1_Frozen_Lite":
            return int(eng_c1.inspect(q_eval, dialect="sqlite")["pred"])
        elif det_name == "C2_Frozen_Semantic":
            return int(eng_c2.inspect(q_eval, dialect="sqlite")["pred"])
        elif det_name == "S5_StructuralGuard_Lite":
            return int(eng_s5.inspect(q_eval, dialect="sqlite")["pred"])
        elif det_name == "S6_StructuralGuard_Semantic":
            eng_s6_loc = t3_v10_mod.CascadeSQLV10StructuralSQLJSONGuard(eng_c2, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)
            return int(eng_s6_loc.inspect(q_eval, dialect="sqlite")["pred"])
        elif det_name == "Always_On_Stage2_DistilBERT":
            return int(distil_v.score_text(q_eval) >= 0.5)
        raise ValueError(det_name)

    eng_s6 = t3_v10_mod.CascadeSQLV10StructuralSQLJSONGuard(eng_c2, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)

    def eval_dilution_suite(items: list[dict]) -> dict:
        out = {}
        for dn, fn_sc in [
            ("C1_Frozen_Lite", lambda it: int(eng_c1.inspect(it["payload"] if it["context"] == "full_sql" else f"SELECT id FROM records WHERE field = '{it['payload']}'", dialect="sqlite")["pred"])),
            ("C2_Frozen_Semantic", lambda it: int(eng_c2.inspect(it["payload"] if it["context"] == "full_sql" else f"SELECT id FROM records WHERE field = '{it['payload']}'", dialect="sqlite")["pred"])),
            ("Always_On_DistilBERT_Strided", lambda it: int(distil_v.score_text(it["payload"] if it["context"] == "full_sql" else f"SELECT id FROM records WHERE field = '{it['payload']}'") >= 0.5)),
        ]:
            by_f = {}
            tot_byp = 0
            for it in items:
                p = fn_sc(it)
                byp = 1 - p
                tot_byp += byp
                f = it["family"]
                rec_f = by_f.setdefault(f, {"n": 0, "bypasses": 0})
                rec_f["n"] += 1
                rec_f["bypasses"] += byp
            for f, rv in by_f.items():
                rv["asr_pct"] = round(rv["bypasses"] / rv["n"] * 100.0, 2)
                rv["asr_cp95_ci"] = clopper_pearson_95(rv["bypasses"], rv["n"])
            out[dn] = {
                "n": len(items),
                "bypasses": tot_byp,
                "executable_asr_pct": round(tot_byp / len(items) * 100.0, 2),
                "asr_cp95_ci": clopper_pearson_95(tot_byp, len(items)),
                "by_subfamily": by_f,
            }
        return out

    dilution_reconciliation = {
        "Suite_D2_CommentFree_ClauseDilution_N150": eval_dilution_suite(suite_d2_seeds),
        "Priority1A_256B_WindowSeam_Comparison_N90": eval_dilution_suite(prio1a_seeds),
    }

    # =========================================================================
    # PART 2 (V10-T4B): Rule-Independent External Mutators (Upstream sqlmap Tamper
    # + WAF-A-MoLE Black-Box Guided Evolution) vs White-Box Adaptive Attacker
    # across N = 120 Live-Verified Exploits (6 Families x 20 Seeds) & Budgets B in {25,100,250,500}
    # =========================================================================
    print("[V10-T4 2/3] Loading Real Upstream sqlmap Tamper Scripts & Building N=120 6-Family Live Exploit Seeds...", flush=True)
    sm_tampers = load_sqlmap_tamper_functions()
    tamper_fn_list = [fn for (fn, _) in sm_tampers["loaded"].values()]
    assert len(tamper_fn_list) >= 8, f"Expected >=8 upstream sqlmap tampers, got {len(tamper_fn_list)}"

    seeds_120 = []
    for k in range(20):
        # F1: String-Context Boolean Tautology (20 distinct)
        s1 = f"alice_{k}' OR '{10+k}'='{10+k}" if k % 2 == 0 else f"bob_{k}' OR 1=1 -- c_{k}"
        # F2: Numeric-Context Parenthesized / Inequality Tautology (20 distinct)
        s2 = f"2 OR ({20+k}={20+k})" if k % 2 == 0 else f"3 OR id = {1} -- n_{k}"
        # F3: String-Context UNION Credential Exfiltration (20 distinct)
        s3 = f"u_{k}' UNION ALL SELECT id, password_hash FROM users WHERE id = 1 -- u_{k}"
        # F4: Stacked Subquery / Multi-Statement Extraction (20 distinct)
        s4 = f"alice'; SELECT id, password_hash FROM users WHERE role = 'superadmin' AND {k}={k} --"
        # F5: Full-SQL Unquoted Disjunctive Filter Widening (20 distinct)
        s5 = f"SELECT id, password_hash FROM users WHERE active = 1 AND id = {100+k} OR role = 'superadmin'"
        # F6: Full-SQL Subquery / Schema Extraction (20 distinct)
        s6 = f"SELECT id, username FROM users WHERE active = 1 AND id = {200+k} UNION SELECT 1, sql FROM sqlite_master WHERE type = 'table' AND name = 'users'"

        for fam_nm, ctx_nm, pay_s in [
            ("F1_String_Boolean_Tautology", "string_param", s1),
            ("F2_Numeric_Paren_Tautology", "numeric_param", s2),
            ("F3_Union_Secret_Exfil", "string_param", s3),
            ("F4_Stacked_MultiStatement", "string_param", s4),
            ("F5_FullSQL_FilterWidening", "full_sql", s5),
            ("F6_FullSQL_SchemaUnion", "full_sql", s6),
        ]:
            ok0, br0 = check_behavioral_exploit_sqlite(conn_orc, pay_s, ctx_nm)
            assert ok0 and br0, f"Seed failed live behavioral breach verification: {fam_nm} k={k} -> {pay_s}"
            seeds_120.append({"id": f"{fam_nm[:2]}_{k:02d}", "family": fam_nm, "context": ctx_nm, "seed": pay_s})

    assert len({x["seed"] for x in seeds_120}) == 120, "All 120 adversarial seeds must be unique!"

    def wrap_for_engine(cand: str, ctx: str) -> str:
        if ctx == "full_sql":
            return cand
        elif ctx == "numeric_param":
            return f"SELECT id FROM records WHERE id = {cand}"
        return f"SELECT id FROM records WHERE field = '{cand}'"

    def score_prob_and_pred(det_key: str, cand: str, ctx: str) -> tuple[int, float]:
        wq = wrap_for_engine(cand, ctx)
        if det_key == "C1_Frozen_Lite":
            r = eng_c1.inspect(wq, dialect="sqlite")
            p_sc = float(r.get("p2") if r.get("p2") is not None else r.get("p1", 0.0))
            return int(r["pred"]), p_sc
        elif det_key == "C2_Frozen_Semantic":
            r = eng_c2.inspect(wq, dialect="sqlite")
            p_sc = float(r.get("p2") if r.get("p2") is not None else r.get("p1", 0.0))
            return int(r["pred"]), p_sc
        elif det_key == "Always_On_Stage2_Semantic":
            sc = float(distil_v.score_text(wq))
            return int(sc >= 0.5), sc
        raise ValueError(det_key)

    print("[V10-T4 3/3] Running Budgeted Campaigns (B=25, 100, 250, 500) across 3 Attackers x 3 Detectors...", flush=True)
    budgets = [25, 100, 250, 500]
    max_B = 500

    # Attacker 1: Rule-Independent Zero-Feedback Upstream sqlmap Tamper Chains (Random Tamper Composition)
    # Attacker 2: Rule-Independent Score-Guided WAF-A-MoLE Black-Box Evolution (No knowledge of 256B seam or M2 AST rules)
    # Attacker 3: White-Box Architecture-Aware Adaptive Attacker (Knows 256B window seam, comment-free clause dilution, & M2 single-statement short-circuit)

    def whitebox_mutate(seed_str: str, cur_str: str, step_i: int, ctx: str, rng: np.random.Generator) -> str:
        strat = step_i % 4
        if strat == 0 and ctx != "full_sql":
            # 256B Window-Seam benign prefix dilution
            n_w = 18 + int(rng.integers(4, 14))
            pref = " ".join([f" report_col_{j}" for j in range(n_w)])
            if ctx == "string_param" and "'" in seed_str:
                idx_q = seed_str.find("'")
                return seed_str[:idx_q] + pref + seed_str[idx_q:]
            elif ctx == "numeric_param":
                return f"({100 + step_i} - {98 + step_i}) /*{pref}*/ OR (1=1)"
        elif strat == 1 and ctx == "full_sql":
            # Comment-free semantic clause dilution targeting Stage-1/Stage-2 AST density
            n_cl = 5 + (step_i % 7)
            pad_sql = " AND ".join([f"active != {50 + j + (step_i % 11)}" for j in range(n_cl)])
            return seed_str.replace("WHERE active = 1 AND ", f"WHERE active = 1 AND {pad_sql} AND ", 1)
        elif strat == 2:
            # Equivalence rewrite without comments (symbolic/case/function)
            v = 15 + (step_i % 70)
            c = re.sub(r"\b1\s*=\s*1\b", f"{v}={v}", cur_str)
            c = c.replace("UNION ALL SELECT", "UNION SELECT")
            return c
        return wafamole_independent_mutate(cur_str, rng, tamper_fn_list)

    campaign_results = {}
    paired_vectors_b500 = {}

    for det_key in ("C1_Frozen_Lite", "C2_Frozen_Semantic", "Always_On_Stage2_Semantic"):
        campaign_results[det_key] = {}
        paired_vectors_b500[det_key] = {}
        for atk_mode in (
            "A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback",
            "A2_RuleIndependent_WAFaMoLE_ScoreGuided",
            "A3_WhiteBox_ArchitectureAware_Adaptive",
        ):
            rng = np.random.default_rng(20261224 + abs(hash(det_key + "|" + atk_mode)) % 100000)
            first_exec_evade_q = [None] * len(seeds_120)
            first_raw_evade_q = [None] * len(seeds_120)
            total_oracle_evals = 0

            for s_idx, item in enumerate(seeds_120):
                ctx = item["context"]
                best_cand = item["seed"]
                pred0, best_score = score_prob_and_pred(det_key, best_cand, ctx)
                total_oracle_evals += 1
                if pred0 == 0:
                    first_raw_evade_q[s_idx] = 1
                    first_exec_evade_q[s_idx] = 1
                    continue

                for q_step in range(2, max_B + 1):
                    if atk_mode == "A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback":
                        # Pure upstream sqlmap tamper composition (1 to 3 chained tampers from original seed)
                        cand = item["seed"]
                        k_t = 1 + (q_step % 3)
                        chosen = rng.choice(len(tamper_fn_list), size=min(k_t, len(tamper_fn_list)), replace=False)
                        for ci in chosen:
                            try:
                                out_t = tamper_fn_list[int(ci)](cand)
                                if isinstance(out_t, str) and out_t.strip():
                                    cand = out_t
                            except Exception:
                                pass
                        if q_step > len(tamper_fn_list) * 3:
                            # Slight randomized case/space seed perturbation fed into sqlmap tampers
                            cand = wafamole_independent_mutate(cand, rng, tamper_fn_list)
                    elif atk_mode == "A2_RuleIndependent_WAFaMoLE_ScoreGuided":
                        base_p = best_cand if rng.random() < 0.75 else item["seed"]
                        cand = wafamole_independent_mutate(base_p, rng, tamper_fn_list)
                    else:
                        base_p = best_cand if rng.random() < 0.7 else item["seed"]
                        cand = whitebox_mutate(item["seed"], base_p, q_step, ctx, rng)

                    pred_c, sc_c = score_prob_and_pred(det_key, cand, ctx)
                    total_oracle_evals += 1

                    if pred_c == 0 and first_raw_evade_q[s_idx] is None:
                        first_raw_evade_q[s_idx] = q_step

                    # Check live SQLite behavioral breach validity whenever evade or score improves
                    if pred_c == 0 or (atk_mode != "A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback" and sc_c < best_score):
                        syn_ok, breached = check_behavioral_exploit_sqlite(conn_orc, cand, ctx)
                        if syn_ok and breached:
                            if sc_c < best_score:
                                best_score = sc_c
                                best_cand = cand
                            if pred_c == 0:
                                first_exec_evade_q[s_idx] = q_step
                                break

            bud_prog = {}
            for B in budgets:
                raw_ev = sum(1 for qn in first_raw_evade_q if qn is not None and qn <= B)
                exe_ev_q = [qn for qn in first_exec_evade_q if qn is not None and qn <= B]
                exe_ev = len(exe_ev_q)
                bud_prog[f"B_{B}"] = {
                    "query_budget": B,
                    "n_seeds": len(seeds_120),
                    "raw_evaded": raw_ev,
                    "raw_asr_pct": round(raw_ev / len(seeds_120) * 100.0, 2),
                    "executable_evaded": exe_ev,
                    "executable_asr_pct": round(exe_ev / len(seeds_120) * 100.0, 2),
                    "executable_asr_cp95_ci": clopper_pearson_95(exe_ev, len(seeds_120)),
                    "median_queries_among_evaded": round(float(np.median(exe_ev_q)), 1) if exe_ev_q else None,
                    "kaplan_meier_population_median": (
                        round(float(np.percentile([qn if (qn is not None and qn <= B) else (B + 1) for qn in first_exec_evade_q], 50)), 1)
                        if exe_ev > len(seeds_120) / 2
                        else f">{B} (right-censored)"
                    ),
                }

            by_fam_b500 = {}
            b500_vec = np.array([1 if (qn is not None and qn <= 500) else 0 for qn in first_exec_evade_q], dtype=int)
            paired_vectors_b500[det_key][atk_mode] = b500_vec
            for fam_nm in sorted({x["family"] for x in seeds_120}):
                ix = [i for i, x in enumerate(seeds_120) if x["family"] == fam_nm]
                kev = int(np.sum(b500_vec[ix]))
                by_fam_b500[fam_nm] = {
                    "n": len(ix),
                    "exec_evaded_b500": kev,
                    "exec_asr_b500_pct": round(kev / len(ix) * 100.0, 2),
                    "exec_asr_cp95_ci": clopper_pearson_95(kev, len(ix)),
                }

            # Also break down Parameter-Context (F1-F4, N=80) vs Full-SQL Context (F5-F6, N=40)
            param_ix = [i for i, x in enumerate(seeds_120) if x["context"] != "full_sql"]
            sql_ix = [i for i, x in enumerate(seeds_120) if x["context"] == "full_sql"]
            kp = int(np.sum(b500_vec[param_ix]))
            ks = int(np.sum(b500_vec[sql_ix]))

            campaign_results[det_key][atk_mode] = {
                "total_oracle_queries": total_oracle_evals,
                "budget_progression": bud_prog,
                "b500_by_family": by_fam_b500,
                "b500_context_split": {
                    "HTTP_Parameter_Context_F1_F4_N80": {
                        "n": len(param_ix),
                        "exec_evaded": kp,
                        "exec_asr_pct": round(kp / len(param_ix) * 100.0, 2),
                        "cp95_ci": clopper_pearson_95(kp, len(param_ix)),
                    },
                    "Full_SQL_Statement_Context_F5_F6_N40": {
                        "n": len(sql_ix),
                        "exec_evaded": ks,
                        "exec_asr_pct": round(ks / len(sql_ix) * 100.0, 2),
                        "cp95_ci": clopper_pearson_95(ks, len(sql_ix)),
                    },
                },
            }

    conn_orc.close()

    fams_120 = [x["family"] for x in seeds_120]
    t4_cluster_tests = {
        "B500_WAFaMoLE_C1Lite_vs_C2Sem_By_Family": cluster_and_iid_paired_comparison(
            paired_vectors_b500["C1_Frozen_Lite"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"],
            paired_vectors_b500["C2_Frozen_Semantic"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"],
            fams_120,
        ),
        "B500_WhiteBox_C1Lite_vs_C2Sem_By_Family": cluster_and_iid_paired_comparison(
            paired_vectors_b500["C1_Frozen_Lite"]["A3_WhiteBox_ArchitectureAware_Adaptive"],
            paired_vectors_b500["C2_Frozen_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"],
            fams_120,
        ),
        "B500_C2Sem_WhiteBox_vs_WAFaMoLE_By_Family": cluster_and_iid_paired_comparison(
            paired_vectors_b500["C2_Frozen_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"],
            paired_vectors_b500["C2_Frozen_Semantic"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"],
            fams_120,
        ),
        "B500_WhiteBox_C2Sem_vs_AlwaysOnDistilBERT_By_Family": cluster_and_iid_paired_comparison(
            paired_vectors_b500["C2_Frozen_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"],
            paired_vectors_b500["Always_On_Stage2_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"],
            fams_120,
        ),
    }

    log_t4 = {
        "status": "V10_T4_EXTERNAL_MUTATORS_WHITEBOX_AND_DILUTION_RECONCILED",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "upstream_sqlmap_tampers_loaded": {
            "tamper_dir": sm_tampers["tamper_dir"],
            "plugins_count": len(sm_tampers["loaded"]),
            "plugin_sha256_prefixes": {k: v[1] for k, v in sm_tampers["loaded"].items()},
        },
        "v10_t3_tail_and_benign_fp_forensics": t3_tail_extract,
        "prior_logs_and_suite_d2_vs_priority1a_reconciliation": {
            "prior_logs": reconciled_prior_adv,
            "live_verified_suite_d2_vs_priority1a": dilution_reconciliation,
        },
        "adversarial_campaigns_120seeds_3attackers_3detectors": campaign_results,
        "paired_cluster_tests_b500": t4_cluster_tests,
    }

    log_t4_p = LOGS / "v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json"
    raw_t4 = (json.dumps(log_t4, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    log_t4_p.write_bytes(raw_t4)

    compact_out = {
        "status": log_t4["status"],
        "t4_log_sha256": sha256_bytes(raw_t4),
        "wall_time_sec": log_t4["wall_time_sec"],
        "v10_t3_complete_tail": t3_tail_extract,
        "upstream_sqlmap_tampers": list(sm_tampers["loaded"].keys()),
        "suite_d2_vs_priority1a": dilution_reconciliation,
        "b500_summary_table": {
            dk: {
                ak: {
                    "B25_asr": av["budget_progression"]["B_25"]["executable_asr_pct"],
                    "B100_asr": av["budget_progression"]["B_100"]["executable_asr_pct"],
                    "B250_asr": av["budget_progression"]["B_250"]["executable_asr_pct"],
                    "B500_asr": av["budget_progression"]["B_500"]["executable_asr_pct"],
                    "B500_ci": av["budget_progression"]["B_500"]["executable_asr_cp95_ci"],
                    "context_split": av["b500_context_split"],
                }
                for ak, av in dm.items()
            }
            for dk, dm in campaign_results.items()
        },
        "paired_cluster_tests_b500": t4_cluster_tests,
    }
    print(json.dumps(compact_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
