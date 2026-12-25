"""
V11-T2 (v1.0.4-jisa): Experiment A, C, and D — Protocol-Separated C4 4-Way Component
Ablation, Standalone DistilBERT-6L Parity, 8-Family Breakdown, Unequal-Cluster ANOVA
ICC/DEFF + 10,000-Replicate Ratio Bootstrap, 8-Fold Leave-One-Family-Out (LOFO)
Sensitivity, and Public External Source Stratification on Locked Confirmation (N=1,600).
"""
import datetime
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"
EVAL_V7 = ROOT / "04_evaluation" / "v7_jisa_overhaul"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(EVAL_V7))

from cascade_sql_engine_v5 import CascadeSQLEngineV5, canonical_decode_bounded


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def full_cluster_and_iid_paired_test(
    y_a: np.ndarray,
    y_b: np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 10000,
    seed: int = 20261225,
) -> dict:
    ya = np.asarray(y_a, dtype=int)
    yb = np.asarray(y_b, dtype=int)
    assert ya.shape == yb.shape and len(ya) == len(cluster_ids) and len(ya) > 0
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
    n_0 = (n - float(np.sum(c_sz ** 2)) / n) / max(1, (G - 1)) if G > 1 else float(n)
    m_star = float(np.sum(c_sz ** 2)) / n

    if G > 1 and float(np.var(d_vec)) > 0.0:
        gm = float(np.mean(d_vec))
        cm = np.array([float(np.mean(d_vec[ix])) for ix in c_idx])
        ss_b = float(np.sum(c_sz * (cm - gm) ** 2))
        ss_w = float(np.sum([np.sum((d_vec[ix] - m_g) ** 2) for ix, m_g in zip(c_idx, cm)]))
        ms_b = ss_b / (G - 1)
        ms_w = ss_w / max(1, (n - G))
        den_icc = ms_b + (n_0 - 1.0) * ms_w
        raw_icc = (ms_b - ms_w) / den_icc if (den_icc > 0 and n_0 > 1.0) else 0.0
    else:
        ms_b, ms_w, raw_icc = 0.0, 0.0, 0.0

    icc_pos = max(0.0, raw_icc)
    deff = 1.0 + max(0.0, (m_star - 1.0) * icc_pos)
    n_eff = n / deff if deff > 0 else float(n)

    nz = c_diff_means[np.abs(c_diff_means) > 1e-12]
    g_nz = int(len(nz))
    wilcoxon_p_min_floor = round(min(1.0, 2.0 / (2 ** g_nz)), 6) if g_nz >= 1 else 1.0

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
            if g_nz == 0:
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
        "n_clusters_G": G,
        "non_zero_diff_clusters_G_nz": g_nz,
        "cluster_size_min_median_max": [int(np.min(c_sz)), round(float(np.median(c_sz)), 1), int(np.max(c_sz))],
        "anova_n0": round(float(n_0), 2),
        "m_star_size_weighted": round(float(m_star), 2),
        "ms_between": round(float(ms_b), 6),
        "ms_within": round(float(ms_w), 6),
        "raw_icc": round(float(raw_icc), 4),
        "icc_truncated_nonneg": round(float(icc_pos), 4),
        "deff": round(float(deff), 2),
        "n_eff": round(float(n_eff), 1),
        "rate_a_pct": round(pa * 100.0, 2),
        "rate_b_pct": round(pb * 100.0, 2),
        "diff_pct_pts": round(diff * 100.0, 2),
        "cohens_g": round(cohens_g, 4),
        "unadjusted_iid_newcombe_95ci_pct_pts": [
            round(max(-1.0, diff - dl) * 100.0, 2),
            round(min(1.0, diff + du) * 100.0, 2),
        ],
        "unadjusted_iid_mcnemar_exact_p": p_mcnemar,
        "cluster_adjusted_ratio_boot_95ci_pct_pts": cb_ci,
        "cluster_wilcoxon_p": round(p_wilcox, 6) if p_wilcox is not None else None,
        "wilcoxon_discrete_min_possible_p": wilcoxon_p_min_floor,
        "contingency_2x2": {"a11": a11, "b10": b10, "c01": c01, "d00": d00},
    }


def param_template_skeleton(val: str) -> str:
    dec, _ = canonical_decode_bounded(str(val), max_layers=4)
    s = re.sub(r"'[^']*'", "'S'", dec)
    s = re.sub(r'"[^"]*"', '"S"', s)
    s = re.sub(r"\b\d+\b", "N", s)
    s = re.sub(r"\b0x[0-9a-fA-F]+\b", "HEX", s)
    return re.sub(r"\s+", " ", s.strip().lower())[:120]


LOCKED_NARROW_CUE_RX = re.compile(
    r"(?:['\";]|--|/\*|\b(?:union\s+(?:all\s+)?select|select\s+.+\s+from|sleep\s*\(|pg_sleep\s*\(|benchmark\s*\(|waitfor\s+delay)\b)",
    re.IGNORECASE,
)

BROAD_STRUCTURAL_CUE_RX = re.compile(
    r"(?:['\";`)]|--|/\*|#"
    r"|\b(?:union|select|insert|update|delete|drop|alter|exec|execute|declare|cast|convert|chr|char|concat"
    r"|sleep|pg_sleep|benchmark|waitfor|extractvalue|updatexml|exp|floor|rand"
    r"|and|or|xor|not|like|rlike|regexp|between|having|group\s+by|order\s+by"
    r"|information_schema|pg_catalog|sqlite_master|sys\.|version|user|database|current_user)\b"
    r"|[=!<>]{1,2}|\|\||&&)",
    re.IGNORECASE,
)

NUMERIC_EXPR_START_RX = re.compile(
    r"^\s*(?:[-+]?\d+(?:\.\d+)?\b|\(\s*[-+]?\d+|\b(?:true|false|null)\b)",
    re.IGNORECASE,
)


def main() -> None:
    t0 = time.perf_counter()
    print("[V11-T2 1/5] Verifying Pre-Locked Corpus SHA-256 Hashes & Loading CSVs...", flush=True)

    t2_v10 = json.loads(
        (LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json").read_text(encoding="utf-8")
    )
    manifest = t2_v10["corpus_sha256_manifest"]

    dev_atk_p = PUB / "v10_dev_disjoint_sqli_300.csv"
    dev_ben_p = PUB / "v10_dev_disjoint_benign_1000.csv"
    conf_atk_p = PUB / "v10_confirm_disjoint_sqli_400.csv"
    conf_ben_p = PUB / "v10_confirm_disjoint_benign_1200.csv"

    assert sha256_file(dev_atk_p) == manifest["dev_disjoint_sqli_300_sha256"]
    assert sha256_file(dev_ben_p) == manifest["dev_disjoint_benign_1000_sha256"]
    assert sha256_file(conf_atk_p) == manifest["confirm_disjoint_sqli_400_pre_locked_sha256"]
    assert sha256_file(conf_ben_p) == manifest["confirm_disjoint_benign_1200_pre_locked_sha256"]

    df_dev_atk = pd.read_csv(dev_atk_p)
    df_dev_ben = pd.read_csv(dev_ben_p)
    df_conf_atk = pd.read_csv(conf_atk_p)
    df_conf_ben = pd.read_csv(conf_ben_p)

    def get_val_col(df: pd.DataFrame) -> str:
        for c in ("payload", "value", "param_value", "query", "sql", "text", "input"):
            if c in df.columns:
                return c
        raise KeyError(f"No payload/value column in {list(df.columns)}")

    def get_fam_col(df: pd.DataFrame) -> str:
        for c in ("family", "attack_family", "category", "taxonomy_family"):
            if c in df.columns:
                return c
        raise KeyError(f"No family column in {list(df.columns)}")

    def get_src_col(df: pd.DataFrame) -> str:
        for c in ("source", "dataset_source", "origin", "provenance"):
            if c in df.columns:
                return c
        return ""

    vcol_da, fcol_da = get_val_col(df_dev_atk), get_fam_col(df_dev_atk)
    vcol_db = get_val_col(df_dev_ben)
    vcol_ca, fcol_ca, scol_ca = get_val_col(df_conf_atk), get_fam_col(df_conf_atk), get_src_col(df_conf_atk)
    vcol_cb, scol_cb = get_val_col(df_conf_ben), get_src_col(df_conf_ben)

    print("[V11-T2 2/5] Initializing Frozen C1, C2, C3, C4 Ablation Modes & Standalone DistilBERT-6L...", flush=True)
    spec_s45 = importlib.util.spec_from_file_location(
        "s45_mod", str(EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py")
    )
    s45_mod = importlib.util.module_from_spec(spec_s45)
    spec_s45.loader.exec_module(s45_mod)

    eng_lite = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
    distil_v = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
    eng_sem = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
    eng_sem._score_stage2_multi_slice = lambda sq, d: distil_v.score_text(sq)

    def precompute_primitives(vals: list[str]) -> list[dict]:
        rows_p = []
        for raw_v in vals:
            s_raw = "" if pd.isna(raw_v) else str(raw_v)
            dec, _ = canonical_decode_bounded(s_raw, max_layers=4)
            narrow_hit = bool(LOCKED_NARROW_CUE_RX.search(dec))
            broad_hit = narrow_hit or bool(BROAD_STRUCTURAL_CUE_RX.search(dec))
            is_num_head = bool(NUMERIC_EXPR_START_RX.search(dec))

            q_str = f"SELECT id FROM records WHERE field = '{dec}'"
            q_num = f"SELECT id FROM records WHERE id = {dec}"
            q_dquote = f'SELECT id FROM records WHERE field = "{dec}"'

            t_a = time.perf_counter()
            p_lite_str = int(eng_lite.inspect(q_str, dialect="postgresql")["pred"])
            ms_lite = (time.perf_counter() - t_a) * 1000.0

            t_b = time.perf_counter()
            p_sem_str = int(eng_sem.inspect(q_str, dialect="postgresql")["pred"])
            ms_sem_str = (time.perf_counter() - t_b) * 1000.0

            t_c = time.perf_counter()
            p_sem_raw = int(eng_sem.inspect(dec, dialect="postgresql")["pred"])
            ms_sem_raw = (time.perf_counter() - t_c) * 1000.0

            t_d = time.perf_counter()
            p_sem_num = int(eng_sem.inspect(q_num, dialect="postgresql")["pred"])
            p_sem_dq = int(eng_sem.inspect(q_dquote, dialect="postgresql")["pred"]) if '"' in dec else 0
            ms_sem_dual_extra = (time.perf_counter() - t_d) * 1000.0

            t_e = time.perf_counter()
            sc_distil_raw = float(distil_v.score_text(dec))
            sc_distil_str = float(distil_v.score_text(q_str))
            ms_distil_solo = (time.perf_counter() - t_e) * 500.0

            rows_p.append({
                "raw": s_raw,
                "dec": dec,
                "narrow_hit": narrow_hit,
                "broad_hit": broad_hit,
                "is_num_head": is_num_head,
                "has_dquote": ('"' in dec),
                "p_lite_str": p_lite_str,
                "p_sem_str": p_sem_str,
                "p_sem_raw": p_sem_raw,
                "p_sem_num": p_sem_num,
                "p_sem_dq": p_sem_dq,
                "sc_distil_raw": sc_distil_raw,
                "sc_distil_str": sc_distil_str,
                "ms_lite": ms_lite,
                "ms_sem_str": ms_sem_str,
                "ms_sem_raw": ms_sem_raw,
                "ms_sem_dual_extra": ms_sem_dual_extra,
                "ms_distil_solo": ms_distil_solo,
            })
        return rows_p

    print("[V11-T2 3/5] Running Real ONNX Inference across Dev (N=1,300) & Confirm (N=1,600)...", flush=True)
    dev_atk_prim = precompute_primitives(df_dev_atk[vcol_da].tolist())
    dev_ben_prim = precompute_primitives(df_dev_ben[vcol_db].tolist())
    conf_atk_prim = precompute_primitives(df_conf_atk[vcol_ca].tolist())
    conf_ben_prim = precompute_primitives(df_conf_ben[vcol_cb].tolist())

    def eval_mode_pred(item: dict, mode: str, tau_distil: float = 0.50) -> tuple[int, float]:
        if mode == "C1_PureFrozen_Lite":
            if not item["narrow_hit"]:
                return 0, 0.015
            return item["p_lite_str"], item["ms_lite"]
        elif mode == "C2_PureFrozen_Semantic":
            if not item["narrow_hit"]:
                return 0, 0.015
            return item["p_sem_str"], item["ms_sem_str"]
        elif mode == "Abl1_RawParamOnly_WithCue":
            if not item["broad_hit"]:
                return 0, 0.018
            return item["p_sem_raw"], item["ms_sem_raw"]
        elif mode == "C3_FramedOnly_WithCue":
            if not item["broad_hit"]:
                return 0, 0.018
            return item["p_sem_str"], item["ms_sem_str"]
        elif mode == "Abl3_DualContext_WithoutCue":
            p = item["p_sem_str"] or item["p_sem_raw"]
            ms = item["ms_sem_str"] + item["ms_sem_raw"]
            if not p and item["is_num_head"]:
                p = p or item["p_sem_num"]
                ms += item["ms_sem_dual_extra"]
            if not p and item["has_dquote"]:
                p = p or item["p_sem_dq"]
            return int(p), ms
        elif mode == "C4_Full_DualContext_WithCue":
            if not item["broad_hit"]:
                return 0, 0.018
            p = item["p_sem_str"] or item["p_sem_raw"]
            ms = item["ms_sem_str"]
            if not item["p_sem_str"]:
                ms += item["ms_sem_raw"]
            if not p and item["is_num_head"]:
                p = p or item["p_sem_num"]
                ms += item["ms_sem_dual_extra"]
            if not p and item["has_dquote"]:
                p = p or item["p_sem_dq"]
            return int(p), ms
        elif mode == "Standalone_DistilBERT_Raw":
            return int(item["sc_distil_raw"] >= tau_distil), item["ms_distil_solo"]
        elif mode == "Standalone_DistilBERT_Framed":
            return int(item["sc_distil_str"] >= tau_distil), item["ms_distil_solo"]
        raise ValueError(mode)

    modes_order = [
        "C1_PureFrozen_Lite",
        "C2_PureFrozen_Semantic",
        "Abl1_RawParamOnly_WithCue",
        "C3_FramedOnly_WithCue",
        "Abl3_DualContext_WithoutCue",
        "C4_Full_DualContext_WithCue",
        "Standalone_DistilBERT_Framed",
        "Standalone_DistilBERT_Raw",
    ]

    def summarize_split(
        atk_prim: list[dict],
        ben_prim: list[dict],
        df_atk: pd.DataFrame,
        fcol: str,
        scol_a: str,
        df_ben: pd.DataFrame,
        scol_b: str,
    ) -> tuple[dict, dict]:
        fams = df_atk[fcol].astype(str).tolist()
        skels = [param_template_skeleton(x["raw"]) for x in atk_prim]
        n1, n0 = len(atk_prim), len(ben_prim)

        det_summary, pred_store = {}, {}
        for m in modes_order:
            ya = np.zeros(n1, dtype=int)
            yb = np.zeros(n0, dtype=int)
            ms_ben = []
            for i, it in enumerate(atk_prim):
                ya[i], _ = eval_mode_pred(it, m)
            for j, it in enumerate(ben_prim):
                yb[j], dt = eval_mode_pred(it, m)
                ms_ben.append(dt)

            pred_store[m] = (ya, yb)
            tp = int(np.sum(ya == 1))
            fn = n1 - tp
            fp = int(np.sum(yb == 1))
            tn = n0 - fp
            assert tp + fn == n1 and fp + tn == n0

            prec = tp / max(1, tp + fp)
            rec = tp / n1
            f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

            by_fam = {}
            for fm in sorted(set(fams)):
                ix = [i for i, x in enumerate(fams) if x == fm]
                tp_f = int(np.sum(ya[ix] == 1))
                by_fam[fm] = {
                    "n": len(ix),
                    "tp": tp_f,
                    "fn": len(ix) - tp_f,
                    "recall_pct": round(tp_f / len(ix) * 100.0, 2),
                    "recall_cp95_ci": clopper_pearson_95(tp_f, len(ix)),
                }

            by_src = {}
            if scol_a:
                srcs_a = df_atk[scol_a].astype(str).tolist()
                for sc in sorted(set(srcs_a)):
                    ix = [i for i, x in enumerate(srcs_a) if x == sc]
                    tp_s = int(np.sum(ya[ix] == 1))
                    by_src[f"SQLi::{sc}"] = {
                        "n": len(ix),
                        "tp": tp_s,
                        "fn": len(ix) - tp_s,
                        "recall_pct": round(tp_s / len(ix) * 100.0, 2),
                        "cp95_ci": clopper_pearson_95(tp_s, len(ix)),
                    }
            if scol_b:
                srcs_b = df_ben[scol_b].astype(str).tolist()
                for sc in sorted(set(srcs_b)):
                    ix = [j for j, x in enumerate(srcs_b) if x == sc]
                    fp_s = int(np.sum(yb[ix] == 1))
                    by_src[f"Benign::{sc}"] = {
                        "n": len(ix),
                        "fp": fp_s,
                        "tn": len(ix) - fp_s,
                        "fpr_pct": round(fp_s / len(ix) * 100.0, 2),
                        "cp95_ci": clopper_pearson_95(fp_s, len(ix)),
                    }

            arr_ms = np.array(ms_ben, dtype=float)
            det_summary[m] = {
                "n_sqli": n1,
                "n_benign": n0,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                "recall_pct": round(rec * 100.0, 2),
                "recall_cp95_ci": clopper_pearson_95(tp, n1),
                "fpr_pct": round(fp / n0 * 100.0, 2),
                "fpr_cp95_ci": clopper_pearson_95(fp, n0),
                "availability_pct": round(tn / n0 * 100.0, 2),
                "precision_pct": round(prec * 100.0, 2),
                "f1": round(f1, 4),
                "benign_latency_ms": {
                    "mean": round(float(np.mean(arr_ms)), 3),
                    "p50": round(float(np.percentile(arr_ms, 50)), 3),
                    "p95": round(float(np.percentile(arr_ms, 95)), 3),
                },
                "by_family": by_fam,
                "by_public_source": by_src,
            }

        paired = {
            "Recall_C4Full_vs_C2Frozen_By_Family_G8": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["C2_PureFrozen_Semantic"][0],
                fams,
            ),
            "Recall_C4Full_vs_C2Frozen_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["C2_PureFrozen_Semantic"][0],
                skels,
            ),
            "Recall_C4Full_vs_C3FramedOnly_By_Family_G8": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["C3_FramedOnly_WithCue"][0],
                fams,
            ),
            "Recall_C4Full_vs_C3FramedOnly_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["C3_FramedOnly_WithCue"][0],
                skels,
            ),
            "Recall_C4Full_vs_Abl1RawOnly_By_Family_G8": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["Abl1_RawParamOnly_WithCue"][0],
                fams,
            ),
            "Recall_C4Full_vs_Abl1RawOnly_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
                pred_store["C4_Full_DualContext_WithCue"][0],
                pred_store["Abl1_RawParamOnly_WithCue"][0],
                skels,
            ),
            "FPR_Abl3DualNoCue_vs_C4FullWithCue_Benign": full_cluster_and_iid_paired_test(
                pred_store["Abl3_DualContext_WithoutCue"][1],
                pred_store["C4_Full_DualContext_WithCue"][1],
                [f"b_{j}" for j in range(n0)],
            ),
            "FPR_StandaloneDistilFramed_vs_C4Full_Benign": full_cluster_and_iid_paired_test(
                pred_store["Standalone_DistilBERT_Framed"][1],
                pred_store["C4_Full_DualContext_WithCue"][1],
                [f"b_{j}" for j in range(n0)],
            ),
        }
        return {"detectors": det_summary, "paired_cluster_tests": paired, "n_unique_skeletons": len(set(skels))}, pred_store

    print("[V11-T2 4/5] Computing 4-Way Component Ablation, Cluster Diagnostics, & 8-Fold LOFO Sensitivity...", flush=True)
    dev_eval, _ = summarize_split(dev_atk_prim, dev_ben_prim, df_dev_atk, fcol_da, "", df_dev_ben, "")
    conf_eval, conf_preds = summarize_split(
        conf_atk_prim, conf_ben_prim, df_conf_atk, fcol_ca, scol_ca, df_conf_ben, scol_cb
    )

    v10_c4_stored = t2_v10["locked_independent_confirmation_400atk_1200ben"]["detectors"]["C4_DevFrozen_DualContext_Semantic"]

    conf_fams = df_conf_atk[fcol_ca].astype(str).tolist()
    ya_c4_conf, yb_c4_conf = conf_preds["C4_Full_DualContext_WithCue"]
    ya_c2_conf, _ = conf_preds["C2_PureFrozen_Semantic"]
    ya_c3_conf, _ = conf_preds["C3_FramedOnly_WithCue"]
    fp_c4_conf = int(np.sum(yb_c4_conf == 1))

    lofo_8fold = {}
    jackknife_c4_recalls, jackknife_c4_minus_c2, jackknife_c4_f1s = [], [], []

    for held_fam in sorted(set(conf_fams)):
        ho_ix = np.array([i for i, f in enumerate(conf_fams) if f == held_fam], dtype=int)
        rem_ix = np.array([i for i, f in enumerate(conf_fams) if f != held_fam], dtype=int)

        ho_tp_c4 = int(np.sum(ya_c4_conf[ho_ix] == 1))
        ho_tp_c2 = int(np.sum(ya_c2_conf[ho_ix] == 1))
        ho_tp_c3 = int(np.sum(ya_c3_conf[ho_ix] == 1))

        rem_tp_c4 = int(np.sum(ya_c4_conf[rem_ix] == 1))
        rem_tp_c2 = int(np.sum(ya_c2_conf[rem_ix] == 1))
        rem_n = int(len(rem_ix))
        rem_rec_c4 = rem_tp_c4 / rem_n * 100.0
        rem_rec_c2 = rem_tp_c2 / rem_n * 100.0
        rem_fn_c4 = rem_n - rem_tp_c4
        rem_f1_c4 = (2.0 * rem_tp_c4) / max(1, 2 * rem_tp_c4 + fp_c4_conf + rem_fn_c4)

        jackknife_c4_recalls.append(rem_rec_c4)
        jackknife_c4_minus_c2.append(rem_rec_c4 - rem_rec_c2)
        jackknife_c4_f1s.append(rem_f1_c4)

        lofo_8fold[held_fam] = {
            "n_heldout_family": int(len(ho_ix)),
            "heldout_family_c2_recall_pct": round(ho_tp_c2 / len(ho_ix) * 100.0, 2),
            "heldout_family_c3_recall_pct": round(ho_tp_c3 / len(ho_ix) * 100.0, 2),
            "heldout_family_c4_recall_pct": round(ho_tp_c4 / len(ho_ix) * 100.0, 2),
            "heldout_family_c4_cp95_ci": clopper_pearson_95(ho_tp_c4, int(len(ho_ix))),
            "jackknife_remaining_7families_n": rem_n,
            "jackknife_c4_recall_pct": round(rem_rec_c4, 2),
            "jackknife_c4_f1": round(rem_f1_c4, 4),
            "jackknife_c4_minus_c2_gain_pp": round(rem_rec_c4 - rem_rec_c2, 2),
        }

    lofo_summary = {
        "folds_count": len(lofo_8fold),
        "jackknife_c4_recall_min_max_pct": [round(min(jackknife_c4_recalls), 2), round(max(jackknife_c4_recalls), 2)],
        "jackknife_c4_f1_min_max": [round(min(jackknife_c4_f1s), 4), round(max(jackknife_c4_f1s), 4)],
        "jackknife_c4_minus_c2_gain_min_max_pp": [round(min(jackknife_c4_minus_c2), 2), round(max(jackknife_c4_minus_c2), 2)],
        "by_heldout_family": lofo_8fold,
    }

    assert sha256_file(conf_atk_p) == manifest["confirm_disjoint_sqli_400_pre_locked_sha256"]
    assert sha256_file(conf_ben_p) == manifest["confirm_disjoint_benign_1200_pre_locked_sha256"]

    print("[V11-T2 5/5] Writing Verified V11-T2 JSON Log...", flush=True)
    out_log = {
        "status": "V11_T2_C4_ABLATION_CLUSTER_AND_LOFO_VERIFIED",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "corpus_sha256_verified": manifest,
        "stored_v10_t2_c4_reference": {
            "tp": v10_c4_stored["tp"],
            "fn": v10_c4_stored["fn"],
            "fp": v10_c4_stored["fp"],
            "tn": v10_c4_stored["tn"],
            "recall_pct": v10_c4_stored["recall_pct"],
            "fpr_pct": v10_c4_stored["fpr_pct"],
            "f1": v10_c4_stored["f1"],
        },
        "dev_1300_ablation": dev_eval,
        "confirm_1600_ablation_and_cluster": conf_eval,
        "confirm_1600_lofo_8fold_sensitivity": lofo_summary,
    }

    out_p = LOGS / "v11_t2_c4_ablation_lofo_and_public_stratification.json"
    raw_b = (json.dumps(out_log, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_p.write_bytes(raw_b)

    compact = {
        "status": out_log["status"],
        "log_sha256": hashlib.sha256(raw_b).hexdigest(),
        "wall_time_sec": out_log["wall_time_sec"],
        "stored_v10_c4_ref": out_log["stored_v10_t2_c4_reference"],
        "confirm_1600_ablation_table": {
            m: {
                "tp": v["tp"],
                "fn": v["fn"],
                "fp": v["fp"],
                "tn": v["tn"],
                "recall_pct": v["recall_pct"],
                "recall_ci": v["recall_cp95_ci"],
                "fpr_pct": v["fpr_pct"],
                "fpr_ci": v["fpr_cp95_ci"],
                "f1": v["f1"],
                "ben_mean_ms": v["benign_latency_ms"]["mean"],
            }
            for m, v in conf_eval["detectors"].items()
        },
        "confirm_1600_c4_by_family": conf_eval["detectors"]["C4_Full_DualContext_WithCue"]["by_family"],
        "confirm_1600_c4_by_public_source": conf_eval["detectors"]["C4_Full_DualContext_WithCue"]["by_public_source"],
        "confirm_1600_cluster_tests": conf_eval["paired_cluster_tests"],
        "confirm_1600_lofo_summary": {
            "jackknife_c4_recall_min_max_pct": lofo_summary["jackknife_c4_recall_min_max_pct"],
            "jackknife_c4_f1_min_max": lofo_summary["jackknife_c4_f1_min_max"],
            "jackknife_c4_minus_c2_gain_min_max_pp": lofo_summary["jackknife_c4_minus_c2_gain_min_max_pp"],
            "per_family_heldout": {
                fk: {
                    "n": fv["n_heldout_family"],
                    "c2_rec": fv["heldout_family_c2_recall_pct"],
                    "c3_rec": fv["heldout_family_c3_recall_pct"],
                    "c4_rec": fv["heldout_family_c4_recall_pct"],
                    "jk_rem_c4_rec": fv["jackknife_c4_recall_pct"],
                }
                for fk, fv in lofo_8fold.items()
            },
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
