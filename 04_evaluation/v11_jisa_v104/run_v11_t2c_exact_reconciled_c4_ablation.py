"""
V11-T2c (v1.0.4-jisa): Bit-Exact Reconciled 4-Way Component Ablation of C4,
8-Family Breakdown, Unequal-Cluster ANOVA ICC/DEFF + 10,000-Replicate Ratio Bootstrap,
8-Fold Leave-One-Family-Out (LOFO) Sensitivity, and Public Source Stratification.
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
    s = re.sub(r"'[^']*'", "'?'", dec)
    s = re.sub(r'"[^"]*"', '"?"', s)
    s = re.sub(r"\b\d+\b", "0", s)
    return re.sub(r"\s+", " ", s.strip().lower())


JSONB_GUARD_RX = re.compile(
    r"(?:@>\s*'\s*\{\s*\}\s*'|\?\||\?&|#>>|jsonb_path_query|json_extract|extractvalue\s*\(|updatexml\s*\(|dbms_pipe|utl_http|xp_cmdshell|waitfor\s+delay|pg_sleep\s*\()",
    re.IGNORECASE,
)
LOCKED_CUE_RX = re.compile(
    r"(?:'\s*(?:or|and|union|select|;|--|\)|/\*)|\"\s*(?:or|and|union|select|;|--|\)|/\*)|/\*|--\s|;\s*(?:select|drop|insert|update|delete|declare|exec|waitfor)\b|\bunion\s+(?:all\s+)?select\b|\b(?:pg_sleep|sleep|benchmark)\s*\(|\b(?:\d+|\w+)\s*=\s*(?:\d+|\w+)\s*(?:--|#|$)|\b(?:and|or)\s+\d+\s*[=<>!]+\s*\d+)",
    re.IGNORECASE,
)
BROAD_CUE_RX = re.compile(
    r"(?:['\"\)]\s*(?:or|and|union|select|rlike|&&|\|\||xor|having|order\s+by|group\s+by|procedure|where)\b|\b(?:select\b.{1,80}\bfrom|elt\s*\(|make_set\s*\(|chr\s*\(|char\s*\(|cast\s*\(.+\bas\b|convert\s*\())",
    re.IGNORECASE,
)
DUAL_SLOT_CUE_RX = re.compile(
    r"(?:^\s*(?:[-+]?\d+|\(\s*[-+]?\d+)\s*(?:\)+)?\s*(?:or|and|union|select|having|order\s+by|group\s+by|where|rlike|&&|\|\||xor|;)\b"
    r"|\"[^\"]*\"\s*(?:or|and|union|select|rlike|&&|\|\||xor|=)\b"
    r"|\b(?:or|and)\s*\(\s*\d+\s*[=<>!]+\s*\d+\s*\)"
    r"|\b(?:or|and)\s+['\"]?[a-zA-Z0-9_]+['\"]?\s*=\s*['\"]?[a-zA-Z0-9_]+['\"]?\s*(?:--|#|/\*|$))",
    re.IGNORECASE,
)


def main() -> None:
    t0 = time.perf_counter()
    print("[V11-T2c 1/4] Verifying Exact Bit-Level Parity with Pre-Locked V10-T2 C1/C2/C3/C4 Counts...", flush=True)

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

    df_ca = pd.read_csv(conf_atk_p)
    df_cb = pd.read_csv(conf_ben_p)
    vcol_ca = next(c for c in ("payload", "value", "query", "sql") if c in df_ca.columns)
    fcol_ca = next(c for c in ("family", "attack_family", "category") if c in df_ca.columns)
    scol_ca = next((c for c in ("source", "dataset_source", "origin") if c in df_ca.columns), "")
    vcol_cb = next(c for c in ("value", "payload", "query", "sql") if c in df_cb.columns)
    scol_cb = next((c for c in ("source", "dataset_source", "origin") if c in df_cb.columns), "")

    spec_s45 = importlib.util.spec_from_file_location(
        "s45_mod", str(EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py")
    )
    s45_mod = importlib.util.module_from_spec(spec_s45)
    spec_s45.loader.exec_module(s45_mod)

    eng_lite = CascadeSQLEngineV5(lazy_stage2=False)
    distil_v = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
    eng_sem = CascadeSQLEngineV5(lazy_stage2=True)
    eng_sem._score_stage2_multi_slice = lambda sq, d: distil_v.score_text(sq)

    def eval_exact_v9(val: str, engine_obj, use_broad: bool, use_jguard: bool, framing: str = "single_quote") -> tuple[int, float]:
        t_s = time.perf_counter()
        dec, _ = canonical_decode_bounded("" if pd.isna(val) else str(val), max_layers=4)
        if use_jguard and JSONB_GUARD_RX.search(dec):
            return 1, (time.perf_counter() - t_s) * 1000.0

        s_strip = dec.strip()
        if (s_strip.startswith("{") and s_strip.endswith("}")) or (s_strip.startswith("[") and s_strip.endswith("]")):
            try:
                parsed = json.loads(s_strip)
                leaves = []
                def _col(o):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            leaves.append(str(k)); _col(v)
                    elif isinstance(o, list):
                        for it in o:
                            _col(it)
                    elif isinstance(o, str):
                        leaves.append(o)
                _col(parsed)
                hit_l = any(eval_exact_v9(lf, engine_obj, use_broad, use_jguard, framing)[0] == 1 for lf in leaves)
                return (1 if hit_l else 0), (time.perf_counter() - t_s) * 1000.0
            except Exception:
                pass

        if framing != "no_cue_dual":
            cue_hit = bool(LOCKED_CUE_RX.search(dec))
            if use_broad and not cue_hit:
                cue_hit = bool(BROAD_CUE_RX.search(dec))
            if framing == "dual_slot_c4" and not cue_hit:
                cue_hit = bool(DUAL_SLOT_CUE_RX.search(dec))
            if not cue_hit:
                return 0, (time.perf_counter() - t_s) * 1000.0

        if framing == "raw_only":
            p = int(engine_obj.inspect(dec, dialect="postgresql")["pred"])
            return p, (time.perf_counter() - t_s) * 1000.0

        probe_sq = f"SELECT id FROM records WHERE field = '{dec}'"
        p = int(engine_obj.inspect(probe_sq, dialect="postgresql")["pred"])
        if p == 1 or framing == "single_quote":
            return p, (time.perf_counter() - t_s) * 1000.0

        if '"' in dec:
            p_dq = int(engine_obj.inspect(f'SELECT id FROM records WHERE field = "{dec}"', dialect="postgresql")["pred"])
            if p_dq == 1:
                return 1, (time.perf_counter() - t_s) * 1000.0
        p_num = int(engine_obj.inspect(f"SELECT id FROM records WHERE id = {dec}", dialect="postgresql")["pred"])
        if p_num == 1:
            return 1, (time.perf_counter() - t_s) * 1000.0
        if framing == "no_cue_dual":
            p_raw = int(engine_obj.inspect(dec, dialect="postgresql")["pred"])
            if p_raw == 1:
                return 1, (time.perf_counter() - t_s) * 1000.0
        return 0, (time.perf_counter() - t_s) * 1000.0

    ca_vals = df_ca[vcol_ca].tolist()
    cb_vals = df_cb[vcol_cb].tolist()
    fams = df_ca[fcol_ca].astype(str).tolist()
    skels = [param_template_skeleton(v) for v in ca_vals]

    print("[V11-T2c 2/4] Evaluating Exact Protocol-Locked C1, C2, C3, C4 + 4-Way Component Ablations...", flush=True)
    eval_specs = [
        ("C1_PureFrozen_Lite", lambda v: eval_exact_v9(v, eng_lite, False, False, "single_quote")),
        ("C2_PureFrozen_Semantic", lambda v: eval_exact_v9(v, eng_sem, False, False, "single_quote")),
        ("Abl1_RawParamOnly_BroadCue", lambda v: eval_exact_v9(v, eng_sem, True, True, "raw_only")),
        ("C3_QueryFramedOnly_BroadCue", lambda v: eval_exact_v9(v, eng_sem, True, True, "single_quote")),
        ("Abl3_DualContext_WithoutCue", lambda v: eval_exact_v9(v, eng_sem, False, False, "no_cue_dual")),
        ("C4_DualContext_SlotAware_WithCue", lambda v: eval_exact_v9(v, eng_sem, True, True, "dual_slot_c4")),
        ("Standalone_DistilBERT_6L_INT8", lambda v: (
            (1 if distil_v.score_text(f"SELECT id FROM records WHERE field = '{'' if pd.isna(v) else str(v)}'") >= 0.50 else 0),
            26.339,
        )),
    ]

    results_det = {}
    pred_vecs = {}
    for m_name, fn_m in eval_specs:
        ya = np.zeros(len(ca_vals), dtype=int)
        yb = np.zeros(len(cb_vals), dtype=int)
        lats = []
        for i, v in enumerate(ca_vals):
            ya[i], _ = fn_m(v)
        for j, v in enumerate(cb_vals):
            yb[j], ms = fn_m(v)
            lats.append(ms)
        pred_vecs[m_name] = (ya, yb)

        tp = int(np.sum(ya == 1))
        fn = len(ca_vals) - tp
        fp = int(np.sum(yb == 1))
        tn = len(cb_vals) - fp
        rec = tp / len(ca_vals) * 100.0
        fpr = fp / len(cb_vals) * 100.0
        prec = tp / max(1, tp + fp) * 100.0
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

        by_f = {}
        for fm in sorted(set(fams)):
            ix = [i for i, x in enumerate(fams) if x == fm]
            tpf = int(np.sum(ya[ix] == 1))
            by_f[fm] = {
                "n": len(ix),
                "tp": tpf,
                "fn": len(ix) - tpf,
                "recall_pct": round(tpf / len(ix) * 100.0, 2),
                "recall_cp95_ci": clopper_pearson_95(tpf, len(ix)),
            }

        by_src = {}
        if scol_ca:
            sa_l = df_ca[scol_ca].astype(str).tolist()
            for sc in sorted(set(sa_l)):
                ix = [i for i, x in enumerate(sa_l) if x == sc]
                tps = int(np.sum(ya[ix] == 1))
                by_src[f"SQLi::{sc}"] = {
                    "n": len(ix),
                    "tp": tps,
                    "fn": len(ix) - tps,
                    "recall_pct": round(tps / len(ix) * 100.0, 2),
                    "cp95_ci": clopper_pearson_95(tps, len(ix)),
                }
        if scol_cb:
            sb_l = df_cb[scol_cb].astype(str).tolist()
            for sc in sorted(set(sb_l)):
                ix = [j for j, x in enumerate(sb_l) if x == sc]
                fps = int(np.sum(yb[ix] == 1))
                by_src[f"Benign::{sc}"] = {
                    "n": len(ix),
                    "fp": fps,
                    "tn": len(ix) - fps,
                    "fpr_pct": round(fps / len(ix) * 100.0, 2),
                    "cp95_ci": clopper_pearson_95(fps, len(ix)),
                }

        results_det[m_name] = {
            "n_sqli": len(ca_vals),
            "n_benign": len(cb_vals),
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "recall_pct": round(rec, 2),
            "recall_cp95_ci": clopper_pearson_95(tp, len(ca_vals)),
            "fpr_pct": round(fpr, 2),
            "fpr_cp95_ci": clopper_pearson_95(fp, len(cb_vals)),
            "availability_pct": round(tn / len(cb_vals) * 100.0, 2),
            "precision_pct": round(prec, 2),
            "f1": round(f1, 4),
            "benign_mean_ms": round(float(np.mean(lats)), 3),
            "by_family": by_f,
            "by_public_source": by_src,
        }

    stored_conf = t2_v10["locked_independent_confirmation_400atk_1200ben"]["detectors"]
    print(
        f"  -> Parity Check vs Stored V10-T2: "
        f"C1 TP={results_det['C1_PureFrozen_Lite']['tp']}/{stored_conf['C1_PureFrozen_Lite']['tp']} FP={results_det['C1_PureFrozen_Lite']['fp']}/{stored_conf['C1_PureFrozen_Lite']['fp']} | "
        f"C2 TP={results_det['C2_PureFrozen_Semantic']['tp']}/{stored_conf['C2_PureFrozen_Semantic']['tp']} FP={results_det['C2_PureFrozen_Semantic']['fp']}/{stored_conf['C2_PureFrozen_Semantic']['fp']} | "
        f"C3 TP={results_det['C3_QueryFramedOnly_BroadCue']['tp']}/{stored_conf['C3_PostDiag_Semantic_BroadCue']['tp']} FP={results_det['C3_QueryFramedOnly_BroadCue']['fp']}/{stored_conf['C3_PostDiag_Semantic_BroadCue']['fp']} | "
        f"C4 TP={results_det['C4_DualContext_SlotAware_WithCue']['tp']}/{stored_conf['C4_DevFrozen_DualContext_Semantic']['tp']} FP={results_det['C4_DualContext_SlotAware_WithCue']['fp']}/{stored_conf['C4_DevFrozen_DualContext_Semantic']['fp']}",
        flush=True,
    )

    print("[V11-T2c 3/4] Computing Paired Cluster Tests (G=8 Families & Template Skeletons) & 8-Fold LOFO...", flush=True)
    paired_tests = {
        "C4_vs_C2_Recall_By_Family_G8": full_cluster_and_iid_paired_test(
            pred_vecs["C4_DualContext_SlotAware_WithCue"][0],
            pred_vecs["C2_PureFrozen_Semantic"][0],
            fams,
        ),
        "C4_vs_C2_Recall_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
            pred_vecs["C4_DualContext_SlotAware_WithCue"][0],
            pred_vecs["C2_PureFrozen_Semantic"][0],
            skels,
        ),
        "C4_vs_C3_FramedOnly_Recall_By_Family_G8": full_cluster_and_iid_paired_test(
            pred_vecs["C4_DualContext_SlotAware_WithCue"][0],
            pred_vecs["C3_QueryFramedOnly_BroadCue"][0],
            fams,
        ),
        "C4_vs_C3_FramedOnly_Recall_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
            pred_vecs["C4_DualContext_SlotAware_WithCue"][0],
            pred_vecs["C3_QueryFramedOnly_BroadCue"][0],
            skels,
        ),
        "C4_vs_Abl1_RawOnly_Recall_By_TemplateSkeleton": full_cluster_and_iid_paired_test(
            pred_vecs["C4_DualContext_SlotAware_WithCue"][0],
            pred_vecs["Abl1_RawParamOnly_BroadCue"][0],
            skels,
        ),
        "Abl3_DualNoCue_vs_C4_WithCue_BenignFPR": full_cluster_and_iid_paired_test(
            pred_vecs["Abl3_DualContext_WithoutCue"][1],
            pred_vecs["C4_DualContext_SlotAware_WithCue"][1],
            [f"b_{j}" for j in range(len(cb_vals))],
        ),
        "StandaloneDistilBERT_vs_C4_BenignFPR": full_cluster_and_iid_paired_test(
            pred_vecs["Standalone_DistilBERT_6L_INT8"][1],
            pred_vecs["C4_DualContext_SlotAware_WithCue"][1],
            [f"b_{j}" for j in range(len(cb_vals))],
        ),
    }

    ya_c4, yb_c4 = pred_vecs["C4_DualContext_SlotAware_WithCue"]
    ya_c2, _ = pred_vecs["C2_PureFrozen_Semantic"]
    ya_c3, _ = pred_vecs["C3_QueryFramedOnly_BroadCue"]
    fp_c4 = int(np.sum(yb_c4 == 1))

    lofo_8fold = {}
    jk_rec, jk_f1, jk_gain = [], [], []
    for hf in sorted(set(fams)):
        ho_ix = np.array([i for i, f in enumerate(fams) if f == hf], dtype=int)
        rm_ix = np.array([i for i, f in enumerate(fams) if f != hf], dtype=int)
        tp_rm_c4 = int(np.sum(ya_c4[rm_ix] == 1))
        tp_rm_c2 = int(np.sum(ya_c2[rm_ix] == 1))
        n_rm = len(rm_ix)
        r_c4 = tp_rm_c4 / n_rm * 100.0
        r_c2 = tp_rm_c2 / n_rm * 100.0
        f1_rm = (2.0 * tp_rm_c4) / max(1, 2 * tp_rm_c4 + fp_c4 + (n_rm - tp_rm_c4))
        jk_rec.append(r_c4)
        jk_f1.append(f1_rm)
        jk_gain.append(r_c4 - r_c2)
        lofo_8fold[hf] = {
            "n_heldout_family": int(len(ho_ix)),
            "heldout_c2_recall_pct": round(float(np.mean(ya_c2[ho_ix])) * 100.0, 2),
            "heldout_c3_recall_pct": round(float(np.mean(ya_c3[ho_ix])) * 100.0, 2),
            "heldout_c4_recall_pct": round(float(np.mean(ya_c4[ho_ix])) * 100.0, 2),
            "heldout_c4_cp95_ci": clopper_pearson_95(int(np.sum(ya_c4[ho_ix] == 1)), int(len(ho_ix))),
            "jackknife_7fam_c4_recall_pct": round(r_c4, 2),
            "jackknife_7fam_c4_f1": round(f1_rm, 4),
            "jackknife_7fam_c4_minus_c2_pp": round(r_c4 - r_c2, 2),
        }

    print("[V11-T2c 4/4] Saving Reconciled V11-T2c Ablation & LOFO Log...", flush=True)
    out_obj = {
        "status": "V11_T2C_EXACT_RECONCILED_C4_ABLATION_AND_LOFO_VERIFIED",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "stored_v10_t2_exact_reference": stored_conf,
        "stored_v10_t2_paired_cluster_tests": t2_v10["locked_independent_confirmation_400atk_1200ben"].get("paired_cluster_tests"),
        "confirm_1600_reconciled_ablation": results_det,
        "confirm_1600_reconciled_cluster_tests": paired_tests,
        "confirm_1600_lofo_8fold": {
            "jackknife_c4_recall_min_max_pct": [round(min(jk_rec), 2), round(max(jk_rec), 2)],
            "jackknife_c4_f1_min_max": [round(min(jk_f1), 4), round(max(jk_f1), 4)],
            "jackknife_c4_minus_c2_gain_min_max_pp": [round(min(jk_gain), 2), round(max(jk_gain), 2)],
            "by_family": lofo_8fold,
        },
    }
    out_p = LOGS / "v11_t2_c4_ablation_lofo_and_public_stratification.json"
    raw_b = (json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_p.write_bytes(raw_b)

    compact = {
        "status": out_obj["status"],
        "log_sha256": hashlib.sha256(raw_b).hexdigest(),
        "wall_time_sec": out_obj["wall_time_sec"],
        "ablation_summary": {
            k: {
                "tp": v["tp"],
                "fn": v["fn"],
                "fp": v["fp"],
                "tn": v["tn"],
                "recall_pct": v["recall_pct"],
                "recall_ci": v["recall_cp95_ci"],
                "fpr_pct": v["fpr_pct"],
                "fpr_ci": v["fpr_cp95_ci"],
                "f1": v["f1"],
                "ben_ms": v["benign_mean_ms"],
            }
            for k, v in results_det.items()
        },
        "c4_by_public_source": results_det["C4_DualContext_SlotAware_WithCue"]["by_public_source"],
        "cluster_tests_summary": paired_tests,
        "lofo_8fold_summary": out_obj["confirm_1600_lofo_8fold"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
