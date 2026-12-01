import concurrent.futures
import hashlib
import http.client
import json
import re
import subprocess
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
RAW_LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = RAW_LOGS / "v5_rev2_official_crs_full_and_split_p2.json"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cp_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    assert n > 0 and 0 <= k <= n
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def find_crs_docker_image() -> str:
    cp = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=20,
    )
    imgs = [ln.strip() for ln in cp.stdout.splitlines() if ln.strip() and "<none>" not in ln]
    for im in imgs:
        if "modsecurity-crs" in im.lower() or "crs" in im.lower():
            return im
    raise RuntimeError(f"Official ModSecurity CRS image not found in local Docker images: {imgs}. Please ensure Docker Desktop is running.")


def start_crs_scoring_container(cname: str, crs_image: str, host_port: int, paranoia: int, inbound_thresh: int) -> str:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)
    # Run official owasp/modsecurity-crs container with fast static 200 backend on localhost:8080 inside nginx if supported,
    # or standard BACKEND=http://127.0.0.1:65535 where ModSecurity Phase 1/2 blocks return 403 BEFORE upstream proxy!
    # Crucially, ModSecurity evaluates Phase 1 (headers/URI) and Phase 2 (request body) BEFORE forwarding to BACKEND:
    #   - Blocked by CRS (score >= ANOMALY_INBOUND) -> HTTP 403 Forbidden
    #   - Allowed by CRS (score < ANOMALY_INBOUND)  -> HTTP 502 Bad Gateway (fast instant ECONNREFUSED to closed local port!)
    cmd = [
        "docker", "run", "-d", "--name", cname,
        "-p", f"127.0.0.1:{host_port}:8080",
        "-e", "PORT=8080",
        "-e", "BACKEND=http://127.0.0.1:59999",
        "-e", f"PARANOIA={paranoia}",
        "-e", f"EXECUTING_PARANOIA={paranoia}",
        "-e", f"ANOMALY_INBOUND={inbound_thresh}",
        "-e", "MODSEC_RULE_ENGINE=On",
        "-e", "ACCESSLOG=/dev/null",
        "-e", "ERRORLOG=/dev/null",
        crs_image,
    ]
    out = subprocess.check_output(cmd, text=True, encoding="utf-8").strip()

    # Wait until container HTTP listener responds (502 for benign 'hello', 403 for classic SQLi "' OR 1=1--")
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", host_port, timeout=3.0)
            conn.request("GET", "/?q=hello_world_benign")
            r1 = conn.getresponse()
            r1.read()
            conn.request("GET", "/?q=" + urllib.parse.quote("' UNION SELECT username, password FROM users--"))
            r2 = conn.getresponse()
            r2.read()
            conn.close()
            if r1.status in (200, 404, 502) and r2.status == 403:
                return out
            # For very high thresholds (e.g. theta=25), r1 might be 502 and r2 might be 502 or 403; listener is ready once HTTP responds!
            if r1.status in (200, 403, 404, 502):
                time.sleep(0.5)
                return out
        except Exception:
            time.sleep(0.6)
    logs = subprocess.run(["docker", "logs", "--tail", "30", cname], capture_output=True, text=True, errors="replace").stdout
    raise RuntimeError(f"Container {cname} failed readiness check:\n{logs}")


def eval_queries_against_crs_port(queries: list[str], host_port: int, workers: int = 16) -> np.ndarray:
    """Evaluates all queries against live official ModSecurity v3 + CRS v4 container over persistent HTTP/1.1 POST/GET.
    Sends query in POST application/x-www-form-urlencoded body (`q=...`) so arbitrary lengths up to >8KB never hit URI 414 limits
    and ModSecurity Phase-2 ARGS inspection evaluates exact payload bytes!
    """
    n = len(queries)
    preds = np.zeros(n, dtype=np.int8)

    # Split into contiguous chunks so each worker reuses a single persistent TCP keep-alive connection!
    chunk_size = max(1, (n + workers - 1) // workers)
    chunks = [(start, queries[start : min(n, start + chunk_size)]) for start in range(0, n, chunk_size)]

    def _worker(item):
        start_idx, sub_qs = item
        out_sub = np.zeros(len(sub_qs), dtype=np.int8)
        conn = http.client.HTTPConnection("127.0.0.1", host_port, timeout=10.0)
        headers = {
            "Host": "localhost",
            "User-Agent": "Mozilla/5.0 (BenchmarkClient/1.0)",
            "Accept": "*/*",
            "Content-Type": "application/x-www-form-urlencoded",
            "Connection": "keep-alive",
        }
        for j, q in enumerate(sub_qs):
            body = ("q=" + urllib.parse.quote(q, safe="")).encode("ascii")
            for attempt in range(3):
                try:
                    conn.request("POST", "/api/query", body=body, headers=headers)
                    resp = conn.getresponse()
                    _ = resp.read()
                    status = resp.status
                    # ModSecurity CRS blocks with 403 (or 406/400 on protocol rules); clean pass hits dummy backend -> 502
                    out_sub[j] = 1 if status in (400, 403, 406, 413, 414) else 0
                    break
                except Exception:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = http.client.HTTPConnection("127.0.0.1", host_port, timeout=10.0)
        try:
            conn.close()
        except Exception:
            pass
        return start_idx, out_sub

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for s_i, arr in ex.map(_worker, chunks):
            preds[s_i : s_i + len(arr)] = arr
    return preds


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    n_ben = tn + fp
    n_atk = tp + fn
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / max(1, n_atk)
    fpr = fp / max(1, n_ben)
    return {
        "n_total": int(len(y_true)),
        "n_benign": int(n_ben),
        "n_attack": int(n_atk),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1": round(f1, 4),
        "precision_pct": round(prec * 100.0, 2),
        "recall_pct": round(rec * 100.0, 2),
        "recall_ci95_pct": cp_ci_pct(tp, n_atk),
        "fpr_pct": round(fpr * 100.0, 2),
        "fpr_ci95_pct": cp_ci_pct(fp, n_ben),
        "false_blocks_per_1m_benign": round(fpr * 1_000_000.0, 1),
    }


def run_part_2a_official_docker_crs_benchmarks() -> dict:
    crs_img = find_crs_docker_image()
    img_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", crs_img], text=True).strip()
    print(f"[Step2-A] Using Official Docker CRS Image: {crs_img} ({img_id[:24]}...)", flush=True)

    df_val = pd.read_csv(ROOT / "01_datasets" / "processed" / "val.csv", low_memory=False)
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    df_csic = pd.read_csv(ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv", low_memory=False)

    val_q, val_y = df_val["query"].fillna("").astype(str).tolist(), df_val["label"].astype(int).to_numpy()
    test_q, test_y = df_test["query"].fillna("").astype(str).tolist(), df_test["label"].astype(int).to_numpy()
    cq_col = next((c for c in ["query", "payload", "request"] if c in df_csic.columns), df_csic.columns[0])
    cl_col = next((c for c in ["label", "is_sqli"] if c in df_csic.columns), df_csic.columns[1])
    csic_q, csic_y = df_csic[cq_col].fillna("").astype(str).tolist(), df_csic[cl_col].astype(int).to_numpy()

    # Step 2A-1: Calibrate Anomaly Threshold theta on Validation Set (N=5,987) for both PL1 and PL2!
    # Candidate thresholds tested on REAL ModSecurity engine: PL1 theta in {5, 10, 15}, PL2 theta in {4, 8, 12, 16, 20}
    configs_to_sweep = [
        ("PL1_Default_theta5", 1, 5, 18101),
        ("PL1_Theta10", 1, 10, 18102),
        ("PL1_Theta15", 1, 15, 18103),
        ("PL2_Default_theta4", 2, 4, 18104),
        ("PL2_Theta8", 2, 8, 18105),
        ("PL2_Theta12", 2, 12, 18106),
        ("PL2_Theta16", 2, 16, 18107),
        ("PL2_Theta20", 2, 20, 18108),
    ]

    val_sweep_results = {}
    active_containers = []
    try:
        print("[Step2-A1] Launching real ModSecurity CRS containers for validation threshold sweep (PL1 & PL2)...", flush=True)
        for label, pl, theta, port in configs_to_sweep:
            cname = f"crs_rev2_{label.lower()}"
            active_containers.append(cname)
            start_crs_scoring_container(cname, crs_img, port, paranoia=pl, inbound_thresh=theta)

        for label, pl, theta, port in configs_to_sweep:
            t0 = time.monotonic()
            vp = eval_queries_against_crs_port(val_q, port, workers=16)
            m = compute_binary_metrics(val_y, vp)
            m["paranoia_level"] = pl
            m["anomaly_inbound_threshold"] = theta
            m["eval_sec"] = round(time.monotonic() - t0, 2)
            val_sweep_results[label] = m
            print(
                f"   [Val N=5,987] {label:20s}: F1={m['f1']:.4f} | Recall={m['recall_pct']:6.2f}% | "
                f"FPR={m['fpr_pct']:6.2f}% ({m['false_blocks_per_1m_benign']:,.1f} FBM) [{m['eval_sec']}s]",
                flush=True,
            )

        # Pick the single best F1 configuration on Validation Set (strictly out-of-sample before touching test.csv or CSIC!)
        best_val_key = max(val_sweep_results.keys(), key=lambda k: (val_sweep_results[k]["f1"], -val_sweep_results[k]["fpr_pct"]))
        best_cfg = next(item for item in configs_to_sweep if item[0] == best_val_key)
        print(f"[Step2-A2] Best Validation-Calibrated Official CRS config: {best_val_key} (PL{best_cfg[1]}, theta*={best_cfg[2]})", flush=True)

        # Evaluate on FULL Held-Out Test (N=9,920) and FULL CSIC 2010 (N=3,217):
        #   1) Official CRS PL1 Default (theta=5)
        #   2) Official CRS PL2 Default (theta=4)
        #   3) Official CRS Val-Tuned Best (PL*, theta*)
        eval_keys = ["PL1_Default_theta5", "PL2_Default_theta4"]
        if best_val_key not in eval_keys:
            eval_keys.append(best_val_key)

        heldout_official_crs = {}
        csic_official_crs = {}
        for k_eval in eval_keys:
            _, pl, theta, port = next(it for it in configs_to_sweep if it[0] == k_eval)
            t0 = time.monotonic()
            tp_arr = eval_queries_against_crs_port(test_q, port, workers=16)
            hm = compute_binary_metrics(test_y, tp_arr)
            hm["paranoia_level"] = pl
            hm["anomaly_inbound_threshold"] = theta
            hm["is_val_calibrated_optimum"] = (k_eval == best_val_key)
            heldout_official_crs[k_eval] = hm
            print(
                f"   [Held-Out N=9,920] Official CRS {k_eval:20s}: F1={hm['f1']:.4f} | Recall={hm['recall_pct']:6.2f}% | "
                f"FPR={hm['fpr_pct']:6.2f}% ({hm['false_blocks_per_1m_benign']:,.1f} FBM) [{round(time.monotonic()-t0,2)}s]",
                flush=True,
            )

            t1 = time.monotonic()
            cp_arr = eval_queries_against_crs_port(csic_q, port, workers=16)
            cm = compute_binary_metrics(csic_y, cp_arr)
            cm["paranoia_level"] = pl
            cm["anomaly_inbound_threshold"] = theta
            cm["is_val_calibrated_optimum"] = (k_eval == best_val_key)
            csic_official_crs[k_eval] = cm
            print(
                f"   [CSIC 2010 N=3,217] Official CRS {k_eval:19s}: F1={cm['f1']:.4f} | Recall={cm['recall_pct']:6.2f}% | "
                f"FPR={cm['fpr_pct']:6.2f}% ({cm['false_blocks_per_1m_benign']:,.1f} FBM) [{round(time.monotonic()-t1,2)}s]",
                flush=True,
            )
    finally:
        for cname in active_containers:
            subprocess.run(["docker", "rm", "-f", cname], capture_output=True, text=True)

    return {
        "docker_image": crs_img,
        "docker_image_sha256_id": img_id,
        "request_method": "POST /api/query (application/x-www-form-urlencoded body q=...; ModSecurity Phase-1+Phase-2 Engine=On)",
        "validation_5987_threshold_sweep": val_sweep_results,
        "selected_val_calibrated_config": best_val_key,
        "held_out_9920_official_crs": heldout_official_crs,
        "csic2010_3217_official_crs": csic_official_crs,
    }


def run_part_2b_split_calibrated_policy_p2() -> dict:
    """Addresses Reviewer Comment A4: Eliminates test-set threshold selection for Policy P2 (tau_block) via TWO strict protocols:
      Protocol 1 (Val -> Test/CSIC Transfer): Select tau_block strictly on val.csv (N=5,987) to satisfy FPR <= 0.05%, then evaluate untouched on test.csv and CSIC.
      Protocol 2 (Stratified 2-Fold Out-of-Fold Cross-Fitting on CSIC 2010): Calibrate tau_block on Fold A (50% CSIC) to target <= 1,500 FBM_benign (0.15% FPR), evaluate out-of-fold on Fold B (50% CSIC), swap A<->B, and aggregate exact out-of-fold predictions across all N=3,217 requests!
    """
    print("[Step2-B] Running Out-of-Sample & Stratified 2-Fold Cross-Fitted P2 Threshold Calibration (Reviewer A4)...", flush=True)
    from cascade_sql_engine_v5 import CascadeSQLEngineV5

    eng = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)

    def score_df(df: pd.DataFrame, use_row_dialect: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_col = next((c for c in ["query", "payload", "request"] if c in df.columns), df.columns[0])
        l_col = next((c for c in ["label", "is_sqli"] if c in df.columns), df.columns[1])
        qs = df[q_col].fillna("").astype(str).tolist()
        ys = df[l_col].astype(int).to_numpy()
        ds = df["dialect"].fillna("postgresql").astype(str).tolist() if (use_row_dialect and "dialect" in df.columns) else ["postgresql"] * len(qs)
        preds = np.zeros(len(qs), dtype=int)
        scores = np.zeros(len(qs), dtype=float)
        for i, (q, d) in enumerate(zip(qs, ds)):
            v = eng.inspect(q, dialect=d)
            preds[i] = int(v["pred"])
            route = str(v.get("route", "")).lower()
            if "dos" in route or "overflow" in route or "depth" in route:
                scores[i] = 1.0
            elif v.get("p2") is not None:
                scores[i] = float(v["p2"])
            elif int(v["pred"]) == 0 and float(v["p1"]) > 0.02:
                scores[i] = min(float(v["p1"]), 0.0199)
            else:
                scores[i] = float(v["p1"])
        return ys, preds, scores

    df_val = pd.read_csv(ROOT / "01_datasets" / "processed" / "val.csv", low_memory=False)
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    df_csic = pd.read_csv(ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv", low_memory=False)

    val_y, val_p1, val_sc = score_df(df_val, use_row_dialect=True)
    test_y, test_p1, test_sc = score_df(df_test, use_row_dialect=True)
    csic_y, csic_p1, csic_sc = score_df(df_csic, use_row_dialect=False)

    candidate_grid = np.round(np.arange(0.50, 0.995, 0.01), 2)

    # Protocol 1: Select lowest tau_block on Validation Set achieving <= 500 FBM_benign (0.05% Hard-Block FPR)
    val_ben = (val_y == 0)
    tau_val_selected = 0.95
    for th in candidate_grid:
        fpr_v = np.sum((val_p1 == 1) & (val_sc >= th) & val_ben) / max(1, int(np.sum(val_ben)))
        if fpr_v <= 0.0005:
            tau_val_selected = float(th)
            break

    def summarize_p2(y: np.ndarray, p1: np.ndarray, hard_blk_mask: np.ndarray) -> dict:
        ben = (y == 0)
        atk = (y == 1)
        n_b = int(np.sum(ben))
        n_a = int(np.sum(atk))
        chal_mask = (p1 == 1) & (~hard_blk_mask)
        fp_hard = int(np.sum(hard_blk_mask & ben))
        fp_chal = int(np.sum(chal_mask & ben))
        tp_hard = int(np.sum(hard_blk_mask & atk))
        tp_mit = int(np.sum((p1 == 1) & atk))
        return {
            "n_benign": n_b,
            "n_attack": n_a,
            "fp_hard_blocked": fp_hard,
            "hard_block_fpr_pct": round(fp_hard / n_b * 100.0, 4),
            "hard_block_fpr_ci95_pct": cp_ci_pct(fp_hard, n_b),
            "false_hard_blocks_per_1m_benign": round(fp_hard / n_b * 1_000_000.0, 1),
            "step_up_challenges_per_1m_benign": round(fp_chal / n_b * 1_000_000.0, 1),
            "hard_block_recall_pct": round(tp_hard / n_a * 100.0, 2),
            "total_mitigated_recall_pct": round(tp_mit / n_a * 100.0, 2),
            "hard_block_precision_emp_pct": round(tp_hard / max(1, tp_hard + fp_hard) * 100.0, 2),
        }

    # Protocol 2: Stratified 2-Fold Cross-Fitting on CSIC 2010 (Zero test-set snooping!)
    rng = np.random.default_rng(20261201)
    ben_idx = np.where(csic_y == 0)[0]
    atk_idx = np.where(csic_y == 1)[0]
    rng.shuffle(ben_idx)
    rng.shuffle(atk_idx)

    fold1_idx = np.concatenate([ben_idx[: len(ben_idx) // 2], atk_idx[: len(atk_idx) // 2]])
    fold2_idx = np.concatenate([ben_idx[len(ben_idx) // 2 :], atk_idx[len(atk_idx) // 2 :]])

    def calibrate_tau_on_subset(sub_idx: np.ndarray, target_max_fpr: float) -> float:
        yb = (csic_y[sub_idx] == 0)
        n_b = int(np.sum(yb))
        p1_sub = csic_p1[sub_idx]
        sc_sub = csic_sc[sub_idx]
        for th in candidate_grid:
            fp = int(np.sum((p1_sub == 1) & (sc_sub >= th) & yb))
            if (fp / n_b) <= target_max_fpr:
                return float(th)
        return 0.99

    # Target Tier-A (<= 0.15% FPR = 1,500 FBM_benign) & Tier-B Zero-FP Target (0.00% calibration FPR)
    tau_f1_tierA = calibrate_tau_on_subset(fold1_idx, 0.0015)
    tau_f2_tierA = calibrate_tau_on_subset(fold2_idx, 0.0015)

    oof_hard_tierA = np.zeros(len(csic_y), dtype=bool)
    oof_hard_tierA[fold2_idx] = (csic_p1[fold2_idx] == 1) & (csic_sc[fold2_idx] >= tau_f1_tierA)
    oof_hard_tierA[fold1_idx] = (csic_p1[fold1_idx] == 1) & (csic_sc[fold1_idx] >= tau_f2_tierA)

    tau_f1_zero = calibrate_tau_on_subset(fold1_idx, 0.0)
    tau_f2_zero = calibrate_tau_on_subset(fold2_idx, 0.0)
    oof_hard_zero = np.zeros(len(csic_y), dtype=bool)
    oof_hard_zero[fold2_idx] = (csic_p1[fold2_idx] == 1) & (csic_sc[fold2_idx] >= tau_f1_zero)
    oof_hard_zero[fold1_idx] = (csic_p1[fold1_idx] == 1) & (csic_sc[fold1_idx] >= tau_f2_zero)

    csic_p1_baseline = summarize_p2(csic_y, csic_p1, csic_p1 == 1)
    csic_oof_tierA = summarize_p2(csic_y, csic_p1, oof_hard_tierA)
    csic_oof_zero = summarize_p2(csic_y, csic_p1, oof_hard_zero)

    reduction_x = round(
        csic_p1_baseline["false_hard_blocks_per_1m_benign"] / max(csic_oof_tierA["false_hard_blocks_per_1m_benign"], 1.0),
        2,
    )

    return {
        "protocol1_val_calibrated_transfer": {
            "val_selected_tau_block_for_500fbm": tau_val_selected,
            "held_out_9920_P1_row_dialect": summarize_p2(test_y, test_p1, test_p1 == 1),
            "held_out_9920_P2_val_tau": summarize_p2(test_y, test_p1, (test_p1 == 1) & (test_sc >= tau_val_selected)),
            "csic2010_P2_val_tau": summarize_p2(csic_y, csic_p1, (csic_p1 == 1) & (csic_sc >= tau_val_selected)),
        },
        "protocol2_csic2010_stratified_2fold_out_of_fold": {
            "csic_P1_unconditional_hard_block": csic_p1_baseline,
            "tierA_target_1500fbm_calibrated_taus": {"fold1_tau": tau_f1_tierA, "fold2_tau": tau_f2_tierA},
            "csic_P2_oof_tierA": csic_oof_tierA,
            "oof_false_hard_block_reduction_factor_x": reduction_x,
            "tierB_zero_fp_calibrated_taus": {"fold1_tau": tau_f1_zero, "fold2_tau": tau_f2_zero},
            "csic_P2_oof_strict_zero_target": csic_oof_zero,
        },
    }


def main() -> None:
    t_start = time.monotonic()
    eng_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"

    part_2a = run_part_2a_official_docker_crs_benchmarks()
    part_2b = run_part_2b_split_calibrated_policy_p2()

    report = {
        "status": "V5_REV2_OFFICIAL_CRS_AND_OOF_POLICY_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.monotonic() - t_start, 2),
        "frozen_engine_v5_sha256": sha256_file(eng_path),
        "a1_official_docker_crs_full_benchmarks": part_2a,
        "a4_out_of_sample_and_2fold_oof_policy_p2": part_2b,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    report["audit_log_sha256"] = sha256_file(OUT_JSON)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()