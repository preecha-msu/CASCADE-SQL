import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from scipy.stats import beta

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v6")
V5_ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v5")

assert ROOT.exists(), f"Missing V6 root: {ROOT}"
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clopper_pearson_95(k: int, n: int) -> list[float]:
    if n <= 0:
        raise ValueError(f"Denominator n must be > 0, got {n}")
    if k < 0 or k > n:
        raise ValueError(f"Invalid k={k} for n={n}")
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [round(lo * 100.0, 4), round(hi * 100.0, 4)]


def canonical_l2_skeleton(q: str) -> str:
    s = str(q).strip().lower()
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.DOTALL)
    s = re.sub(r"--[^\r\n]*", " ", s)
    s = re.sub(r"'([^']|'')*'", "'STR'", s)
    s = re.sub(r'"([^"]|"")*"', '"ID"', s)
    s = re.sub(r"\b0x[0-9a-f]+\b", "HEX", s)
    s = re.sub(r"\b\d+(\.\d+)?\b", "NUM", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def ast_coarse_skeleton(q: str) -> str:
    import sqlglot
    s = canonical_l2_skeleton(q)
    try:
        parsed = sqlglot.parse_one(q, error_level=sqlglot.ErrorLevel.IGNORE)
        if parsed is None:
            return "UNPARSED:" + re.sub(r"[a-z_][a-z0-9_]*", "TOK", s)
        node_types = [type(node).__name__ for node in parsed.walk()]
        return "AST:" + ">".join(node_types[:64])
    except Exception:
        return "FALLBACK:" + re.sub(r"[a-z_][a-z0-9_]*", "TOK", s)


def load_engine():
    engine_v5_path = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_sql_engine_v5.py"
    if engine_v5_path.exists():
        from cascade_sql_engine_v5 import CascadeSQLEngineV5
        return CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False), str(engine_v5_path.relative_to(ROOT))
    from cascade_onnx_engine import CascadeSQLOnnxEngine
    base_p = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_onnx_engine.py"
    return CascadeSQLOnnxEngine(), str(base_p.relative_to(ROOT))


def inspect_single(engine, query: str, dialect: str = "postgresql") -> dict:
    if hasattr(engine, "inspect"):
        return engine.inspect(query, dialect=dialect)
    out = engine.inspect_single_query_timed(query, dialect)
    return out


def check_docker_and_gpu() -> dict:
    disk = shutil.disk_usage(ROOT)
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "vram_gib": round(props.total_memory / (1024 ** 3), 2),
            "cuda": torch.version.cuda,
        }
    docker_ok = False
    docker_images = []
    docker_containers = []
    try:
        r_img = subprocess.run(
            ["docker", "images", "--format", "{{.Repository}}:{{.Tag}} ({{.Size}})"],
            capture_output=True, text=True, encoding="utf-8", timeout=10
        )
        if r_img.returncode == 0:
            docker_ok = True
            docker_images = [ln.strip() for ln in r_img.stdout.splitlines() if ln.strip()][:25]
        r_ps = subprocess.run(
            ["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Image}}\t{{.Status}}"],
            capture_output=True, text=True, encoding="utf-8", timeout=10
        )
        if r_ps.returncode == 0:
            docker_containers = [ln.strip() for ln in r_ps.stdout.splitlines() if ln.strip()][:20]
    except Exception:
        pass
    return {
        "logical_cpus": os.cpu_count(),
        "ram_total_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "ram_available_gib": round(psutil.virtual_memory().available / (1024 ** 3), 2),
        "disk_free_gib": round(disk.free / (1024 ** 3), 2),
        "gpu": gpu,
        "docker_daemon_ready": docker_ok,
        "docker_images": docker_images,
        "docker_containers": docker_containers,
    }


def measure_isolated_rss() -> dict:
    probe_code = r"""
import gc, json, os, sys
from pathlib import Path
import psutil
import onnxruntime as ort

ROOT = Path(sys.argv[1])
MODE = sys.argv[2]
proc = psutil.Process(os.getpid())
gc.collect()
rss_python_base = proc.memory_info().rss / (1024 * 1024)

s1 = ROOT / "02_models_colab" / "exported_onnx" / "stage1_cnn_bilstm_int8.onnx"
s2 = ROOT / "02_models_colab" / "exported_onnx" / "stage2_ast_verifier_int8.onnx"

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
if MODE == "arena_disabled":
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False

sess1 = ort.InferenceSession(str(s1), sess_options=so, providers=["CPUExecutionProvider"])
rss_after_s1 = proc.memory_info().rss / (1024 * 1024)

if MODE != "lazy_s1_only":
    sess2 = ort.InferenceSession(str(s2), sess_options=so, providers=["CPUExecutionProvider"])

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
import sqlglot
_ = sqlglot.parse_one("SELECT id, payload->>'role' FROM users WHERE id = 1", read="postgres")
gc.collect()
rss_ready = proc.memory_info().rss / (1024 * 1024)

print(json.dumps({
    "mode": MODE,
    "python_ort_base_mib": round(rss_python_base, 3),
    "after_stage1_load_mib": round(rss_after_s1, 3),
    "ready_with_ast_parser_mib": round(rss_ready, 3),
    "model_plus_ast_delta_mib": round(rss_ready - rss_python_base, 3)
}))
"""
    results = {}
    for mode in ["lazy_s1_only", "arena_disabled", "default_arena"]:
        out = subprocess.check_output(
            [sys.executable, "-c", probe_code, str(ROOT), mode],
            text=True,
            encoding="utf-8",
        ).strip()
        results[mode] = json.loads(out.splitlines()[-1])
    return results


def scan_manuscript_and_logs_discrepancies() -> dict:
    raw_dir = ROOT / "05_results_and_paper" / "raw_logs"
    raw_files = sorted(p.name for p in raw_dir.glob("*.json")) if raw_dir.exists() else []

    # Extract exact key metrics from existing V5 raw logs for 100% reconciliation
    extracted_v5_facts = {}
    for fname in raw_files:
        fp = raw_dir / fname
        txt = fp.read_text(encoding="utf-8", errors="replace")
        if any(k in fname.lower() for k in ["adaptive", "bandit", "dilution", "jsonb", "leakage", "tri_oracle", "memory", "cloud", "docker", "s5", "supp", "rev"]):
            extracted_v5_facts[fname] = {
                "size_kb": round(fp.stat().st_size / 1024.0, 2),
                "has_25_250_or_225": bool(re.search(r"\b225\b|\b25\b", txt) and "jsonb" in txt.lower()),
                "has_bandit_or_dilution": bool(re.search(r"bandit|dilution", txt, re.IGNORECASE)),
                "has_tri_oracle": bool(re.search(r"fleiss|tri_oracle|0\.6232", txt, re.IGNORECASE)),
            }

    tex_patterns = {
        "rss_74_7": r"74\.7|74\.65",
        "rss_99_4": r"99\.4",
        "rss_73_11": r"73\.11",
        "rss_126_5": r"126\.5",
        "asr_30_0": r"30\.0\s*\\?%",
        "asr_28_33": r"28\.33",
        "asr_28_0": r"28\.0\s*\\?%",
        "leakage_1_36": r"1\.36",
        "strict_3757": r"3[,{]?757",
        "jsonb_25_residual": r"25/250|225/250",
        "csic_2_84": r"2\.84",
    }
    tex_hits = {k: [] for k in tex_patterns}
    for tf in sorted((ROOT / "05_results_and_paper").rglob("*.tex")):
        rel = tf.relative_to(ROOT).as_posix()
        for lineno, line in enumerate(tf.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
            for k, pat in tex_patterns.items():
                if re.search(pat, line):
                    tex_hits[k].append({"file": rel, "line": lineno, "text": line.strip()[:140]})

    return {
        "raw_logs_total": len(raw_files),
        "raw_logs_all_names": raw_files,
        "key_v5_logs_matched": extracted_v5_facts,
        "tex_discrepancy_locations": {k: v[:8] for k, v in tex_hits.items()},
        "tex_discrepancy_counts": {k: len(v) for k, v in tex_hits.items()},
    }


def inspect_engine_code_parameters(engine_rel: str) -> dict:
    p = ROOT / engine_rel
    txt = p.read_text(encoding="utf-8", errors="replace")
    return {
        "lines_count": len(txt.splitlines()),
        "has_k_max_window_cap": bool(re.search(r"k_max|max_windows", txt, re.IGNORECASE)),
        "win_bytes_defined": re.findall(r"WIN_BYTES\s*=\s*\d+", txt),
        "stride_bytes_defined": re.findall(r"STRIDE_BYTES\s*=\s*\d+", txt),
        "dos_guard_signature": re.findall(r"def check_dos_guard[^\n]+", txt),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[V6-Task1 1/6] Checking Hardware, GPU & Docker Readiness...", flush=True)
    hw_env = check_docker_and_gpu()

    print("[V6-Task1 2/6] Verifying Frozen Artifacts & SHA-256 Hashes...", flush=True)
    key_artifacts = [
        "01_datasets/processed/train.csv",
        "01_datasets/processed/val.csv",
        "01_datasets/processed/test.csv",
        "02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx",
        "02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx",
        "02_models_colab/exported_onnx/router_thresholds.json",
    ]
    artifact_hashes = {rel: (sha256_file(ROOT / rel) if (ROOT / rel).exists() else "MISSING") for rel in key_artifacts}
    engine, engine_rel_path = load_engine()
    artifact_hashes[engine_rel_path] = sha256_file(ROOT / engine_rel_path)
    engine_code_audit = inspect_engine_code_parameters(engine_rel_path)

    print("[V6-Task1 3/6] Auditing 4-Tier Dataset Leakage & Evaluating Frozen Engine on Full vs Disjoint Subsets...", flush=True)
    df_train = pd.read_csv(ROOT / "01_datasets" / "processed" / "train.csv", low_memory=False)
    df_val = pd.read_csv(ROOT / "01_datasets" / "processed" / "val.csv", low_memory=False)
    df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)

    train_val_q = pd.concat([df_train["query"].fillna(""), df_val["query"].fillna("")], ignore_index=True).astype(str)
    test_q = df_test["query"].fillna("").astype(str)

    set_tv_exact = set(train_val_q.tolist())
    l0_hits = int(sum(1 for q in test_q if q in set_tv_exact))

    tpl_col = next((c for c in ["template_hash", "canonical_template", "group_id", "template_id"] if c in df_test.columns and c in df_train.columns), None)
    if tpl_col:
        tv_tpl = set(df_train[tpl_col].astype(str)).union(set(df_val[tpl_col].astype(str)))
        l1_hits = int(sum(1 for t in df_test[tpl_col].astype(str) if t in tv_tpl))
    else:
        l1_hits = None

    tv_l2 = set(canonical_l2_skeleton(q) for q in train_val_q)
    test_l2 = [canonical_l2_skeleton(q) for q in test_q]
    l2_mask = np.array([s in tv_l2 for s in test_l2], dtype=bool)
    l2_hits = int(l2_mask.sum())

    tv_l3 = set(ast_coarse_skeleton(q) for q in train_val_q)
    test_l3 = [ast_coarse_skeleton(q) for q in test_q]
    l3_mask = np.array([s in tv_l3 for s in test_l3], dtype=bool)
    strict_disjoint_mask = (~l2_mask) & (~l3_mask)

    y_true = df_test["label"].astype(int).values
    dialects = df_test["dialect"].fillna("postgresql").astype(str).tolist() if "dialect" in df_test.columns else ["postgresql"] * len(df_test)

    preds = np.zeros(len(df_test), dtype=int)
    routes = {}
    for i, (q, d) in enumerate(zip(test_q.tolist(), dialects)):
        r = inspect_single(engine, q, d)
        preds[i] = int(r["pred"])
        rt = str(r.get("route", "unknown"))
        routes[rt] = routes.get(rt, 0) + 1

    def summarize_subset(mask: np.ndarray) -> dict:
        yt = y_true[mask]
        yp = preds[mask]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        n_pos = tp + fn
        n_neg = fp + tn
        rec = tp / max(1, n_pos)
        fpr = fp / max(1, n_neg)
        prec = tp / max(1, tp + fp)
        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        return {
            "n": int(mask.sum()),
            "n_sqli": int(n_pos),
            "n_benign": int(n_neg),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "f1": round(f1, 6),
            "recall_pct": round(rec * 100.0, 4),
            "recall_ci95_pct": clopper_pearson_95(tp, n_pos) if n_pos > 0 else None,
            "fpr_pct": round(fpr * 100.0, 4),
            "fpr_ci95_pct": clopper_pearson_95(fp, n_neg) if n_neg > 0 else None,
            "precision_pct": round(prec * 100.0, 4),
        }

    full_metrics = summarize_subset(np.ones(len(df_test), dtype=bool))
    l2_disjoint_metrics = summarize_subset(~l2_mask)
    strict_l3_disjoint_metrics = summarize_subset(strict_disjoint_mask)

    print("[V6-Task1 4/6] Measuring Isolated Subprocess Memory Accounting (3 ORT Scopes)...", flush=True)
    rss_audit = measure_isolated_rss()

    print("[V6-Task1 5/6] Probing Edge Cases, Window-Seam Coordinates (192B/256B), and Formal Invariants...", flush=True)
    # Specifically test a comment-free payload split right across the [192, 256) overlap seam!
    seam_split_commentfree = (
        "SELECT id FROM catalog WHERE sku = '" + ("x" * 150) + "' OR (" + ("a" + "_" * 66 + "b") + " = " + ("a" + "_" * 66 + "b") + ")"
    )
    edge_probes = [
        ("empty_string", ""),
        ("whitespace_only", "   \t\r\n  "),
        ("null_byte_embedded", "SELECT\x001\x00FROM users WHERE id='1' OR '1'='1'"),
        ("pre_decode_16kb_overflow", "SELECT " + ("A" * 16500)),
        ("post_decode_35_nested_parens", "SELECT " + ("(" * 35) + "1" + (")" * 35)),
        ("fullwidth_nfkc_nested_sqli", "%ef%bc%87%20OR%201%ef%bc%9d1--"),
        ("m1_benign_contraction", "couldn't find O'Reilly's book in St. John's catalog"),
        ("m1_quote_operator_attack", "O'Reilly' OR '1'='1"),
        ("m2_benign_pg_jsonb", "SELECT id, profile->>'email' FROM accounts WHERE settings @> '{\"mfa\": true}'::jsonb"),
        ("m2_malicious_pg_jsonb_union", "SELECT id FROM accounts WHERE settings @> '{\"a\":1}'::jsonb UNION SELECT password FROM users--"),
        ("m2_jsonb_subtle_subquery_probe", "SELECT id FROM accounts WHERE (settings->>'tier') = (SELECT passwd FROM pg_shadow LIMIT 1)"),
        ("seam_256b_boundary_classic", ("SELECT col1 FROM catalog_items WHERE category = '" + ("a" * 198) + "'") + "' OR 1=1--"),
        ("seam_64b_overlap_span_commentfree", seam_split_commentfree),
        ("lexical_comment_veto_probe", ("SELECT name FROM products WHERE sku = 'SKU1000' " * 3) + "/*benign_pad*/ OR 1=1"),
    ]
    edge_results = {}
    for name, payload in edge_probes:
        t_p = time.perf_counter_ns()
        out = inspect_single(engine, payload, dialect="postgresql")
        dt_ms = (time.perf_counter_ns() - t_p) / 1e6
        edge_results[name] = {
            "len_bytes": len(payload.encode("utf-8", errors="replace")),
            "latency_ms": round(dt_ms, 4),
            "verdict": {
                "pred": out.get("pred"),
                "route": out.get("route"),
                "mitigation": out.get("mitigation"),
                "p1": round(float(out["p1"]), 6) if out.get("p1") is not None else None,
                "p2": round(float(out["p2"]), 6) if out.get("p2") is not None else None,
            },
        }

    print("[V6-Task1 6/6] Scanning Manuscript .tex & Existing Raw Logs for Reviewer Discrepancy Points...", flush=True)
    discrepancy_scan = scan_manuscript_and_logs_discrepancies()

    report = {
        "status": "V6_TASK1_FORENSIC_RECONCILIATION_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "workspace_root": str(ROOT),
        "v5_root_exists_separately": V5_ROOT.exists(),
        "hardware_and_docker_readiness": hw_env,
        "engine_module_loaded": engine_rel_path,
        "engine_code_parameters": engine_code_audit,
        "artifact_sha256": artifact_hashes,
        "held_out_routing_distribution": routes,
        "four_tier_leakage_audit": {
            "held_out_total_rows": int(len(df_test)),
            "L0_exact_byte_overlap_count": l0_hits,
            "L0_exact_byte_overlap_pct": round(l0_hits / len(df_test) * 100.0, 4),
            "L1_template_col_used": tpl_col,
            "L1_template_overlap_count": l1_hits,
            "L2_canonical_literal_stripped_overlap_count": l2_hits,
            "L2_canonical_literal_stripped_overlap_pct": round(l2_hits / len(df_test) * 100.0, 4),
            "L3_strict_ast_and_canonical_disjoint_rows": int(strict_disjoint_mask.sum()),
            "L3_strict_disjoint_pct_of_test": round(float(strict_disjoint_mask.mean() * 100.0), 4),
            "performance_full_held_out": full_metrics,
            "performance_L2_canonical_disjoint": l2_disjoint_metrics,
            "performance_L3_strict_ast_disjoint": strict_l3_disjoint_metrics,
        },
        "isolated_host_memory_accounting_mib": rss_audit,
        "edge_case_and_invariant_probes": edge_results,
        "manuscript_and_log_discrepancy_scan": discrepancy_scan,
    }

    out_path = ROOT / "05_results_and_paper" / "raw_logs" / "v6_task1_forensic_reconciliation_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    final_sha = sha256_file(out_path)

    print(json.dumps({
        "status": report["status"],
        "wall_time_sec": report["wall_time_sec"],
        "hardware_and_docker_readiness": hw_env,
        "engine_code_parameters": engine_code_audit,
        "held_out_routing_distribution": routes,
        "four_tier_leakage_audit": report["four_tier_leakage_audit"],
        "isolated_host_memory_accounting_mib": rss_audit,
        "edge_case_verdicts": {k: v["verdict"] for k, v in edge_results.items()},
        "tex_discrepancy_counts": discrepancy_scan["tex_discrepancy_counts"],
        "raw_logs_all_names": discrepancy_scan["raw_logs_all_names"],
        "output_log_path": str(out_path.relative_to(ROOT)),
        "output_log_sha256": final_sha,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()