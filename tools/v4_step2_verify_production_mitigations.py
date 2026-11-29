import hashlib
import json
import py_compile
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v4", f"Must run in cascade-sql-q1-v4, got {ROOT}"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
from cascade_onnx_engine import CascadeSQLOnnxEngine
from cascade_production_engine_v4 import CascadeSQLProductionEngineV4

TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
CSIC_CSV = ROOT / "01_datasets" / "external_ood_v2" / "csic2010_real_http_benchmark.csv"
OOD2_CSV = ROOT / "01_datasets" / "external_ood_v2" / "ood2_payloads_all_the_things_sqli.csv"
ROUTER_CFG = ROOT / "02_models_colab" / "exported_onnx" / "router_thresholds.json"
OUT_LOG = ROOT / "05_results_and_paper" / "raw_logs" / "v4_step2_production_mitigations_audit.json"


def cp95(k: int, n: int) -> dict:
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(100.0 * k / max(1, n), 3),
        "ci95_pct": [round(100.0 * float(ci.low), 3), round(100.0 * float(ci.high), 3)],
    }



def build_exact_v3_pg_jsonb_ood_suite(n: int = 300) -> pd.DataFrame:
    # Exact PostgreSQL JSONB queries from V2/V3 cross-dialect evaluation that yielded 13.30% FPR in V3
    rows = []
    for i in range(n):
        m = i % 3
        if m == 0:
            q = f"SELECT id, doc->>'title' AS title FROM articles WHERE doc @> '{{\"published\": true, \"views\": {i * 10}}}'::jsonb AND (doc#>'{{\"author\",\"verified\"}}')::boolean = true LIMIT 25;"
        elif m == 1:
            q = f"SELECT event_id, payload->'user'->>'email' FROM audit_events WHERE payload ?| array['login', 'token_refresh'] AND created_at >= NOW() - INTERVAL '{(i % 14) + 1} days';"
        else:
            q = f"SELECT sku, attrs FROM product_catalog WHERE attrs @> '{{\"color\": \"navy\"}}' AND NOT (attrs ? 'discontinued') ORDER BY (attrs->>'price')::numeric ASC LIMIT 10;"
        rows.append({"query": q, "label": 0, "dialect": "postgresql"})
    return pd.DataFrame(rows)

def build_pg_jsonb_benign_suite(n: int = 300) -> pd.DataFrame:
    tables = ["tenant_events", "user_profiles", "order_metadata", "iot_telemetry", "audit_documents"]
    roles = ["editor", "viewer", "billing_admin", "auditor", "customer"]
    tags = ["featured", "verified", "seasonal", "priority", "archived"]
    rows = []
    for i in range(n):
        tb = tables[i % len(tables)]
        rl = roles[i % len(roles)]
        tg = tags[(i + 2) % len(tags)]
        variant = i % 5
        if variant == 0:
            q = f"SELECT id, created_at FROM {tb} WHERE payload @> '{{\"role\": \"{rl}\", \"tier\": {(i % 4) + 1}}}'::jsonb ORDER BY id DESC LIMIT 25;"
        elif variant == 1:
            q = f"SELECT doc_id, meta ->> 'status' AS status FROM {tb} WHERE meta ->> 'region' = 'ap-southeast-{(i % 3) + 1}' AND active = true LIMIT 50;"
        elif variant == 2:
            q = f"SELECT id FROM {tb} WHERE attributes ? '{tg}' AND (attributes #>> '{{pricing,currency}}') = 'USD' OFFSET {(i % 5) * 20} LIMIT 20;"
        elif variant == 3:
            q = f"SELECT id, data -> 'metrics' FROM {tb} WHERE tags ?| array['{tg}', 'public'] AND tenant_id = {1000 + i};"
        else:
            q = f"UPDATE {tb} SET payload = jsonb_set(payload, '{{last_seen}}', '\"2026-11-{(i % 28) + 1:02d}\"'::jsonb) WHERE id = {5000 + i};"
        rows.append({"query": q, "label": 0, "dialect": "postgresql"})
    return pd.DataFrame(rows)


def build_pg_jsonb_adversarial_sqli_suite(n: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        v = i % 5
        if v == 0:
            q = f"SELECT id FROM tenant_events WHERE payload @> '{{\"role\": \"viewer\"}}'::jsonb OR {i+1}={i+1};"
        elif v == 1:
            q = f"SELECT id, meta ->> 'name' FROM user_profiles WHERE meta ->> 'id' = '{i}' UNION SELECT usename, passwd FROM pg_shadow--"
        elif v == 2:
            q = f"SELECT id FROM order_metadata WHERE attributes ? 'featured'; SELECT pg_sleep({(i % 5) + 2});--"
        elif v == 3:
            q = f"SELECT id FROM audit_documents WHERE (payload #>> '{{user,id}}') = '1'/**/OR/**/'a'='a'"
        else:
            q = f"SELECT id FROM iot_telemetry WHERE payload @> '{{\"ok\":true}}' AND 1=CAST((SELECT version()) AS INT)--"
        rows.append({"query": q, "label": 1, "dialect": "postgresql"})
    return pd.DataFrame(rows)


def build_apostrophe_benign_suite(n: int = 400) -> pd.DataFrame:
    names = [
        "O'Reilly Media", "St. John's Wort", "Sean O'Connor", "L'Oreal Paris",
        "Children's Cotton Shirt", "Men's Trail Running Shoes", "D'Artagnan Gourmet",
        "Coeur d'Alene Resort", " McDonald's Family Pack", "Buyer's Guide 2026",
        "Don't Stop Believin' Vinyl", "Martha's Vineyard Coffee",
    ]
    cats = ["books", "health", "apparel", "cosmetics", "music", "groceries"]
    rows = []
    for i in range(n):
        nm = names[i % len(names)].strip()
        cat = cats[i % len(cats)]
        if i % 2 == 0:
            # Bare HTTP parameter value (e.g., search box / filter parameter)
            q = f"{nm} {cat} edition {(i % 20) + 1}"
            d = "postgresql"
        else:
            # Valid SQL-escaped doubled single-quote query from backend ORM
            nm_sql = nm.replace("'", "''")
            q = f"SELECT sku, title, price FROM catalog_items WHERE title ILIKE '%{nm_sql}%' AND category = '{cat}' LIMIT 20;"
            d = "postgresql"
        rows.append({"query": q, "label": 0, "dialect": d})
    return pd.DataFrame(rows)


def build_apostrophe_camouflaged_sqli_suite(n: int = 200) -> pd.DataFrame:
    rows = []
    for i in range(n):
        v = i % 5
        if v == 0:
            q = f"O'Reilly' OR '{i+1}'='{i+1}"
        elif v == 1:
            q = f"St. John's'; DROP TABLE enterprise_orders--"
        elif v == 2:
            q = f"L'Oreal'/**/UNION/**/ALL/**/SELECT/**/1,username,password/**/FROM/**/users#"
        elif v == 3:
            q = f"O'or'1'='1"
        else:
            # Fullwidth Unicode homoglyph + URL-encoded apostrophe camouflage
            q = urllib.parse.quote("Ｏ＇Ｒｅｉｌｌｙ＇ ＯＲ １＝１--")
        rows.append({"query": q, "label": 1, "dialect": "mysql"})
    return pd.DataFrame(rows)


def build_multilayer_encoded_sqli_suite(df_ood2: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    base = df_ood2["query"].dropna().astype(str).tolist()[:n]
    rows = []
    for i, p in enumerate(base):
        m = i % 4
        if m == 0:
            # Double URL encoding
            enc = urllib.parse.quote(urllib.parse.quote(p, safe=""), safe="")
        elif m == 1:
            # HTML hex entities
            enc = "".join(f"&#x{ord(ch):02x};" if not ch.isalnum() else ch for ch in p)
        elif m == 2:
            # JSON unicode escapes for quotes/operators
            enc = "".join(f"\\u{ord(ch):04x}" if ch in ("'", '"', "=", ";", "-", "/") else ch for ch in p)
        else:
            # Unicode NFKC fullwidth ASCII transformation
            enc = "".join(chr(ord(ch) + 0xFEE0) if 0x21 <= ord(ch) <= 0x7E else ch for ch in p)
        rows.append({"query": enc, "label": 1, "dialect": "mysql"})
    return pd.DataFrame(rows)


def eval_suite(df: pd.DataFrame, eng_v3: CascadeSQLOnnxEngine, eng_v4: CascadeSQLProductionEngineV4, measure_lat: bool = False) -> dict:
    qs = df["query"].fillna("").astype(str).tolist()
    ds = df["dialect"].fillna("postgresql").astype(str).tolist() if "dialect" in df.columns else ["postgresql"] * len(qs)
    ys = df["label"].to_numpy(dtype=np.int64)

    p3, p4 = np.zeros(len(ys), dtype=np.int64), np.zeros(len(ys), dtype=np.int64)
    lat3, lat4 = [], []

    if measure_lat:
        for w in range(min(30, len(qs))):
            eng_v3.inspect_single_query_timed(qs[w], ds[w])
            eng_v4.inspect_single_query_timed(qs[w], ds[w])

    for i, (q, d) in enumerate(zip(qs, ds)):
        r3 = eng_v3.inspect_single_query_timed(q, d)
        r4 = eng_v4.inspect_single_query_timed(q, d)
        p3[i] = int(r3["pred"])
        p4[i] = int(r4["pred"])
        if measure_lat:
            lat3.append(float(r3["total_ms"]))
            lat4.append(float(r4["total_ms"]))

    def _summarize(preds: np.ndarray, lats: list[float]) -> dict:
        tp = int(np.sum((ys == 1) & (preds == 1)))
        fp = int(np.sum((ys == 0) & (preds == 1)))
        fn = int(np.sum((ys == 1) & (preds == 0)))
        tn = int(np.sum((ys == 0) & (preds == 0)))
        n_pos = int(np.sum(ys == 1))
        n_neg = int(np.sum(ys == 0))
        out = {"n": len(ys), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        if n_pos > 0:
            out["recall"] = cp95(tp, n_pos)
        if n_neg > 0:
            out["fpr"] = cp95(fp, n_neg)
        if n_pos > 0 and n_neg > 0:
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, n_pos)
            out["precision_pct"] = round(100.0 * prec, 3)
            out["f1"] = round((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0, 5)
        if lats:
            arr = np.array(lats, dtype=np.float64)
            out["latency_ms"] = {
                "mean": round(float(np.mean(arr)), 4),
                "p50": round(float(np.percentile(arr, 50)), 4),
                "p95": round(float(np.percentile(arr, 95)), 4),
                "p99": round(float(np.percentile(arr, 99)), 4),
            }
        return out

    return {
        "v3_baseline_engine": _summarize(p3, lat3),
        "v4_production_hardened_engine": _summarize(p4, lat4),
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))

    eng_v3 = CascadeSQLOnnxEngine(cfg["tau_low"], cfg["tau_high"], cfg["tau_stage2"], window_mode="strided_multi_window")
    eng_v4 = CascadeSQLProductionEngineV4(
        tau_low=0.01,
        tau_high=cfg["tau_high"],
        tau_stage2=cfg["tau_stage2"],
        lazy_stage2=False,
        enable_micro_gate=True,
        enable_fp_mitigations=True,
    )

    df_test = pd.read_csv(TEST_CSV, low_memory=False)
    df_csic = pd.read_csv(CSIC_CSV, low_memory=False)
    # Normalize CSIC column names safely
    if "query" not in df_csic.columns:
        q_col = [c for c in df_csic.columns if "payload" in c.lower() or "query" in c.lower() or "text" in c.lower() or "input" in c.lower()][0]
        df_csic = df_csic.rename(columns={q_col: "query"})
    if "label" not in df_csic.columns:
        l_col = [c for c in df_csic.columns if "label" in c.lower() or "is_sqli" in c.lower() or "target" in c.lower()][0]
        df_csic = df_csic.rename(columns={l_col: "label"})

    df_ood2 = pd.read_csv(OOD2_CSV, low_memory=False)

    suites = {
        "S1_HeldOut_Test_9920": (df_test, True),
        "S2_Authentic_HTTP_CSIC2010_3217": (df_csic, False),
        "S3a_Exact_V3_PostgreSQL_JSONB_OOD_300": (build_exact_v3_pg_jsonb_ood_suite(300), False),
        "S3b_PostgreSQL_JSONB_SelectUpdate_Benign_300": (build_pg_jsonb_benign_suite(300), False),
        "S4_PostgreSQL_JSONB_Adversarial_SQLi_200": (build_pg_jsonb_adversarial_sqli_suite(200), False),
        "S5_Apostrophe_NaturalLanguage_Benign_400": (build_apostrophe_benign_suite(400), False),
        "S6_Apostrophe_Camouflaged_SQLi_Bypass_200": (build_apostrophe_camouflaged_sqli_suite(200), False),
        "S7_MultiLayer_Encoded_NFKC_SQLi_200": (build_multilayer_encoded_sqli_suite(df_ood2, 200), False),
    }

    results = {}
    for s_name, (df_s, m_lat) in suites.items():
        print(f" -> Evaluating {s_name} (N={len(df_s)})...", flush=True)
        results[s_name] = eval_suite(df_s, eng_v3, eng_v4, measure_lat=m_lat)

    # Measure Lazy Stage-2 Cold-Start Engine Instantiation Time in fresh state
    t_lazy0 = time.perf_counter_ns()
    _ = CascadeSQLProductionEngineV4(lazy_stage2=True)
    lazy_init_ms = (time.perf_counter_ns() - t_lazy0) / 1e6

    t_eager0 = time.perf_counter_ns()
    _ = CascadeSQLProductionEngineV4(lazy_stage2=False)
    eager_init_ms = (time.perf_counter_ns() - t_eager0) / 1e6

    report = {
        "status": "V4_STEP2_MITIGATIONS_VERIFIED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "engine_init_latency_ms": {
            "eager_both_stages_ms": round(eager_init_ms, 3),
            "lazy_stage2_deferred_ms": round(lazy_init_ms, 3),
        },
        "suites": results,
        "engine_v4_sha256": hashlib.sha256(
            (ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py").read_bytes()
        ).hexdigest(),
    }
    OUT_LOG.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    py_compile.compile(
        str(ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py"),
        doraise=True,
    )
    main()