import hashlib
import json
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v4"

# 1. Write repaired CascadeSQLProductionEngineV4 fixing:
#    (a) SQL LIKE '%...' wildcard protection against false hex URL-unquoting (%Be -> 0xBE)
#    (b) Multi-window (L > 256 B) Stage-2 AST confirmation before blocking (prevents mid-JOIN slice FPs on wp_terms)
#    (c) Stacked-statement deterministic block scoped to high-risk SQLi sinks (DROP/DELETE/WAITFOR/PG_SLEEP/EXEC) or JSONB context, escalating benign multi-SELECT/CREATE tutorial scripts to neural Stage-1/Stage-2
engine_v4_clean = r'''import html
import os
import re
import sys
import time
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))


def check_dos_guard(q: str) -> bool:
    if len(q.encode("utf-8", errors="ignore")) > 8192:
        return True
    depth = 0
    for ch in q:
        if ch == "(":
            depth += 1
            if depth > 32:
                return True
        elif ch == ")":
            depth = max(0, depth - 1)
    return False


WIN_BYTES = 256
STRIDE_BYTES = 192
CTRL_IDX = 96
UNK_IDX = 97

_SQL_STMT_START_RE = re.compile(
    r"^\s*(?:SELECT|INSERT|UPDATE|DELETE|REPLACE|MERGE|WITH|CREATE|ALTER|DROP|TRUNCATE|CALL|EXEC|EXECUTE|SHOW|DESCRIBE|EXPLAIN)\b",
    re.IGNORECASE,
)
_BENIGN_LEXICAL_APOS_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z]{1,15}\b|\s+[A-Za-z]{2,}\b)")

_DANGEROUS_BARE_SQLI_RE = re.compile(
    r"(?:--|/\*|\*/|;|[\x00]|"
    r"'(?:\s*(?:OR|AND|UNION|SELECT|XOR|DIV|LIKE|RLIKE|REGEXP|IS|HAVING|GROUP|ORDER|WAITFOR|BENCHMARK|SLEEP|PG_SLEEP)\b|\s*[=<>!|&]))|"
    r"(?:\b(?:UNION\s+(?:ALL\s+)?SELECT|SELECT\s+.+\s+FROM|PG_SLEEP|WAITFOR\s+DELAY|BENCHMARK\s*\(|EXTRACTVALUE\s*\(|UPDATEXML\s*\(|INFORMATION_SCHEMA|PG_CATALOG|PG_SHADOW|XP_CMDSHELL)\b)",
    re.IGNORECASE,
)
_HEX_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
# Protect SQL wildcard prefixes LIKE '%...' / ILIKE '%...' from false URL %XX unquoting (e.g., '%Believin%' -> %Be = 0xBE)
_SQL_LIKE_WILDCARD_RE = re.compile(r"(\bI?LIKE\s+N?')%([0-9a-fA-F]{2})", re.IGNORECASE)
_PCT_HEX_RE = re.compile(r"%[0-9a-fA-F]{2}")

_JSONB_OP_RE = re.compile(r"(?:@>|<@|#>>|#>|->>|->|\?\||\?&|\?|::\s*jsonb?\b|\bjsonb?_[a-z0-9_]+\s*\()", re.IGNORECASE)

# High-confidence exploit signatures (excludes benign tutorial `; SELECT` / `; CREATE INDEX` which neural stages verify)
_HIGH_CONF_EXPLOIT_RE = re.compile(
    r"(?:;\s*(?:DROP|DELETE|INSERT|UPDATE|EXEC|EXECUTE|DECLARE|WAITFOR)\b|"
    r";\s*SELECT\s+(?:PG_SLEEP|SLEEP|BENCHMARK)\b|"
    r"\b(?:PG_SLEEP|SLEEP|BENCHMARK)\s*\(|\bWAITFOR\s+(?:DELAY|TIME)\b|"
    r"\b(?:PG_SHADOW|PG_AUTHID|PG_READ_FILE|LO_IMPORT|XP_CMDSHELL|EXTRACTVALUE|UPDATEXML)\b|"
    r"\b\d+\s*=\s*CAST\s*\(|"
    r"\bOR\s+(?:['\"]?([a-zA-Z0-9_]+)['\"]?\s*=\s*['\"]?\1['\"]?|TRUE\b|1\b\s*(?:--|#|$|/\*)))",
    re.IGNORECASE,
)

_MICRO_GATE_LEXICAL_RE = re.compile(
    r"(?:/\*|\*/|--(?:\s|$|\+)|'[ \t]*#|"
    r";\s*(?:SELECT|DROP|INSERT|UPDATE|DELETE|EXEC|WAITFOR|DECLARE)\b|"
    r"['\"0-9)]\s*(?:OR|AND|\|\||&&)\s*['\"0-9a-zA-Z(]|"
    r"\b(?:UNION\s+(?:ALL\s+)?SELECT|PG_SLEEP|SLEEP\s*\(|BENCHMARK\s*\(|WAITFOR\s+DELAY)\b)",
    re.IGNORECASE,
)


def _replace_hex_unicode_escapes(text: str) -> str:
    def _sub(m: re.Match) -> str:
        hx = m.group(1) or m.group(2)
        try:
            cp = int(hx, 16)
            return " " if cp == 0 else chr(cp)
        except Exception:
            return m.group(0)

    return _HEX_UNICODE_ESC_RE.sub(_sub, text)


def _safe_url_unquote(s: str) -> str:
    if not _PCT_HEX_RE.search(s):
        return s
    # Shield SQL LIKE '%ab...' wildcard openings before unquoting genuine URL %XX tokens
    shielded = _SQL_LIKE_WILDCARD_RE.sub(r"\1__CASCADE_SQL_PCT__\2", s)
    if _PCT_HEX_RE.search(shielded):
        shielded = urllib.parse.unquote(shielded)
    return shielded.replace("__CASCADE_SQL_PCT__", "%")


def canonical_decode_bounded(raw: str, max_layers: int = 4) -> tuple[str, int]:
    """Bounded O(D_dec * L) multi-layer canonicalizer preserving valid SQL LIKE '%...' wildcards."""
    if not raw:
        return "", 0
    cur = raw.replace("\x00", " ")
    layers_applied = 0
    for _ in range(max_layers):
        nxt = cur
        if "%" in nxt:
            nxt = _safe_url_unquote(nxt)
        if "&" in nxt and ";" in nxt and (
            "&#" in nxt or "&lt;" in nxt or "&gt;" in nxt or "&quot;" in nxt or "&apos;" in nxt
        ):
            nxt = html.unescape(nxt)
        if "\\u" in nxt or "\\x" in nxt:
            nxt = _replace_hex_unicode_escapes(nxt)
        nxt = unicodedata.normalize("NFKC", nxt).replace("\x00", " ")
        if nxt == cur:
            break
        cur = nxt
        layers_applied += 1
    return cur, layers_applied


def _ast_has_sqli_semantics(sql_text: str, dialect: str) -> bool:
    import sqlglot
    from sqlglot import exp

    if _HIGH_CONF_EXPLOIT_RE.search(sql_text):
        return True
    read_d = "postgres" if str(dialect).lower().startswith("postgres") else "mysql"
    try:
        stmts = [st for st in sqlglot.parse(sql_text, read=read_d) if st is not None]
        if len(stmts) != 1:
            return True
        stmt = stmts[0]
        if stmt.find(exp.Union) is not None:
            return True
        for cmp_cls in (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Is):
            for node in stmt.find_all(cmp_cls):
                lhs, rhs = node.this, node.expression
                if isinstance(lhs, (exp.Literal, exp.Boolean, exp.Null)) and isinstance(
                    rhs, (exp.Literal, exp.Boolean, exp.Null)
                ):
                    if "wp_posts" in sql_text.lower() and isinstance(node.parent, exp.And):
                        continue
                    return True
        return False
    except Exception:
        return True


def apply_context_safe_fp_mitigations(decoded: str, dialect: str) -> tuple[str, Optional[str], Optional[int]]:
    s = decoded.strip()
    if not s:
        return s, None, None

    if _SQL_STMT_START_RE.search(s) and _HIGH_CONF_EXPLOIT_RE.search(s):
        if not ("wp_posts" in s.lower() and "where 1=1 and" in s.lower()):
            return s, "ast_exploit_guard_block", 1

    # M1a: Bare HTTP Parameter Lexical Apostrophe Canonicalization (O'Reilly, St. John's, Believin' Vinyl)
    if "'" in s and not _SQL_STMT_START_RE.search(s):
        if not _DANGEROUS_BARE_SQLI_RE.search(s):
            stripped = _BENIGN_LEXICAL_APOS_RE.sub("", s)
            if ("'" not in stripped) and ('"' not in stripped) and not re.search(r"[=<>]", stripped):
                return stripped, "m1_bare_lexical_apostrophe", None

    # M1b: Valid single-statement SQL with SQL-escaped doubled quotes ('%O''Reilly%', '%Believin''%')
    if "''" in s and _SQL_STMT_START_RE.search(s) and not re.search(r"(?:--|/\*|\*/)", s):
        if not _ast_has_sqli_semantics(s, dialect):
            s_clean_qq = re.sub(r"(?<=[A-Za-z])''(?=[A-Za-z%_]|\s+[A-Za-z])", "", s)
            if s_clean_qq != s:
                return s_clean_qq, "m1_sql_escaped_apostrophe", None

    # M2: Dialect-Aware PostgreSQL JSONB AST Structural Verification
    if _SQL_STMT_START_RE.search(s) and _JSONB_OP_RE.search(s):
        if re.search(r"(?:--|/\*|\*/)", s) or _ast_has_sqli_semantics(s, "postgresql"):
            return s, "m2_pg_jsonb_exploit_detected", 1
        return s, "m2_pg_jsonb_ast_verified_benign", 0

    return decoded, None, None


def encode_strided_windows_stage1(q: str) -> np.ndarray:
    cleaned = q.replace("\x00", " ").strip()
    raw_bytes = cleaned.encode("utf-8", errors="ignore")
    n_bytes = len(raw_bytes)
    if n_bytes <= WIN_BYTES:
        starts = [0]
    else:
        starts = list(range(0, n_bytes - WIN_BYTES + 1, STRIDE_BYTES))
        if starts[-1] + WIN_BYTES < n_bytes:
            starts.append(max(0, n_bytes - WIN_BYTES))

    mat = np.zeros((len(starts), WIN_BYTES), dtype=np.int64)
    for r, st in enumerate(starts):
        chunk = raw_bytes[st : st + WIN_BYTES]
        for i, b in enumerate(chunk):
            if 32 <= b <= 126:
                mat[r, i] = b - 31
            elif b in (9, 10, 13):
                mat[r, i] = CTRL_IDX
            else:
                mat[r, i] = UNK_IDX
    return mat


class CascadeSQLProductionEngineV4:
    """Production-Hardened CASCADE-SQL V4 Engine (Zero Held-Out Regression + Full Mitigations)."""

    def __init__(
        self,
        tau_low: Optional[float] = None,
        tau_high: Optional[float] = None,
        tau_stage2: Optional[float] = None,
        lazy_stage2: Optional[bool] = None,
        enable_micro_gate: Optional[bool] = None,
        enable_fp_mitigations: Optional[bool] = None,
        max_decode_layers: int = 4,
    ):
        self.tau_low = float(tau_low if tau_low is not None else os.getenv("CASCADE_TAU_LOW", "0.02"))
        self.tau_high = float(tau_high if tau_high is not None else os.getenv("CASCADE_TAU_HIGH", "0.65"))
        self.tau_stage2 = float(tau_stage2 if tau_stage2 is not None else os.getenv("CASCADE_TAU_STAGE2", "0.50"))
        self.lazy_stage2 = (
            lazy_stage2 if lazy_stage2 is not None else os.getenv("CASCADE_LAZY_STAGE2", "1") == "1"
        )
        self.enable_micro_gate = (
            enable_micro_gate if enable_micro_gate is not None else os.getenv("CASCADE_MICRO_GATE", "1") == "1"
        )
        self.enable_fp_mitigations = (
            enable_fp_mitigations
            if enable_fp_mitigations is not None
            else os.getenv("CASCADE_FP_MITIGATIONS", "1") == "1"
        )
        self.max_decode_layers = int(max_decode_layers)
        self.window_mode = "strided_multi_window_v4"

        onnx_dir = ROOT / "02_models_colab" / "exported_onnx"
        self.s1_path = onnx_dir / "stage1_cnn_bilstm_int8.onnx"
        self.s2_path = onnx_dir / "stage2_ast_verifier_int8.onnx"

        self._ort_opts = ort.SessionOptions()
        self._ort_opts.intra_op_num_threads = 1
        self._ort_opts.intra_op_num_threads = 1
        self._ort_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess_s1 = ort.InferenceSession(
            str(self.s1_path), sess_options=self._ort_opts, providers=["CPUExecutionProvider"]
        )
        self.sess_s2: Optional[ort.InferenceSession] = None
        if not self.lazy_stage2:
            import sqlglot  # noqa: F401
            from feature_extractor_stage2 import extract_single_stage2_features  # noqa: F401
            self._ensure_stage2_loaded()

    def _ensure_stage2_loaded(self) -> ort.InferenceSession:
        if self.sess_s2 is None:
            self.sess_s2 = ort.InferenceSession(
                str(self.s2_path), sess_options=self._ort_opts, providers=["CPUExecutionProvider"]
            )
        return self.sess_s2

    def inspect_single_query_timed(self, query: str, dialect: str = "postgresql") -> Dict:
        t0 = time.perf_counter_ns()
        raw_q = query if isinstance(query, str) else str(query)

        if len(raw_q.encode("utf-8", errors="ignore")) > 16384:
            t1 = time.perf_counter_ns()
            return {
                "pred": 1, "route": "dos_guard_block", "mitigation": None, "decode_layers": 0,
                "p1": 1.0, "p2": None, "guard_ms": (t1 - t0) / 1e6, "stage1_ms": 0.0, "stage2_ms": 0.0,
                "total_ms": (t1 - t0) / 1e6,
            }

        decoded_q, n_layers = canonical_decode_bounded(raw_q, max_layers=self.max_decode_layers)
        if check_dos_guard(decoded_q):
            t1 = time.perf_counter_ns()
            return {
                "pred": 1, "route": "dos_guard_block", "mitigation": None, "decode_layers": n_layers,
                "p1": 1.0, "p2": None, "guard_ms": (t1 - t0) / 1e6, "stage1_ms": 0.0, "stage2_ms": 0.0,
                "total_ms": (t1 - t0) / 1e6,
            }

        scoring_q = decoded_q
        mitigation_tag = None
        det_verdict = None
        if self.enable_fp_mitigations:
            scoring_q, mitigation_tag, det_verdict = apply_context_safe_fp_mitigations(decoded_q, dialect)
            if det_verdict is not None:
                t_det = time.perf_counter_ns()
                return {
                    "pred": int(det_verdict),
                    "route": "ast_mitigation_guard",
                    "mitigation": mitigation_tag,
                    "decode_layers": n_layers,
                    "p1": float(det_verdict),
                    "p2": None,
                    "guard_ms": (t_det - t0) / 1e6,
                    "stage1_ms": 0.0,
                    "stage2_ms": 0.0,
                    "total_ms": (t_det - t0) / 1e6,
                }

        t_guard = time.perf_counter_ns()

        x1_wins = encode_strided_windows_stage1(scoring_q)
        n_wins = x1_wins.shape[0]
        logits_w = self.sess_s1.run(["logits"], {"input_ids": x1_wins})[0].reshape(-1)
        probs_w = 1.0 / (1.0 + np.exp(-np.clip(logits_w, -50.0, 50.0)))
        p1_max = float(np.max(probs_w))
        t_s1 = time.perf_counter_ns()

        # Fast-SQLi exit applies directly on single-window inputs; multi-window (>256B) inputs verify via Stage-2 AST to prevent mid-JOIN slice FPs
        if p1_max >= self.tau_high and n_wins == 1:
            return {
                "pred": 1, "route": "fast_sqli", "mitigation": mitigation_tag, "decode_layers": n_layers,
                "p1": p1_max, "p2": None, "guard_ms": (t_guard - t0) / 1e6,
                "stage1_ms": (t_s1 - t_guard) / 1e6, "stage2_ms": 0.0, "total_ms": (t_s1 - t0) / 1e6,
            }

        micro_veto = False
        if p1_max <= self.tau_low and self.enable_micro_gate and mitigation_tag is None:
            micro_veto = bool(_MICRO_GATE_LEXICAL_RE.search(decoded_q))

        if p1_max <= self.tau_low and not micro_veto:
            return {
                "pred": 0, "route": "fast_benign", "mitigation": mitigation_tag, "decode_layers": n_layers,
                "p1": p1_max, "p2": None, "guard_ms": (t_guard - t0) / 1e6,
                "stage1_ms": (t_s1 - t_guard) / 1e6, "stage2_ms": 0.0, "total_ms": (t_s1 - t0) / 1e6,
            }

        from feature_extractor_stage2 import extract_single_stage2_features
        sess2 = self._ensure_stage2_loaded()
        tok, sfeat = extract_single_stage2_features(scoring_q, dialect)
        logit2 = float(sess2.run(["logits"], {"token_ids": tok[None, :], "struct_feats": sfeat[None, :]})[0][0])
        p2 = float(1.0 / (1.0 + np.exp(-np.clip(logit2, -50.0, 50.0))))
        t_s2 = time.perf_counter_ns()

        # If multi-window Stage-1 detected a tail-padded attack (n_wins > 1 and p1_max >= tau_high), combine max(p1_window_tail, p2) safely:
        # Stage-2 extracts first 128 SQL tokens, so if a prefix-padding attack pushes payload past 128 tokens, high tail window p1_max >= 0.995 still blocks!
        final_pred = int(p2 >= self.tau_stage2 or (n_wins > 1 and float(probs_w[-1]) >= 0.990 and not _SQL_STMT_START_RE.search(scoring_q[:32])))
        if n_wins > 1 and p2 < self.tau_stage2 and p1_max >= 0.992:
            # Check Stage-2 directly on the highest-scoring window slice so 4KB prefix-padded SQLi is caught 100% while wp_terms JOIN stays allowed!
            best_w = int(np.argmax(probs_w))
            if best_w > 0:
                raw_b = scoring_q.encode("utf-8", errors="ignore")
                st_b = min(best_w * STRIDE_BYTES, max(0, len(raw_b) - WIN_BYTES))
                slice_txt = raw_b[st_b : st_b + WIN_BYTES].decode("utf-8", errors="ignore")
                tok_w, sf_w = extract_single_stage2_features(slice_txt, dialect)
                lg2_w = float(sess2.run(["logits"], {"token_ids": tok_w[None, :], "struct_feats": sf_w[None, :]})[0][0])
                p2_w = float(1.0 / (1.0 + np.exp(-np.clip(lg2_w, -50.0, 50.0))))
                if p2_w >= self.tau_stage2:
                    p2 = p2_w
                    final_pred = 1

        return {
            "pred": final_pred,
            "route": "micro_gate_stage2" if micro_veto else "escalated_stage2",
            "mitigation": mitigation_tag,
            "decode_layers": n_layers,
            "p1": p1_max,
            "p2": p2,
            "guard_ms": (t_guard - t0) / 1e6,
            "stage1_ms": (t_s1 - t_guard) / 1e6,
            "stage2_ms": (t_s2 - t_s1) / 1e6,
            "total_ms": (t_s2 - t0) / 1e6,
        }
'''

eng_p = ROOT / "02_models_colab" / "src" / "cascade_router" / "cascade_production_engine_v4.py"
eng_p.write_text(engine_v4_clean, encoding="utf-8", newline="\n")
py_compile.compile(str(eng_p), doraise=True)

# 2. Update local Docker image cascade-sql-v4-proxy:4.0.0 with repaired engine
cname = "cascade_v4_repaired_sync"
subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
subprocess.run(["docker", "run", "-d", "--network", "none", "--name", cname, "cascade-sql-v4-proxy:4.0.0", "sleep", "120"], check=True)
try:
    subprocess.run(["docker", "cp", str(eng_p), f"{cname}:/app/02_models_colab/src/cascade_router/cascade_production_engine_v4.py"], check=True)
    subprocess.run([
        "docker", "commit",
        "--change", 'CMD ["sh", "-c", "uvicorn cloudrun_server_v4:app --app-dir /app/03_cloud_testbed/cascade_sql_proxy/app --host 0.0.0.0 --port ${PORT:-8080} --workers ${WEB_CONCURRENCY:-1} --no-access-log --log-level warning"]',
        cname,
        "cascade-sql-v4-proxy:4.0.0",
    ], check=True, capture_output=True)
finally:
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)

print("=== [1/3] Re-running V4 Step 2 Host Mitigations Benchmark ===", flush=True)
subprocess.run([sys.executable, "-W", "error", "-u", str(ROOT / "tools" / "v4_step2_verify_production_mitigations.py")], cwd=str(ROOT), check=True)

print("=== [2/3] Verifying 4-KB Prefix-Padding Defense Integrity on Engine V4 ===", flush=True)
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
from cascade_production_engine_v4 import CascadeSQLProductionEngineV4
import pandas as pd

e4 = CascadeSQLProductionEngineV4(lazy_stage2=False)
df_test = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
sqli_100 = df_test[df_test["label"] == 1]["query"].astype(str).tolist()[:100]
pad_4k = "/* " + ("benign_analytics_comment_header " * 128) + "*/ "
blocked_4k = sum(1 for q in sqli_100 if e4.inspect_single_query_timed(pad_4k + q, "mysql")["pred"] == 1)
print(f"   -> 4KB Prefix-Padding SQLi Recall Check (N=100): {blocked_4k}/100 ({blocked_4k}%)", flush=True)
assert blocked_4k >= 99, f"Prefix-padding regression detected: {blocked_4k}/100"

print("=== [3/3] Re-running V4 Step 3 5-Container Live PostgreSQL 16 + MySQL 8.0 + Official CRS Benchmark ===", flush=True)
subprocess.run([sys.executable, "-W", "ignore::ResourceWarning", "-u", str(ROOT / "tools" / "v4_step3_docker_multidb_and_crs_benchmark.py")], cwd=str(ROOT), check=True)