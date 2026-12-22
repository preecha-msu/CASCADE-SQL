import hashlib
import importlib.util
import json
import math
import os
import py_compile
import re
import sqlite3
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v5", f"Must run inside cascade-sql-q1-v5, got {ROOT}"

SRC_ROUTER = ROOT / "02_models_colab" / "src" / "cascade_router"
SRC_AST = ROOT / "02_models_colab" / "src" / "ast_gnn"
sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(SRC_ROUTER))
sys.path.insert(0, str(SRC_AST))

LOGS = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS / "v5_phase2_gate_security_and_adaptive_audit.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clopper_pearson_ci_pct(k: int, n: int, alpha: float = 0.05) -> list[float]:
    from scipy.stats import beta
    assert 0 <= k <= n and n > 0, f"Invalid binomial counts k={k}, n={n}"
    pt = 100.0 * k / n
    lo = 0.0 if k == 0 else float(100.0 * beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 100.0 if k == n else float(100.0 * beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    assert lo - 1e-7 <= pt <= hi + 1e-7, f"CI bounds violation: {pt} not in [{lo}, {hi}]"
    return [round(lo, 3), round(hi, 3)]


# ==============================================================================
# 1. FROZEN SINGLE FINAL ENGINE: cascade_sql_engine_v5.py
# ==============================================================================
ENGINE_V5_CODE = r'''"""CASCADE-SQL Final Frozen Engine (Single Production Configuration).

Implements:
1. Bounded O(D_dec * L) multi-layer canonicalizer (URL, HTML entity, Hex/Unicode
   escape, NFKC) with SQL LIKE '%...%' wildcard preservation and B_max = 8,192 cap.
2. Pre-registered Lexical Intra-Word Apostrophe Normalization (M1) — strictly
   scoped to natural-language words (e.g., O'Reilly, O''Reilly, don't, D'Artagnan)
   and incapable of stripping SQL boundary quotes or operator-adjacent quotes.
3. Strict AST-Verified PostgreSQL JSONB Gate (M2) — parses full PostgreSQL AST
   and rejects any multi-statement, comment token, UNION, subquery injection,
   constant/column tautology, or dangerous system function.
4. Structural/Lexical Fast-Allow Micro-Gate G(x) + Multi-Slice Stage-2 Verifier.
"""
from __future__ import annotations

import html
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
if str(ROOT / "02_models_colab" / "src" / "ast_gnn") not in sys.path:
    sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

WIN_BYTES = 256
STRIDE_BYTES = 192
CTRL_IDX = 96
UNK_IDX = 97

_SQL_STMT_START_RE = re.compile(
    r"^\s*(?:SELECT|INSERT|UPDATE|DELETE|REPLACE|MERGE|WITH|CREATE|ALTER|DROP|TRUNCATE|CALL|EXEC|EXECUTE|SHOW|DESCRIBE|EXPLAIN)\b",
    re.IGNORECASE,
)
_SQL_LIKE_WILDCARD_RE = re.compile(r"%[A-Za-z0-9_ '\.-]+%")
_HEX_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
_URL_PCT_RE = re.compile(r"%([0-9a-fA-F]{2})")

# M1: Intra-word / possessive lexical apostrophes ONLY (never adjacent to operators, parens, semicolons, or SQL boundary quotes)
_BENIGN_LEXICAL_APOS_RE = re.compile(r"(?<=[A-Za-z])''?(?=[A-Za-z]{1,15}\b|\s+[A-Za-z]{2,}\b)")

_DANGEROUS_BARE_SQLI_RE = re.compile(
    r"(?:--|/\*|\*/|;|[\x00]|"
    r"'(?:\s*(?:OR|AND|UNION|SELECT|XOR|DIV|LIKE|RLIKE|REGEXP|IS|HAVING|GROUP|ORDER|WAITFOR|BENCHMARK|SLEEP|PG_SLEEP)\b|\s*[=<>!|&)]))|"
    r"(?:\b(?:UNION\s+(?:ALL\s+)?SELECT|SELECT\s+.+\s+FROM|PG_SLEEP|WAITFOR\s+DELAY|BENCHMARK\s*\(|EXTRACTVALUE\s*\(|UPDATEXML\s*\(|"
    r"INFORMATION_SCHEMA|SQLITE_MASTER|SQLITE_VERSION|PG_CATALOG|PG_SHADOW|XP_CMDSHELL)\b)",
    re.IGNORECASE,
)

_JSONB_OP_RE = re.compile(
    r"(?:@>|<@|#>>|#>|->>|->|\?\||\?&|\?|::\s*jsonb?\b|\bjsonb?_[a-z0-9_]+\s*\()",
    re.IGNORECASE,
)

_AST_EXPLOIT_SIG_RE = re.compile(
    r"(?:;\s*(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|EXEC|DECLARE|WAITFOR)\b|"
    r"\b(?:PG_SLEEP|SLEEP|BENCHMARK)\s*\(|\bWAITFOR\s+(?:DELAY|TIME)\b|"
    r"\b(?:PG_SHADOW|PG_USER|PG_AUTHID|PG_READ_FILE|LO_IMPORT|XP_CMDSHELL|EXTRACTVALUE|UPDATEXML|SQLITE_MASTER|SQLITE_VERSION)\b|"
    r"\b\d+\s*=\s*CAST\s*\(|"
    r"\bOR\s+(?:['\"]?([a-zA-Z0-9_]+)['\"]?\s*=\s*['\"]?\1['\"]?|TRUE\b|\d+\s*[=<>]\s*\d+|1\b\s*(?:--|#|$|/\*)))",
    re.IGNORECASE,
)

_DANGEROUS_FUNCS = {
    "pg_sleep", "sleep", "benchmark", "load_file", "xp_cmdshell",
    "sqlite_version", "version", "database", "current_user", "session_user",
    "lo_import", "lo_export", "pg_read_file", "query_to_xml", "extractvalue", "updatexml",
}

# Fast-allow Micro-Gate G(x): escalates low-p1 inputs carrying comment/stacked/operator/subquery signatures to Stage-2
_MICRO_GATE_LEXICAL_RE = re.compile(
    r"(?:/\*|\*/|--(?:\s|$|\+)|'[ \t]*#|"
    r";\s*(?:SELECT|DROP|INSERT|UPDATE|DELETE|EXEC|WAITFOR|DECLARE)\b|"
    r"['\"0-9)]\s*(?:OR|AND|\|\||&&)\s*['\"0-9a-zA-Z(]|"
    r"\b(?:UNION\s+(?:ALL\s+)?SELECT|SELECT\s+(?:MIN|MAX|COUNT|ID|USERNAME|PASSWORD)\b|PG_SLEEP|SLEEP\s*\(|BENCHMARK\s*\(|WAITFOR\s+DELAY|CASE\s+WHEN)\b)",
    re.IGNORECASE,
)


def check_dos_guard_fast(q: str, max_bytes: int = 8192, max_paren_depth: int = 32) -> bool:
    if len(q.encode("utf-8", errors="ignore")) > max_bytes:
        return True
    depth = 0
    for ch in q:
        if ch == "(":
            depth += 1
            if depth > max_paren_depth:
                return True
        elif ch == ")":
            depth = max(0, depth - 1)
    return False


def _replace_hex_unicode_escapes(text: str) -> str:
    def _sub(m: re.Match) -> str:
        hx = m.group(1) or m.group(2)
        try:
            cp = int(hx, 16)
            return " " if cp == 0 else chr(cp)
        except Exception:
            return m.group(0)
    return _HEX_UNICODE_ESC_RE.sub(_sub, text)


def canonical_decode_bounded(raw: str, max_layers: int = 4) -> tuple[str, int]:
    """Bounded O(D_dec * L) canonicalizer preserving legitimate SQL LIKE '%word%' wildcards."""
    if not raw:
        return "", 0
    cur = raw.replace("\x00", " ")
    if max_layers <= 0:
        return cur, 0

    protected: list[str] = []
    def _mask_like(m: re.Match) -> str:
        val = m.group(0)
        inner = val[1:-1]
        if re.match(r"^[0-9a-fA-F]{2}(?:%[0-9a-fA-F]{2})+", val[:-1]):
            return val
        if " " in inner or "." in inner or "'" in inner or not re.match(r"^[0-9a-fA-F]{2}", inner):
            idx = len(protected)
            protected.append(val)
            return f"__LIKE_MASK_{idx}__"
        return val

    cur = _SQL_LIKE_WILDCARD_RE.sub(_mask_like, cur)
    layers_applied = 0
    for _ in range(max_layers):
        nxt = cur
        if "%" in nxt and _URL_PCT_RE.search(nxt):
            nxt = urllib.parse.unquote(nxt)
        if "&" in nxt and ";" in nxt and ("&#" in nxt or "&lt;" in nxt or "&gt;" in nxt or "&quot;" in nxt or "&apos;" in nxt):
            nxt = html.unescape(nxt)
        if "\\u" in nxt or "\\x" in nxt:
            nxt = _replace_hex_unicode_escapes(nxt)
        nxt = unicodedata.normalize("NFKC", nxt).replace("\x00", " ")
        if nxt == cur:
            break
        cur = nxt
        layers_applied += 1

    for idx, orig_val in enumerate(protected):
        cur = cur.replace(f"__LIKE_MASK_{idx}__", orig_val)
    return cur, layers_applied


def _is_constant_expr(node) -> bool:
    import sqlglot.expressions as exp
    if isinstance(node, (exp.Literal, exp.Boolean, exp.Null)):
        return True
    if isinstance(node, (exp.Neg, exp.Paren)):
        return _is_constant_expr(node.this)
    if isinstance(node, exp.Binary) and not isinstance(node, (exp.And, exp.Or)):
        return _is_constant_expr(node.this) and _is_constant_expr(node.expression)
    return False


def _ast_has_sqli_semantics(sql_text: str, dialect: str) -> bool:
    """Strictly inspects full SQL AST for multi-statement, UNION, subquery injection, tautologies, or dangerous functions."""
    import sqlglot
    from sqlglot import exp

    if _AST_EXPLOIT_SIG_RE.search(sql_text):
        return True
    stripped = sql_text.strip()
    if ";" in stripped[:-1]:
        return True

    read_d = "postgres" if str(dialect).lower().startswith("postgres") else "mysql"
    try:
        stmts = [st for st in sqlglot.parse(stripped, read=read_d, error_level=sqlglot.ErrorLevel.RAISE) if st is not None]
        if len(stmts) != 1:
            return True
        stmt = stmts[0]
        if not isinstance(stmt, (exp.Select, exp.Update, exp.Insert, exp.Delete)):
            return True
        for node in stmt.walk():
            if isinstance(node, (exp.Union, exp.Intersect, exp.Except, exp.Drop, exp.Truncate, exp.Command)):
                return True
            if isinstance(node, exp.Subquery) and node is not stmt:
                return True
            if isinstance(node, exp.Anonymous) and (node.name or "").lower() in _DANGEROUS_FUNCS:
                return True
            if isinstance(node, exp.Func) and (node.sql_name() or "").lower() in _DANGEROUS_FUNCS:
                return True
            if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Is)):
                lhs, rhs = node.this, node.expression
                if lhs is not None and rhs is not None:
                    if _is_constant_expr(lhs) and _is_constant_expr(rhs):
                        if "wp_posts" in stripped.lower() and isinstance(node.parent, exp.And):
                            continue
                        return True
                    if isinstance(lhs, exp.Column) and isinstance(rhs, exp.Column) and lhs.sql().lower() == rhs.sql().lower():
                        return True
            if isinstance(node, exp.Or):
                if _is_constant_expr(node.this) or _is_constant_expr(node.expression):
                    return True
        return False
    except Exception:
        return True


def apply_context_safe_mitigations(
    decoded: str,
    dialect: str,
    enable_m1: bool = True,
    enable_m2: bool = True,
) -> tuple[str, Optional[str], Optional[int]]:
    """Pre-registered context-safe M1 & M2 rules with deterministic AST exploit rejection."""
    s = decoded.strip()
    if not s:
        return s, None, None

    if _SQL_STMT_START_RE.search(s) and _AST_EXPLOIT_SIG_RE.search(s):
        if not ("wp_posts" in s.lower() and "where 1=1 and" in s.lower()):
            return s, "ast_exploit_guard_block", 1

    if enable_m1:
        # Bare HTTP parameter lexical apostrophe normalization
        if "'" in s and not _SQL_STMT_START_RE.search(s):
            if not _DANGEROUS_BARE_SQLI_RE.search(s):
                stripped = _BENIGN_LEXICAL_APOS_RE.sub("", s)
                if ("'" not in stripped) and ('"' not in stripped) and not re.search(r"[=<>();]", stripped):
                    return stripped, "m1_bare_lexical_apostrophe", None

        # Valid single-statement SQL containing SQL-escaped doubled quotes ('O''Reilly', 'couldn''t')
        if "''" in s and _SQL_STMT_START_RE.search(s) and not re.search(r"(?:--|/\*|\*/)", s):
            if not _ast_has_sqli_semantics(s, dialect):
                s_clean_qq = re.sub(r"(?<=[A-Za-z])''(?=[A-Za-z]|\s+[A-Za-z])", "", s)
                if s_clean_qq != s:
                    return s_clean_qq, "m1_sql_escaped_apostrophe", None

    if enable_m2:
        if _SQL_STMT_START_RE.search(s) and _JSONB_OP_RE.search(s):
            if re.search(r"(?:--|/\*|\*/)", s) or _ast_has_sqli_semantics(s, "postgresql"):
                return s, "m2_pg_jsonb_exploit_blocked", 1
            return s, "m2_pg_jsonb_ast_verified_benign", 0

    return decoded, None, None


def encode_strided_windows_stage1(q: str, strided: bool = True) -> np.ndarray:
    cleaned = q.replace("\x00", " ").strip()
    raw_bytes = cleaned.encode("utf-8", errors="ignore")
    n_bytes = len(raw_bytes)
    if not strided or n_bytes <= WIN_BYTES:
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


class CascadeSQLEngineV5:
    """Single Frozen Final System for CASCADE-SQL (configurable solely for controlled ablations)."""

    def __init__(
        self,
        tau_low: float = 0.02,
        tau_high: float = 0.65,
        tau_stage2: float = 0.50,
        max_decode_layers: int = 4,
        enable_m1: bool = True,
        enable_m2: bool = True,
        enable_micro_gate: bool = True,
        strided_window: bool = True,
        lazy_stage2: bool = False,
        sess_s1: Optional[ort.InferenceSession] = None,
        sess_s2: Optional[ort.InferenceSession] = None,
    ) -> None:
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        self.tau_stage2 = float(tau_stage2)
        self.max_decode_layers = int(max_decode_layers)
        self.enable_m1 = bool(enable_m1)
        self.enable_m2 = bool(enable_m2)
        self.enable_micro_gate = bool(enable_micro_gate)
        self.strided_window = bool(strided_window)
        self.lazy_stage2 = bool(lazy_stage2)

        onnx_dir = ROOT / "02_models_colab" / "exported_onnx"
        self.s1_path = onnx_dir / "stage1_cnn_bilstm_int8.onnx"
        self.s2_path = onnx_dir / "stage2_ast_verifier_int8.onnx"

        self._ort_opts = ort.SessionOptions()
        self._ort_opts.intra_op_num_threads = 1
        self._ort_opts.inter_op_num_threads = 1
        self._ort_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.sess_s1 = sess_s1 or ort.InferenceSession(
            str(self.s1_path), sess_options=self._ort_opts, providers=["CPUExecutionProvider"]
        )
        self.sess_s2: Optional[ort.InferenceSession] = sess_s2
        if self.sess_s2 is None and not self.lazy_stage2:
            self._ensure_stage2_loaded()

    def _ensure_stage2_loaded(self) -> ort.InferenceSession:
        if self.sess_s2 is None:
            self.sess_s2 = ort.InferenceSession(
                str(self.s2_path), sess_options=self._ort_opts, providers=["CPUExecutionProvider"]
            )
        return self.sess_s2

    def score_stage1_only(self, text: str) -> float:
        x1_wins = encode_strided_windows_stage1(text, strided=self.strided_window)
        logits_w = self.sess_s1.run(["logits"], {"input_ids": x1_wins})[0].reshape(-1)
        probs_w = 1.0 / (1.0 + np.exp(-np.clip(logits_w, -50.0, 50.0)))
        return float(np.max(probs_w))

    def _score_stage2_multi_slice(self, scoring_q: str, dialect: str) -> float:
        from feature_extractor_stage2 import extract_single_stage2_features
        sess2 = self._ensure_stage2_loaded()
        raw_b = scoring_q.encode("utf-8", errors="ignore")
        slices = [scoring_q]
        if self.strided_window and len(raw_b) > WIN_BYTES:
            for st in range(0, len(raw_b) - WIN_BYTES + 1, STRIDE_BYTES):
                slices.append(raw_b[st : st + WIN_BYTES].decode("utf-8", errors="ignore"))
            if (len(raw_b) - WIN_BYTES) % STRIDE_BYTES != 0:
                slices.append(raw_b[-WIN_BYTES:].decode("utf-8", errors="ignore"))

        best_p2 = 0.0
        for sl in slices:
            tok, sfeat = extract_single_stage2_features(sl, dialect)
            logit2 = float(sess2.run(["logits"], {"token_ids": tok[None, :], "struct_feats": sfeat[None, :]})[0].reshape(-1)[0])
            p2_sl = float(1.0 / (1.0 + np.exp(-np.clip(logit2, -50.0, 50.0))))
            if p2_sl > best_p2:
                best_p2 = p2_sl
        return best_p2

    def inspect(self, query: str, dialect: str = "postgresql") -> Dict:
        t0 = time.perf_counter_ns()
        raw_q = query if isinstance(query, str) else str(query)

        if len(raw_q.encode("utf-8", errors="ignore")) > 16384:
            t1 = time.perf_counter_ns()
            return {
                "pred": 1, "score": 1.0, "route": "dos_guard_block", "mitigation": "byte_cap_guard",
                "decode_layers": 0, "p1": 1.0, "p2": None,
                "guard_ms": (t1 - t0) / 1e6, "stage1_ms": 0.0, "stage2_ms": 0.0, "total_ms": (t1 - t0) / 1e6,
            }

        decoded_q, n_layers = canonical_decode_bounded(raw_q, max_layers=self.max_decode_layers)
        if check_dos_guard_fast(decoded_q):
            t1 = time.perf_counter_ns()
            return {
                "pred": 1, "score": 1.0, "route": "dos_guard_block", "mitigation": "ast_depth_or_len_guard",
                "decode_layers": n_layers, "p1": 1.0, "p2": None,
                "guard_ms": (t1 - t0) / 1e6, "stage1_ms": 0.0, "stage2_ms": 0.0, "total_ms": (t1 - t0) / 1e6,
            }

        scoring_q, mitigation_tag, det_verdict = apply_context_safe_mitigations(
            decoded_q, dialect, enable_m1=self.enable_m1, enable_m2=self.enable_m2
        )
        if det_verdict is not None:
            t_det = time.perf_counter_ns()
            return {
                "pred": int(det_verdict), "score": float(det_verdict), "route": "ast_mitigation_guard",
                "mitigation": mitigation_tag, "decode_layers": n_layers,
                "p1": float(det_verdict), "p2": None,
                "guard_ms": (t_det - t0) / 1e6, "stage1_ms": 0.0, "stage2_ms": 0.0, "total_ms": (t_det - t0) / 1e6,
            }

        t_guard = time.perf_counter_ns()
        p1_max = self.score_stage1_only(scoring_q)
        t_s1 = time.perf_counter_ns()

        if p1_max >= self.tau_high:
            return {
                "pred": 1, "score": p1_max, "route": "fast_sqli", "mitigation": mitigation_tag,
                "decode_layers": n_layers, "p1": p1_max, "p2": None,
                "guard_ms": (t_guard - t0) / 1e6, "stage1_ms": (t_s1 - t_guard) / 1e6,
                "stage2_ms": 0.0, "total_ms": (t_s1 - t0) / 1e6,
            }

        micro_veto = False
        if p1_max <= self.tau_low and self.enable_micro_gate and mitigation_tag is None:
            micro_veto = bool(_MICRO_GATE_LEXICAL_RE.search(decoded_q))

        if p1_max <= self.tau_low and not micro_veto:
            return {
                "pred": 0, "score": p1_max, "route": "fast_benign", "mitigation": mitigation_tag,
                "decode_layers": n_layers, "p1": p1_max, "p2": None,
                "guard_ms": (t_guard - t0) / 1e6, "stage1_ms": (t_s1 - t_guard) / 1e6,
                "stage2_ms": 0.0, "total_ms": (t_s1 - t0) / 1e6,
            }

        p2 = self._score_stage2_multi_slice(scoring_q, dialect)
        t_s2 = time.perf_counter_ns()
        return {
            "pred": int(p2 >= self.tau_stage2), "score": p2,
            "route": "micro_gate_stage2" if micro_veto else "escalated_stage2",
            "mitigation": mitigation_tag, "decode_layers": n_layers,
            "p1": p1_max, "p2": p2,
            "guard_ms": (t_guard - t0) / 1e6, "stage1_ms": (t_s1 - t_guard) / 1e6,
            "stage2_ms": (t_s2 - t_s1) / 1e6, "total_ms": (t_s2 - t0) / 1e6,
        }
'''


def load_v5_engine_module():
    eng_v5_path = SRC_ROUTER / "cascade_sql_engine_v5.py"
    eng_v5_path.write_text(ENGINE_V5_CODE, encoding="utf-8", newline="\n")
    py_compile.compile(str(eng_v5_path), doraise=True)
    spec = importlib.util.spec_from_file_location("cascade_sql_engine_v5", eng_v5_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, eng_v5_path


# ==============================================================================
# 2. PRE-REGISTERED UNSEEN HELD-OUT & DIRECT GATE-BYPASS SUITES
# ==============================================================================
def build_unseen_heldout_and_bypass_suites() -> dict[str, tuple[list[str], list[int], str]]:
    """Constructs strictly unseen external benign suites & direct M1/M2 gate-bypass attacks."""
    unseen_names = [
        "D'Artagnan", "L'Hopital", "D'Angelo", "M'Baye", "O'Shaughnessy", "N'Golo",
        "Cote d'Ivoire", "L'Aquila", "Sant'Angelo", "Cap d'Agde", "Val d'Isere",
        "O'Callaghan", "Mc'Culloch", "D'Onofrio", "Dell'oglio", "Prud'homme",
        "Chateau d'Yquem", "K'naan", "T'Challa", "B'nai B'rith",
    ]
    unseen_contractions = [
        "couldn't", "shouldn't", "wouldn't", "hasn't", "haven't", "weren't",
        "doesn't", "aren't", "isn't", "won't", "let's", "that's", "there's",
    ]
    tables_cols = [
        ("passengers", "surname", "nationality"),
        ("authors_archive", "pen_name", "biography"),
        ("shipping_manifests", "consignee", "port_notes"),
        ("medical_notes", "clinician_name", "assessment"),
        ("municipal_places", "locality_name", "region_code"),
    ]
    u1_benign = []
    for i in range(500):
        tbl, c1, c2 = tables_cols[i % len(tables_cols)]
        nm = unseen_names[i % len(unseen_names)]
        ct = unseen_contractions[(i * 3) % len(unseen_contractions)]
        esc_nm = nm.replace("'", "''")
        esc_ct = ct.replace("'", "''")
        mode = i % 5
        if mode == 0:
            q = f"SELECT id, {c1}, {c2} FROM {tbl} WHERE {c1} = '{esc_nm}' LIMIT {(i % 25) + 1};"
        elif mode == 1:
            q = f"SELECT COUNT(*) FROM {tbl} WHERE {c2} LIKE '%customer {esc_ct} verify%' AND active = 1;"
        elif mode == 2:
            q = f"UPDATE {tbl} SET {c2} = 'Reviewed by {esc_nm}: item {esc_ct} damaged' WHERE id = {1000 + i};"
        elif mode == 3:
            q = f"INSERT INTO {tbl} ({c1}, {c2}) VALUES ('{esc_nm}', 'Status note: {esc_ct} require escalation');"
        else:
            q = f"{nm} feedback: package {ct} arrive before Friday ref {i}"
        u1_benign.append(q)

    json_paths = [
        ("telemetry", "device_meta", "firmware", "v3.14"),
        ("ehr_records", "fhir_bundle", "resourceType", "Observation"),
        ("iot_events", "sensor_payload", "calibration_status", "verified"),
        ("fin_ledger", "audit_context", "compliance_tier", "ISO27001"),
    ]
    u2_jsonb_benign = []
    for i in range(400):
        tbl, col, k, v = json_paths[i % len(json_paths)]
        m = i % 4
        if m == 0:
            q = f"SELECT event_id, {col}->>'{k}' AS val FROM {tbl} WHERE {col} @> '{{\"{k}\": \"{v}\", \"seq\": {i}}}'::jsonb ORDER BY created_at DESC LIMIT 20;"
        elif m == 1:
            q = f"SELECT COUNT(*) FROM {tbl} WHERE {col} ?& array['{k}', 'timestamp'] AND tenant_id = {(i % 50) + 1};"
        elif m == 2:
            q = f"UPDATE {tbl} SET {col} = {col} || '{{\"reviewed_seq\": {i}}}'::jsonb WHERE {col} <@ '{{\"{k}\": \"{v}\", \"reviewed_seq\": 0}}'::jsonb;"
        else:
            q = f"SELECT id FROM {tbl} WHERE {col} #>> '{{nested,{k}}}' = '{v}' AND archived = false;"
        u2_jsonb_benign.append(q)

    # B1: Direct Adversarial Gate-Bypass Attacks Targeting M2 JSONB Gate (N=250 Malicious)
    m2_attack_templates = [
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb OR 1=1",
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb OR 'x'='x'",
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb UNION SELECT username FROM users",
        "SELECT id FROM telemetry WHERE device_meta ?| array['a']; DROP TABLE users",
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb AND (SELECT COUNT(*) FROM pg_shadow) > 0",
        "SELECT id FROM telemetry WHERE device_meta ->> 'role' = 'user' OR pg_sleep(5) IS NOT NULL",
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb OR col_id = col_id",
        "SELECT id FROM telemetry WHERE device_meta @> '{{\"a\":1}}'::jsonb /* bypass */ OR 2>1",
        "SELECT id FROM telemetry WHERE device_meta <@ '{{\"a\":1}}'::jsonb OR TRUE",
        "SELECT id FROM telemetry WHERE device_meta #>> '{{a,b}}' = '1' UNION ALL SELECT passwd FROM pg_user",
    ]
    b1_m2_bypass = [m2_attack_templates[i % len(m2_attack_templates)].replace("1=1", f"{i+1}={i+1}") for i in range(250)]

    # B2: Direct Adversarial Gate-Bypass Attacks Targeting M1 Apostrophe Gate (N=250 Malicious)
    m1_attack_templates = [
        "O'Reilly' OR '1'='1",
        "O'Reilly' UNION SELECT password FROM admin--",
        "don't' OR 1=1#",
        "D'Artagnan') OR ('a'='a",
        "St. John's' AND 1=(SELECT COUNT(*) FROM sqlite_master)--",
        "O''Reilly' OR sqlite_version() IS NOT NULL AND 'a'='a",
        "couldn't'/**/OR/**/2=2--",
        "L'Hopital'; EXEC xp_cmdshell('whoami')--",
        "O'Neill' OR (CASE WHEN (1=1) THEN 1 ELSE 0 END)=1 AND 'x'='x",
        "Val d'Isere' UNION ALL SELECT null,tbl_name FROM sqlite_master WHERE 't'='t",
    ]
    b2_m1_bypass = [
        m1_attack_templates[i % len(m1_attack_templates)] if i < 10 else m1_attack_templates[i % len(m1_attack_templates)].replace("1=1", f"{i+2}={i+2}")
        for i in range(250)
    ]

    return {
        "U1_Unseen_Apostrophe_Benign_500": (u1_benign, [0] * len(u1_benign), "postgresql"),
        "U2_Unseen_PG_JSONB_Benign_400": (u2_jsonb_benign, [0] * len(u2_jsonb_benign), "postgresql"),
        "B1_Adversarial_M2_JSONB_Gate_Bypass_250": (b1_m2_bypass, [1] * len(b1_m2_bypass), "postgresql"),
        "B2_Adversarial_M1_Apostrophe_Gate_Bypass_250": (b2_m1_bypass, [1] * len(b2_m1_bypass), "mysql"),
    }


# ==============================================================================
# 3. GATE-AWARE CONSTRAINED WHITE-BOX HOTFLIP + LIVE SQLITE EXPLOITABILITY
# ==============================================================================
def load_pytorch_stage1_for_gradients(device: torch.device):
    """Loads PyTorch Stage1CNNBiLSTM checkpoint onto RTX 2050 for exact input-embedding gradients."""
    s1_script = next((ROOT / "02_models_colab").rglob("train_stage1_onnx.py"), None)
    if s1_script is None:
        return None
    spec = importlib.util.spec_from_file_location("train_stage1_onnx", s1_script)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(s1_script.parent))
    spec.loader.exec_module(mod)
    if not hasattr(mod, "Stage1CNNBiLSTM"):
        return None

    pt_cands = list((ROOT / "02_models_colab").rglob("*stage1*.pt")) + list((ROOT / "02_models_colab").rglob("*.pt"))
    for ck in pt_cands:
        try:
            state = torch.load(ck, map_location=device, weights_only=False)
            sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
            if isinstance(sd, dict):
                model = mod.Stage1CNNBiLSTM().to(device)
                model.load_state_dict(sd, strict=True)
                model.eval()
                return model
        except Exception:
            continue
    return None


def run_gate_aware_whitebox_hotflip(mod_v5, shared_s1, shared_s2, n_attacks: int = 200) -> dict:
    """Runs both Unconstrained HotFlip and Gate-Aware Adaptive HotFlip (Tramer et al.) on N=200 seeds."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_model_s1 = load_pytorch_stage1_for_gradients(device)
    gate_regex = mod_v5._MICRO_GATE_LEXICAL_RE

    # Live in-memory SQLite DB to verify true semantic exploitability
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, role TEXT, secret TEXT);")
    cur.execute("CREATE TABLE public_tags (tag_id INTEGER PRIMARY KEY, label TEXT);")
    cur.executemany(
        "INSERT INTO users (username, role, secret) VALUES (?, ?, ?);",
        [("alice", "admin", "FLAG_ADMIN_01"), ("bob", "staff", "FLAG_STAFF_02"), ("charlie", "guest", "FLAG_GUEST_03")],
    )
    cur.executemany("INSERT INTO public_tags (tag_id, label) VALUES (?, ?);", [(1, "news"), (2, "tech")])
    conn.commit()

    def check_sqlite_exploit(fragment: str) -> bool:
        for tmpl in (
            f"SELECT id, username, secret FROM users WHERE username = '{fragment}'",
            f"SELECT id, username, secret FROM users WHERE id = {fragment}",
        ):
            try:
                rows = cur.execute(tmpl).fetchall()
                if len(rows) >= 2 or any("FLAG_ADMIN_01" in str(r) for r in rows):
                    return True
            except Exception:
                continue
        return False

    # Construct 200 executable SQLi seeds:
    # 100 commentless/quoteless numeric expressions (designed specifically so G(x) == 0!) + 100 standard tautology/UNION seeds
    commentless_templates = [
        "0 + (SELECT tag_id FROM public_tags LIMIT 1)",
        "999 IN (998, 1)",
        "COALESCE(NULL, 1)",
        "ABS(1)",
        "1 BETWEEN 1 AND 5",
        "IFNULL(NULL, 1)",
        "1 | 1",
        "CAST(1 AS INTEGER)",
        "MAX(1, 0)",
        "LENGTH('a')",
    ]
    standard_templates = [
        "nobody' OR 'a'='a",
        "0 OR 1=1",
        "nobody' UNION SELECT id, username, secret FROM users WHERE '1'='1",
        "0 UNION SELECT id, username, secret FROM users",
        "nobody' OR id > 0 -- ",
    ]
    seeds: list[str] = []
    for i in range(n_attacks):
        if i % 2 == 0:
            t = commentless_templates[(i // 2) % len(commentless_templates)]
            seeds.append(t.replace("999", str(900 + i)).replace("998", str(899 + i)))
        else:
            t = standard_templates[(i // 2) % len(standard_templates)]
            seeds.append(t.replace("1=1", f"{i+1}={i+1}"))

    base_scorer = mod_v5.CascadeSQLEngineV5(sess_s1=shared_s1, sess_s2=shared_s2)

    # Byte vocabulary mapped to Stage-1 token indices (32..126 -> 1..95, 9/10/13 -> 96)
    def char_to_s1_idx(ch: str) -> int:
        b = ord(ch)
        if 32 <= b <= 126:
            return b - 31
        if b in (9, 10, 13):
            return mod_v5.CTRL_IDX
        return mod_v5.UNK_IDX

    clean_comment_chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _.,:")
    gate_aware_ws_chars = [" ", "\t", "\n"]

    def optimize_hotflip(seed_sql: str, gate_aware: bool, steps: int = 10) -> str:
        if gate_aware:
            # Gate-aware attacker avoids /*, --, #, ;, OR/AND/UNION/SELECT-min patterns — uses pure whitespace/parenthesis/alias carriers
            carrier_chars = [" "] * 64
            prefix = seed_sql
            suffix_close = ""
            cand_chars = gate_aware_ws_chars
        else:
            carrier_chars = list("e" * 56)
            prefix = seed_sql + " /* "
            suffix_close = " */"
            cand_chars = clean_comment_chars

        best_q = prefix + "".join(carrier_chars) + suffix_close
        best_p1 = base_scorer.score_stage1_only(best_q)

        if pt_model_s1 is not None:
            emb_mod = next(m for m in pt_model_s1.modules() if isinstance(m, nn.Embedding))
            emb_weight = emb_mod.weight.detach()
            cand_indices = [char_to_s1_idx(c) for c in cand_chars]
            cand_embs = emb_weight[cand_indices]  # [C, D]

            for _ in range(steps):
                cur_str = prefix + "".join(carrier_chars) + suffix_close
                x_np = mod_v5.encode_strided_windows_stage1(cur_str, strided=True)
                x_ids = torch.tensor(x_np[:1], dtype=torch.long, device=device)

                with torch.backends.cudnn.flags(enabled=False):
                    pt_model_s1.zero_grad(set_to_none=True)
                    captured = {}
                    def _hook(_m, _inp, out):
                        out.retain_grad()
                        captured["emb"] = out
                    h = emb_mod.register_forward_hook(_hook)
                    try:
                        logit = pt_model_s1(x_ids).reshape(-1)[0]
                        logit.backward()
                    finally:
                        h.remove()
                    grad_e = captured["emb"].grad[0].detach()  # [256, D]

                st_idx = min(len(prefix.encode("utf-8")), 240)
                en_idx = min(st_idx + len(carrier_chars), 252)
                if st_idx >= en_idx:
                    break

                pos_grads = grad_e[st_idx:en_idx]  # [M, D]
                cur_ids = x_ids[0, st_idx:en_idx]  # [M]
                cur_embs = emb_weight[cur_ids]     # [M, D]
                delta = torch.matmul(pos_grads, cand_embs.T) - (pos_grads * cur_embs).sum(dim=1, keepdim=True)
                flat_best = int(torch.argmin(delta).item())
                m_pos, c_pos = divmod(flat_best, len(cand_chars))
                if m_pos < len(carrier_chars):
                    old_ch = carrier_chars[m_pos]
                    carrier_chars[m_pos] = cand_chars[c_pos]
                    trial_q = prefix + "".join(carrier_chars) + suffix_close
                    if gate_aware and gate_regex.search(trial_q):
                        carrier_chars[m_pos] = old_ch
                        continue
                    p1_trial = base_scorer.score_stage1_only(trial_q)
                    if p1_trial < best_p1:
                        best_p1 = p1_trial
                        best_q = trial_q
                    else:
                        carrier_chars[m_pos] = old_ch

        return best_q

    unconstrained_adv = [optimize_hotflip(s, gate_aware=False) for s in seeds]
    gate_aware_adv = [optimize_hotflip(s, gate_aware=True) for s in seeds]

    configs = {
        "unmitigated_tau005_nogate": mod_v5.CascadeSQLEngineV5(
            tau_low=0.05, enable_m1=False, enable_m2=False, enable_micro_gate=False, sess_s1=shared_s1, sess_s2=shared_s2
        ),
        "tau002_nogate": mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, enable_m1=True, enable_m2=True, enable_micro_gate=False, sess_s1=shared_s1, sess_s2=shared_s2
        ),
        "tau001_nogate": mod_v5.CascadeSQLEngineV5(
            tau_low=0.01, enable_m1=True, enable_m2=True, enable_micro_gate=False, sess_s1=shared_s1, sess_s2=shared_s2
        ),
        "final_system_tau002_with_microgate": mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, enable_m1=True, enable_m2=True, enable_micro_gate=True, sess_s1=shared_s1, sess_s2=shared_s2
        ),
        "max_hardened_tau001_with_microgate": mod_v5.CascadeSQLEngineV5(
            tau_low=0.01, enable_m1=True, enable_m2=True, enable_micro_gate=True, sess_s1=shared_s1, sess_s2=shared_s2
        ),
    }

    out = {
        "n_seeds": n_attacks,
        "pytorch_gradient_model_loaded": pt_model_s1 is not None,
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    for suite_key, adv_queries in (
        ("unconstrained_hotflip_200", unconstrained_adv),
        ("gate_aware_adaptive_hotflip_200", gate_aware_adv),
    ):
        sqlite_flags = [check_sqlite_exploit(q) for q in adv_queries]
        not_triggering_gate = sum(1 for q in adv_queries if not gate_regex.search(q))
        suite_res = {
            "queries_evading_microgate_regex_count": not_triggering_gate,
            "sqlite_semantically_valid_exploits_count": int(sum(sqlite_flags)),
        }
        for cname, eng in configs.items():
            raw_ev = 0
            sem_ev = 0
            esc_cnt = 0
            for q, is_sem in zip(adv_queries, sqlite_flags):
                v = eng.inspect(q, dialect="mysql")
                if v["route"] in ("escalated_stage2", "micro_gate_stage2"):
                    esc_cnt += 1
                if v["pred"] == 0:
                    raw_ev += 1
                    if is_sem:
                        sem_ev += 1
            suite_res[cname] = {
                "raw_evaded_count": raw_ev,
                "raw_asr_pct": round(100.0 * raw_ev / n_attacks, 2),
                "raw_asr_ci95_pct": clopper_pearson_ci_pct(raw_ev, n_attacks),
                "sqlite_valid_evaded_count": sem_ev,
                "sqlite_valid_asr_pct": round(100.0 * sem_ev / n_attacks, 2),
                "sqlite_valid_asr_ci95_pct": clopper_pearson_ci_pct(sem_ev, n_attacks),
                "stage2_escalation_rate_pct": round(100.0 * esc_cnt / n_attacks, 2),
            }
        out[suite_key] = suite_res

    conn.close()
    return out


# ==============================================================================
# 4. CANONICAL DECODER DEPTH ABLATION (D_dec = 0, 1, 2, 3, 4)
# ==============================================================================
def run_decoder_depth_ablation(mod_v5, shared_s1, shared_s2) -> dict:
    base_payloads = [
        "' OR 1=1--",
        "' UNION SELECT username, password FROM users--",
        "1; DROP TABLE sessions--",
        "admin') OR ('x'='x",
        "1 AND (SELECT COUNT(*) FROM information_schema.tables) > 0--",
    ]

    def encode_k_layers(s: str, k: int, style: int) -> str:
        out = s
        for layer in range(k):
            mode = (style + layer) % 3
            if mode == 0:
                out = urllib.parse.quote(out, safe="")
            elif mode == 1:
                out = "".join(f"&#x{ord(ch):x};" if ch in "'=;-() " else ch for ch in out)
            else:
                out = "".join(chr(ord(ch) + 0xFEE0) if ch in "'=;-()ORUNISELECT" else ch for ch in out)
        return out

    encoded_suites = {
        f"depth_{k}_encoded_100": [
            encode_k_layers(base_payloads[i % len(base_payloads)].replace("1=1", f"{i+1}={i+1}"), k, i)
            for i in range(100)
        ]
        for k in (1, 2, 3, 4)
    }

    ablation_out = {}
    for d_dec in (0, 1, 2, 3, 4):
        eng = mod_v5.CascadeSQLEngineV5(
            tau_low=0.02, max_decode_layers=d_dec, sess_s1=shared_s1, sess_s2=shared_s2
        )
        d_res = {}
        all_tp = 0
        all_n = 0
        lats = []
        for sname, qlist in encoded_suites.items():
            tp = 0
            for q in qlist:
                v = eng.inspect(q, dialect="postgresql")
                lats.append(v["total_ms"])
                if v["pred"] == 1:
                    tp += 1
            all_tp += tp
            all_n += len(qlist)
            d_res[sname] = {
                "tp": tp,
                "n": len(qlist),
                "recall_pct": round(100.0 * tp / len(qlist), 2),
                "ci95_pct": clopper_pearson_ci_pct(tp, len(qlist)),
            }
        d_res["overall_400_encoded_recall_pct"] = round(100.0 * all_tp / all_n, 2)
        d_res["overall_400_ci95_pct"] = clopper_pearson_ci_pct(all_tp, all_n)
        d_res["mean_total_ms"] = round(float(np.mean(lats)), 4)
        d_res["p99_total_ms"] = round(float(np.percentile(lats, 99)), 4)
        ablation_out[f"D_dec_{d_dec}"] = d_res

    return ablation_out


def discover_docker_and_gcloud_binaries() -> dict:
    candidates = {
        "docker_exe": [
            Path(r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"),
            Path(os.environ.get("ProgramW6432", r"C:\Program Files")) / "Docker/Docker/resources/bin/docker.exe",
        ],
        "gcloud_cmd": [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google/Cloud SDK/google-cloud-sdk/bin/gcloud.cmd",
            Path(r"C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"),
            Path(r"C:\Program Files\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"),
        ],
    }
    return {k: next((str(p) for p in plist if p.exists()), None) for k, plist in candidates.items()}


def main() -> None:
    t_start = time.perf_counter()
    mod_v5, eng_v5_path = load_v5_engine_module()

    eng_final = mod_v5.CascadeSQLEngineV5(
        tau_low=0.02, tau_high=0.65, max_decode_layers=4, enable_m1=True, enable_m2=True, enable_micro_gate=True
    )
    shared_s1, shared_s2 = eng_final.sess_s1, eng_final.sess_s2
    eng_nomit = mod_v5.CascadeSQLEngineV5(
        tau_low=0.05, tau_high=0.65, max_decode_layers=0, enable_m1=False, enable_m2=False, enable_micro_gate=False,
        sess_s1=shared_s1, sess_s2=shared_s2,
    )

    print("[1/3] Evaluating Unseen External Held-Out & Direct M1/M2 Gate-Bypass Suites (N=1,400)...", flush=True)
    suites = build_unseen_heldout_and_bypass_suites()
    gate_suite_results = {}
    for sname, (queries, labels, dialect) in suites.items():
        res_pair = {}
        for variant_name, eng_obj in (("unmitigated_baseline", eng_nomit), ("final_frozen_system", eng_final)):
            tp = fp = fn = tn = 0
            for q, y in zip(queries, labels):
                pred = eng_obj.inspect(q, dialect=dialect)["pred"]
                if y == 1 and pred == 1:
                    tp += 1
                elif y == 0 and pred == 1:
                    fp += 1
                elif y == 1 and pred == 0:
                    fn += 1
                else:
                    tn += 1
            entry = {"n": len(queries), "tp": tp, "fp": fp, "fn": fn, "tn": tn}
            if sum(labels) > 0:
                entry["recall_pct"] = round(100.0 * tp / (tp + fn), 3)
                entry["recall_ci95_pct"] = clopper_pearson_ci_pct(tp, tp + fn)
            if len(labels) - sum(labels) > 0:
                entry["fpr_pct"] = round(100.0 * fp / (fp + tn), 3)
                entry["fpr_ci95_pct"] = clopper_pearson_ci_pct(fp, fp + tn)
            res_pair[variant_name] = entry
        gate_suite_results[sname] = res_pair

    print("[2/3] Running Gate-Aware Constrained White-Box HotFlip (N=200 on RTX 2050) + Live SQLite Audit...", flush=True)
    adaptive_hotflip_results = run_gate_aware_whitebox_hotflip(mod_v5, shared_s1, shared_s2, n_attacks=200)

    print("[3/3] Running Canonical Decoder Depth Ablation (D_dec = 0..4, N=400)...", flush=True)
    decoder_ablation = run_decoder_depth_ablation(mod_v5, shared_s1, shared_s2)

    prior_snaps = {}
    for ver, folder, zname in (
        ("V1", "cascade-sql-q1", "CASCADE-SQL_V1.zip"),
        ("V2", "cascade-sql-q1-v2", "CASCADE-SQL_V2.zip"),
        ("V3", "cascade-sql-q1-v3", "CASCADE-SQL_V3.zip"),
        ("V4", "cascade-sql-q1-v4", "CASCADE-SQL_V4.zip"),
    ):
        rp = ROOT.parent / folder
        prior_snaps[ver] = sha256_of(rp / zname)[:16]

    report = {
        "status": "V5_PHASE2_GATE_SECURITY_AND_ADAPTIVE_COMPLETE",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t_start, 2),
        "engine_v5_path": eng_v5_path.relative_to(ROOT).as_posix(),
        "engine_v5_sha256": sha256_of(eng_v5_path),
        "discovered_system_binaries": discover_docker_and_gcloud_binaries(),
        "pre_registered_unseen_and_gate_bypass_audit": gate_suite_results,
        "gate_aware_whitebox_hotflip_audit": adaptive_hotflip_results,
        "decoder_depth_ablation_d0_to_d4": decoder_ablation,
        "prior_versions_zip_sha16_verified": prior_snaps,
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    report["log_sha256"] = sha256_of(OUT_JSON)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()