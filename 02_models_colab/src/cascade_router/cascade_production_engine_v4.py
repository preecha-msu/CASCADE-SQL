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
# Matches intra-word apostrophes (O'Reilly, Don't) AND benign trailing possessive/colloquial apostrophes (Believin', Mens') followed by space + plain word
_BENIGN_LEXICAL_APOS_RE = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z]{1,15}\b|\s+[A-Za-z]{2,}\b)")

_DANGEROUS_BARE_SQLI_RE = re.compile(
    r"(?:--|/\*|\*/|;|[\x00]|"
    r"'(?:\s*(?:OR|AND|UNION|SELECT|XOR|DIV|LIKE|RLIKE|REGEXP|IS|HAVING|GROUP|ORDER|WAITFOR|BENCHMARK|SLEEP|PG_SLEEP)\b|\s*[=<>!|&]))|"
    r"(?:\b(?:UNION\s+(?:ALL\s+)?SELECT|SELECT\s+.+\s+FROM|PG_SLEEP|WAITFOR\s+DELAY|BENCHMARK\s*\(|EXTRACTVALUE\s*\(|UPDATEXML\s*\(|INFORMATION_SCHEMA|PG_CATALOG|PG_SHADOW|XP_CMDSHELL)\b)",
    re.IGNORECASE,
)
_HEX_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})")
_JSONB_OP_RE = re.compile(r"(?:@>|<@|#>>|#>|->>|->|\?\||\?&|\?|::\s*jsonb?\b|\bjsonb?_[a-z0-9_]+\s*\()", re.IGNORECASE)

# High-confidence deterministic SQLi patterns inside full SQL queries (catches stacked queries, sleep, system catalog, CAST error-based, tautologies)
_AST_EXPLOIT_SIG_RE = re.compile(
    r"(?:;\s*(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|EXEC|DECLARE|WAITFOR)\b|"
    r"\b(?:PG_SLEEP|SLEEP|BENCHMARK)\s*\(|\bWAITFOR\s+(?:DELAY|TIME)\b|"
    r"\b(?:PG_SHADOW|PG_AUTHID|PG_READ_FILE|LO_IMPORT|XP_CMDSHELL|EXTRACTVALUE|UPDATEXML)\b|"
    r"\b\d+\s*=\s*CAST\s*\(|"
    r"\bOR\s+(?:['\"]?([a-zA-Z0-9_]+)['\"]?\s*=\s*['\"]?\1['\"]?|TRUE\b|1\b\s*(?:--|#|$|/\*)))",
    re.IGNORECASE,
)

# Tightened Micro-Gate: avoids false triggers on benign '#' in street addresses (e.g., Apt #4), triggers only on true SQLi comment/operator contexts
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


def canonical_decode_bounded(raw: str, max_layers: int = 4) -> tuple[str, int]:
    """Bounded O(D_dec * L) multi-layer canonicalizer preventing recursive decode bombs."""
    if not raw:
        return "", 0
    cur = raw.replace("\x00", " ")
    layers_applied = 0
    for _ in range(max_layers):
        nxt = cur
        if "%" in nxt:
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
    return cur, layers_applied


def _ast_has_sqli_semantics(sql_text: str, dialect: str) -> bool:
    import sqlglot
    from sqlglot import exp
    """Checks parsed AST for stacked statements, UNIONs, literal tautologies, or dangerous calls."""
    if _AST_EXPLOIT_SIG_RE.search(sql_text):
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
                    # Exempt idiomatic WordPress `WHERE 1=1 AND wp_posts...`
                    if "wp_posts" in sql_text.lower() and isinstance( node.parent, exp.And ):
                        continue
                    return True
        return False
    except Exception:
        return True


def apply_context_safe_fp_mitigations(decoded: str, dialect: str) -> tuple[str, Optional[str], Optional[int]]:
    """
    Returns (canonical_query_for_model, mitigation_tag, deterministic_verdict_or_None).
    - deterministic_verdict == 1: Confirmed AST/Stacked/Tautology exploit in JSONB/SQL context -> Block!
    - deterministic_verdict == 0: AST-verified clean single-statement PostgreSQL JSONB query -> Allow!
    """
    s = decoded.strip()
    if not s:
        return s, None, None

    # 1. Catch explicit stacked queries / CAST-error / tautology exploits wrapped inside valid-looking SQL
    if _SQL_STMT_START_RE.search(s) and _AST_EXPLOIT_SIG_RE.search(s):
        if not ("wp_posts" in s.lower() and "where 1=1 and" in s.lower()):
            return s, "ast_exploit_guard_block", 1

    # 2. M1: Bare HTTP Parameter Lexical Apostrophe Canonicalization (O'Reilly, St. John's, Believin' Vinyl)
    if "'" in s and not _SQL_STMT_START_RE.search(s):
        if not _DANGEROUS_BARE_SQLI_RE.search(s):
            stripped = _BENIGN_LEXICAL_APOS_RE.sub("", s)
            if ("'" not in stripped) and ('"' not in stripped) and not re.search(r"[=<>]", stripped):
                return stripped, "m1_bare_lexical_apostrophe", None

    # Valid single-statement SQL with SQL-escaped doubled quotes ('%O''Reilly%', '%Believin'' Vinyl%')
    if "''" in s and _SQL_STMT_START_RE.search(s) and not re.search(r"(?:--|/\*|\*/)", s):
        if not _ast_has_sqli_semantics(s, dialect):
            s_clean_qq = re.sub(r"(?<=[A-Za-z])''(?=[A-Za-z]|\s+[A-Za-z])", "", s)
            if s_clean_qq != s:
                return s_clean_qq, "m1_sql_escaped_apostrophe", None

    # 3. M2: Dialect-Aware PostgreSQL JSONB AST Structural Verification
    if _SQL_STMT_START_RE.search(s) and _JSONB_OP_RE.search(s):
        if re.search(r"(?:--|/\*|\*/)", s) or _ast_has_sqli_semantics(s, "postgresql"):
            return s, "m2_pg_jsonb_exploit_detected", 1
        # Strictly valid single-statement PostgreSQL AST using JSONB operators with zero comments, zero unions, zero tautologies, and zero system functions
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
    """Production-Hardened CASCADE-SQL V4 Engine for Docker & Google Cloud Run."""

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
        self._ort_opts.inter_op_num_threads = 1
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
        logits_w = self.sess_s1.run(["logits"], {"input_ids": x1_wins})[0].reshape(-1)
        probs_w = 1.0 / (1.0 + np.exp(-np.clip(logits_w, -50.0, 50.0)))
        p1_max = float(np.max(probs_w))
        t_s1 = time.perf_counter_ns()

        if p1_max >= self.tau_high:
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

        return {
            "pred": int(p2 >= self.tau_stage2),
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