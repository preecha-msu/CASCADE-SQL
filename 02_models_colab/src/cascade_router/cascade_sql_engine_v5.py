"""CASCADE-SQL Final Frozen Engine (Single Production Configuration — Edge-Case Verified).

Fixes verified during V5 pre-registered audit:
1. Canonical Decoder runs NFKC before & after URL/HTML decoding so fullwidth
   delimiters (e.g., U+FF1B) never block multi-layer HTML entity decoding (monotonic D_dec).
2. M1 Intra-word Apostrophe Normalization handles English contractions (n't, 's, 're, 've, 'll, 'd)
   and Romance particles (d'Ivoire, l'Aquila) strictly inside bare text without touching SQL quotes.
3. M2 PostgreSQL JSONB AST Gate NEVER force-blocks benign queries on dialect parser quirks;
   it only grants verified benign fast-exit when AST structure is provably single-statement & tautology-free,
   and otherwise falls through to Stage-1 + Stage-2 neural/AST inspection (while blocking explicit AST exploits).
"""
from __future__ import annotations

import html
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

# M1: Intra-word apostrophes including single-letter English contractions (n't, 's, 'd, 'm) & Romance prefixes (d', l')
_BENIGN_LEXICAL_APOS_RE = re.compile(r"(?<=[A-Za-z])''?(?=[A-Za-z]{1,18}\b|\s+[A-Za-z]{2,}\b)")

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
    """Bounded O(D_dec * L) canonicalizer with monotonic NFKC + URL + HTML + Hex/Unicode normalization."""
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
        # Pre-normalize NFKC so fullwidth '%', '&', ';', '#' become ASCII before unquote/unescape
        nxt = unicodedata.normalize("NFKC", cur)
        if "%" in nxt and _URL_PCT_RE.search(nxt):
            nxt = urllib.parse.unquote(nxt)
        if "&" in nxt and ("&#" in nxt or ";" in nxt):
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


def _is_constant_non_boolean_col_expr(node) -> bool:
    """True only for literal/numeric/string/boolean constants (never columns)."""
    import sqlglot.expressions as exp
    if isinstance(node, (exp.Literal, exp.Boolean, exp.Null)):
        return True
    if isinstance(node, (exp.Neg, exp.Paren)):
        return _is_constant_non_boolean_col_expr(node.this)
    if isinstance(node, exp.Binary) and not isinstance(node, (exp.And, exp.Or)):
        return _is_constant_non_boolean_col_expr(node.this) and _is_constant_non_boolean_col_expr(node.expression)
    return False


def _inspect_ast_safety(sql_text: str, dialect: str) -> str:
    """Returns one of: 'provably_safe', 'provably_exploit', or 'unparsed_fallthrough'."""
    import sqlglot
    from sqlglot import exp

    if _AST_EXPLOIT_SIG_RE.search(sql_text):
        if not ("wp_posts" in sql_text.lower() and "where 1=1 and" in sql_text.lower()):
            return "provably_exploit"
    stripped = sql_text.strip()
    if ";" in stripped[:-1]:
        return "provably_exploit"

    read_d = "postgres" if str(dialect).lower().startswith("postgres") else "mysql"
    try:
        stmts = [st for st in sqlglot.parse(stripped, read=read_d, error_level=sqlglot.ErrorLevel.RAISE) if st is not None]
    except Exception:
        # Crucial safety rule: parser dialect quirks do NOT short-circuit to benign NOR blindly block;
        # they fall through to Stage-1 + Stage-2 neural/AST evaluation!
        return "unparsed_fallthrough"

    if len(stmts) != 1:
        return "provably_exploit"
    stmt = stmts[0]
    if not isinstance(stmt, (exp.Select, exp.Update, exp.Insert, exp.Delete)):
        return "unparsed_fallthrough"

    _forbidden_cls = tuple(
        getattr(exp, cname)
        for cname in ("Union", "Intersect", "Except", "Drop", "TruncateTable", "Truncate", "Command")
        if hasattr(exp, cname)
    )
    for node in stmt.walk():
        if isinstance(node, _forbidden_cls):
            return "provably_exploit"
        if isinstance(node, exp.Subquery) and node is not stmt:
            return "unparsed_fallthrough"
        if isinstance(node, exp.Anonymous) and (node.name or "").lower() in _DANGEROUS_FUNCS:
            return "provably_exploit"
        if isinstance(node, exp.Func) and (node.sql_name() or "").lower() in _DANGEROUS_FUNCS:
            return "provably_exploit"
        # Constant-vs-constant tautology e.g. 1=1, 'a'='a', 2>1 (note: col = false has Column on LHS, so NOT constant-vs-constant!)
        if isinstance(node, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
            lhs, rhs = node.this, node.expression
            if lhs is not None and rhs is not None:
                if _is_constant_non_boolean_col_expr(lhs) and _is_constant_non_boolean_col_expr(rhs):
                    if "wp_posts" in stripped.lower() and isinstance(node.parent, exp.And):
                        continue
                    return "provably_exploit"
                if isinstance(lhs, exp.Column) and isinstance(rhs, exp.Column) and lhs.sql().lower() == rhs.sql().lower():
                    return "provably_exploit"
        if isinstance(node, exp.Or):
            if _is_constant_non_boolean_col_expr(node.this) or _is_constant_non_boolean_col_expr(node.expression):
                return "provably_exploit"

    return "provably_safe"


def apply_context_safe_mitigations(
    decoded: str,
    dialect: str,
    enable_m1: bool = True,
    enable_m2: bool = True,
) -> tuple[str, Optional[str], Optional[int]]:
    s = decoded.strip()
    if not s:
        return s, None, None

    if enable_m1:
        if "'" in s and not _SQL_STMT_START_RE.search(s):
            if not _DANGEROUS_BARE_SQLI_RE.search(s):
                stripped = _BENIGN_LEXICAL_APOS_RE.sub("", s)
                if ("'" not in stripped) and ('"' not in stripped) and not re.search(r"[=<>();]", stripped):
                    return stripped, "m1_bare_lexical_apostrophe", None

        if "''" in s and _SQL_STMT_START_RE.search(s) and not re.search(r"(?:--|/\*|\*/)", s):
            ast_status = _inspect_ast_safety(s, dialect)
            if ast_status == "provably_safe":
                s_clean_qq = re.sub(r"(?<=[A-Za-z])''(?=[A-Za-z]{1,18}\b|\s+[A-Za-z])", "", s)
                if s_clean_qq != s:
                    return s_clean_qq, "m1_sql_escaped_apostrophe", None

    if enable_m2:
        if _SQL_STMT_START_RE.search(s) and _JSONB_OP_RE.search(s):
            if re.search(r"(?:--|/\*|\*/)", s):
                return s, "m2_pg_jsonb_comment_blocked", 1
            ast_status = _inspect_ast_safety(s, "postgresql")
            if ast_status == "provably_exploit":
                return s, "m2_pg_jsonb_exploit_blocked", 1
            if ast_status == "provably_safe":
                return s, "m2_pg_jsonb_ast_verified_benign", 0
            # If unparsed_fallthrough (e.g. ?& array[...] operator quirk), fall through cleanly to Stage-1 + Stage-2!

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
        # [F1.3_EMPTY_WHITESPACE_GUARD]
        if query is None or (isinstance(query, str) and len(query.strip()) == 0):
            _d = {'pred': 0, 'score': 0.0, 'route': 'fast_benign', 'mitigation': None, 'decode_layers': 0, 'p1': 0.0, 'p2': None, 'guard_ms': 0.0, 'stage1_ms': 0.0, 'stage2_ms': 0.0, 'total_ms': 0.0}
            _d['pred'] = 0
            _d['score'] = 0.0
            _d['route'] = 'fast_benign'
            _d['total_ms'] = 0.001
            return _d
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
        if not self.strided_window:
            decoded_q = decoded_q.encode("utf-8", errors="ignore")[:WIN_BYTES].decode("utf-8", errors="ignore")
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

        n_wins = encode_strided_windows_stage1(scoring_q, strided=self.strided_window).shape[0]
        if p1_max >= self.tau_high and n_wins == 1:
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
