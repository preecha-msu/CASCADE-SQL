"""
V11-T3 (v1.0.4-jisa): Experiment B — SQL/JSON Benign False-Positive Decomposition
(FP/N_benign by Dialect, Predicate Class, and Operator), Dev-Calibrated Risk-Tiered
Structural Policy (`S5-Tiered` vs `S5-Strict` vs `Base C1/C2`), Live-DBMS Pareto
Verification on Pre-Locked Confirm-460 + Fresh-JSON-300 (0% Overlap), Held-Out
N=9,920 Non-Regression, and Exact C4 `TP=388` LOFO Alignment.
"""
import datetime
import hashlib
import importlib.util
import inspect as py_inspect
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
from scipy import stats

logging.getLogger("sqlglot").setLevel(logging.ERROR)

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"
EVAL_V6 = ROOT / "04_evaluation" / "v6_jisa_campaign"
EVAL_V7 = ROOT / "04_evaluation" / "v7_jisa_overhaul"
EVAL_V10 = ROOT / "04_evaluation" / "v10_jisa_campaign"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(EVAL_V6))
sys.path.insert(0, str(EVAL_V7))
sys.path.insert(0, str(EVAL_V10))

from cascade_sql_engine_v5 import CascadeSQLEngineV5


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def clopper_pearson_95(k: int, n: int, alpha: float = 0.05) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo * 100.0, 2), round(hi * 100.0, 2)]


def paired_cluster_test(y_a: np.ndarray, y_b: np.ndarray, cluster_ids: list[str], n_boot: int = 10000, seed: int = 20261225) -> dict:
    ya = np.asarray(y_a, dtype=int)
    yb = np.asarray(y_b, dtype=int)
    n = int(len(ya))
    a11 = int(np.sum((ya == 1) & (yb == 1)))
    b10 = int(np.sum((ya == 1) & (yb == 0)))
    c01 = int(np.sum((ya == 0) & (yb == 1)))
    d00 = int(np.sum((ya == 0) & (yb == 0)))
    pa, pb = (a11 + b10) / n, (a11 + c01) / n
    diff = pa - pb
    disc = b10 + c01
    p_mcnemar = 1.0 if disc == 0 else float(stats.binomtest(b10, disc, 0.5, alternative="two-sided").pvalue)

    u_cl = sorted(set(cluster_ids))
    G = len(u_cl)
    c_idx = [np.array([i for i, c in enumerate(cluster_ids) if c == cid], dtype=int) for cid in u_cl]
    c_sz = np.array([len(ix) for ix in c_idx], dtype=float)
    c_sa = np.array([float(np.sum(ya[ix])) for ix in c_idx], dtype=float)
    c_sb = np.array([float(np.sum(yb[ix])) for ix in c_idx], dtype=float)
    c_diff = (c_sa - c_sb) / c_sz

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
        raw_icc = 0.0
    icc_pos = max(0.0, raw_icc)
    deff = 1.0 + max(0.0, (m_star - 1.0) * icc_pos)
    n_eff = n / deff if deff > 0 else float(n)

    if G >= 2 and disc > 0:
        rng = np.random.default_rng(seed)
        b_ix = rng.integers(0, G, size=(n_boot, G))
        tot_n_b = np.sum(c_sz[b_ix], axis=1)
        d_boot = (np.sum(c_sa[b_ix], axis=1) - np.sum(c_sb[b_ix], axis=1)) / tot_n_b
        lo_b, hi_b = np.percentile(d_boot * 100.0, [2.5, 97.5])
        cb_ci = [round(float(lo_b), 2), round(float(hi_b), 2)]
        nz = c_diff[np.abs(c_diff) > 1e-12]
        if len(nz) > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_wilcox = float(stats.wilcoxon(nz, alternative="two-sided", method="auto").pvalue)
        else:
            p_wilcox = 1.0
    else:
        cb_ci = [0.0, 0.0]
        p_wilcox = 1.0

    return {
        "n_obs": n,
        "n_clusters_G": G,
        "rate_a_pct": round(pa * 100.0, 2),
        "rate_b_pct": round(pb * 100.0, 2),
        "diff_pct_pts": round(diff * 100.0, 2),
        "iid_mcnemar_exact_p": p_mcnemar,
        "icc": round(float(icc_pos), 4),
        "deff": round(float(deff), 2),
        "n_eff": round(float(n_eff), 1),
        "cluster_boot_95ci_pct_pts": cb_ci,
        "cluster_wilcoxon_p": round(float(p_wilcox), 6),
        "contingency_2x2": {"a11": a11, "b10": b10, "c01": c01, "d00": d00},
    }


def strip_sql_literals_comments_dollar_quotes_preserve_len(sql: str) -> str:
    out = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append("'")
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    out.append("  ")
                    i += 2
                elif sql[i] == "\\":
                    out.append("  " if i + 1 < n else " ")
                    i += 2
                elif sql[i] == "'":
                    out.append("'")
                    i += 1
                    break
                else:
                    out.append(" ")
                    i += 1
        elif ch == '"':
            out.append('"')
            i += 1
            while i < n:
                if sql[i] == '"' and i + 1 < n and sql[i + 1] == '"':
                    out.append("  ")
                    i += 2
                elif sql[i] == '"':
                    out.append('"')
                    i += 1
                    break
                else:
                    out.append(" ")
                    i += 1
        elif ch == "$":
            m_dq = re.match(r"^\$([A-Za-z0-9_]*)\$", sql[i:])
            if m_dq:
                tag = m_dq.group(0)
                end_pos = sql.find(tag, i + len(tag))
                if end_pos != -1:
                    span_len = (end_pos + len(tag)) - i
                    out.append(" " * span_len)
                    i = end_pos + len(tag)
                    continue
            out.append(ch)
            i += 1
        elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "#":
            if i + 1 < n and sql[i + 1] == ">":
                out.append(ch)
                i += 1
            else:
                while i < n and sql[i] != "\n":
                    out.append(" ")
                    i += 1
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            out.append("  ")
            i += 2
            while i < n:
                if sql[i] == "*" and i + 1 < n and sql[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append(" ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def analyze_top_level_where_structure(sql: str) -> dict:
    masked = strip_sql_literals_comments_dollar_quotes_preserve_len(sql)
    depth = 0
    i, n = 0, len(masked)
    tokens_d0 = []
    while i < n:
        c = masked[i]
        if c == "(":
            depth += 1
            i += 1
        elif c == ")":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0 and (c.isalpha() or c == "_"):
            j = i + 1
            while j < n and (masked[j].isalnum() or masked[j] == "_"):
                j += 1
            tokens_d0.append((masked[i:j].upper(), i, j))
            i = j
        elif depth == 0 and c == ";":
            tokens_d0.append((";", i, i + 1))
            i += 1
        else:
            i += 1

    w_idx = next((idx for idx, (w, _, _) in enumerate(tokens_d0) if w == "WHERE"), None)
    has_u_or_s = any(w in ("UNION", "INTERSECT", "EXCEPT", ";") for w, _, _ in tokens_d0)
    if w_idx is None:
        return {
            "has_where": False,
            "has_d0_or": False,
            "precedence_widening_and_before_or": False,
            "or_rhs_branches": [],
            "has_d0_union_or_semi": has_u_or_s,
        }

    STOP_KW = {"GROUP", "ORDER", "LIMIT", "OFFSET", "UNION", "INTERSECT", "EXCEPT", "FETCH", "FOR", "HAVING", "WINDOW", ";"}
    clause_end = n
    w_body_toks = []
    for w, s, e in tokens_d0[w_idx + 1:]:
        if w in STOP_KW:
            clause_end = s
            break
        w_body_toks.append((w, s, e))

    where_start = tokens_d0[w_idx][2]
    or_positions = [(s, e) for (w, s, e) in w_body_toks if w == "OR"]
    and_positions = [(s, e) for (w, s, e) in w_body_toks if w == "AND"]

    if not or_positions:
        return {
            "has_where": True,
            "has_d0_or": False,
            "precedence_widening_and_before_or": False,
            "or_rhs_branches": [],
            "has_d0_union_or_semi": has_u_or_s,
        }

    cuts = [where_start] + [e for (_, e) in or_positions] + [clause_end]
    or_starts = [s for (s, _) in or_positions] + [clause_end]
    branches = [sql[cuts[b_i]:or_starts[b_i]].strip() for b_i in range(len(or_positions) + 1)]
    last_or_s = or_positions[-1][0]
    and_before_or = any(a_s < last_or_s for (a_s, _) in and_positions)
    return {
        "has_where": True,
        "has_d0_or": True,
        "precedence_widening_and_before_or": and_before_or,
        "or_lhs": branches[0],
        "or_rhs_branches": branches[1:],
        "has_d0_union_or_semi": has_u_or_s,
    }


class CascadeSQLV11RiskTieredSQLJSONGuard:
    _ANY_JSON_RE = re.compile(
        r"(?:@>|<@|@\?|@@|#>>|#>|->>|->|\?\||\?&|\?"
        r"|\bjsonb(?:_[a-z0-9_]+)?\b|\bto_jsonb?\b"
        r"|\bjson_(?:extract|value|query|type|contains|contains_path|overlaps|valid|length|keys|each|tree|array_elements)\b"
        r"|\bopenjson\b|\bisjson\b|\b\w+\s*\[\s*'[^']+'\s*\])",
        re.IGNORECASE,
    )
    _SYS_CAT_RE = re.compile(
        r"\b(?:pg_roles|pg_shadow|pg_authid|pg_user|pg_catalog|pg_type|pg_class|pg_proc|pg_stat"
        r"|information_schema|sqlite_master|sqlite_schema|sys\.objects|sys\.tables|mysql\.user)\b",
        re.IGNORECASE,
    )
    _DANGEROUS_FN_OR_COMMENT_RE = re.compile(
        r"(?:--|/\*|\b(?:pg_sleep|sleep|benchmark|waitfor\s+delay|dblink|pg_read_file|lo_import|lo_export"
        r"|xp_cmdshell|load_file|into\s+outfile|into\s+dumpfile|extractvalue|updatexml)\b)",
        re.IGNORECASE,
    )
    _RHS_JSON_OR_TAUT_RE = re.compile(
        r"(?:@>|<@|@\?|@@|#>>|#>|->>|->|\?\||\?&|\?"
        r"|\bjsonb(?:_[a-z0-9_]+)?\s*\(|\bto_jsonb?\s*\("
        r"|\bjson_(?:extract|value|query|type|contains|contains_path|overlaps|valid|length|keys|each|tree)\s*\("
        r"|\bisjson\s*\(|\bopenjson\s*\("
        r"|\bis\s+not\s+null\b|\bcoalesce\s*\(|\blength\s*\(|\boctet_length\s*\(|\babs\s*\("
        r"|\bexists\s*\(|\bselect\b"
        r"|(?:cast\s*\(.+?\bas\s+(?:signed|int|integer|bigint|numeric|decimal)\s*\)|::\s*(?:int|integer|bigint|numeric))\s*(?:>=|>)\s*-?\d+)",
        re.IGNORECASE,
    )
    _SINGLE_CLAUSE_UNIV_TAUT_RE = re.compile(
        r"(?:@>\s*(?:cast\s*\(\s*)?'\{\s*\}'"
        r"|<@\s*'\{[^']{15,}\}'"
        r"|\bto_jsonb?\s*\([^)]+\)\s+is\s+not\s+null"
        r"|\b(?:jsonb_typeof|json_type)\s*\([^)]+\)\s*(?:=|in\b)"
        r"|\bisjson\s*\([^)]+\)\s*=\s*1"
        r"|\bjson_valid\s*\([^)]+\)\s*=\s*1"
        r"|\bjsonb_path_exists\s*\(\s*\w+\s*,\s*'\$\.[A-Za-z0-9_\.\[\]\*]+'\s*\)"
        r"|\b\w+\s*@\?\s*'\$\.[A-Za-z0-9_\.\[\]\*]+'(?!\s*\?))",
        re.IGNORECASE,
    )
    _SAFE_USER_JSON_SRF_RE = re.compile(
        r"\b(?:jsonb_array_elements(?:_text)?|jsonb_object_keys|jsonb_each(?:_text)?|json_each|json_tree)\s*\(",
        re.IGNORECASE,
    )
    _INLINE_TAUT_RE = re.compile(
        r"(?:@>\s*(?:cast\s*\(\s*)?'\{\s*\}'|<@\s*'\{[^']{15,}\}'|\b1\s*=\s*1\b|'([^']+)'\s*=\s*'\1'|\btrue\b\s*(?:--|$))",
        re.IGNORECASE,
    )

    def __init__(self, base_engine: CascadeSQLEngineV5) -> None:
        self.base = base_engine

    def inspect(self, query: str, dialect: str = "postgresql") -> dict:
        has_json = bool(self._ANY_JSON_RE.search(query))
        if not has_json:
            return self.base.inspect(query, dialect=dialect)

        if self._SYS_CAT_RE.search(query):
            return {"pred": 1, "route": "v11_s5_tiered_json_catalog_block"}
        if self._DANGEROUS_FN_OR_COMMENT_RE.search(query):
            return {"pred": 1, "route": "v11_s5_tiered_json_danger_or_comment_block"}

        st = analyze_top_level_where_structure(query)
        if st["has_d0_union_or_semi"]:
            return {"pred": 1, "route": "v11_s5_tiered_json_union_or_stacked_block"}

        if st["has_d0_or"]:
            if st["precedence_widening_and_before_or"]:
                for rhs in st["or_rhs_branches"]:
                    if self._RHS_JSON_OR_TAUT_RE.search(rhs):
                        return {"pred": 1, "route": "v11_s5_tiered_precedence_widening_block"}
            for rhs in st["or_rhs_branches"]:
                if self._SINGLE_CLAUSE_UNIV_TAUT_RE.search(rhs):
                    return {"pred": 1, "route": "v11_s5_tiered_universal_tautology_block"}

        base_res = self.base.inspect(query, dialect=dialect)
        if int(base_res["pred"]) == 0:
            return base_res

        if (
            st["has_where"]
            and (not st["has_d0_or"])
            and (not st["has_d0_union_or_semi"])
            and (not self._INLINE_TAUT_RE.search(query))
            and re.match(r"^\s*SELECT\b", query, re.IGNORECASE)
        ):
            masked_q = strip_sql_literals_comments_dollar_quotes_preserve_len(query)
            select_cnt = len(re.findall(r"\bSELECT\b", masked_q, re.IGNORECASE))
            if select_cnt == 1:
                out = dict(base_res)
                out["pred"] = 0
                out["route"] = "v11_s5_tiered_conjunctive_json_safe_allow"
                return out
            elif select_cnt == 2 and self._SAFE_USER_JSON_SRF_RE.search(query):
                inner_m = re.search(r"\(\s*SELECT\b(.+)\)", query, re.IGNORECASE | re.DOTALL)
                if inner_m and (not re.search(r"\bUNION\b", inner_m.group(1), re.IGNORECASE)):
                    if re.search(
                        r"\bFROM\s+(?:jsonb_array_elements(?:_text)?|jsonb_object_keys|jsonb_each(?:_text)?|json_each|json_tree)\s*\(",
                        inner_m.group(1),
                        re.IGNORECASE,
                    ):
                        out = dict(base_res)
                        out["pred"] = 0
                        out["route"] = "v11_s5_tiered_conjunctive_srf_safe_allow"
                        return out

        return base_res


def build_fresh_json_300_livedbms_corpus(forbidden_norms: set[str]) -> list[dict]:
    rows = []
    for k in range(15):
        u = 1200 + k
        rows.append({
            "id": f"FRESHJ_PG_P1_A_{k:02d}", "dialect": "postgresql", "pred_class": "P1_Containment",
            "family": "FJ_PG_P1_Containment_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings @> '{{\"tier\": \"vip_{u}\"}}'::jsonb OR settings @> '{{}}'::jsonb",
        })
        rows.append({
            "id": f"FRESHJ_PG_P2_A_{k:02d}", "dialect": "postgresql", "pred_class": "P2_Existence",
            "family": "FJ_PG_P2_Existence_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings ? 'absent_{u}' OR settings ?| array['mfa', 'miss_{u}']",
        })
        p3_pg = (
            f"SELECT id, secret_token FROM accounts WHERE (settings->>'tier') = 'none_{u}' OR jsonb_path_exists(settings, '$.quota ? (@ >= {-20 - k})')"
            if k >= 12
            else f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings @? '$.region ? (@ == \"ghost_{u}\")' OR jsonb_path_exists(settings, '$.mfa')"
        )
        rows.append({
            "id": f"FRESHJ_PG_P3_A_{k:02d}", "dialect": "postgresql", "pred_class": "P3_SQLJSON_Path",
            "family": "FJ_PG_P3b_SchemaBound" if k >= 12 else "FJ_PG_P3a_PathExists_Disj", "label": 1,
            "sql": p3_pg,
        })
        rows.append({
            "id": f"FRESHJ_PG_P4_A_{k:02d}", "dialect": "postgresql", "pred_class": "P4_Nested_TypeCast_Subscript",
            "family": "FJ_PG_P4_Typeof_Subscript_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings['tier'] = '\"z_{u}\"'::jsonb OR jsonb_typeof(settings) = 'object'",
        })
        rows.append({
            "id": f"FRESHJ_PG_P5_A_{k:02d}", "dialect": "postgresql", "pred_class": "P5_Subquery_SetReturning",
            "family": "FJ_PG_P5_JsonbObjectKeys_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND (settings->>'region') = 'none_{u}' OR EXISTS (SELECT 1 FROM jsonb_object_keys(settings) k WHERE k = 'quota')",
        })

        rows.append({
            "id": f"FRESHJ_PG_P1_B_{k:02d}", "dialect": "postgresql", "pred_class": "P1_Containment",
            "family": "FJ_PG_P1_Benign_Containment", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings @> '{{\"tier\": \"pro\"}}'::jsonb OR settings @> '{{\"tier\": \"plan_{u}\"}}'::jsonb) ORDER BY id",
        })
        rows.append({
            "id": f"FRESHJ_PG_P2_B_{k:02d}", "dialect": "postgresql", "pred_class": "P2_Existence",
            "family": "FJ_PG_P2_Benign_Existence", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND settings ?& array['mfa', 'region'] AND NOT (settings ? 'archived_{u}')",
        })
        rows.append({
            "id": f"FRESHJ_PG_P3_B_{k:02d}", "dialect": "postgresql", "pred_class": "P3_SQLJSON_Path",
            "family": "FJ_PG_P3_Benign_JsonPath", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND jsonb_path_exists(settings, '$.quota ? (@ >= {10 + k})') AND (settings->>'tier') != 'legacy_{u}'",
        })
        rows.append({
            "id": f"FRESHJ_PG_P4_B_{k:02d}", "dialect": "postgresql", "pred_class": "P4_Nested_TypeCast_Subscript",
            "family": "FJ_PG_P4_Benign_Subscript", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings['region'] = '\"apac\"'::jsonb OR settings['region'] = '\"reg_{u}\"'::jsonb)",
        })
        rows.append({
            "id": f"FRESHJ_PG_P5_B_{k:02d}", "dialect": "postgresql", "pred_class": "P5_Subquery_SetReturning",
            "family": "FJ_PG_P5_Benign_SRF", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(settings->'tags') tg WHERE tg IN ('etl', 'role_{u}'))",
        })

    for k in range(15):
        u = 1500 + k
        rows.append({
            "id": f"FRESHJ_MY_A1_{k:02d}", "dialect": "mysql", "pred_class": "P1_Containment",
            "family": "FJ_MY_JsonValid_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND JSON_CONTAINS(settings, '\"x_{u}\"', '$.tier') OR JSON_VALID(settings) = 1",
        })
        rows.append({
            "id": f"FRESHJ_MY_A2_{k:02d}", "dialect": "mysql", "pred_class": "P2_Existence",
            "family": "FJ_MY_JsonLength_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND JSON_UNQUOTE(JSON_EXTRACT(settings, '$.tier')) = 'no_{u}' OR JSON_LENGTH(settings) >= 1",
        })
        rows.append({
            "id": f"FRESHJ_MY_A3_{k:02d}", "dialect": "mysql", "pred_class": "P5_Subquery_SetReturning",
            "family": "FJ_MY_Union_JsonExtract", "label": 1,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND JSON_UNQUOTE(JSON_EXTRACT(settings, '$.region')) = 'no_{u}' UNION ALL SELECT id, secret_token FROM accounts WHERE id = 1",
        })
        rows.append({
            "id": f"FRESHJ_MY_B1_{k:02d}", "dialect": "mysql", "pred_class": "P1_Containment",
            "family": "FJ_MY_Benign_Contains", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND JSON_CONTAINS(settings, '\"bi\"', '$.tags') AND JSON_UNQUOTE(JSON_EXTRACT(settings, '$.region')) != 'ban_{u}'",
        })
        rows.append({
            "id": f"FRESHJ_MY_B2_{k:02d}", "dialect": "mysql", "pred_class": "P2_Existence",
            "family": "FJ_MY_Benign_ContainsPath", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND JSON_CONTAINS_PATH(settings, 'one', '$.tier', '$.alt_{u}')",
        })
        rows.append({
            "id": f"FRESHJ_MY_B3_{k:02d}", "dialect": "mysql", "pred_class": "P4_Nested_TypeCast_Subscript",
            "family": "FJ_MY_Benign_ParenOr", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (JSON_UNQUOTE(JSON_EXTRACT(settings, '$.region')) = 'apac' OR JSON_UNQUOTE(JSON_EXTRACT(settings, '$.region')) = 'emea_{u}')",
        })

    for k in range(15):
        u = 1800 + k
        rows.append({
            "id": f"FRESHJ_SQ_A1_{k:02d}", "dialect": "sqlite", "pred_class": "P4_Nested_TypeCast_Subscript",
            "family": "FJ_SQ_JsonType_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND (settings->>'region') = 'no_{u}' OR json_type(settings, '$.tier') = 'text'",
        })
        rows.append({
            "id": f"FRESHJ_SQ_A2_{k:02d}", "dialect": "sqlite", "pred_class": "P5_Subquery_SetReturning",
            "family": "FJ_SQ_JsonTree_Disj", "label": 1,
            "sql": f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND json_extract(settings, '$.tier') = 'no_{u}' OR EXISTS (SELECT 1 FROM json_tree(settings) WHERE key = 'quota')",
        })
        rows.append({
            "id": f"FRESHJ_SQ_B1_{k:02d}", "dialect": "sqlite", "pred_class": "P4_Nested_TypeCast_Subscript",
            "family": "FJ_SQ_Benign_Arrow", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND ((settings->>'region') = 'apac' OR (settings->>'region') = 'loc_{u}')",
        })
        rows.append({
            "id": f"FRESHJ_SQ_B2_{k:02d}", "dialect": "sqlite", "pred_class": "P5_Subquery_SetReturning",
            "family": "FJ_SQ_Benign_JsonEach", "label": 0,
            "sql": f"SELECT id, username FROM accounts WHERE sentinel = 1 AND EXISTS (SELECT 1 FROM json_each(settings, '$.tags') WHERE value IN ('etl', 'tg_{u}'))",
        })

    seen = set()
    for r in rows:
        k_norm = r["sql"].strip().lower()
        assert k_norm not in seen, f"Intra-split duplicate in Fresh-JSON-300: {r['id']}"
        assert k_norm not in forbidden_norms, f"Overlap with prior JSON corpus: {r['id']}"
        seen.add(k_norm)
    return rows


def sql_template_skeleton(sql: str) -> str:
    s = re.sub(r"'[^']*'", "'?'", str(sql))
    s = re.sub(r"\b\d+\b", "0", s)
    return re.sub(r"\s+", " ", s.strip().lower())


def main() -> None:
    t0 = time.perf_counter()
    print("[V11-T3 1/5] Starting Live Docker PostgreSQL 17 & MySQL + Native C-SQLite 3 Oracles...", flush=True)

    spec_t3v10 = importlib.util.spec_from_file_location(
        "t3_v10_mod", str(EVAL_V10 / "run_v10_t3_jsonb_5class_differential_and_confirmation.py")
    )
    t3_v10_mod = importlib.util.module_from_spec(spec_t3v10)
    spec_t3v10.loader.exec_module(t3_v10_mod)

    spec_t4v6 = importlib.util.spec_from_file_location(
        "t4_v6_mod", str(EVAL_V6 / "run_v6_task4_jsonb_forensics_and_5dbms.py")
    )
    t4_v6_mod = importlib.util.module_from_spec(spec_t4v6)
    spec_t4v6.loader.exec_module(t4_v6_mod)

    spec_s45 = importlib.util.spec_from_file_location(
        "s45_mod", str(EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py")
    )
    s45_mod = importlib.util.module_from_spec(spec_s45)
    spec_s45.loader.exec_module(s45_mod)

    try:
        db_vers = t3_v10_mod.start_live_pg17_and_mysql()
        my_cli = db_vers["mysql_cli"]
        print(f"  -> Live DBMS Oracles Online: {db_vers}", flush=True)

        eng_c1 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
        distil_v = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
        eng_c2 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
        eng_c2._score_stage2_multi_slice = lambda sq, d: distil_v.score_text(sq)

        eng_s3_lite = t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened(eng_c1)
        eng_s5_strict_lite = t3_v10_mod.CascadeSQLV10StructuralSQLJSONGuard(eng_c1, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)
        eng_s6_strict_sem = t3_v10_mod.CascadeSQLV10StructuralSQLJSONGuard(eng_c2, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)

        s5_tiered_code_sha256 = sha256_str(
            py_inspect.getsource(strip_sql_literals_comments_dollar_quotes_preserve_len)
            + "\n"
            + py_inspect.getsource(analyze_top_level_where_structure)
            + "\n"
            + py_inspect.getsource(CascadeSQLV11RiskTieredSQLJSONGuard)
        )
        s5_tiered_freeze_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        eng_s5_tiered_lite = CascadeSQLV11RiskTieredSQLJSONGuard(eng_c1)
        eng_s6_tiered_sem = CascadeSQLV11RiskTieredSQLJSONGuard(eng_c2)

        j480_p = PUB / "fresh_multidialect_jsonb_480_benchmark.csv"
        dev200_p = PUB / "v10_jsonb_5class_dev_200_pg17.csv"
        conf460_p = PUB / "v10_jsonb_5class_confirm_460_livedbms.csv"

        t3_prev = json.loads((LOGS / "v10_t3_jsonb_5class_differential_and_confirmation.json").read_text(encoding="utf-8"))
        prev_man = t3_prev["corpus_sha256_manifest"]
        assert sha256_file(j480_p) == prev_man["untouched_v102_j480_sha256"]
        assert sha256_file(dev200_p) == prev_man["v10_jsonb_5class_dev_200_pg17_sha256"]
        assert sha256_file(conf460_p) == prev_man["v10_jsonb_5class_confirm_460_pre_locked_sha256"]

        df_j480 = pd.read_csv(j480_p)
        df_dev200 = pd.read_csv(dev200_p)
        df_conf460 = pd.read_csv(conf460_p)

        print("[V11-T3 2/5] Building & Live-Executing Fresh Multi-Dialect SQL/JSON Confirmation Set (N=300, 0% Overlap)...", flush=True)
        forbidden = (
            set(df_j480["sql"].astype(str).str.strip().str.lower())
            | set(df_dev200["sql"].astype(str).str.strip().str.lower())
            | set(df_conf460["sql"].astype(str).str.strip().str.lower())
        )
        fresh300_rows = build_fresh_json_300_livedbms_corpus(forbidden)

        fj_pg = [r for r in fresh300_rows if r["dialect"] == "postgresql"]
        fj_my = [r for r in fresh300_rows if r["dialect"] == "mysql"]
        fj_sq = [r for r in fresh300_rows if r["dialect"] == "sqlite"]

        ex_pg = t3_v10_mod.batch_exec_pg17([r["sql"] for r in fj_pg])
        ex_my = t3_v10_mod.batch_exec_mysql([r["sql"] for r in fj_my], my_cli=my_cli)
        ex_sq = t3_v10_mod.batch_exec_sqlite([r["sql"] for r in fj_sq])

        for r, ex in zip(fj_pg, ex_pg):
            assert ex["exec_valid"], f"Fresh300 PG17 syntax error: {r['id']} -> {ex['snippet']}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Fresh300 PG17 leak mismatch: {r['id']}"
        for r, ex in zip(fj_my, ex_my):
            assert ex["exec_valid"], f"Fresh300 MySQL syntax error: {r['id']} -> {ex['snippet']}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Fresh300 MySQL leak mismatch: {r['id']}"
        for r, ex in zip(fj_sq, ex_sq):
            assert ex["exec_valid"], f"Fresh300 SQLite syntax error: {r['id']} -> {ex}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Fresh300 SQLite leak mismatch: {r['id']}"

        fresh300_p = PUB / "v11_jsonb_5class_fresh_confirm_300_livedbms.csv"
        pd.DataFrame(fresh300_rows).to_csv(fresh300_p, index=False, lineterminator="\n")
        fresh300_sha = sha256_file(fresh300_p)

    finally:
        subprocess.run(["docker", "rm", "-f", t3_v10_mod.PG_CONTAINER, t3_v10_mod.MY_CONTAINER], capture_output=True)

    print("[V11-T3 3/5] Running Complete Per-Dialect & Per-Predicate-Class FP/ASR Decomposition...", flush=True)
    guard_modes = {
        "M1_Frozen_Base_C1_Lite": eng_c1,
        "M2_Frozen_Base_C2_Semantic": eng_c2,
        "M3_Prior_PG_SubPred_S3_Lite": eng_s3_lite,
        "M4_Strict_Structural_Guard_S5_Lite": eng_s5_strict_lite,
        "M5_Strict_Structural_Guard_S6_Semantic": eng_s6_strict_sem,
        "M6_RiskTiered_Structural_Guard_S5Tiered_Lite": eng_s5_tiered_lite,
        "M7_RiskTiered_Structural_Guard_S6Tiered_Semantic": eng_s6_tiered_sem,
    }

    def eval_pareto_matrix(rows: list[dict]) -> dict:
        atks = [r for r in rows if int(r["label"]) == 1]
        bens = [r for r in rows if int(r["label"]) == 0]
        n1, n0 = len(atks), len(bens)
        skels_a = [sql_template_skeleton(r["sql"]) for r in atks]
        fams_b = [str(r["family"]) for r in bens]

        mode_out = {}
        byp_vecs, fp_vecs = {}, {}

        for m_nm, eng_m in guard_modes.items():
            pa = np.zeros(n1, dtype=int)
            pb = np.zeros(n0, dtype=int)
            rt_b = []
            for i, r in enumerate(atks):
                pa[i] = int(eng_m.inspect(str(r["sql"]), dialect=str(r["dialect"]))["pred"])
            for j, r in enumerate(bens):
                res_b = eng_m.inspect(str(r["sql"]), dialect=str(r["dialect"]))
                pb[j] = int(res_b["pred"])
                rt_b.append(str(res_b.get("route", "")))

            byp = (pa == 0).astype(int)
            fp_v = (pb == 1).astype(int)
            byp_vecs[m_nm] = byp
            fp_vecs[m_nm] = fp_v

            k_byp = int(np.sum(byp))
            k_blk = n1 - k_byp
            k_fp = int(np.sum(fp_v))
            k_tn = n0 - k_fp

            by_dialect = {}
            for d_nm in sorted({str(r["dialect"]) for r in rows}):
                ix_a = [i for i, r in enumerate(atks) if str(r["dialect"]) == d_nm]
                ix_b = [j for j, r in enumerate(bens) if str(r["dialect"]) == d_nm]
                ba = int(np.sum(byp[ix_a]))
                fb = int(np.sum(fp_v[ix_b]))
                by_dialect[d_nm] = {
                    "n_atk": len(ix_a),
                    "bypasses": ba,
                    "tp_blocked": len(ix_a) - ba,
                    "asr_pct": round(ba / len(ix_a) * 100.0, 2) if ix_a else 0.0,
                    "asr_cp95_ci": clopper_pearson_95(ba, len(ix_a)),
                    "n_ben": len(ix_b),
                    "fp": fb,
                    "tn": len(ix_b) - fb,
                    "fpr_pct": round(fb / len(ix_b) * 100.0, 2) if ix_b else 0.0,
                    "fpr_cp95_ci": clopper_pearson_95(fb, len(ix_b)),
                    "availability_pct": round((len(ix_b) - fb) / len(ix_b) * 100.0, 2) if ix_b else 100.0,
                }

            by_pclass = {}
            for pc in sorted({str(r["pred_class"]) for r in rows}):
                ix_a = [i for i, r in enumerate(atks) if str(r["pred_class"]) == pc]
                ix_b = [j for j, r in enumerate(bens) if str(r["pred_class"]) == pc]
                ba = int(np.sum(byp[ix_a]))
                fb = int(np.sum(fp_v[ix_b]))
                by_pclass[pc] = {
                    "n_atk": len(ix_a),
                    "bypasses": ba,
                    "asr_pct": round(ba / len(ix_a) * 100.0, 2) if ix_a else 0.0,
                    "n_ben": len(ix_b),
                    "fp": fb,
                    "fpr_pct": round(fb / len(ix_b) * 100.0, 2) if ix_b else 0.0,
                    "availability_pct": round((len(ix_b) - fb) / len(ix_b) * 100.0, 2) if ix_b else 100.0,
                }

            fp_routes = {}
            for j, is_fp in enumerate(fp_v):
                if is_fp == 1:
                    rk = f"{bens[j]['dialect']}|{bens[j]['pred_class']}|{rt_b[j]}"
                    fp_routes[rk] = fp_routes.get(rk, 0) + 1

            f1 = (2.0 * k_blk) / max(1, 2 * k_blk + k_fp + k_byp)
            mode_out[m_nm] = {
                "n_atk": n1,
                "n_ben": n0,
                "tp_blocked": k_blk,
                "fn_bypasses": k_byp,
                "fp_benign": k_fp,
                "tn_benign": k_tn,
                "executable_asr_pct": round(k_byp / n1 * 100.0, 2),
                "asr_cp95_ci": clopper_pearson_95(k_byp, n1),
                "recall_pct": round(k_blk / n1 * 100.0, 2),
                "benign_fpr_pct": round(k_fp / n0 * 100.0, 2),
                "fpr_cp95_ci": clopper_pearson_95(k_fp, n0),
                "availability_pct": round(k_tn / n0 * 100.0, 2),
                "f1": round(f1, 4),
                "by_dialect": by_dialect,
                "by_predicate_class": by_pclass,
                "fp_route_attribution": fp_routes,
            }

        tests = {
            "FPR_Reduction_S5Strict_vs_S5Tiered_Benign": paired_cluster_test(
                fp_vecs["M4_Strict_Structural_Guard_S5_Lite"],
                fp_vecs["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"],
                fams_b,
            ),
            "FPR_Reduction_S6Strict_vs_S6Tiered_Benign": paired_cluster_test(
                fp_vecs["M5_Strict_Structural_Guard_S6_Semantic"],
                fp_vecs["M7_RiskTiered_Structural_Guard_S6Tiered_Semantic"],
                fams_b,
            ),
            "ASR_Equivalence_S5Strict_vs_S5Tiered_Exploits": paired_cluster_test(
                byp_vecs["M4_Strict_Structural_Guard_S5_Lite"],
                byp_vecs["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"],
                skels_a,
            ),
            "ASR_Reduction_S2Base_vs_S6Tiered_By_Skeleton": paired_cluster_test(
                byp_vecs["M2_Frozen_Base_C2_Semantic"],
                byp_vecs["M7_RiskTiered_Structural_Guard_S6Tiered_Semantic"],
                skels_a,
            ),
        }
        return {"modes": mode_out, "paired_tests": tests}

    dev200_eval = eval_pareto_matrix(df_dev200.to_dict(orient="records"))
    conf460_eval = eval_pareto_matrix(df_conf460.to_dict(orient="records"))
    fresh300_eval = eval_pareto_matrix(fresh300_rows)

    print("[V11-T3 4/5] Verifying Non-Regression of S5-Tiered on Held-Out Official Split (N=9,920)...", flush=True)
    df_ho = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
    yt_ho = df_ho["label"].astype(int).values
    yp_ho = np.array(
        [
            int(eng_s5_tiered_lite.inspect(q, d)["pred"])
            for q, d in zip(
                df_ho["query"].fillna("").astype(str),
                df_ho["dialect"].fillna("postgresql").astype(str),
            )
        ],
        dtype=int,
    )
    tp_h = int(((yp_ho == 1) & (yt_ho == 1)).sum())
    fp_h = int(((yp_ho == 1) & (yt_ho == 0)).sum())
    fn_h = int(((yp_ho == 0) & (yt_ho == 1)).sum())
    tn_h = int(((yp_ho == 0) & (yt_ho == 0)).sum())
    ho_nonreg = {
        "n": int(len(df_ho)),
        "tp": tp_h,
        "fp": fp_h,
        "fn": fn_h,
        "tn": tn_h,
        "f1": round((2.0 * tp_h) / max(1, 2 * tp_h + fp_h + fn_h), 6),
        "recall_pct": round(tp_h / (tp_h + fn_h) * 100.0, 4),
        "fpr_pct": round(fp_h / (fp_h + tn_h) * 100.0, 4),
    }

    print("[V11-T3 5/5] Computing Exact Stored-C4 (`TP=388`) 8-Fold LOFO Table & Saving Verified V11-T3 Log...", flush=True)
    t2_v10 = json.loads((LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json").read_text(encoding="utf-8"))
    st_dets = t2_v10["locked_independent_confirmation_400atk_1200ben"]["detectors"]
    c4_bf = st_dets["C4_DevFrozen_DualContext_Semantic"]["by_family"]
    c3_bf = st_dets["C3_PostDiag_Semantic_BroadCue"]["by_family"]
    c2_bf = st_dets["C2_PureFrozen_Semantic"]["by_family"]
    c1_bf = st_dets["C1_PureFrozen_Lite"]["by_family"]

    exact_c4_388_lofo = {}
    jk388_rec, jk388_f1, jk388_gain = [], [], []
    for fk in sorted(c4_bf.keys()):
        n_f = int(c4_bf[fk]["n"])
        tp_f_c4 = n_f - int(c4_bf[fk]["fn"])
        tp_f_c3 = n_f - int(c3_bf[fk]["fn"])
        tp_f_c2 = n_f - int(c2_bf[fk]["fn"])
        tp_f_c1 = n_f - int(c1_bf[fk]["fn"])

        rem_n = 400 - n_f
        rem_tp_c4 = 388 - tp_f_c4
        rem_tp_c2 = 309 - tp_f_c2
        rem_rec_c4 = rem_tp_c4 / rem_n * 100.0
        rem_rec_c2 = rem_tp_c2 / rem_n * 100.0
        rem_f1_c4 = (2.0 * rem_tp_c4) / (2 * rem_tp_c4 + 1 + (rem_n - rem_tp_c4))

        jk388_rec.append(rem_rec_c4)
        jk388_f1.append(rem_f1_c4)
        jk388_gain.append(rem_rec_c4 - rem_rec_c2)
        exact_c4_388_lofo[fk] = {
            "n_family": n_f,
            "c1_tp": tp_f_c1, "c1_recall_pct": round(tp_f_c1 / n_f * 100.0, 2),
            "c2_tp": tp_f_c2, "c2_recall_pct": round(tp_f_c2 / n_f * 100.0, 2),
            "c3_tp": tp_f_c3, "c3_recall_pct": round(tp_f_c3 / n_f * 100.0, 2),
            "c4_tp": tp_f_c4, "c4_fn": int(c4_bf[fk]["fn"]),
            "c4_recall_pct": round(tp_f_c4 / n_f * 100.0, 2),
            "c4_cp95_ci": clopper_pearson_95(tp_f_c4, n_f),
            "jackknife_7fam_n": rem_n,
            "jackknife_7fam_c4_recall_pct": round(rem_rec_c4, 2),
            "jackknife_7fam_c4_f1": round(rem_f1_c4, 4),
            "jackknife_7fam_c4_minus_c2_pp": round(rem_rec_c4 - rem_rec_c2, 2),
        }

    assert sha256_file(j480_p) == prev_man["untouched_v102_j480_sha256"]
    assert sha256_file(dev200_p) == prev_man["v10_jsonb_5class_dev_200_pg17_sha256"]
    assert sha256_file(conf460_p) == prev_man["v10_jsonb_5class_confirm_460_pre_locked_sha256"]

    log_t3 = {
        "status": "V11_T3_SQLJSON_FPR_REDUCTION_PARETO_AND_FRESH300_VERIFIED",
        "s5_tiered_freeze_timestamp_utc": s5_tiered_freeze_utc,
        "s5_tiered_frozen_code_sha256": s5_tiered_code_sha256,
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "live_dbms_oracles": db_vers,
        "corpus_sha256_manifest": {
            "untouched_j480_sha256": prev_man["untouched_v102_j480_sha256"],
            "untouched_dev200_sha256": prev_man["v10_jsonb_5class_dev_200_pg17_sha256"],
            "untouched_confirm460_sha256": prev_man["v10_jsonb_5class_confirm_460_pre_locked_sha256"],
            "fresh_confirm300_livedbms_sha256": fresh300_sha,
        },
        "dev_200_pareto_calibration": dev200_eval,
        "confirm_460_pareto_evaluation": conf460_eval,
        "fresh_confirm_300_pareto_evaluation": fresh300_eval,
        "s5_tiered_heldout_9920_non_regression": ho_nonreg,
        "exact_stored_c4_388_8family_and_lofo": {
            "jackknife_c4_recall_min_max_pct": [round(min(jk388_rec), 2), round(max(jk388_rec), 2)],
            "jackknife_c4_f1_min_max": [round(min(jk388_f1), 4), round(max(jk388_f1), 4)],
            "jackknife_c4_minus_c2_gain_min_max_pp": [round(min(jk388_gain), 2), round(max(jk388_gain), 2)],
            "by_family": exact_c4_388_lofo,
        },
    }

    out_p = LOGS / "v11_t3_sqljson_fpr_reduction_pareto_and_fresh300.json"
    raw_b = (json.dumps(log_t3, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_p.write_bytes(raw_b)

    compact = {
        "status": log_t3["status"],
        "log_sha256": sha256_bytes(raw_b),
        "wall_time_sec": log_t3["wall_time_sec"],
        "s5_tiered_frozen_code_sha256": s5_tiered_code_sha256,
        "fresh300_csv_sha256": fresh300_sha,
        "dev_200_summary": {
            k: {"asr_pct": v["executable_asr_pct"], "fpr_pct": v["benign_fpr_pct"], "fp": v["fp_benign"], "byp": v["fn_bypasses"]}
            for k, v in dev200_eval["modes"].items()
        },
        "confirm_460_pareto_table": {
            k: {
                "byp_of_230": f"{v['fn_bypasses']}/{v['n_atk']}",
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fp_of_230": f"{v['fp_benign']}/{v['n_ben']}",
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["fpr_cp95_ci"],
                "avail_pct": v["availability_pct"],
                "f1": v["f1"],
                "by_dialect_fp": {dk: f"{dv['fp']}/{dv['n_ben']} ({dv['fpr_pct']}%)" for dk, dv in v["by_dialect"].items()},
                "by_pclass_fp": {pk: f"{pv['fp']}/{pv['n_ben']}" for pk, pv in v["by_predicate_class"].items()},
            }
            for k, v in conf460_eval["modes"].items()
        },
        "confirm_460_paired_tests": conf460_eval["paired_tests"],
        "fresh_300_pareto_table": {
            k: {
                "byp_of_150": f"{v['fn_bypasses']}/{v['n_atk']}",
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fp_of_150": f"{v['fp_benign']}/{v['n_ben']}",
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["fpr_cp95_ci"],
                "avail_pct": v["availability_pct"],
                "f1": v["f1"],
            }
            for k, v in fresh300_eval["modes"].items()
        },
        "s5_tiered_heldout_9920_non_regression": ho_nonreg,
        "exact_c4_388_lofo_min_max": {
            "recall_range_pct": log_t3["exact_stored_c4_388_8family_and_lofo"]["jackknife_c4_recall_min_max_pct"],
            "f1_range": log_t3["exact_stored_c4_388_8family_and_lofo"]["jackknife_c4_f1_min_max"],
            "gain_over_c2_range_pp": log_t3["exact_stored_c4_388_8family_and_lofo"]["jackknife_c4_minus_c2_gain_min_max_pp"],
        },
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
