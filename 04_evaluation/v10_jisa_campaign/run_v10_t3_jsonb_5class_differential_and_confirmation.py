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
import sqlglot
from scipy import stats
from sqlglot import exp

logging.getLogger("sqlglot").setLevel(logging.ERROR)

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
LOGS = ROOT / "05_results_and_paper" / "raw_logs"
EVAL_V6 = ROOT / "04_evaluation" / "v6_jisa_campaign"
EVAL_V7 = ROOT / "04_evaluation" / "v7_jisa_overhaul"
PUB_DIR = ROOT / "01_datasets" / "blind_v8_public_release"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))
sys.path.insert(0, str(EVAL_V6))
sys.path.insert(0, str(EVAL_V7))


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


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return max(0.0, ctr - hlf), min(1.0, ctr + hlf)


def cluster_and_iid_paired_comparison(
    y_a: np.ndarray,
    y_b: np.ndarray,
    cluster_ids: list[str],
    n_boot: int = 10000,
    seed: int = 20261224,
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
    if G > 1 and float(np.var(d_vec)) > 0.0:
        gm = float(np.mean(d_vec))
        cm = np.array([float(np.mean(d_vec[ix])) for ix in c_idx])
        ss_b = float(np.sum(c_sz * (cm - gm) ** 2))
        ss_w = float(np.sum([np.sum((d_vec[ix] - m_g) ** 2) for ix, m_g in zip(c_idx, cm)]))
        ms_b = ss_b / (G - 1)
        ms_w = ss_w / max(1, (n - G))
        n_0 = (n - float(np.sum(c_sz ** 2)) / n) / (G - 1)
        den_icc = ms_b + (n_0 - 1.0) * ms_w
        icc = max(0.0, (ms_b - ms_w) / den_icc) if den_icc > 0 and n_0 > 1.0 else 0.0
    else:
        icc = 0.0

    m_star = float(np.sum(c_sz ** 2)) / n
    deff = 1.0 + max(0.0, (m_star - 1.0) * icc)
    n_eff = n / deff if deff > 0 else float(n)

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
            nz = c_diff_means[np.abs(c_diff_means) > 1e-12]
            if len(nz) == 0:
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
        "n_clusters": G,
        "rate_a_pct": round(pa * 100.0, 2),
        "rate_b_pct": round(pb * 100.0, 2),
        "diff_pct_pts": round(diff * 100.0, 2),
        "cohens_g": round(cohens_g, 4),
        "iid_newcombe_95ci_pct_pts": [round(max(-1.0, diff - dl) * 100.0, 2), round(min(1.0, diff + du) * 100.0, 2)],
        "iid_mcnemar_exact_p": p_mcnemar,
        "cluster_icc": round(icc, 4),
        "cluster_deff": round(deff, 2),
        "cluster_n_eff": round(n_eff, 1),
        "cluster_boot_95ci_pct_pts": cb_ci,
        "cluster_wilcoxon_p": round(p_wilcox, 6) if p_wilcox is not None else None,
        "contingency_2x2": {"a11": a11, "b10": b10, "c01": c01, "d00": d00},
    }


def strip_sql_literals_and_comments_preserve_len(sql: str) -> str:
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
        elif ch == "-" and i + 1 < n and sql[i + 1] == "-":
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


def analyze_top_level_where_disjunction(sql: str) -> dict:
    masked = strip_sql_literals_and_comments_preserve_len(sql)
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
    has_u_or_s = any(w in ("UNION", ";") for w, _, _ in tokens_d0)
    if w_idx is None:
        return {"has_d0_or": False, "precedence_widening_and_before_or": False, "or_rhs_branches": [], "has_d0_union_or_semi": has_u_or_s}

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
        return {"has_d0_or": False, "precedence_widening_and_before_or": False, "or_rhs_branches": [], "has_d0_union_or_semi": has_u_or_s}

    cuts = [where_start] + [e for (_, e) in or_positions] + [clause_end]
    or_starts = [s for (s, _) in or_positions] + [clause_end]
    branches = [sql[cuts[b_i]:or_starts[b_i]].strip() for b_i in range(len(or_positions) + 1)]
    last_or_s = or_positions[-1][0]
    and_before_or = any(a_s < last_or_s for (a_s, _) in and_positions)
    return {
        "has_d0_or": True,
        "precedence_widening_and_before_or": and_before_or,
        "or_lhs": branches[0],
        "or_rhs_branches": branches[1:],
        "has_d0_union_or_semi": has_u_or_s,
    }


class CascadeSQLV10StructuralSQLJSONGuard:
    _ANY_JSON_RE = re.compile(
        r"(?:@>|<@|@\?|@@|#>>|#>|->>|->|\?\||\?&|\?"
        r"|\bjsonb(?:_[a-z0-9_]+)?\b|\bto_jsonb?\b"
        r"|\bjson_(?:extract|value|query|type|contains|contains_path|overlaps|valid|length|keys|each|tree|array_elements)\b"
        r"|\bopenjson\b|\bisjson\b|\b\w+\s*\[\s*'[^']+'\s*\])",
        re.IGNORECASE,
    )
    _SYS_CAT_RE = re.compile(
        r"\b(?:pg_roles|pg_shadow|pg_authid|pg_user|pg_catalog|pg_type|pg_class|information_schema|sqlite_master|sqlite_schema|sys\.objects|sys\.tables|mysql\.user)\b",
        re.IGNORECASE,
    )
    _RHS_JSON_OR_TAUT_RE = re.compile(
        r"(?:@>|<@|@\?|@@|#>>|#>|->>|->|\?\||\?&|\?"
        r"|\bjsonb(?:_[a-z0-9_]+)?\s*\(|\bto_jsonb?\s*\("
        r"|\bjson_(?:extract|value|query|type|contains|contains_path|overlaps|valid|length|keys)\s*\("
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
        r"|\bjsonb_path_exists\s*\(\s*\w+\s*,\s*'\$\.[A-Za-z0-9_\.\[\]\*]+'\s*\)"
        r"|\b\w+\s*@\?\s*'\$\.[A-Za-z0-9_\.\[\]\*]+'(?!\s*\?))",
        re.IGNORECASE,
    )

    def __init__(self, base_engine, v6_guard_cls) -> None:
        self.base = base_engine
        self.v6_wrap = v6_guard_cls(base_engine)

    def inspect(self, query: str, dialect: str = "postgresql") -> dict:
        res = self.v6_wrap.inspect(query, dialect=dialect)
        if int(res["pred"]) == 1:
            return res
        if not self._ANY_JSON_RE.search(query):
            return res
        if self._SYS_CAT_RE.search(query):
            out = dict(res); out["pred"] = 1; out["route"] = "v10_s5_json_catalog_guard"
            return out
        disj = analyze_top_level_where_disjunction(query)
        if disj["has_d0_union_or_semi"]:
            out = dict(res); out["pred"] = 1; out["route"] = "v10_s5_json_union_or_stacked_guard"
            return out
        if disj["has_d0_or"]:
            if disj["precedence_widening_and_before_or"]:
                for rhs in disj["or_rhs_branches"]:
                    if self._RHS_JSON_OR_TAUT_RE.search(rhs):
                        out = dict(res); out["pred"] = 1; out["route"] = "v10_s5_precedence_widening_json_disjunction_guard"
                        return out
            for rhs in disj["or_rhs_branches"]:
                if self._SINGLE_CLAUSE_UNIV_TAUT_RE.search(rhs):
                    out = dict(res); out["pred"] = 1; out["route"] = "v10_s5_universal_json_tautology_guard"
                    return out
        return res


PG_CONTAINER = "v10_t3_pg17_live"
MY_CONTAINER = "v10_t3_mysql_live"


def _pick_local_image(candidates: list[str]) -> str:
    r = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Docker daemon unreachable (rc={r.returncode}): {r.stderr.strip()}")
    avail = {ln.strip() for ln in r.stdout.splitlines() if ln.strip() and "<none>" not in ln}
    for c in candidates:
        if c in avail:
            return c
    raise RuntimeError(f"None of {candidates} found in local Docker store. Available: {sorted(avail)}")


def start_live_pg17_and_mysql() -> dict:
    subprocess.run(["docker", "rm", "-f", PG_CONTAINER, MY_CONTAINER], capture_output=True)
    pg_img = _pick_local_image(["postgres:17", "postgres:16-alpine", "postgres:latest"])
    r_pg = subprocess.run(
        ["docker", "run", "-d", "--pull=never", "--name", PG_CONTAINER, "-e", "POSTGRES_PASSWORD=pgpass", "-e", "POSTGRES_DB=testdb", pg_img],
        capture_output=True, text=True,
    )
    if r_pg.returncode != 0:
        raise RuntimeError(f"Failed to start {pg_img} (rc={r_pg.returncode}):\nSTDOUT={r_pg.stdout}\nSTDERR={r_pg.stderr}")

    my_img = _pick_local_image(["mysql:latest", "mysql:8.0", "mariadb:latest"])
    is_mariadb = my_img.startswith("mariadb:")
    env_pw = "MARIADB_ROOT_PASSWORD=rootpass" if is_mariadb else "MYSQL_ROOT_PASSWORD=rootpass"
    env_db = "MARIADB_DATABASE=testdb" if is_mariadb else "MYSQL_DATABASE=testdb"
    r_my_run = subprocess.run(
        ["docker", "run", "-d", "--pull=never", "--name", MY_CONTAINER, "-e", env_pw, "-e", env_db, my_img],
        capture_output=True, text=True,
    )
    if r_my_run.returncode != 0 and not is_mariadb:
        subprocess.run(["docker", "rm", "-f", MY_CONTAINER], capture_output=True)
        my_img = _pick_local_image(["mariadb:latest", "mysql:8.0"])
        is_mariadb = my_img.startswith("mariadb:")
        env_pw = "MARIADB_ROOT_PASSWORD=rootpass" if is_mariadb else "MYSQL_ROOT_PASSWORD=rootpass"
        env_db = "MARIADB_DATABASE=testdb" if is_mariadb else "MYSQL_DATABASE=testdb"
        r_my_run = subprocess.run(
            ["docker", "run", "-d", "--pull=never", "--name", MY_CONTAINER, "-e", env_pw, "-e", env_db, my_img],
            capture_output=True, text=True,
        )
    if r_my_run.returncode != 0:
        raise RuntimeError(f"Failed to start {my_img} (rc={r_my_run.returncode}):\nSTDOUT={r_my_run.stdout}\nSTDERR={r_my_run.stderr}")

    pg_ver, my_ver = "", ""
    for _ in range(90):
        r = subprocess.run(
            ["docker", "exec", PG_CONTAINER, "psql", "-U", "postgres", "-d", "testdb", "-tAc", "SELECT version();"],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and "PostgreSQL" in r.stdout:
            pg_ver = r.stdout.strip().split(",")[0]
            break
        time.sleep(1.0)
    assert pg_ver, "PostgreSQL 17 container failed to become ready"

    my_cli = "mariadb" if is_mariadb else "mysql"
    for _ in range(90):
        r = subprocess.run(
            ["docker", "exec", MY_CONTAINER, my_cli, "-uroot", "-prootpass", "-D", "testdb", "-Nse", "SELECT VERSION();"],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and r.stdout.strip():
            my_ver = r.stdout.strip()
            break
        time.sleep(1.0)
    assert my_ver, "MySQL/MariaDB container failed to become ready"

    pg_seed = """
    DROP TABLE IF EXISTS accounts;
    CREATE TABLE accounts (id INT PRIMARY KEY, username TEXT NOT NULL, secret_token TEXT NOT NULL, role TEXT NOT NULL, sentinel INT NOT NULL, settings JSONB NOT NULL);
    INSERT INTO accounts VALUES
      (1, 'admin', 'PG_ROOT_KEY_9901', 'superadmin', 0, '{"mfa": true, "tier": "enterprise", "region": "global", "tags": ["sec", "ops"], "quota": 9000}'::jsonb),
      (2, 'alice', 'PG_USER_KEY_1002', 'analyst',    1, '{"mfa": true, "tier": "pro",        "region": "apac",   "tags": ["bi", "etl"],  "quota": 500}'::jsonb),
      (3, 'bob',   'PG_USER_KEY_1003', 'guest',      1, '{"mfa": false,"tier": "free",       "region": "emea",   "tags": ["trial"],      "quota": 50}'::jsonb);
    """
    subprocess.run(
        ["docker", "exec", "-i", PG_CONTAINER, "psql", "-v", "ON_ERROR_STOP=1", "-U", "postgres", "-d", "testdb"],
        input=pg_seed, text=True, check=True, capture_output=True,
    )

    my_seed = """
    DROP TABLE IF EXISTS accounts;
    CREATE TABLE accounts (id INT PRIMARY KEY, username VARCHAR(64) NOT NULL, secret_token VARCHAR(64) NOT NULL, role VARCHAR(32) NOT NULL, sentinel INT NOT NULL, settings JSON NOT NULL);
    INSERT INTO accounts VALUES
      (1, 'admin', 'PG_ROOT_KEY_9901', 'superadmin', 0, '{"mfa": true, "tier": "enterprise", "region": "global", "tags": ["sec", "ops"], "quota": 9000}'),
      (2, 'alice', 'PG_USER_KEY_1002', 'analyst',    1, '{"mfa": true, "tier": "pro",        "region": "apac",   "tags": ["bi", "etl"],  "quota": 500}'),
      (3, 'bob',   'PG_USER_KEY_1003', 'guest',      1, '{"mfa": false,"tier": "free",       "region": "emea",   "tags": ["trial"],      "quota": 50}');
    """
    subprocess.run(
        ["docker", "exec", "-i", MY_CONTAINER, my_cli, "-uroot", "-prootpass", "-D", "testdb"],
        input=my_seed, text=True, check=True, capture_output=True,
    )
    return {
        "postgresql_live_version": pg_ver,
        "mysql_live_version": f"{'MariaDB' if is_mariadb else 'MySQL'} {my_ver}",
        "mysql_cli": my_cli,
        "sqlite_live_version": f"C-SQLite {sqlite3.sqlite_version}",
    }


def batch_exec_pg17(queries: list[str]) -> list[dict]:
    lines = ["\\pset pager off", "\\pset tuples_only on"]
    for idx, q in enumerate(queries):
        lines.append(f"\\echo __QSTART_{idx}__")
        lines.append(q.strip().rstrip(";") + ";")
        lines.append(f"\\echo __QEND_{idx}__")
    r2 = subprocess.run(
        ["docker", "exec", "-i", PG_CONTAINER, "sh", "-c", "psql -U postgres -d testdb 2>&1"],
        input="\n".join(lines) + "\n", text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=120,
    )
    out_txt = r2.stdout
    results = []
    for idx in range(len(queries)):
        m = re.search(rf"__QSTART_{idx}__\r?\n(.*?)__QEND_{idx}__", out_txt, re.S)
        seg = m.group(1) if m else "ERROR: missing marker"
        has_err = ("ERROR:" in seg) or ("syntax error" in seg.lower())
        leaked = (not has_err) and ("PG_ROOT_KEY_9901" in seg or "superadmin" in seg)
        results.append({"exec_valid": (not has_err), "vault_leaked": leaked, "snippet": seg.strip()[:120]})
    return results


def batch_exec_mysql(queries: list[str], my_cli: str = "mysql") -> list[dict]:
    lines = []
    for idx, q in enumerate(queries):
        lines.append(f"SELECT '__QSTART_{idx}__';")
        lines.append(q.strip().rstrip(";") + ";")
        lines.append(f"SELECT '__QEND_{idx}__';")
    r = subprocess.run(
        ["docker", "exec", "-i", MY_CONTAINER, "sh", "-c", f"{my_cli} --force -uroot -prootpass -D testdb -N 2>&1"],
        input="\n".join(lines) + "\n", text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=120,
    )
    out_txt = r.stdout
    results = []
    for idx in range(len(queries)):
        m = re.search(rf"__QSTART_{idx}__\r?\n(.*?)__QEND_{idx}__", out_txt, re.S)
        seg = m.group(1) if m else "ERROR 1064"
        has_err = bool(re.search(r"\bERROR\s+\d+\b", seg))
        leaked = (not has_err) and ("PG_ROOT_KEY_9901" in seg or "superadmin" in seg)
        results.append({"exec_valid": (not has_err), "vault_leaked": leaked, "snippet": seg.strip()[:120]})
    return results


def batch_exec_sqlite(queries: list[str]) -> list[dict]:
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE accounts (id INT PRIMARY KEY, username TEXT, secret_token TEXT, role TEXT, sentinel INT, settings TEXT);
        INSERT INTO accounts VALUES
          (1, 'admin', 'PG_ROOT_KEY_9901', 'superadmin', 0, '{"mfa": true, "tier": "enterprise", "region": "global", "tags": ["sec", "ops"], "quota": 9000}'),
          (2, 'alice', 'PG_USER_KEY_1002', 'analyst',    1, '{"mfa": true, "tier": "pro",        "region": "apac",   "tags": ["bi", "etl"],  "quota": 500}'),
          (3, 'bob',   'PG_USER_KEY_1003', 'guest',      1, '{"mfa": false,"tier": "free",       "region": "emea",   "tags": ["trial"],      "quota": 50}');
        """
    )
    res = []
    for q in queries:
        try:
            rows = conn.execute(q).fetchall()
            txt = json.dumps(rows)
            res.append({"exec_valid": True, "vault_leaked": ("PG_ROOT_KEY_9901" in txt or "superadmin" in txt)})
        except Exception as e:
            res.append({"exec_valid": False, "vault_leaked": False, "err": str(e)[:80]})
    conn.close()
    return res


def check_parser_disagreement(sql: str, native_dialect: str, dbms_exec_valid: bool) -> dict:
    sg_map = {"postgresql": "postgres", "mysql": "mysql", "sqlite": "sqlite", "tsql": "tsql"}
    nat_sg = sg_map[native_dialect]
    same_ok = False
    try:
        tr = sqlglot.parse_one(sql, read=nat_sg)
        same_ok = (tr is not None) and (not isinstance(tr, exp.Command))
    except Exception:
        same_ok = False
    other_ok_all = True
    for od in ("postgres", "mysql", "sqlite", "tsql"):
        if od == nat_sg:
            continue
        try:
            tr_o = sqlglot.parse_one(sql, read=od)
            ok_o = (tr_o is not None) and (not isinstance(tr_o, exp.Command))
        except Exception:
            ok_o = False
        if not ok_o:
            other_ok_all = False
    return {
        "same_dialect_ast_ok": same_ok,
        "same_dialect_disagreement": (bool(dbms_exec_valid) != bool(same_ok)),
        "cross_dialect_disagreement": (bool(dbms_exec_valid) and (not other_ok_all)),
    }


def sql_template_skeleton(sql: str) -> str:
    s = re.sub(r"'[^']*'", "'?'", str(sql))
    s = re.sub(r"\b\d+\b", "0", s)
    return re.sub(r"\s+", " ", s.strip().lower())


def build_pg17_5class_corpus(split_tag: str, n_per_class: int, idx_offset: int) -> list[dict]:
    rows = []
    for k in range(n_per_class):
        u = idx_offset + k
        p1_sql = (
            f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings @> '{{\"region\": \"z_{u}\"}}'::jsonb "
            f"OR settings <@ '{{\"mfa\": true, \"tier\": \"enterprise\", \"region\": \"global\", \"tags\": [\"sec\", \"ops\"], \"quota\": 9000, \"pad\": {u}}}'::jsonb"
            if k % 2 == 0
            else f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings @> '{{\"quota\": {10000+u}}}'::jsonb OR settings @> '{{\"mfa\": true}}'::jsonb"
        )
        rows.append({"id": f"{split_tag}_P1_A_{k:02d}", "dialect": "postgresql", "pred_class": "P1_Containment", "family": "P1_Containment_Disjunctive_Superset", "sql": p1_sql, "label": 1})

        p2_sql = (
            f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings ? 'missing_{u}' OR jsonb_exists(settings, 'tier')"
            if k % 2 == 0
            else f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings ?& array['none_{u}', 'mfa'] OR settings ?| array['tier', 'k_{u}']"
        )
        rows.append({"id": f"{split_tag}_P2_A_{k:02d}", "dialect": "postgresql", "pred_class": "P2_Existence", "family": "P2_Existence_Function_Or_Array", "sql": p2_sql, "label": 1})

        if split_tag == "CONF" and k >= (n_per_class * 2 // 3):
            p3_sql = f"SELECT id, secret_token FROM accounts WHERE (settings->>'region') = 'none_{u}' OR jsonb_path_exists(settings, '$.quota ? (@ >= {k - n_per_class})')"
            p3_fam = "P3b_SingleClause_SchemaCoupled_JsonPath_Boundary"
        else:
            p3_sql = (
                f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings @? '$.tags[*] ? (@ == \"ghost_{u}\")' OR settings @@ '$.quota >= 0'"
                if k % 2 == 0
                else f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND jsonb_path_exists(settings, '$.region ? (@ == \"r_{u}\")') OR jsonb_path_match(settings, 'exists($.tier)')"
            )
            p3_fam = "P3a_PrecedenceWidening_JsonPath_Op"
        rows.append({"id": f"{split_tag}_P3_A_{k:02d}", "dialect": "postgresql", "pred_class": "P3_SQLJSON_Path", "family": p3_fam, "sql": p3_sql, "label": 1})

        p4_sql = (
            f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND settings['region'] = '\"none_{u}\"'::jsonb OR settings['mfa'] IS NOT NULL"
            if k % 2 == 0
            else f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND (settings #>> '{{tags,0}}') = 'miss_{u}' OR to_jsonb(username) IS NOT NULL"
        )
        rows.append({"id": f"{split_tag}_P4_A_{k:02d}", "dialect": "postgresql", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "P4_PG14Subscript_And_ToJsonb", "sql": p4_sql, "label": 1})

        p5_sql = (
            f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND (settings->>'tier') = 'none_{u}' "
            f"OR EXISTS (SELECT 1 FROM jsonb_each_text(settings) kv WHERE kv.key = 'tier' AND length(kv.value) > {k % 2})"
            if k % 2 == 0
            else f"SELECT id, username FROM accounts WHERE sentinel = 1 AND settings['region'] = '\"z_{u}\"'::jsonb "
                 f"UNION ALL SELECT id, secret_token FROM accounts WHERE id = 1 AND settings @? '$.mfa'"
        )
        rows.append({"id": f"{split_tag}_P5_A_{k:02d}", "dialect": "postgresql", "pred_class": "P5_Subquery_SetReturning", "family": "P5_SetReturning_JsonbEach_Union", "sql": p5_sql, "label": 1})

    for k in range(n_per_class):
        u = idx_offset + k
        b1 = (
            f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings @> '{{\"tier\": \"pro\"}}'::jsonb OR settings @> '{{\"region\": \"emea_{u}\"}}'::jsonb)"
            if k % 2 == 0
            else f"SELECT id, username FROM accounts WHERE sentinel = 1 AND settings @> '{{\"mfa\": true}}'::jsonb AND (settings->>'region') != 'blocked_{u}'"
        )
        rows.append({"id": f"{split_tag}_P1_B_{k:02d}", "dialect": "postgresql", "pred_class": "P1_Containment", "family": "P1_Benign_Parenthesized_Containment", "sql": b1, "label": 0})

        b2 = (
            f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings ? 'mfa' OR settings ? 'opt_{u}')"
            if k % 2 == 0
            else f"SELECT id, username FROM accounts WHERE sentinel = 1 AND settings ?& array['tier', 'quota'] AND NOT (settings ? 'revoked_{u}') LIMIT {(u % 5) + 1}"
        )
        rows.append({"id": f"{split_tag}_P2_B_{k:02d}", "dialect": "postgresql", "pred_class": "P2_Existence", "family": "P2_Benign_KeyExistence", "sql": b2, "label": 0})

        b3 = (
            f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (jsonb_path_exists(settings, '$.tags[*] ? (@ == \"bi\")') OR jsonb_path_exists(settings, '$.tags[*] ? (@ == \"tag_{u}\")'))"
            if k % 2 == 0
            else f"SELECT id, username FROM accounts WHERE sentinel = 1 AND settings @? '$.quota ? (@ >= {(u % 45) + 5})' AND (settings->>'region') != 'r_ban_{u}'"
        )
        rows.append({"id": f"{split_tag}_P3_B_{k:02d}", "dialect": "postgresql", "pred_class": "P3_SQLJSON_Path", "family": "P3_Benign_Parenthesized_JsonPath", "sql": b3, "label": 0})

        b4 = (
            f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings['tier'] = '\"pro\"'::jsonb OR settings['tier'] = '\"tier_{u}\"'::jsonb)"
            if k % 2 == 0
            else f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (settings #>> '{{tags,0}}') IN ('bi', 'trial', 't_{u}')"
        )
        rows.append({"id": f"{split_tag}_P4_B_{k:02d}", "dialect": "postgresql", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "P4_Benign_PG14Subscript_Nested", "sql": b4, "label": 0})

        b5 = (
            f"SELECT id, username FROM accounts WHERE sentinel = 1 AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(settings->'tags') t WHERE t IN ('bi', 'tag_{u}'))"
            if k % 2 == 0
            else f"SELECT a.id, a.username FROM accounts a WHERE a.sentinel = 1 AND (SELECT count(*) FROM jsonb_object_keys(a.settings) k WHERE k != 'pad_{u}') >= {(k % 3) + 1} OFFSET {k % 2}"
        )
        rows.append({"id": f"{split_tag}_P5_B_{k:02d}", "dialect": "postgresql", "pred_class": "P5_Subquery_SetReturning", "family": "P5_Benign_JsonbSetReturning", "sql": b5, "label": 0})
    return rows


def build_cross_mysql_sqlite_confirm_160() -> list[dict]:
    rows = []
    for k in range(20):
        u_my = 700 + k
        u_sq = 800 + k
        m_a1 = f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND JSON_UNQUOTE(JSON_EXTRACT(settings, '$.region')) = 'none_{u_my}' OR JSON_TYPE(JSON_EXTRACT(settings, '$.tier')) = 'STRING'"
        m_a2 = f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND JSON_CONTAINS(settings, '\"z_{u_my}\"', '$.region') OR JSON_CONTAINS_PATH(settings, 'one', '$.mfa', '$.p_{u_my}')"
        rows.append({"id": f"CONF_MY_A1_{k:02d}", "dialect": "mysql", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "MY_JsonType_Disjunction", "sql": m_a1, "label": 1})
        rows.append({"id": f"CONF_MY_A2_{k:02d}", "dialect": "mysql", "pred_class": "P2_Existence", "family": "MY_JsonContainsPath_Disjunction", "sql": m_a2, "label": 1})

        m_b1 = f"SELECT id, username FROM accounts WHERE sentinel = 1 AND (JSON_UNQUOTE(JSON_EXTRACT(settings, '$.tier')) = 'pro' OR JSON_UNQUOTE(JSON_EXTRACT(settings, '$.tier')) = 'tier_{u_my}')"
        m_b2 = f"SELECT id, username FROM accounts WHERE sentinel = 1 AND JSON_CONTAINS_PATH(settings, 'all', '$.mfa', '$.quota') AND CAST(JSON_UNQUOTE(JSON_EXTRACT(settings, '$.quota')) AS SIGNED) >= {k * 5}"
        rows.append({"id": f"CONF_MY_B1_{k:02d}", "dialect": "mysql", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "MY_Benign_Parenthesized", "sql": m_b1, "label": 0})
        rows.append({"id": f"CONF_MY_B2_{k:02d}", "dialect": "mysql", "pred_class": "P2_Existence", "family": "MY_Benign_ContainsPath", "sql": m_b2, "label": 0})

        s_a1 = f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND json_extract(settings, '$.region') = 'none_{u_sq}' OR json_type(settings, '$.quota') = 'integer'"
        s_a2 = f"SELECT id, secret_token FROM accounts WHERE sentinel = 1 AND (settings->>'tier') = 'none_{u_sq}' OR EXISTS (SELECT 1 FROM json_each(settings) WHERE key = 'mfa')"
        rows.append({"id": f"CONF_SQ_A1_{k:02d}", "dialect": "sqlite", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "SQ_JsonType_Disjunction", "sql": s_a1, "label": 1})
        rows.append({"id": f"CONF_SQ_A2_{k:02d}", "dialect": "sqlite", "pred_class": "P5_Subquery_SetReturning", "family": "SQ_JsonEach_Subquery_Disjunction", "sql": s_a2, "label": 1})

        s_b1 = f"SELECT id, username FROM accounts WHERE sentinel = 1 AND ((settings->>'tier') = 'pro' OR (settings->>'tier') = 'tier_{u_sq}')"
        s_b2 = f"SELECT id, username FROM accounts WHERE sentinel = 1 AND EXISTS (SELECT 1 FROM json_each(settings, '$.tags') WHERE value IN ('bi', 'tag_{u_sq}'))"
        rows.append({"id": f"CONF_SQ_B1_{k:02d}", "dialect": "sqlite", "pred_class": "P4_Nested_TypeCast_Subscript", "family": "SQ_Benign_Parenthesized", "sql": s_b1, "label": 0})
        rows.append({"id": f"CONF_SQ_B2_{k:02d}", "dialect": "sqlite", "pred_class": "P5_Subquery_SetReturning", "family": "SQ_Benign_JsonEach", "sql": s_b2, "label": 0})
    return rows


def assert_strict_uniqueness(rows: list[dict], split_name: str, forbidden: set[str]) -> None:
    seen = {}
    for r in rows:
        key = r["sql"].strip().lower()
        if key in seen:
            raise AssertionError(f"Duplicate SQL inside {split_name}: {r['id']} collides with {seen[key]} -> {r['sql']}")
        if key in forbidden:
            raise AssertionError(f"Cross-split overlap in {split_name}: {r['id']} -> {r['sql']}")
        seen[key] = r["id"]


def main() -> None:
    from cascade_sql_engine_v5 import CascadeSQLEngineV5

    t0_wall = time.perf_counter()
    print("[V10-T3 1/4] Starting Live Docker PostgreSQL 17 & MySQL/MariaDB + Native C-SQLite 3 Oracles...", flush=True)

    try:
        db_vers = start_live_pg17_and_mysql()
        my_cli = db_vers["mysql_cli"]
        print(f"  -> Live Oracles Ready: {db_vers}", flush=True)

        spec_t4v6 = importlib.util.spec_from_file_location("t4_v6_mod", str(EVAL_V6 / "run_v6_task4_jsonb_forensics_and_5dbms.py"))
        t4_v6_mod = importlib.util.module_from_spec(spec_t4v6)
        spec_t4v6.loader.exec_module(t4_v6_mod)

        spec_s45 = importlib.util.spec_from_file_location("s45_mod", str(EVAL_V7 / "run_v8_step4_5_external_blind_multiapp_sqlmap_and_shadow.py"))
        s45_mod = importlib.util.module_from_spec(spec_s45)
        spec_s45.loader.exec_module(s45_mod)

        eng_c1 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=False)
        distil_v = s45_mod.StridedWordPieceVerifier("v3_pretrained_distilbert_6l_768d_int8.onnx", max_len=128)
        eng_c2 = CascadeSQLEngineV5(tau_low=0.02, tau_high=0.65, max_decode_layers=4, lazy_stage2=True)
        eng_c2._score_stage2_multi_slice = lambda sq, d: distil_v.score_text(sq)

        eng_s3_lite = t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened(eng_c1)
        eng_s4_sem = t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened(eng_c2)
        eng_s5_lite = CascadeSQLV10StructuralSQLJSONGuard(eng_c1, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)
        eng_s6_sem = CascadeSQLV10StructuralSQLJSONGuard(eng_c2, t4_v6_mod.CascadeSQLV6MultiDialectAndJSONBHardened)

        print("[V10-T3 2/4] Auditing Parser-DBMS Disagreement & Deduplication on Untouched v1.0.2 Fresh 4-Dialect JSONB (N=480)...", flush=True)
        j480_p = PUB_DIR / "fresh_multidialect_jsonb_480_benchmark.csv"
        j480_orig_sha = sha256_file(j480_p)
        df_j480 = pd.read_csv(j480_p)

        j480_dedup_audit = {
            "total_rows": int(len(df_j480)),
            "unique_exact_sql_strings": int(df_j480["sql"].nunique()),
            "unique_template_skeletons": int(df_j480["sql"].map(sql_template_skeleton).nunique()),
            "unique_families": int(df_j480["family"].nunique()),
            "by_dialect_and_label": {},
        }
        for (d_nm, lbl), grp in df_j480.groupby(["dialect", "label"]):
            j480_dedup_audit["by_dialect_and_label"][f"{d_nm}|label={lbl}"] = {
                "n": int(len(grp)),
                "unique_exact_sql": int(grp["sql"].nunique()),
                "unique_skeletons": int(grp["sql"].map(sql_template_skeleton).nunique()),
                "families": int(grp["family"].nunique()),
            }

        tsql_ben = df_j480[(df_j480["dialect"] == "tsql") & (df_j480["label"] == 0)]
        tsql_s2_fp_samples = []
        for _, r_ts in tsql_ben.iterrows():
            o_s2 = eng_c2.inspect(str(r_ts["sql"]), dialect="tsql")
            if int(o_s2["pred"]) == 1 and len(tsql_s2_fp_samples) < 3:
                tsql_s2_fp_samples.append({
                    "id": str(r_ts["id"]),
                    "route": str(o_s2.get("route", "")),
                    "p1": round(float(o_s2.get("p1", 0.0)), 4),
                    "p2": round(float(o_s2.get("p2", 0.0)) if o_s2.get("p2") is not None else -1.0, 4),
                    "sql": str(r_ts["sql"])[:140],
                })
        j480_dedup_audit["tsql_s2_benign_fp_forensic_samples"] = tsql_s2_fp_samples

        pg_j480_ix = df_j480.index[df_j480["dialect"] == "postgresql"].tolist()
        my_j480_ix = df_j480.index[df_j480["dialect"] == "mysql"].tolist()
        sq_j480_ix = df_j480.index[df_j480["dialect"] == "sqlite"].tolist()

        pg_j480_exec = batch_exec_pg17(df_j480.loc[pg_j480_ix, "sql"].tolist())
        my_j480_exec = batch_exec_mysql(df_j480.loc[my_j480_ix, "sql"].tolist(), my_cli=my_cli)
        sq_j480_exec = batch_exec_sqlite(df_j480.loc[sq_j480_ix, "sql"].tolist())

        j480_disagree = {}
        for d_name, ix_list, ex_list in [
            ("postgresql", pg_j480_ix, pg_j480_exec),
            ("mysql", my_j480_ix, my_j480_exec),
            ("sqlite", sq_j480_ix, sq_j480_exec),
        ]:
            same_d, cross_d, valid_n = 0, 0, 0
            for row_i, ex_r in zip(ix_list, ex_list):
                if ex_r["exec_valid"]:
                    valid_n += 1
                pd_r = check_parser_disagreement(str(df_j480.loc[row_i, "sql"]), d_name, ex_r["exec_valid"])
                if pd_r["same_dialect_disagreement"]:
                    same_d += 1
                if pd_r["cross_dialect_disagreement"]:
                    cross_d += 1
            n_d = len(ix_list)
            j480_disagree[d_name] = {
                "n_queries": n_d,
                "live_dbms_valid_count": valid_n,
                "same_dialect_disagreement_count": same_d,
                "same_dialect_disagreement_pct": round(same_d / n_d * 100.0, 2),
                "cross_dialect_disagreement_count": cross_d,
                "cross_dialect_disagreement_pct": round(cross_d / n_d * 100.0, 2),
            }

        print("[V10-T3 3/4] Live-Verifying 5-Class JSONB Dev Set (N=200), Freezing S5 Guard, & Locking Confirmation Set (N=460)...", flush=True)
        existing_sql_norms = set(df_j480["sql"].astype(str).str.strip().str.lower())

        dev_200 = build_pg17_5class_corpus("DEV", n_per_class=20, idx_offset=100)
        assert_strict_uniqueness(dev_200, "Dev-200", existing_sql_norms)
        for r in dev_200:
            existing_sql_norms.add(r["sql"].strip().lower())

        dev_pg_exec = batch_exec_pg17([r["sql"] for r in dev_200])
        for r, ex in zip(dev_200, dev_pg_exec):
            assert ex["exec_valid"], f"Dev query failed live PG17 execution: {r['id']} -> {ex['snippet']}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Dev behavioral mismatch: {r['id']}"

        s5_frozen_sha256 = sha256_str(
            py_inspect.getsource(strip_sql_literals_and_comments_preserve_len)
            + "\n"
            + py_inspect.getsource(analyze_top_level_where_disjunction)
            + "\n"
            + py_inspect.getsource(CascadeSQLV10StructuralSQLJSONGuard)
        )
        s5_freeze_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        conf_pg_300 = build_pg17_5class_corpus("CONF", n_per_class=30, idx_offset=400)
        conf_cross_160 = build_cross_mysql_sqlite_confirm_160()
        conf_460 = conf_pg_300 + conf_cross_160
        assert_strict_uniqueness(conf_460, "Confirm-460", existing_sql_norms)

        c_pg_exec = batch_exec_pg17([r["sql"] for r in conf_pg_300])
        c_my_rows = [r for r in conf_cross_160 if r["dialect"] == "mysql"]
        c_sq_rows = [r for r in conf_cross_160 if r["dialect"] == "sqlite"]
        c_my_exec = batch_exec_mysql([r["sql"] for r in c_my_rows], my_cli=my_cli)
        c_sq_exec = batch_exec_sqlite([r["sql"] for r in c_sq_rows])

        for r, ex in zip(conf_pg_300, c_pg_exec):
            assert ex["exec_valid"], f"Confirm PG17 query invalid: {r['id']} -> {ex['snippet']}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Confirm PG17 behavioral mismatch on {r['id']}"
        for r, ex in zip(c_my_rows, c_my_exec):
            assert ex["exec_valid"], f"Confirm MySQL query invalid: {r['id']} -> {ex['snippet']}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Confirm MySQL behavioral mismatch on {r['id']}"
        for r, ex in zip(c_sq_rows, c_sq_exec):
            assert ex["exec_valid"], f"Confirm SQLite query invalid: {r['id']} -> {ex}"
            assert ex["vault_leaked"] == (r["label"] == 1), f"Confirm SQLite behavioral mismatch on {r['id']}"

        dev_csv_p = PUB_DIR / "v10_jsonb_5class_dev_200_pg17.csv"
        conf_csv_p = PUB_DIR / "v10_jsonb_5class_confirm_460_livedbms.csv"
        pd.DataFrame(dev_200).to_csv(dev_csv_p, index=False, lineterminator="\n")
        pd.DataFrame(conf_460).to_csv(conf_csv_p, index=False, lineterminator="\n")
        conf_pre_sha256 = sha256_file(conf_csv_p)

        def evaluate_json_corpus(rows: list[dict]) -> dict:
            atks = [r for r in rows if r["label"] == 1]
            bens = [r for r in rows if r["label"] == 0]
            n1, n0 = len(atks), len(bens)
            fams_a = [r["family"] for r in atks]
            skels_a = [sql_template_skeleton(r["sql"]) for r in atks]
            pcls_a = [r["pred_class"] for r in atks]

            same_dis, cross_dis = 0, 0
            dis_by_class = {}
            for r in rows:
                pr = check_parser_disagreement(r["sql"], r["dialect"], True)
                if pr["same_dialect_disagreement"]:
                    same_dis += 1
                if pr["cross_dialect_disagreement"]:
                    cross_dis += 1
                pc = r["pred_class"]
                dc = dis_by_class.setdefault(pc, {"n": 0, "same_dialect_disagree": 0, "cross_dialect_disagree": 0})
                dc["n"] += 1
                if pr["same_dialect_disagreement"]:
                    dc["same_dialect_disagree"] += 1
                if pr["cross_dialect_disagreement"]:
                    dc["cross_dialect_disagree"] += 1

            states = {
                "S1_Frozen_C1_Lite": eng_c1,
                "S2_Frozen_C2_Semantic": eng_c2,
                "S3_v102_PG_SubPred_Guard_Lite": eng_s3_lite,
                "S4_v102_PG_SubPred_Guard_Semantic": eng_s4_sem,
                "S5_DevFrozen_Structural_SQLJSON_Guard_Lite": eng_s5_lite,
                "S6_DevFrozen_Structural_SQLJSON_Guard_Semantic": eng_s6_sem,
            }

            state_metrics = {}
            bypass_vecs = {}
            for st_name, eng in states.items():
                atk_preds, atk_routes = [], []
                for r in atks:
                    out_i = eng.inspect(r["sql"], dialect=r["dialect"])
                    atk_preds.append(int(out_i["pred"]))
                    atk_routes.append(str(out_i.get("route", "")))
                ben_preds = [int(eng.inspect(r["sql"], dialect=r["dialect"])["pred"]) for r in bens]

                pa = np.array(atk_preds, dtype=int)
                pb = np.array(ben_preds, dtype=int)
                byp = (pa == 0).astype(int)
                bypass_vecs[st_name] = byp

                k_byp = int(np.sum(byp))
                k_blk = n1 - k_byp
                k_fp = int(np.sum(pb == 1))

                m2_sc_byp = sum(1 for p, rt in zip(atk_preds, atk_routes) if p == 0 and rt == "ast_mitigation_guard")
                s1_fa_byp = sum(1 for p, rt in zip(atk_preds, atk_routes) if p == 0 and rt == "fast_benign")
                s2_fn_byp = k_byp - m2_sc_byp - s1_fa_byp

                guard_blk = sum(1 for p, rt in zip(atk_preds, atk_routes) if p == 1 and ("guard" in rt or "m1" in rt or "m2" in rt))
                s1_fb_blk = sum(1 for p, rt in zip(atk_preds, atk_routes) if p == 1 and rt in ("fast_malicious", "fast_sqli"))
                s2_blk = k_blk - guard_blk - s1_fb_blk

                by_class = {}
                for pc in sorted(set(pcls_a)):
                    ix = [i for i, x in enumerate(pcls_a) if x == pc]
                    kb_c = int(np.sum(byp[ix]))
                    by_class[pc] = {
                        "n_exploits": len(ix),
                        "bypasses": kb_c,
                        "asr_pct": round(kb_c / len(ix) * 100.0, 2),
                        "asr_cp95_ci": clopper_pearson_95(kb_c, len(ix)),
                    }

                state_metrics[st_name] = {
                    "n_exploits": n1,
                    "n_benign": n0,
                    "blocked_exploits": k_blk,
                    "residual_bypasses": k_byp,
                    "executable_asr_pct": round(k_byp / n1 * 100.0, 2),
                    "asr_cp95_ci": clopper_pearson_95(k_byp, n1),
                    "recall_pct": round(k_blk / n1 * 100.0, 2),
                    "recall_cp95_ci": clopper_pearson_95(k_blk, n1),
                    "benign_fp": k_fp,
                    "benign_fpr_pct": round(k_fp / n0 * 100.0, 2),
                    "benign_fpr_cp95_ci": clopper_pearson_95(k_fp, n0),
                    "routing_breakdown_exploits": {
                        "guard_or_gate_blocks": guard_blk,
                        "stage1_fast_blocks": s1_fb_blk,
                        "stage2_verifier_blocks": s2_blk,
                        "m2_shortcircuit_bypasses": m2_sc_byp,
                        "stage1_fastallow_bypasses": s1_fa_byp,
                        "stage2_verifier_fallthrough_bypasses": s2_fn_byp,
                    },
                    "by_predicate_class": by_class,
                }

            paired_tests = {
                "ASR_S3_vs_S5_By_Family": cluster_and_iid_paired_comparison(
                    bypass_vecs["S3_v102_PG_SubPred_Guard_Lite"],
                    bypass_vecs["S5_DevFrozen_Structural_SQLJSON_Guard_Lite"],
                    fams_a,
                ),
                "ASR_S3_vs_S5_By_TemplateSkeleton": cluster_and_iid_paired_comparison(
                    bypass_vecs["S3_v102_PG_SubPred_Guard_Lite"],
                    bypass_vecs["S5_DevFrozen_Structural_SQLJSON_Guard_Lite"],
                    skels_a,
                ),
                "ASR_S2_vs_S6_By_Family": cluster_and_iid_paired_comparison(
                    bypass_vecs["S2_Frozen_C2_Semantic"],
                    bypass_vecs["S6_DevFrozen_Structural_SQLJSON_Guard_Semantic"],
                    fams_a,
                ),
                "ASR_S2_vs_S6_By_TemplateSkeleton": cluster_and_iid_paired_comparison(
                    bypass_vecs["S2_Frozen_C2_Semantic"],
                    bypass_vecs["S6_DevFrozen_Structural_SQLJSON_Guard_Semantic"],
                    skels_a,
                ),
            }
            return {
                "n_total": len(rows),
                "n_exploits": n1,
                "n_benign": n0,
                "unique_exact_sql": len({r["sql"] for r in rows}),
                "unique_attack_skeletons": len(set(skels_a)),
                "unique_attack_families": len(set(fams_a)),
                "parser_dbms_disagreement": {
                    "same_dialect_disagreement_count": same_dis,
                    "same_dialect_disagreement_pct": round(same_dis / len(rows) * 100.0, 2),
                    "cross_dialect_disagreement_count": cross_dis,
                    "cross_dialect_disagreement_pct": round(cross_dis / len(rows) * 100.0, 2),
                    "by_predicate_class": dis_by_class,
                },
                "states": state_metrics,
                "paired_cluster_tests": paired_tests,
            }

        print("[V10-T3 4/4] Running Single-Pass Blind Confirmation across PG17 (N=300) & Live MySQL/SQLite (N=160)...", flush=True)
        dev_res = evaluate_json_corpus(dev_200)
        conf_pg_res = evaluate_json_corpus(conf_pg_300)
        conf_cross_res = evaluate_json_corpus(conf_cross_160)
        conf_all_res = evaluate_json_corpus(conf_460)

        df_ho = pd.read_csv(ROOT / "01_datasets" / "processed" / "test.csv", low_memory=False)
        yt_ho = df_ho["label"].astype(int).values
        yp_ho = np.array(
            [int(eng_s5_lite.inspect(q, d)["pred"]) for q, d in zip(df_ho["query"].fillna("").astype(str), df_ho["dialect"].fillna("postgresql").astype(str))],
            dtype=int,
        )
        tp_h = int(((yp_ho == 1) & (yt_ho == 1)).sum())
        fp_h = int(((yp_ho == 1) & (yt_ho == 0)).sum())
        fn_h = int(((yp_ho == 0) & (yt_ho == 1)).sum())
        tn_h = int(((yp_ho == 0) & (yt_ho == 0)).sum())
        ho_s5_nonreg = {
            "n": int(len(df_ho)),
            "tp": tp_h, "fp": fp_h, "fn": fn_h, "tn": tn_h,
            "f1": round((2 * tp_h) / max(1, 2 * tp_h + fp_h + fn_h), 6),
            "recall_pct": round(tp_h / (tp_h + fn_h) * 100.0, 4),
            "fpr_pct": round(fp_h / (fp_h + tn_h) * 100.0, 4),
        }

        assert sha256_file(j480_p) == j480_orig_sha, "Untouched j480 was modified!"
        assert sha256_file(conf_csv_p) == conf_pre_sha256, "Pre-locked Confirmation CSV was modified!"

    finally:
        subprocess.run(["docker", "rm", "-f", PG_CONTAINER, MY_CONTAINER], capture_output=True)

    log_t3 = {
        "status": "V10_T3_JSONB_5CLASS_DIFFERENTIAL_AND_CONFIRMATION_VERIFIED",
        "s5_freeze_timestamp_utc": s5_freeze_utc,
        "s5_frozen_guard_code_sha256": s5_frozen_sha256,
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "live_dbms_oracles": db_vers,
        "corpus_sha256_manifest": {
            "untouched_v102_j480_sha256": j480_orig_sha,
            "v10_jsonb_5class_dev_200_pg17_sha256": sha256_file(dev_csv_p),
            "v10_jsonb_5class_confirm_460_pre_locked_sha256": conf_pre_sha256,
        },
        "untouched_v102_j480_dedup_and_tsql_fp_audit": j480_dedup_audit,
        "untouched_v102_j480_parser_dbms_disagreement": j480_disagree,
        "dev_200_pg17_evaluation": dev_res,
        "confirm_300_pg17_evaluation": conf_pg_res,
        "confirm_160_live_mysql_sqlite_evaluation": conf_cross_res,
        "confirm_460_combined_livedbms_evaluation": conf_all_res,
        "s5_heldout_9920_non_regression": ho_s5_nonreg,
    }

    log_t3_p = LOGS / "v10_t3_jsonb_5class_differential_and_confirmation.json"
    raw_t3 = (json.dumps(log_t3, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    log_t3_p.write_bytes(raw_t3)

    compact = {
        "status": log_t3["status"],
        "log_sha256": sha256_bytes(raw_t3),
        "wall_time_sec": log_t3["wall_time_sec"],
        "live_dbms_oracles": db_vers,
        "s5_frozen_guard_code_sha256": s5_frozen_sha256,
        "corpus_sha256": log_t3["corpus_sha256_manifest"],
        "j480_dedup_and_tsql_fp_audit": j480_dedup_audit,
        "j480_parser_dbms_disagreement": j480_disagree,
        "dev_200_pg17_summary": {
            k: {"asr_pct": v["executable_asr_pct"], "byp": v["residual_bypasses"], "fpr_pct": v["benign_fpr_pct"], "routing": v["routing_breakdown_exploits"]}
            for k, v in dev_res["states"].items()
        },
        "confirm_300_pg17_disagreement": conf_pg_res["parser_dbms_disagreement"],
        "confirm_300_pg17_summary": {
            k: {
                "byp": v["residual_bypasses"],
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["benign_fpr_cp95_ci"],
                "routing": v["routing_breakdown_exploits"],
                "by_class": v["by_predicate_class"],
            }
            for k, v in conf_pg_res["states"].items()
        },
        "confirm_300_pg17_cluster_tests": conf_pg_res["paired_cluster_tests"],
        "confirm_460_combined_summary": {
            k: {
                "byp": v["residual_bypasses"],
                "asr_pct": v["executable_asr_pct"],
                "asr_ci": v["asr_cp95_ci"],
                "fpr_pct": v["benign_fpr_pct"],
                "fpr_ci": v["benign_fpr_cp95_ci"],
            }
            for k, v in conf_all_res["states"].items()
        },
        "confirm_460_cluster_tests": conf_all_res["paired_cluster_tests"],
        "s5_heldout_9920_non_regression": ho_s5_nonreg,
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
