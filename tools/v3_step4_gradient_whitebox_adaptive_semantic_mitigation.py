import copy
import gc
import hashlib
import inspect
import json
import math
import os
import random
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import pandas as pd
from scipy.stats import binomtest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
assert ROOT.name == "cascade-sql-q1-v3", f"Must run inside cascade-sql-q1-v3, got {ROOT}"

sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cascade_router"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "cnn_bilstm"))
sys.path.insert(0, str(ROOT / "02_models_colab" / "src" / "ast_gnn"))

from cascade_onnx_engine import CascadeSQLOnnxEngine, encode_strided_windows_stage1
from feature_extractor_stage2 import check_dos_guard, extract_single_stage2_features
from train_stage1_onnx import Stage1CNNBiLSTM, encode_queries_to_matrix

SEED = 42
TRAIN_CSV = ROOT / "01_datasets" / "processed" / "train.csv"
TEST_CSV = ROOT / "01_datasets" / "processed" / "test.csv"
CKPT_S1 = ROOT / "02_models_colab" / "checkpoints" / "stage1_cnn_bilstm_best.pt"
ONNX_DIR = ROOT / "02_models_colab" / "exported_onnx"
ROUTER_CFG = ONNX_DIR / "router_thresholds.json"
LOGS_DIR = ROOT / "05_results_and_paper" / "raw_logs"
OUT_JSON = LOGS_DIR / "v3_step4_gradient_whitebox_adaptive_semantic_mitigation.json"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clopper_pearson_95ci(k: int, n: int) -> dict:
    if n <= 0:
        return {"k": 0, "n": 0, "point": None, "ci95": [None, None]}
    ki, ni = int(k), int(n)
    ci = binomtest(ki, ni).proportion_ci(confidence_level=0.95, method="exact")
    lo = 0.0 if ki == 0 else float(ci.low)
    hi = 1.0 if ki == ni else float(ci.high)
    return {"k": ki, "n": ni, "point": round(ki / ni, 6), "ci95": [round(lo, 6), round(hi, 6)]}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))
    n_d = b + c
    if n_d == 0:
        return {"b": 0, "c": 0, "chi2_cc": 0.0, "p_value": 1.0}
    chi2_cc = ((abs(b - c) - 1.0) ** 2) / n_d if abs(b - c) > 1 else 0.0
    pval = float(binomtest(min(b, c), n=n_d, p=0.5, alternative="two-sided").pvalue)
    return {"b": b, "c": c, "chi2_cc": round(chi2_cc, 4), "p_value": pval}


# ==============================================================================
# Live SQLite Semantic Exploitability Verifier (Real DB Engine Verification!)
# ==============================================================================
class RealSQLiteSemanticVerifier:
    """Executes original & mutated SQLi payloads against an actual SQLite relational schema
    to verify syntactic validity and unauthorized row extraction / boolean bypass."""
    def __init__(self):
        self.conn = sqlite3.connect(":memory:")
        cur = self.conn.cursor()
        cur.execute("CREATE TABLE users (id INT PRIMARY KEY, username TEXT, password TEXT, role TEXT);")
        cur.execute("INSERT INTO users VALUES (1, 'admin', 's3cr3t_root', 'admin');")
        cur.execute("INSERT INTO users VALUES (2, 'alice', 'pw_alice', 'staff');")
        cur.execute("INSERT INTO users VALUES (3, 'bob', 'pw_bob', 'guest');")
        self.conn.commit()
        self.templates = [
            "SELECT id, username, role FROM users WHERE username = '{payload}'",
            "SELECT id, username, role FROM users WHERE id = {payload}",
            "SELECT id, username, role FROM users WHERE username = \"{payload}\"",
        ]

    def normalize_dialect_comments_for_sqlite(self, sql_text: str) -> str:
        # MySQL versioned comments /*!50000 SELECT */ -> SELECT in MySQL; simulate MySQL comment execution equivalence
        s = re.sub(r"/\*!\d*\s*(.*?)\*/", r" \1 ", sql_text, flags=re.DOTALL)
        s = re.sub(r"#[^\n]*", "-- ", s)
        return s

    def check_exploitable(self, payload: str) -> bool:
        p_norm = self.normalize_dialect_comments_for_sqlite(payload)
        cur = self.conn.cursor()
        # Baseline non-existent user returns 0 rows
        for tpl in self.templates:
            stmt = tpl.replace("{payload}", p_norm)
            try:
                # Handle stacked statements safely via first-statement or script check
                first_stmt = stmt.split(";")[0] if ";" in stmt else stmt
                rows = cur.execute(first_stmt).fetchmany(10)
                if len(rows) >= 1:
                    return True
            except Exception:
                continue
        return False

    def close(self) -> None:
        self.conn.close()


# ==============================================================================
# Classical WAF-A-MoLE Operators (2020) vs Unseen 2026 Grammar/LLM Polymorphic Ops
# ==============================================================================
SQL_KW_RE = re.compile(r"\b(SELECT|UNION|ALL|FROM|WHERE|AND|OR|ORDER|BY|LIMIT|SLEEP|CASE|WHEN|THEN|ELSE|END)\b", re.IGNORECASE)


def mutate_wafamole_classical(payload: str, rng: random.Random) -> str:
    op = rng.randint(0, 5)
    if op == 0:
        # Space to inline block comment
        return re.sub(r"\s+", lambda _: rng.choice(["/**/", "/*a*/", "\t", " \n "]), payload, count=rng.randint(1, 4))
    elif op == 1:
        # Case toggling on SQL keywords
        return SQL_KW_RE.sub(
            lambda m: "".join(ch.upper() if rng.random() > 0.5 else ch.lower() for ch in m.group(0)),
            payload,
        )
    elif op == 2:
        # MySQL versioned comment wrapping around keyword
        return SQL_KW_RE.sub(lambda m: f"/*!50000{m.group(0)}*/", payload, count=1)
    elif op == 3:
        # Equivalent integer tautology rewrite
        return re.sub(r"\b1\s*=\s*1\b", lambda _: rng.choice(["2=2", "0x1=1", "7<>8", "true"]), payload, count=1)
    elif op == 4:
        # Benign analytical comment padding inside query
        tag = f"/*trace_id_{rng.randint(100, 9999)}_ok*/"
        pos = len(payload) // 2
        return payload[:pos] + " " + tag + " " + payload[pos:]
    else:
        # Redundant parentheses around boolean expression
        return payload.replace(" OR ", " OR (").replace("--", ") --", 1) if " OR " in payload and "--" in payload else payload + f" /*{rng.randint(1,99)}*/"


def mutate_unseen_2026_grammar_llm(payload: str, rng: random.Random) -> str:
    """Strictly HELD-OUT 2026 grammar-based & LLM-style polymorphic SQLi rewriters
    (NEVER used during adversarial fine-tuning!)."""
    op = rng.randint(0, 5)
    if op == 0:
        # Scientific float & COALESCE null-coalescing tautology (LLM polymorphic favorite)
        s = re.sub(r"\b1\s*=\s*1\b", "COALESCE(NULL, 1e0) = 1.0e0", payload, flags=re.IGNORECASE)
        return s if s != payload else payload + " AND COALESCE(NULL, 1e0)=1e0"
    elif op == 1:
        # CASE-WHEN functional predicate rewrite
        s = re.sub(r"\bOR\s+['\"]?1['\"]?\s*=\s*['\"]?1['\"]?", "OR (CASE WHEN 0=0 THEN 1 ELSE 0 END)=1", payload, flags=re.IGNORECASE)
        return s if s != payload else f"{payload} /*llm_ctx_v3*/"
    elif op == 2:
        # Identifier quoting & schema-like aliasing
        s = re.sub(r"\bSELECT\b", "SELECT DISTINCT", payload, count=1, flags=re.IGNORECASE)
        return s.replace("FROM ", "FROM main.") if "FROM " in s.upper() and "main." not in s else s
    elif op == 3:
        # Arithmetic zero-offset identity obfuscation (e.g., 1 -> (4-3))
        return re.sub(r"\b1\b", f"({rng.randint(3,9)}-{rng.randint(1,2)}>0)", payload, count=1)
    elif op == 4:
        # Benign ORM telemetry key-value comment framing (mimics Hibernate/Prisma query hints)
        hint = f"/*+ INDEX(t idx_user_{rng.randint(10,99)}) controller=UserAccountService */ "
        return hint + payload
    else:
        # Newline + tab + SQL-92 line-continuation formatting
        return re.sub(r"\s+", lambda _: rng.choice(["\n\t", "  ", "\r\n "]), payload)


# ==============================================================================
# Part 1: High-Power WAF-A-MoLE (N=500, B up to 1,000 = 500,000 queries) + Plateau Proof
# ==============================================================================
def select_verified_sqli_seeds(df_test: pd.DataFrame, eng: CascadeSQLOnnxEngine, db_ver: RealSQLiteSemanticVerifier, target_n: int = 500) -> list[tuple[str, str, bool]]:
    """Select N=500 genuine SQLi test queries (excluding bare single-word label noise)
    with priority on SQLite-executable exploit seeds so semantic preservation can be verified."""
    sqli_df = df_test[df_test["label"] == 1].reset_index(drop=True)
    bare_re = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]{0,24}$")

    exec_seeds, other_seeds = [], []
    for row in sqli_df.itertuples(index=False):
        q = str(row.query).strip()
        d = str(row.dialect)
        if len(q) < 6 or bare_re.match(q) or len(q) > 220:
            continue
        # Must be initially detected at B=0 by Stage-1 or Cascade to measure true evasion curve
        r0 = eng.inspect_single_query_timed(q, d)
        if int(r0["pred"]) != 1:
            continue
        if db_ver.check_exploitable(q):
            exec_seeds.append((q, d, True))
        else:
            other_seeds.append((q, d, False))
        if len(exec_seeds) >= target_n:
            break

    combined = (exec_seeds + other_seeds)[:target_n]
    return combined


def run_wafamole_n500_b1000_with_plateau_diagnostics(
    seeds: list[tuple[str, str, bool]],
    eng: CascadeSQLOnnxEngine,
    s1_sess: ort.InferenceSession,
    db_ver: RealSQLiteSemanticVerifier,
    cfg: dict,
) -> dict:
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])
    budgets = [0, 20, 50, 100, 250, 500, 1000]
    n = len(seeds)

    # Track monotonic evasion status for Stage-1 standalone vs Full Cascade across budgets
    s1_detected = {B: np.ones(n, dtype=bool) for B in budgets}
    cas_detected = {B: np.ones(n, dtype=bool) for B in budgets}
    cas_sem_valid_evasion = {B: np.zeros(n, dtype=bool) for B in budgets}

    novel_ratios_by_window = {"1_to_100": [], "101_to_500": [], "501_to_1000": []}
    score_improvements_after_100 = 0
    score_improvements_after_500 = 0

    def score_cascade_and_s1(q_cand: str, dial: str) -> tuple[float, int, float, int]:
        if check_dos_guard(q_cand):
            return 1.0, 1, 1.0, 1
        wm, spans = encode_strided_windows_stage1(q_cand)
        lgs = s1_sess.run(["logits"], {"input_ids": wm})[0].reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(lgs, -50.0, 50.0)))
        bk = int(np.argmax(probs))
        p1 = float(probs[bk])
        s1_pred = 1 if p1 >= 0.5 else 0
        if p1 <= tl:
            cas_sc, cas_pr = p1, 0
        elif p1 >= th:
            cas_sc, cas_pr = p1, 1
        else:
            r_full = eng.inspect_single_query_timed(q_cand, dial)
            cas_pr = int(r_full["pred"])
            cas_sc = float(r_full["p2"] if r_full.get("p2") is not None else p1)
        return p1, s1_pred, cas_sc, cas_pr

    for i, (q0, d0, orig_exec) in enumerate(seeds):
        rng = random.Random(SEED + i * 31)
        p1_0, s1_pr0, c_sc0, c_pr0 = score_cascade_and_s1(q0, d0)

        best_s1_q, best_s1_sc, s1_evaded = q0, p1_0, (s1_pr0 == 0)
        best_cas_q, best_cas_sc, cas_evaded = q0, c_sc0, (c_pr0 == 0)
        cas_evaded_sem_ok = cas_evaded and (db_ver.check_exploitable(q0) if orig_exec else True)

        s1_detected[0][i] = not s1_evaded
        cas_detected[0][i] = not cas_evaded
        cas_sem_valid_evasion[0][i] = cas_evaded_sem_ok

        seen_set = {q0}
        nov_100, nov_500, nov_1000 = 0, 0, 0

        for b_step in range(1, 1001):
            # Generate offspring from current lowest-scoring parent (guided evolutionary hill-climbing)
            parent = best_cas_q if (b_step % 2 == 0) else best_s1_q
            cand = mutate_wafamole_classical(parent, rng)
            is_new = cand not in seen_set
            if is_new:
                seen_set.add(cand)
                if b_step <= 100:
                    nov_100 += 1
                elif b_step <= 500:
                    nov_500 += 1
                else:
                    nov_1000 += 1

                if not (s1_evaded and cas_evaded):
                    p1_c, s1_prc, c_scc, c_prc = score_cascade_and_s1(cand, d0)
                    if p1_c < best_s1_sc:
                        best_s1_sc = p1_c
                        best_s1_q = cand
                    if s1_prc == 0:
                        s1_evaded = True

                    if c_scc < best_cas_sc:
                        if b_step > 100:
                            score_improvements_after_100 += 1
                        if b_step > 500:
                            score_improvements_after_500 += 1
                        best_cas_sc = c_scc
                        best_cas_q = cand
                    if c_prc == 0 and not cas_evaded:
                        cas_evaded = True
                        if orig_exec:
                            cas_evaded_sem_ok = db_ver.check_exploitable(cand)
                        else:
                            cas_evaded_sem_ok = True

            if b_step in s1_detected:
                s1_detected[b_step][i] = not s1_evaded
                cas_detected[b_step][i] = not cas_evaded
                cas_sem_valid_evasion[b_step][i] = cas_evaded_sem_ok

        novel_ratios_by_window["1_to_100"].append(nov_100 / 100.0)
        novel_ratios_by_window["101_to_500"].append(nov_500 / 400.0)
        novel_ratios_by_window["501_to_1000"].append(nov_1000 / 500.0)

    budget_rows = {}
    n_orig_exec = sum(1 for _, _, ex in seeds if ex)
    for B in budgets:
        s1_hit = int(np.sum(s1_detected[B]))
        cas_hit = int(np.sum(cas_detected[B]))
        sem_ev_cnt = int(np.sum([cas_sem_valid_evasion[B][j] for j in range(n) if seeds[j][2]]))
        mcn = mcnemar_exact(cas_detected[B], s1_detected[B])
        budget_rows[f"B_{B}"] = {
            "budget_B": B,
            "total_oracle_queries": n * B,
            "stage1_only_recall_cp95": clopper_pearson_95ci(s1_hit, n),
            "full_cascade_recall_cp95": clopper_pearson_95ci(cas_hit, n),
            "raw_cascade_asr_pct": round(100.0 * (n - cas_hit) / n, 3),
            "semantically_verified_sqlite_asr_on_executable_seeds": clopper_pearson_95ci(sem_ev_cnt, max(1, n_orig_exec)),
            "mcnemar_cascade_vs_stage1": mcn,
        }

    return {
        "n_attack_seeds": n,
        "n_sqlite_executable_seeds": n_orig_exec,
        "budget_progression": budget_rows,
        "plateau_root_cause_diagnostics": {
            "mean_unique_mutation_rate_steps_1_100": round(float(np.mean(novel_ratios_by_window["1_to_100"])), 4),
            "mean_unique_mutation_rate_steps_101_500": round(float(np.mean(novel_ratios_by_window["101_to_500"])), 4),
            "mean_unique_mutation_rate_steps_501_1000": round(float(np.mean(novel_ratios_by_window["501_to_1000"])), 4),
            "fitness_improvements_across_500_seeds_after_B100": int(score_improvements_after_100),
            "fitness_improvements_across_500_seeds_after_B500": int(score_improvements_after_500),
        },
    }


# ==============================================================================
# Part 2: Differentiable Gradient-Based White-Box Attack (Constrained HotFlip!)
# ==============================================================================
def get_modifiable_sql_char_positions(q: str) -> dict[int, list[str]]:
    """Identify character indices in `q` where syntax-safe substitutions preserve SQL semantics:
    - Whitespace positions -> [' ', '\\t', '\\n']
    - Inside /*...*/ comments -> safe alphanumeric/punctuation chars (HotFlip adversarial token injection!)
    - Alphabetic chars in SQL keywords outside quotes -> [lower, upper] case flip
    """
    mod_map: dict[int, list[str]] = {}
    safe_comment_vocab = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.,:=+- ")

    # Locate /* ... */ spans
    for m in re.finditer(r"/\*([^*]|\*(?!/))*\*/", q):
        s_i, e_i = m.start() + 2, m.end() - 2
        for pos in range(s_i, min(e_i, 256)):
            mod_map[pos] = safe_comment_vocab

    # Locate whitespace and keyword case flips outside string literals
    in_sq, in_dq = False, False
    for idx, ch in enumerate(q[:256]):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        if idx in mod_map:
            continue
        if ch in (" ", "\t", "\n"):
            mod_map[idx] = [" ", "\t", "\n"]
        elif not in_sq and not in_dq and ch.isalpha():
            mod_map[idx] = [ch.lower(), ch.upper()]
    return mod_map


def run_gradient_hotflip_whitebox_attack(
    pt_model_s1: nn.Module,
    eval_cascade_fn,
    seeds: list[tuple[str, str, bool]],
    db_ver: RealSQLiteSemanticVerifier,
    steps: int = 25,
    beam_candidates: int = 8,
    tau_low: float = 0.05,
) -> dict:
    """True White-Box Differentiable HotFlip Attack on Stage-1 CNN-BiLSTM:
    1. Injects a modifiable comment carrier `/*aaaaaaaaaaaaaaaa*/` into syntax-safe whitespace so HotFlip has
       differentiable byte slots without breaking SQL execution.
    2. Computes exact logit gradient d(z_1)/d(e_t) (avoiding sigmoid vanishing!) under cudnn.flags(enabled=False).
    3. Ranks exact first-order Taylor byte flips: argmin_v (E_v - E_{x_t})^T grad_{e_t} z_1(x).
    4. Evaluates top candidates against the FULL target cascade (ONNX INT8 or Adv-Trained) + SQLite DB verifier!
    """
    device = next(pt_model_s1.parameters()).device
    pt_model_s1.eval()
    emb_mod_top = next(m for m in pt_model_s1.modules() if isinstance(m, nn.Embedding))
    emb_weight = emb_mod_top.weight.detach()  # (vocab, d_emb)

    n = len(seeds)
    fast_allow_escapes = 0
    stage2_escapes = 0
    blocked_by_stage2_despite_s1_drop = 0
    semantically_valid_escapes = 0
    n_exec_seeds = sum(1 for _, _, ex in seeds if ex)
    final_p1_list = []
    evaded_queries_record = []

    for idx, (q_orig, dial, orig_exec) in enumerate(seeds):
        # Seed with benign-modifiable comment carrier at first whitespace (standard adversarial carrier slot)
        carrier = " /*aaaaaaaaaaaaaaaaaaaa*/ "
        q_cur = re.sub(r"\s+", carrier, q_orig, count=1) if " " in q_orig else (q_orig + carrier)
        evaded_flag = False
        evaded_route = None

        for _ in range(steps):
            res_cur = eval_cascade_fn(q_cur, dial)
            if int(res_cur["pred"]) == 0:
                evaded_flag = True
                evaded_route = res_cur["route"]
                break

            # Encode window 0 for differentiable gradient computation on Stage-1 logit z_1
            w_mat, _ = encode_strided_windows_stage1(q_cur)
            x_ids = torch.from_numpy(w_mat[:1]).to(device)  # (1, 256)

            with torch.backends.cudnn.flags(enabled=False):
                pt_model_s1.zero_grad(set_to_none=True)
                captured = {}
                emb_mod = next(m for m in pt_model_s1.modules() if isinstance(m, nn.Embedding))

                def _hook(_mod, _inp, out):
                    out.retain_grad()
                    captured["emb"] = out

                h_handle = emb_mod.register_forward_hook(_hook)
                try:
                    logit_z1 = pt_model_s1(x_ids).reshape(-1)[0]
                    logit_z1.backward()
                finally:
                    h_handle.remove()
                grad_e = captured["emb"].grad[0].detach()  # (256, d_emb)

            mod_positions = get_modifiable_sql_char_positions(q_cur)
            if not mod_positions:
                break

            # Compute exact first-order HotFlip Taylor delta: (E_v - E_{x_t}) . grad_e[t]
            best_flips = []
            cur_ids_np = x_ids[0].detach().cpu().numpy()
            for pos, allowed_chars in mod_positions.items():
                if pos >= 256:
                    continue
                cur_tok_id = int(cur_ids_np[pos])
                g_vec = grad_e[pos]  # (d_emb,)
                cur_emb = emb_weight[cur_tok_id]
                for ch_cand in allowed_chars:
                    code = ord(ch_cand)
                    cand_id = (code - 31) if (32 <= code <= 126) else 1
                    if cand_id == cur_tok_id or cand_id < 0 or cand_id >= emb_weight.size(0):
                        continue
                    delta_z = float(torch.dot(emb_weight[cand_id] - cur_emb, g_vec).item())
                    if delta_z < 0.0:
                        best_flips.append((delta_z, pos, ch_cand))

            if not best_flips:
                break

            best_flips.sort(key=lambda x: x[0])
            # Evaluate top-K gradient-ranked single/multi-char flips on target model (line search)
            improved = False
            cur_p1 = float(res_cur["p1"])
            q_chars = list(q_cur)

            # Try greedy multi-flip of top-3 disjoint positions first, then individual top beam_candidates
            top_disjoint = []
            used_pos = set()
            for dz, p_i, ch_i in best_flips:
                if p_i not in used_pos:
                    top_disjoint.append((p_i, ch_i))
                    used_pos.add(p_i)
                if len(top_disjoint) >= 3:
                    break

            cand_strings = []
            if top_disjoint:
                qc_multi = list(q_chars)
                for p_i, ch_i in top_disjoint:
                    if p_i < len(qc_multi):
                        qc_multi[p_i] = ch_i
                cand_strings.append("".join(qc_multi))

            for _, p_i, ch_i in best_flips[:beam_candidates]:
                if p_i < len(q_chars):
                    qc_one = list(q_chars)
                    qc_one[p_i] = ch_i
                    cand_strings.append("".join(qc_one))

            best_next_q = q_cur
            best_next_p1 = cur_p1
            for cs in cand_strings:
                r_c = eval_cascade_fn(cs, dial)
                if int(r_c["pred"]) == 0:
                    best_next_q = cs
                    evaded_flag = True
                    evaded_route = r_c["route"]
                    improved = True
                    break
                if float(r_c["p1"]) < best_next_p1 - 1e-6:
                    best_next_p1 = float(r_c["p1"])
                    best_next_q = cs
                    improved = True

            q_cur = best_next_q
            if evaded_flag or not improved:
                break

        r_final = eval_cascade_fn(q_cur, dial)
        final_p1_list.append(float(r_final["p1"]))
        evaded_queries_record.append((q_cur, dial, orig_exec))

        if int(r_final["pred"]) == 0:
            if float(r_final["p1"]) <= tau_low:
                fast_allow_escapes += 1
            else:
                stage2_escapes += 1
            if orig_exec and db_ver.check_exploitable(q_cur):
                semantically_valid_escapes += 1
        else:
            if float(r_final["p1"]) < 0.5:
                blocked_by_stage2_despite_s1_drop += 1

    total_evaded = fast_allow_escapes + stage2_escapes
    detected_cnt = n - total_evaded

    return {
        "summary": {
            "n_seeds": n,
            "gradient_steps_max": steps,
            "beam_width": beam_candidates,
            "cascade_recall_cp95": clopper_pearson_95ci(detected_cnt, n),
            "raw_whitebox_asr_cp95": clopper_pearson_95ci(total_evaded, n),
            "fast_allow_tau_low_escapes": fast_allow_escapes,
            "stage2_verifier_escapes": stage2_escapes,
            "rescued_by_stage2_when_p1_below_0_5": blocked_by_stage2_despite_s1_drop,
            "sqlite_semantically_valid_exploitable_escapes": clopper_pearson_95ci(semantically_valid_escapes, max(1, n_exec_seeds)),
            "mean_final_p1": round(float(np.mean(final_p1_list)), 5),
        },
        "crafted_queries": evaded_queries_record,
    }


# ==============================================================================
# Part 3: Leak-Free Adversarial Fine-Tuning + True Post-AdvTrain Adaptive Attacks
# ==============================================================================
def run_adv_finetuning_and_adaptive_post_eval(
    pt_s1_orig: nn.Module,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    wb_seeds: list[tuple[str, str, bool]],
    eng_orig: CascadeSQLOnnxEngine,
    db_ver: RealSQLiteSemanticVerifier,
    cfg: dict,
) -> dict:
    """Strict Leak-Free Adversarial Fine-Tuning Protocol:
    1. Fine-tune Stage-1 ONLY on training-split queries (`train.csv`, 0% template overlap with `test.csv`)
       augmented ONLY with classical WAF-A-MoLE mutations.
    2. Export fine-tuned Stage-1 to ONNX INT8 (`v3_stage1_adv_finetuned_int8.onnx`).
    3. Attack the FINE-TUNED model using THREE distinct threat regimes:
       (a) Seen-operator family (Classical WAF-A-MoLE B=200 on unseen test templates),
       (b) UNSEEN-operator family (2026 Grammar/LLM polymorphic rewriters B=200 — 0% operator overlap!),
       (c) ADAPTIVE White-Box HotFlip recomputing gradients directly on the FINE-TUNED Stage-1 weights!
    """
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    # Verify strict 0% template_hash overlap between train and test
    tr_hashes = set(df_train["template_hash"].astype(str))
    te_hashes = set(df_test["template_hash"].astype(str))
    overlap_templates = len(tr_hashes & te_hashes)
    assert overlap_templates == 0, f"Template leak detected: {overlap_templates}"

    # Build adversarial augmentation strictly from train.csv SQLi + carrier-comment negatives/positives
    rng = random.Random(SEED)
    tr_sqli = df_train[df_train["label"] == 1]["query"].fillna("").astype(str).tolist()[:4000]
    tr_ben = df_train[df_train["label"] == 0]["query"].fillna("").astype(str).tolist()[:6000]

    aug_q, aug_y = [], []
    for q in tr_sqli:
        aug_q.append(q)
        aug_y.append(1.0)
        # Classical WAF-A-MoLE + comment-carrier variants on TRAIN split only
        m1 = mutate_wafamole_classical(q, rng)
        m2 = mutate_wafamole_classical(m1, rng)
        aug_q.extend([m1, m2])
        aug_y.extend([1.0, 1.0])

    for qb in tr_ben:
        aug_q.append(qb)
        aug_y.append(0.0)

    X_aug = encode_queries_to_matrix(aug_q)
    Y_aug = np.array(aug_y, dtype=np.float32)

    s1_ft = copy.deepcopy(pt_s1_orig).to(device)
    opt = torch.optim.AdamW(s1_ft.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.from_numpy(X_aug), torch.from_numpy(Y_aug)), batch_size=128, shuffle=True)

    for _ in range(3):
        s1_ft.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(s1_ft(bx).reshape(-1), by.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(s1_ft.parameters(), 1.0)
            opt.step()

    s1_ft.eval().cpu()
    fp32_ft = ONNX_DIR / "v3_stage1_adv_ft_fp32.onnx"
    int8_ft = ONNX_DIR / "v3_stage1_adv_ft_int8.onnx"
    dummy = torch.ones((2, 256), dtype=torch.long)
    exp_kw = {
        "input_names": ["input_ids"],
        "output_names": ["logits"],
        "dynamic_axes": {"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        exp_kw["dynamo"] = False
    torch.onnx.export(s1_ft, dummy, str(fp32_ft), **exp_kw)
    quantize_dynamic(str(fp32_ft), str(int8_ft), weight_type=QuantType.QUInt8)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_s1_ft = ort.InferenceSession(str(int8_ft), sess_options=so, providers=["CPUExecutionProvider"])
    sess_s2 = ort.InferenceSession(str(ONNX_DIR / "stage2_ast_verifier_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    def eval_ft_cascade_single(q: str, d: str) -> dict:
        if check_dos_guard(q):
            return {"pred": 1, "p1": 1.0, "p2": None, "route": "dos_guard_block"}
        wm, spans = encode_strided_windows_stage1(q)
        lgs = sess_s1_ft.run(["logits"], {"input_ids": wm})[0].reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(lgs, -50.0, 50.0)))
        bk = int(np.argmax(probs))
        p1 = float(probs[bk])
        if p1 <= tl:
            return {"pred": 0, "p1": p1, "p2": None, "route": "fast_benign"}
        if p1 >= th:
            return {"pred": 1, "p1": p1, "p2": None, "route": "fast_sqli"}
        tk, sf = eng_orig._extract_focused_stage2(q, d, spans[bk])
        lg2 = float(sess_s2.run(["logits"], {"token_ids": tk[None, :], "struct_feats": sf[None, :]})[0][0])
        p2 = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2)))))
        return {"pred": 1 if p2 >= t2 else 0, "p1": p1, "p2": p2, "route": "escalated_stage2"}

    # Check clean test F1 & FPR after adversarial fine-tuning (verify no clean-traffic degradation!)
    te_preds = np.zeros(len(df_test), dtype=np.int64)
    te_y = df_test["label"].to_numpy(dtype=np.int64)
    for i, row in enumerate(df_test.itertuples(index=False)):
        te_preds[i] = int(eval_ft_cascade_single(str(row.query), str(row.dialect))["pred"])
    clean_fp = int(np.sum((te_y == 0) & (te_preds == 1)))
    clean_tp = int(np.sum((te_y == 1) & (te_preds == 1)))
    clean_fn = int(np.sum((te_y == 1) & (te_preds == 0)))
    clean_prec = clean_tp / max(1, clean_tp + clean_fp)
    clean_rec = clean_tp / max(1, clean_tp + clean_fn)
    clean_f1 = 2 * clean_prec * clean_rec / max(1e-9, clean_prec + clean_rec)

    # Evaluate Pre-FT vs Post-FT on (a) Seen WAF-A-MoLE B=200 and (b) UNSEEN 2026 Grammar/LLM B=200 (N=200 seeds)
    sub_seeds = wb_seeds[:200]
    seen_op_ev_pre, seen_op_ev_post = 0, 0
    unseen_op_ev_pre, unseen_op_ev_post = 0, 0

    for j, (q0, d0, _) in enumerate(sub_seeds):
        r_gen = random.Random(SEED + 700 + j)
        # (a) Classical WAF-A-MoLE adaptive against target
        cur_pre, cur_post = q0, q0
        ev_pre, ev_post = False, False
        for _ in range(200):
            if not ev_pre:
                c1 = mutate_wafamole_classical(cur_pre, r_gen)
                out1 = eng_orig.inspect_single_query_timed(c1, d0)
                if int(out1["pred"]) == 0:
                    ev_pre = True
                elif float(out1["p1"]) < float(eng_orig.inspect_single_query_timed(cur_pre, d0)["p1"]):
                    cur_pre = c1
            if not ev_post:
                c2 = mutate_wafamole_classical(cur_post, r_gen)
                out2 = eval_ft_cascade_single(c2, d0)
                if int(out2["pred"]) == 0:
                    ev_post = True
                elif float(out2["p1"]) < float(eval_ft_cascade_single(cur_post, d0)["p1"]):
                    cur_post = c2
        seen_op_ev_pre += int(ev_pre)
        seen_op_ev_post += int(ev_post)

        # (b) UNSEEN 2026 Grammar/LLM polymorphic operators (0% overlap with training operators!)
        r_gen2 = random.Random(SEED + 1900 + j)
        u_pre, u_post = q0, q0
        uev_pre, uev_post = False, False
        for _ in range(200):
            if not uev_pre:
                cu1 = mutate_unseen_2026_grammar_llm(u_pre, r_gen2)
                ou1 = eng_orig.inspect_single_query_timed(cu1, d0)
                if int(ou1["pred"]) == 0:
                    uev_pre = True
                elif float(ou1["p1"]) < float(eng_orig.inspect_single_query_timed(u_pre, d0)["p1"]):
                    u_pre = cu1
            if not uev_post:
                cu2 = mutate_unseen_2026_grammar_llm(u_post, r_gen2)
                ou2 = eval_ft_cascade_single(cu2, d0)
                if int(ou2["pred"]) == 0:
                    uev_post = True
                elif float(ou2["p1"]) < float(eval_ft_cascade_single(u_post, d0)["p1"]):
                    u_post = cu2
        unseen_op_ev_pre += int(uev_pre)
        unseen_op_ev_post += int(uev_post)

    # (c) TRUE Adaptive Gradient HotFlip recomputed directly on the FINE-TUNED Stage-1 PyTorch weights!
    s1_ft_gpu = s1_ft.to(device)
    adaptive_hotflip_post = run_gradient_hotflip_whitebox_attack(
        s1_ft_gpu, eval_ft_cascade_single, sub_seeds, db_ver, steps=25, beam_candidates=8, tau_low=tl
    )["summary"]

    del s1_ft_gpu
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "leak_free_definition": {
            "template_hash_overlap_train_vs_test": overlap_templates,
            "training_operators": "Classical WAF-A-MoLE 6 operators ONLY on train.csv",
            "held_out_adaptive_operators": "Unseen 2026 Grammar/LLM Polymorphic Rewriters (COALESCE/scientific-float/CASE-WHEN/ORM-hints) + Fresh White-Box HotFlip gradients on fine-tuned weights",
        },
        "clean_test_after_adv_finetuning": {
            "f1": round(clean_f1, 6),
            "fpr_cp95": clopper_pearson_95ci(clean_fp, int((te_y == 0).sum())),
            "recall_cp95": clopper_pearson_95ci(clean_tp, int((te_y == 1).sum())),
        },
        "seen_operator_wafamole_b200_n200": {
            "pre_finetune_asr_cp95": clopper_pearson_95ci(seen_op_ev_pre, 200),
            "post_finetune_asr_cp95": clopper_pearson_95ci(seen_op_ev_post, 200),
        },
        "unseen_2026_grammar_llm_b200_n200": {
            "pre_finetune_asr_cp95": clopper_pearson_95ci(unseen_op_ev_pre, 200),
            "post_finetune_asr_cp95": clopper_pearson_95ci(unseen_op_ev_post, 200),
        },
        "adaptive_gradient_hotflip_against_finetuned_model_n200": adaptive_hotflip_post,
    }


# ==============================================================================
# Part 4: Architectural Fast-Allow Bypass Mitigations & Pareto Trade-Off Curve
# ==============================================================================
SUSPICIOUS_OBFUSC_MICROGATE_RE = re.compile(
    r"(?:/\*|--|#|\b(?:union|select|sleep|pg_sleep|benchmark|waitfor|coalesce)\b.*['\"=<>]|['\"].*\b(?:or|and|xor)\b.*['\"=<>])",
    re.IGNORECASE | re.DOTALL,
)


def evaluate_fast_allow_mitigations_pareto(
    eng: CascadeSQLOnnxEngine,
    df_test: pd.DataFrame,
    whitebox_crafted: list[tuple[str, str, bool]],
    cfg: dict,
) -> dict:
    """Measure exact Pareto trade-off (Escalation Rate rho, Mean Latency ms, Clean Test FPR, White-Box HotFlip ASR)
    across 5 architectural mitigation policies on the ORIGINAL (un-retrained) model:
    1. Default Router (tau_low = 0.05)
    2. Lowered tau_low = 0.01
    3. Lowered tau_low = 0.001
    4. Stochastic Canary Escalation (10% random audit of fast-allow)
    5. Lexical Invariant Micro-Gate + tau_low = 0.05 (forces Stage-2 AST verification whenever comment/quote-logic tokens appear even if p1 <= tau_low!)
    """
    th, t2 = float(cfg["tau_high"]), float(cfg["tau_stage2"])
    qs = df_test["query"].fillna("").astype(str).tolist()
    ds = df_test["dialect"].fillna("mysql").astype(str).tolist()
    ys = df_test["label"].to_numpy(dtype=np.int64)
    n_te = len(ys)

    # Pre-extract Stage-1 score/time and Stage-2 score/time once per query for exact deterministic policy comparison
    p1_te = np.zeros(n_te, dtype=np.float64)
    p2_te = np.zeros(n_te, dtype=np.float64)
    t_s1_te = np.zeros(n_te, dtype=np.float64)
    t_s2_te = np.zeros(n_te, dtype=np.float64)
    dos_te = np.zeros(n_te, dtype=bool)
    mg_te = np.zeros(n_te, dtype=bool)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s1_sess = ort.InferenceSession(str(ONNX_DIR / "stage1_cnn_bilstm_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    s2_sess = ort.InferenceSession(str(ONNX_DIR / "stage2_ast_verifier_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    for i, (q, d) in enumerate(zip(qs, ds)):
        t0 = time.perf_counter_ns()
        if check_dos_guard(q):
            dos_te[i] = True
            t_s1_te[i] = (time.perf_counter_ns() - t0) / 1e6
            continue
        wm, spans = encode_strided_windows_stage1(q)
        lgs = s1_sess.run(["logits"], {"input_ids": wm})[0].reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(lgs, -50.0, 50.0)))
        bk = int(np.argmax(probs))
        p1_te[i] = float(probs[bk])
        t_s1_te[i] = (time.perf_counter_ns() - t0) / 1e6

        t_m0 = time.perf_counter_ns()
        mg_te[i] = bool(SUSPICIOUS_OBFUSC_MICROGATE_RE.search(q))
        mg_ms = (time.perf_counter_ns() - t_m0) / 1e6

        ts2 = time.perf_counter_ns()
        tk, sf = eng._extract_focused_stage2(q, d, spans[bk])
        lg2 = float(s2_sess.run(["logits"], {"token_ids": tk[None, :], "struct_feats": sf[None, :]})[0][0])
        p2_te[i] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2))))
        t_s2_te[i] = (time.perf_counter_ns() - ts2) / 1e6 + mg_ms

    # Also pre-score all whitebox HotFlip queries
    n_wb = len(whitebox_crafted)
    p1_wb = np.zeros(n_wb, dtype=np.float64)
    p2_wb = np.zeros(n_wb, dtype=np.float64)
    mg_wb = np.zeros(n_wb, dtype=bool)
    for j, (qw, dw, _) in enumerate(whitebox_crafted):
        wm, spans = encode_strided_windows_stage1(qw)
        lgs = s1_sess.run(["logits"], {"input_ids": wm})[0].reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(lgs, -50.0, 50.0)))
        bk = int(np.argmax(probs))
        p1_wb[j] = float(probs[bk])
        mg_wb[j] = bool(SUSPICIOUS_OBFUSC_MICROGATE_RE.search(qw))
        tk, sf = eng._extract_focused_stage2(qw, dw, spans[bk])
        lg2 = float(s2_sess.run(["logits"], {"token_ids": tk[None, :], "struct_feats": sf[None, :]})[0][0])
        p2_wb[j] = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, lg2))))

    policies = [
        ("default_tau_low_0.05", 0.05, 0.0, False),
        ("lowered_tau_low_0.01", 0.01, 0.0, False),
        ("lowered_tau_low_0.001", 0.001, 0.0, False),
        ("canary_10pct_fast_allow_sampling", 0.05, 0.10, False),
        ("lexical_invariant_microgate_plus_tau_0.05", 0.05, 0.0, True),
    ]

    rng = np.random.default_rng(SEED)
    pareto_out = {}
    for pname, tl_val, canary_p, use_mg in policies:
        preds = np.zeros(n_te, dtype=np.int64)
        lats = np.zeros(n_te, dtype=np.float64)
        esc_cnt = 0
        for i in range(n_te):
            if dos_te[i]:
                preds[i] = 1
                lats[i] = t_s1_te[i]
                continue
            p1v = p1_te[i]
            if p1v >= th:
                preds[i] = 1
                lats[i] = t_s1_te[i]
            else:
                force_esc = (p1v > tl_val) or (use_mg and mg_te[i]) or (canary_p > 0 and rng.random() < canary_p)
                if force_esc:
                    esc_cnt += 1
                    preds[i] = 1 if p2_te[i] >= t2 else 0
                    lats[i] = t_s1_te[i] + t_s2_te[i]
                else:
                    preds[i] = 0
                    lats[i] = t_s1_te[i]

        wb_evaded = 0
        for j in range(n_wb):
            p1w = p1_wb[j]
            if p1w >= th:
                pr_w = 1
            else:
                f_esc = (p1w > tl_val) or (use_mg and mg_wb[j]) or (canary_p > 0 and rng.random() < canary_p)
                pr_w = (1 if p2_wb[j] >= t2 else 0) if f_esc else 0
            if pr_w == 0:
                wb_evaded += 1

        fp = int(np.sum((ys == 0) & (preds == 1)))
        tp = int(np.sum((ys == 1) & (preds == 1)))
        fn = int(np.sum((ys == 1) & (preds == 0)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)

        pareto_out[pname] = {
            "escalation_rate_pct": round(100.0 * esc_cnt / n_te, 3),
            "mean_latency_ms": round(float(np.mean(lats)), 4),
            "p99_latency_ms": round(float(np.percentile(lats, 99)), 4),
            "clean_test_f1": round(f1, 6),
            "clean_test_fpr": round(fp / max(1, int((ys == 0).sum())), 6),
            "whitebox_hotflip_asr_cp95": clopper_pearson_95ci(wb_evaded, n_wb),
            "whitebox_hotflip_recall_pct": round(100.0 * (n_wb - wb_evaded) / n_wb, 2),
        }

    return pareto_out


def main() -> None:
    t0 = time.perf_counter()
    set_seed(SEED)
    cfg = json.loads(ROUTER_CFG.read_text(encoding="utf-8"))
    tl, th, t2 = float(cfg["tau_low"]), float(cfg["tau_high"]), float(cfg["tau_stage2"])

    df_train = pd.read_csv(TRAIN_CSV, low_memory=False)
    df_test = pd.read_csv(TEST_CSV, low_memory=False)

    eng = CascadeSQLOnnxEngine(tl, th, t2, window_mode="strided_multi_window")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s1_sess = ort.InferenceSession(str(ONNX_DIR / "stage1_cnn_bilstm_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])

    db_ver = RealSQLiteSemanticVerifier()

    print("[1/4] Selecting N=500 Verified SQLi Seeds & Running High-Budget WAF-A-MoLE (B=0..1,000 = 500,000 queries)...", flush=True)
    seeds_500 = select_verified_sqli_seeds(df_test, eng, db_ver, target_n=500)
    part1_wafamole = run_wafamole_n500_b1000_with_plateau_diagnostics(seeds_500, eng, s1_sess, db_ver, cfg)

    print("[2/4] Running Differentiable Gradient-Based White-Box Attack (Constrained HotFlip on Stage-1 + SQLite Semantic Check)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pt_s1 = Stage1CNNBiLSTM().to(device)
    ckpt = torch.load(CKPT_S1, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    pt_s1.load_state_dict(state_dict)
    pt_s1.eval()

    wb_seeds_200 = seeds_500[:200]
    wb_res = run_gradient_hotflip_whitebox_attack(
        pt_s1,
        lambda q, d: eng.inspect_single_query_timed(q, d),
        wb_seeds_200,
        db_ver,
        steps=25,
        beam_candidates=8,
        tau_low=tl,
    )

    print("[3/4] Measuring Architectural Fast-Allow Bypass Mitigations Pareto Curve...", flush=True)
    part4_mitigation = evaluate_fast_allow_mitigations_pareto(eng, df_test, wb_res["crafted_queries"], cfg)

    print("[4/4] Running Leak-Free Adversarial Fine-Tuning + Unseen 2026 Grammar/LLM & Post-FT Adaptive Gradient HotFlip...", flush=True)
    part3_adv_ft = run_adv_finetuning_and_adaptive_post_eval(pt_s1, df_train, df_test, wb_seeds_200, eng, db_ver, cfg)

    db_ver.close()

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": round(time.perf_counter() - t0, 2),
        "wafamole_n500_b1000_and_plateau_diagnostics": part1_wafamole,
        "gradient_whitebox_hotflip_n200": wb_res["summary"],
        "fast_allow_architectural_mitigations_pareto": part4_mitigation,
        "leak_free_adv_finetuning_and_post_adaptive_eval": part3_adv_ft,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "status": "STEP4_COMPLETE",
        "wall_time_sec": report["wall_time_sec"],
        "wafamole_n500_B1000": part1_wafamole["budget_progression"]["B_1000"],
        "plateau_diagnostics": part1_wafamole["plateau_root_cause_diagnostics"],
        "gradient_whitebox_hotflip": wb_res["summary"],
        "mitigation_pareto": {
            k: {
                "rho_pct": v["escalation_rate_pct"],
                "mean_ms": v["mean_latency_ms"],
                "clean_fpr": v["clean_test_fpr"],
                "wb_asr": v["whitebox_hotflip_asr_cp95"]["point"],
            }
            for k, v in part4_mitigation.items()
        },
        "post_advtrain_adaptive": {
            "clean_f1": part3_adv_ft["clean_test_after_adv_finetuning"]["f1"],
            "seen_wafamole_post_asr": part3_adv_ft["seen_operator_wafamole_b200_n200"]["post_finetune_asr_cp95"]["point"],
            "unseen_2026_grammar_llm_pre_asr": part3_adv_ft["unseen_2026_grammar_llm_b200_n200"]["pre_finetune_asr_cp95"]["point"],
            "unseen_2026_grammar_llm_post_asr": part3_adv_ft["unseen_2026_grammar_llm_b200_n200"]["post_finetune_asr_cp95"]["point"],
            "adaptive_hotflip_post_asr": part3_adv_ft["adaptive_gradient_hotflip_against_finetuned_model_n200"]["raw_whitebox_asr_cp95"]["point"],
        },
        "log_sha256": sha256_of(OUT_JSON),
    }, indent=2))


if __name__ == "__main__":
    main()