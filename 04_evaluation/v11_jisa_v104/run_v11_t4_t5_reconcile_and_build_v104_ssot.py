"""
V11-T4 & V11-T5 (v1.0.4-jisa):
  1. Critique 3.5 Reconciliation: Unified Adversarial Campaign & Attack-Budget Matrix.
  2. Critique 3.6 Reconciliation: Multi-Worker Scaling Benchmark Parameter Matrix.
  3. Exact Line-Level Inspection of `main.tex`, `supplementary.tex`, and Table 14.
  4. Unified `v1.0.4-jisa` Master SSOT Ledger (`v11_master_ssot_v104.json`) &
     Auto-Generated LaTeX Macros (`v11_v104_ssot_macros.tex`).
"""
import datetime
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(r"E:\TeachPree\Research_Academic_Services\cascade-sql-q1-v7")
PAPER = ROOT / "05_results_and_paper"
MANU = PAPER / "manuscript"
LOGS = PAPER / "raw_logs"
TABS_V6 = PAPER / "tables_latex_v6"
TABS_V8 = PAPER / "tables_latex_v8"
PUB = ROOT / "01_datasets" / "blind_v8_public_release"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def fmt_pct(val: float, dec: int = 2) -> str:
    return f"{float(val):.{dec}f}\\%"


def main() -> None:
    t0 = time.perf_counter()
    print("[V11-T4..T5 1/4] Loading Verified Raw Logs for Adversarial Budget & Multi-Worker Reconciliation...", flush=True)

    v10_t2 = load_json(LOGS / "v10_t2_error_taxonomy_cluster_stats_and_confirmation.json")
    v10_t3 = load_json(LOGS / "v10_t3_jsonb_5class_differential_and_confirmation.json")
    v10_t4 = load_json(LOGS / "v10_t4_external_mutators_whitebox_and_dilution_reconciliation.json")
    v11_t2 = load_json(LOGS / "v11_t2_c4_ablation_lofo_and_public_stratification.json")
    v11_t3 = load_json(LOGS / "v11_t3_sqljson_fpr_reduction_pareto_and_fresh300.json")

    t4_camps = v10_t4["adversarial_campaigns_120seeds_3attackers_3detectors"]

    adversarial_budget_matrix = {
        "Campaign_1_RouterAware_WhiteBox_B200_Section6_2": {
            "manuscript_location": "Section 6.2, Table 13",
            "primary_statistical_unit": "90 seed exploits (6 families x 15 seeds: 45 HTTP parameter + 45 raw full-SQL >256B seam)",
            "secondary_telemetry_unit": "Up to B=200 adaptive queries per seed (18,000 max evaluations)",
            "budget_spec": "B = 200 score-guided router-aware iterations",
            "c1_lite_exec_asr_pct": 34.44,
            "c2_semantic_exec_asr_pct": 0.00,
        },
        "Campaign_2_External_vs_WhiteBox_Mutators_B500": {
            "manuscript_location": "Section 7.2 / 7.3 & Supplementary Table S9",
            "primary_statistical_unit": "120 live-verified seed exploits (6 families F1..F6 x 20 seeds: 80 HTTP param + 40 full-SQL)",
            "secondary_telemetry_unit": "Budget progression B in {25, 100, 250, 500} mutations per seed (up to 60,000 queries/cell)",
            "budget_spec": "B = 25, 100, 250, 500 across 3 mutators (A1: 12 upstream sqlmap tampers, A2: WAF-A-MoLE, A3: white-box seam/clause)",
            "c1_lite_b500_asr_pct": {
                "A1_sqlmap_tampers": t4_camps["C1_Frozen_Lite"]["A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A2_wafamole": t4_camps["C1_Frozen_Lite"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A3_whitebox": t4_camps["C1_Frozen_Lite"]["A3_WhiteBox_ArchitectureAware_Adaptive"]["budget_progression"]["B_500"]["executable_asr_pct"],
            },
            "c2_semantic_b500_asr_pct": {
                "A1_sqlmap_tampers": t4_camps["C2_Frozen_Semantic"]["A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A2_wafamole": t4_camps["C2_Frozen_Semantic"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A3_whitebox": t4_camps["C2_Frozen_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"]["budget_progression"]["B_500"]["executable_asr_pct"],
            },
            "always_on_distilbert_b500_asr_pct": {
                "A1_sqlmap_tampers": t4_camps["Always_On_Stage2_Semantic"]["A1_RuleIndependent_sqlmap_Tamper_ZeroFeedback"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A2_wafamole": t4_camps["Always_On_Stage2_Semantic"]["A2_RuleIndependent_WAFaMoLE_ScoreGuided"]["budget_progression"]["B_500"]["executable_asr_pct"],
                "A3_whitebox": t4_camps["Always_On_Stage2_Semantic"]["A3_WhiteBox_ArchitectureAware_Adaptive"]["budget_progression"]["B_500"]["executable_asr_pct"],
            },
        },
        "Campaign_3_Deterministic_Window_Seam_And_SuiteD2": {
            "manuscript_location": "Section 6.2, Table 13 (Panel C) & Section 7.1, Table 18",
            "primary_statistical_unit": "80 seam-aligned payloads (5 payloads x 16 byte offsets) + 150 Suite D2 comment-free clause-dilution seeds",
            "secondary_telemetry_unit": "Deterministic evaluation (1 pass per offset/seed)",
            "budget_spec": "16 exact byte offsets (256B/192B stride boundary) & 150 multi-clause seeds",
            "c1_lite_asr_pct": {"seam_80": 0.00, "suite_d2_150": 50.00},
            "c2_semantic_asr_pct": {"seam_80": 0.00, "suite_d2_150": 0.00},
        },
        "Campaign_4_Live_EndToEnd_sqlmap_CLI": {
            "manuscript_location": "Section 7.2, Table 19 & Supplementary Table S7",
            "primary_statistical_unit": "12 independent application-endpoint x seed campaigns per tier (36 total campaigns)",
            "secondary_telemetry_unit": "7,632 (C1) and 8,004 (C2) correlated HTTP scanner requests (traffic telemetry only)",
            "budget_spec": "Tool-driven sqlmap v1.10.3.15 (--level=3 --risk=2 --tamper=space2comment,between,randomcase)",
            "unguarded_compromise_rate": "12/12 campaigns (100.00%)",
            "c1_and_c2_compromise_rate": "0/12 campaigns (0.00%, 95% CP CI [0.00, 26.46]%)",
        },
    }

    concurrency_reconciliation = {
        "Benchmark_A_Supp_Table_S3_PerRequest_ASGI_Proxy": {
            "table": "Supplementary Table S3 (tab7_v5_live_http_concurrency.tex)",
            "keep_alive": "Disabled across bursts (per-burst HTTP session setup + full FastAPI reverse-proxy forwarding)",
            "connection_pool": "Unpooled per-request socket lifecycle",
            "requests_per_tier": "800 requests/tier (C in {1, 10, 25, 50, 100})",
            "generator_placement": "Same-host local loopback",
            "cpu_and_workers": "1-Worker vs 4-Worker Uvicorn processes on shared host cores (ORT threads=1/worker)",
            "c50_1w_vs_4w_rps": "625.7 vs 787.1 RPS",
        },
        "Benchmark_B_Supp_Table_S6_KeepAlive_Pooled_Inspection": {
            "table": "Supplementary Table S6 (tabS1_synchronized_concurrency.tex, synced with Figure S1)",
            "keep_alive": "Enabled (persistent HTTP/1.1 Keep-Alive socket reuse)",
            "connection_pool": "Pre-warmed persistent pool sized to concurrency (max_connections = C)",
            "requests_per_tier": "300 requests (C=1,10); 500 requests (C=25,50,100)",
            "generator_placement": "Same-host local loopback",
            "cpu_and_workers": "1-Worker vs 4-Worker stateless Uvicorn processes on multi-core host (ORT_NUM_THREADS=1)",
            "c50_1w_vs_4w_rps": "637.7 vs 2,824.4 RPS",
        },
        "Benchmark_C_Serverless_1vCPU_Linux_Cgroup": {
            "table": "Main Table 20 & Supplementary Section S8",
            "keep_alive": "Per-request HTTP POST over Docker host-to-container NAT bridge",
            "connection_pool": "c=5 concurrent client worker threads (c=1..25 sweep)",
            "requests_per_tier": "3,000-request & 5,000-request sustained soak",
            "generator_placement": "Host client -> isolated Linux cgroup v2 container",
            "cpu_and_workers": "Pinned 1.0 vCPU (--cpus=1.0 --memory=256m/384m --memory-swap=memory), 1 daemon",
            "sustained_rps": "450.05-482.77 RPS (C1 @ 256 MiB, 0 OOM) | 263.71 RPS (C2 @ 384 MiB, 0 OOM)",
        },
    }

    print("[V11-T4..T5 2/4] Inspecting Exact Manuscript & Supplementary Line Anchors...", flush=True)
    main_lines = (MANU / "main.tex").read_text(encoding="utf-8").splitlines()
    supp_lines = (MANU / "supplementary.tex").read_text(encoding="utf-8").splitlines()
    tab14_p = TABS_V6 / "tab_v6_groundtruth_jsonb_5dbms.tex"
    tab14_txt = tab14_p.read_text(encoding="utf-8") if tab14_p.is_file() else ""

    def count_tex_envs(tex_p: Path, base_dir: Path) -> dict:
        raw = tex_p.read_text(encoding="utf-8", errors="replace")
        expanded = []
        for ln in raw.splitlines():
            clean = ln.split("%")[0]
            m_v5 = re.search(r"\\InputVFiveTable\{([^}]+)\}", clean)
            m_in = re.findall(r"\\input\{([^}]+)\}", clean)
            if m_v5:
                fn = m_v5.group(1) if m_v5.group(1).endswith(".tex") else m_v5.group(1) + ".tex"
                cp = PAPER / "tables_latex_v5" / fn
                if cp.is_file():
                    expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
            elif m_in:
                loaded_one = False
                for cand_rel in m_in:
                    fn = cand_rel if cand_rel.endswith(".tex") else cand_rel + ".tex"
                    for b in (base_dir, PAPER, ROOT):
                        cp = (b / fn).resolve()
                        if cp.is_file() and "macros" not in cp.name and "glyphtounicode" not in cp.name:
                            expanded.append(cp.read_text(encoding="utf-8", errors="replace"))
                            loaded_one = True
                            break
                    if loaded_one:
                        break
                if not loaded_one:
                    expanded.append(clean)
            else:
                expanded.append(clean)
        full_s = "\n".join(expanded)
        return {
            "tables": len(re.findall(r"\\begin\{table\*?\}", full_s)),
            "figures": len(re.findall(r"\\begin\{figure\*?\}", full_s)),
            "algorithms": len(re.findall(r"\\begin\{algorithm\*?\}", full_s)),
        }

    counts_before = {
        "main_before_v104": count_tex_envs(MANU / "main.tex", MANU),
        "supp_before_v104": count_tex_envs(MANU / "supplementary.tex", MANU),
    }

    print("[V11-T4..T5 3/4] Assembling Unified `v1.0.4-jisa` Master SSOT Ledger...", flush=True)
    raw_log_hashes = {
        p.name: {"sha256": sha256_file(p), "size_kb": round(p.stat().st_size / 1024.0, 2)}
        for p in sorted(LOGS.glob("*.json"))
        if p.name != "v11_master_ssot_v104.json"
    }
    pub_csv_hashes = {
        p.name: {"sha256": sha256_file(p), "size_kb": round(p.stat().st_size / 1024.0, 2)}
        for p in sorted(PUB.glob("*.csv"))
    }

    conf1600_auth = v10_t2["locked_independent_confirmation_400atk_1200ben"]["detectors"]
    c460_modes = v11_t3["confirm_460_pareto_evaluation"]["modes"]
    f300_modes = v11_t3["fresh_confirm_300_pareto_evaluation"]["modes"]

    v11_ssot = {
        "status": "V11_MASTER_SSOT_V104_UNIFIED_AND_VERIFIED",
        "release_version": "v1.0.4-jisa",
        "zenodo_doi": "10.5281/zenodo.25585154",
        "generated_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lineage": {
            "v8_master_ssot_sha256": sha256_file(LOGS / "v8_master_ssot.json"),
            "v9_master_ssot_sha256": sha256_file(LOGS / "v9_master_ssot.json"),
            "v10_master_ssot_sha256": sha256_file(LOGS / "v10_master_ssot_ledger.json"),
        },
        "held_out_9920_non_regression": v11_t3["s5_tiered_heldout_9920_non_regression"],
        "section_7_3_c4_confirmation_and_ablation": {
            "c4_frozen_code_sha256": v10_t2["c4_frozen_code_sha256"],
            "c4_freeze_timestamp_utc": v10_t2["freeze_timestamp_utc"],
            "corpus_sha256_manifest": v10_t2["corpus_sha256_manifest"],
            "dev_1300_detectors": v10_t2["development_set_evaluation_300atk_1000ben"]["detectors"],
            "confirm_1600_detectors": conf1600_auth,
            "confirm_1600_paired_cluster_tests": v10_t2["locked_independent_confirmation_400atk_1200ben"]["paired_cluster_tests"],
            "component_ablation_4way": v11_t2["confirm_1600_reconciled_ablation"],
            "component_ablation_cluster_tests": v11_t2["confirm_1600_reconciled_cluster_tests"],
            "exact_c4_388_8family_and_lofo": v11_t3["exact_stored_c4_388_8family_and_lofo"],
        },
        "sqljson_5class_security_availability_pareto": {
            "s5_strict_frozen_code_sha256": v10_t3["s5_frozen_guard_code_sha256"],
            "s5_tiered_frozen_code_sha256": v11_t3["s5_tiered_frozen_code_sha256"],
            "s5_tiered_freeze_timestamp_utc": v11_t3["s5_tiered_freeze_timestamp_utc"],
            "live_dbms_oracles": v11_t3["live_dbms_oracles"],
            "corpus_sha256_manifest": v11_t3["corpus_sha256_manifest"],
            "pg17_cross_dialect_disagreement_pct": v10_t3["confirm_300_pg17_evaluation"]["parser_dbms_disagreement"]["cross_dialect_disagreement_pct"],
            "dev_200_pareto": v11_t3["dev_200_pareto_calibration"],
            "confirm_460_pareto": v11_t3["confirm_460_pareto_evaluation"],
            "fresh_confirm_300_pareto": v11_t3["fresh_confirm_300_pareto_evaluation"],
        },
        "five_dialect_validation_scope_classification": {
            "live_execution_engines_count": 3,
            "dialect_specific_validation_protocols_count": 2,
            "group_1_live_dbms_execution_engines": [
                "PostgreSQL 17.12 (Docker postgres:17 live execution)",
                "MySQL 8.4/26.10 & MariaDB 11.x (Docker live execution)",
                "SQLite 3.51.0 (Native C engine live execution with JSON1)",
            ],
            "group_2_dialect_specific_validation_protocols": [
                "Oracle PL/SQL Compatibility Validation (MariaDB sql_mode=ORACLE; not native Oracle Database)",
                "Microsoft T-SQL Static AST & Equivalence Validation (sqlglot T-SQL parser on N=200 queries; not live SQL Server)",
            ],
        },
        "adversarial_campaign_budget_reconciliation": adversarial_budget_matrix,
        "multi_worker_concurrency_reconciliation": concurrency_reconciliation,
        "public_release_csv_manifest": pub_csv_hashes,
        "raw_logs_manifest": raw_log_hashes,
    }

    ssot_p = LOGS / "v11_master_ssot_v104.json"
    raw_ssot = (json.dumps(v11_ssot, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    ssot_p.write_bytes(raw_ssot)
    ssot_sha = sha256_bytes(raw_ssot)

    print("[V11-T4..T5 4/4] Generating Synchronized `v11_v104_ssot_macros.tex`...", flush=True)
    s5_st_460 = c460_modes["M4_Strict_Structural_Guard_S5_Lite"]
    s5_tr_460 = c460_modes["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]
    s5_tr_300 = f300_modes["M6_RiskTiered_Structural_Guard_S5Tiered_Lite"]
    c4_d = conf1600_auth["C4_DevFrozen_DualContext_Semantic"]
    lofo_b = v11_t3["exact_stored_c4_388_8family_and_lofo"]

    macros = [
        "% Auto-generated from 05_results_and_paper/raw_logs/v11_master_ssot_v104.json — DO NOT EDIT MANUALLY",
        f"% V1.0.4 Master SSOT SHA-256: {ssot_sha}",
        "\\providecommand{\\JISAReleaseTag}{v1.0.4-jisa}",
        f"\\providecommand{{\\VOneZeroFourSSOTHashSixteen}}{{{ssot_sha[:16]}}}",
        f"\\providecommand{{\\VOneZeroFourSSOTHashTwentyFour}}{{{ssot_sha[:24]}}}",
        f"\\providecommand{{\\CFourCodeHashSixteen}}{{{v10_t2['c4_frozen_code_sha256'][:16]}}}",
        f"\\providecommand{{\\SFiveTieredCodeHashSixteen}}{{{v11_t3['s5_tiered_frozen_code_sha256'][:16]}}}",
        f"\\providecommand{{\\CFourConfRecallPct}}{{{fmt_pct(c4_d['recall_pct'], 2)}}}",
        f"\\providecommand{{\\CFourConfFPRPct}}{{{fmt_pct(c4_d['fpr_pct'], 2)}}}",
        f"\\providecommand{{\\CFourConfFOne}}{{{c4_d['f1']:.4f}}}",
        f"\\providecommand{{\\CFourLOFORecMinPct}}{{{fmt_pct(lofo_b['jackknife_c4_recall_min_max_pct'][0], 2)}}}",
        f"\\providecommand{{\\CFourLOFORecMaxPct}}{{{fmt_pct(lofo_b['jackknife_c4_recall_min_max_pct'][1], 2)}}}",
        f"\\providecommand{{\\CFourLOFOFOneMin}}{{{lofo_b['jackknife_c4_f1_min_max'][0]:.4f}}}",
        f"\\providecommand{{\\CFourLOFOFOneMax}}{{{lofo_b['jackknife_c4_f1_min_max'][1]:.4f}}}",
        f"\\providecommand{{\\SFiveStrictConfASRPct}}{{{fmt_pct(s5_st_460['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveStrictConfFPRPct}}{{{fmt_pct(s5_st_460['benign_fpr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveStrictConfAvailPct}}{{{fmt_pct(s5_st_460['availability_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredConfASRPct}}{{{fmt_pct(s5_tr_460['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredConfFPRPct}}{{{fmt_pct(s5_tr_460['benign_fpr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredConfAvailPct}}{{{fmt_pct(s5_tr_460['availability_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredConfFOne}}{{{s5_tr_460['f1']:.4f}}}",
        f"\\providecommand{{\\SFiveTieredFreshASRPct}}{{{fmt_pct(s5_tr_300['executable_asr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredFreshFPRPct}}{{{fmt_pct(s5_tr_300['benign_fpr_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredFreshAvailPct}}{{{fmt_pct(s5_tr_300['availability_pct'], 2)}}}",
        f"\\providecommand{{\\SFiveTieredFreshFOne}}{{{s5_tr_300['f1']:.4f}}}",
    ]
    macros_s = "\n".join(macros) + "\n"
    (MANU / "v11_v104_ssot_macros.tex").write_text(macros_s, encoding="utf-8", newline="\n")
    (TABS_V8 / "v11_v104_ssot_macros.tex").write_text(macros_s, encoding="utf-8", newline="\n")

    out = {
        "status": "V11_T4_AND_T5_RECONCILIATION_AND_SSOT_READY",
        "v11_ssot_sha256": ssot_sha,
        "counts_before_v104": counts_before,
        "main_abstract_lines": [f"L{i+1}: {main_lines[i]}" for i in range(64, min(76, len(main_lines)))],
        "main_sec6_3_lines": [f"L{i+1}: {main_lines[i]}" for i in range(290, min(306, len(main_lines)))],
        "main_sec7_tail_to_end": [f"L{i+1}: {main_lines[i]}" for i in range(340, len(main_lines))],
        "tab14_v6_content": tab14_txt,
        "supp_key_lines": [
            f"L{i+1}: {supp_lines[i]}"
            for i in range(len(supp_lines))
            if (i < 68 or i >= 92)
        ],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
