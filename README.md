# CASCADE-SQL: Mitigating Fast-Allow and Prefix-Padding Vulnerabilities in Cascaded Byte-to-AST SQL Injection Inspection Under Serverless Constraints

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![ONNX Runtime INT8](https://img.shields.io/badge/ONNX_Runtime-INT8_CPU-005CED.svg)](02_models_colab/exported_onnx/)
[![SSOT Verified](https://img.shields.io/badge/SSOT_SHA256-a0aeff0e847b-success.svg)](05_results_and_paper/raw_logs/v6_ssot_master.json)

Official reproducible code, quantized INT8 ONNX models, container testbeds, and cryptographic SHA-256 single-source-of-truth (SSOT) evaluation logs for **CASCADE-SQL**: a stateless two-stage byte-to-AST SQL injection (SQLi) inspection filter engineered for 1.0-vCPU / 256 MiB serverless containers complementing parameterized queries.

## Key Verified Results (Locked to v6_ssot_master.json)

- **Held-Out AST-Disjoint Test (N = 9,920, 0.00% template overlap):** **F1 = 0.9989** (0.11% FPR = 4 FPs, 99.85% recall = 9 FNs; 1,062 false blocks/1M benign) at **0.7664 ms** single-thread host mean latency (**4.63x** faster than TinyBERT-4L INT8 and **31.5x** faster than DistilBERT-6L INT8).
- **Same-Hardware 1.0-vCPU / 256 MiB Linux Container Parity:** **1.11 ms** pure in-container AI (**3.42 ms** HTTP loopback E2E vs. 3.76-4.58 ms official owasp/modsecurity-crs containers) at **99.4 MiB** peak post-load RSS (DistilBERT-6L INT8 at 282.2 MiB is OOM-terminated at 256 MiB).
- **Dual-Protocol Prefix-Padding Defense (0-4,096 B):** Sustains **99.50%-100.00% recall across 256-4,096 B** (28.21 ms at 4 KB) vs. 0.00% for truncated fixed-window baselines, with full head-to-head Strided 4L Subword Transformer parity and 128-B single-window dilution diagnostics (86.90% vs. 56.70%).
- **Fast-Allow Evasion & Non-Comment Dilution Boundaries:** Lexical micro-gate cuts unconstrained comment HotFlip ASR from 5.00% to **0.00%** and reduces joint worst-case non-comment syntactic dilution (C1-C3) from 99.50% to **42.50% raw** (**2.50%-4.50% live SQLite-executable ASR**). Stage-2 comment-feature zeroing on N=9,920 yields exact parity (b=0, c=0, p=1.0000).
- **Authentic HTTP CSIC 2010 (N = 3,212 SQLi-verified):** Candidly documents real HTTP domain shift (F1 = 0.7889, 71.63% recall, 2.84% FPR = 28,400 false blocks/1M, compared against DistilBERT-6L at 0.8366 and continuous CRS sweeps peaking at 0.7058).

## Verified Submission Deliverables (SHA-256 Manifest)

| Artifact | Scope / Format | SHA-256 Checksum |
| :--- | :--- | :--- |
| `05_results_and_paper/raw_logs/v6_ssot_master.json` | Single-Source-of-Truth JSON | `a0aeff0e847bff25a9dc6558d4285a788475053edbf413b05cf8dc220e7fe542` |
| `CASCADE-SQL_Manuscript_V5.pdf` | Main Manuscript (**17 pages**, 0.00 pt overfull; Alg 1 + 9 Tabs + 6 Figs) | `a5ced2a75827e1ff767e836f4c1f4bd625ca3366cccc493deec0d9ffbc3aa235` |
| `CASCADE-SQL_Supplementary_V5.pdf` | Supplementary Material (**3 pages**, 0.00 pt overfull; 4 Supp Tabs S1-S4 + 4 Supp Figs) | `9a8c4417828d379875cd8e7c56147b59589c8b9cf08f4062b3aaa9d8dd7b164f` |
| `CASCADE-SQL_Overleaf_V5.zip` | Self-Contained LaTeX / Overleaf Package | `cd9f8144ef55bdca8344a525dce712f39ad74fc4d6806f1d7a9b79d0d6d1552e` |

## Quick Reproduction

```bash
pip install -r requirements.txt
python reproduce_v5_all.py --verify-only
python reproduce_v5_all.py
```

## Funding & License

Released under the [MIT License](LICENSE). Financially supported by **Mahasarakham University**, Thailand.
