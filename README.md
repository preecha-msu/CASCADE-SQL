# CASCADE-SQL (v1.0.4-jisa): Official JISA Reproducibility Artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25621261.svg)](https://doi.org/10.5281/zenodo.25621261)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**CASCADE-SQL: Mitigating Fast-Allow and Prefix-Padding Vulnerabilities in Cascaded Byte-to-AST SQL Injection Inspection Under Serverless Constraints**

- **Author:** Siriporn Noiumkar and Preecha Noiumkar (ORCID: [0009-0000-5964-4896](https://orcid.org/0009-0000-5964-4896)), Mahasarakham University
- **Permanent Zenodo Archive DOI:** [10.5281/zenodo.25621261](https://doi.org/10.5281/zenodo.25621261)
- **GitHub Repository:** [https://github.com/preecha-msu/CASCADE-SQL](https://github.com/preecha-msu/CASCADE-SQL) (Tag: `v1.0.4-jisa`)

## Cryptographic SHA-256 Verification

| Artifact | Verified SHA-256 |
| :--- | :--- |
| `02_models_colab/src/cascade_router/cascade_sql_engine_v5.py` | `e1a05fc3f4208e22244e279f11b79a59bdb26b0470ecaa4a630c2ee48e6f32e8` |
| `02_models_colab/exported_onnx/stage1_cnn_bilstm_int8.onnx` | `c9dc1e6422d43d56ae93b239ec057f8126277c9eee4bd8948a74dca3f9fce802` |
| `02_models_colab/exported_onnx/stage2_ast_verifier_int8.onnx` | `c6743b41897eb7b5d4ae7044ccceb2e163d51aa91dbfc5e9245e9a770ea3fa41` |
| `01_datasets/processed/test.csv` (`N = 9,920`) | `a222de8e3b88b442f4b161e38c9d5f6e3d7a20cbede487a0e82503b72e442ca9` |

## Quick Verification

```bash
python tools/final_f1_3_engine_fix_and_real_verification.py
python tools/final_f1_2_math_and_ssot_forensic_audit.py
```

## One-Command JISA Artifact & SHA-256 Verification (`v1.0.4-jisa`)

To verify full 64-hex SHA-256 digests of all quantized INT8 ONNX models, publicly exported blind HTTP benign benchmarks (`N=1,000` author-independent external benign + `N=600` live PostgreSQL 17 stress benign), exact statistical test logs, the 5,000-request zero-PII shadow-mode JSONL log, Overleaf LaTeX bundles, and the Held-Out full-population routing identity (`(1 - pi)*alpha_0 + pi*alpha_1 == rho` on `N=9,920`):

```bash
python -W error verify_jisa_artifacts_sha256.py
```

Expected output: `"status": "ALL_JISA_ARTIFACTS_AND_INVARIANTS_VERIFIED_OK"` across all 53 verified artifacts.
