# CASCADE-SQL V4 (Production Docker Multi-DBMS & Live Google Cloud Run Verified)

# CASCADE-SQL (V2.0 — Reviewer-Hardened Edition)

**Title:** *CASCADE-SQL: A Pareto-Efficient Cascaded Multi-Model HTTP Inspection Proxy for SQL Injection Defense in Serverless Applications*  
**Author:** Preecha Noiumkar (`preecha.n@msu.ac.th`), Mahasarakham University, Thailand  
**Branch / Tag:** `v2-main` / `v2.0.0` (Strictly isolated from `v1.0.0`)

## V2 Key Upgrades
- **Auto-Reconciled Metrics (`metrics_v2_macros.tex`):** Single-Window (`0.654 ms`, `0.9991` F1) vs. Strided Hardened (`0.698 ms`, `0.9990` F1, `99.63%` Adv. Recall) on `13th Gen Intel Core i5-13420H`.
- **Fair Baselines:** Quantized **ONNX INT8 4-Layer Subword Transformer** (`10.62 ms` -> `15.20x` speedup, `93.42%` compute savings), pure `sqlglot` AST baseline, and tuned OWASP CRS v4 (PL1/PL2) with Clopper-Pearson & Bootstrap 95% CIs.
- **External OOD & LOFO:** Zero-shot Spider/WikiSQL (`0.13%` FPR), PayloadsAllTheThings (`94.58%` recall), WordPress `WHERE 1=1` (`0.00%` FPR), and 4 LOFO splits (`97.92%--99.84%` recall).
- **Stronger Adaptive Security & Systems Rigor:** Grey-box `B=1,000`, White-Box `B=200`, 10 `sqlmap` worst-case audit (`97.80%`), adversarial fine-tuning (`1.0%` ASR), 5-seed stability, 15-bin ECE (`0.00088`), Fail-Closed/Fail-Open analysis, and 36 Crossref-verified BibTeX entries.

## Reproduce All V2 Results
```bash
python reproduce_v2_all.py
```
