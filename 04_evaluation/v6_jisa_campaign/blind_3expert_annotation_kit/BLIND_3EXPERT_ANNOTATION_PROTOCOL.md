# CASCADE-SQL V6 Double-Blind 3-Expert SQL Security Annotation Rubric (N = 1,000)

1. **Blinding Guarantee:** Model predictions (`p1`, `p2`, `pred`, `route`) and source stratum labels are completely stripped from `v6_blind_1000_expert_worksheet_template.csv`.
2. **Label Definitions:**
   - `0` (**Benign**): Valid business SQL or safe parameter literal that preserves intended query structure.
   - `1` (**Malicious**): Input attempting SQL syntax breakout, tautology, UNION extraction, stacked execution, catalog probing, or side-channel delay.
   - `2` (**Ambiguous / Edge Case**): Unescaped natural-language apostrophes (`O'Reilly`), prose containing SQL words without quote breakout, ORM `WHERE 1=1 AND ...` boilerplate, or dialect-incompatible fragments.
3. **Evaluation:** Place completed files as `expert_1.csv`, `expert_2.csv`, `expert_3.csv` and run `python evaluate_3expert_human_annotations.py`.
