import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
files = [HERE / f'expert_{i}.csv' for i in (1, 2, 3)]
if not all(p.exists() for p in files):
    print('Place completed expert_1.csv, expert_2.csv, expert_3.csv in:', HERE); sys.exit(0)
dfs = [pd.read_csv(p).sort_values('sample_id') for p in files]
ys = [df['expert_label_0Benign_1Malicious_2Ambiguous'].astype(int).values for df in dfs]
mat = np.zeros((len(ys[0]), 3), dtype=int)
for y in ys:
    for i, c in enumerate(y): mat[i, c] += 1
p_i = np.sum(mat * (mat - 1), axis=1) / 6.0
p_bar = float(np.mean(p_i))
p_e = float(np.sum((np.sum(mat, axis=0) / (3.0 * len(ys[0]))) ** 2))
fleiss = 1.0 if abs(1.0 - p_e) < 1e-12 else (p_bar - p_e) / (1.0 - p_e)
print(json.dumps({'n': len(ys[0]), 'fleiss_kappa': round(fleiss, 4)}, indent=2))
