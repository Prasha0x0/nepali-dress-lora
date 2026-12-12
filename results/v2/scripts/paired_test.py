"""Paired v1 vs v2 comparison per dress (goal 2): mean difference and Wilcoxon p over seeds.

usage: paired_test.py <rated.csv> <v2_model_key>
"Clearly worse" = mean drop of more than 0.25 and p below 0.05 (design section 3, goal 2).
"""
import sys

import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_csv(sys.argv[1])
v2 = sys.argv[2]
rows = []
for cat, g in d.groupby("category"):
    a = g[g.model_key == "v1"].set_index("seed")["authentic_1_to_5"]
    b = g[g.model_key == v2].set_index("seed")["authentic_1_to_5"]
    s = a.index.intersection(b.index)
    diff = (b[s] - a[s])
    p = wilcoxon(b[s], a[s], zero_method="zsplit").pvalue if (diff != 0).any() else 1.0
    worse = diff.mean() < -0.25 and p < 0.05
    rows.append({"dress": cat, "n_pairs": len(s), "v1": round(a[s].mean(), 2), "v2": round(b[s].mean(), 2),
                 "diff": round(diff.mean(), 2), "wilcoxon_p": round(p, 3),
                 "result": "CLEARLY WORSE" if worse else ("better" if diff.mean() > 0.25 and p < 0.05 else "no clear change")})
t = pd.DataFrame(rows)
print(t.to_string(index=False))
