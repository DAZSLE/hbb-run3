import sys, numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "../src")
from template_utils import trigger_sf_weight
p = "trigger_sf/trigger_sf_2024_txbb.json"
pt = pd.Series([360., 440., 500., 1100.]); tx = pd.Series([0.2, 0.5, 0.3, 0.7])
for v in ("nominal", "up", "down"):
    print(v, np.round(trigger_sf_weight(p, "2024", v, pt, tx), 4))
