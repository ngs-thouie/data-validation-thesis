import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.metrics import precision_score, recall_score, f1_score

RESULTS = 'results'

s1 = pd.read_csv(f'{RESULTS}/s1_rule_only.csv').iloc[0]
s2 = pd.read_csv(f'{RESULTS}/s2_ml_only.csv').iloc[0]
s3 = pd.read_csv(f'{RESULTS}/s3_hybrid_no_hitl.csv').iloc[0]
s4_metrics = pd.read_csv(f'{RESULTS}/s4_hybrid_hitl.csv').iloc[0]

# To get exact metrics for 90%, we simulate 90% accuracy on hitl queue
BASE = '..'
test = pd.read_parquet(f'{BASE}/data/test.parquet')
import json
with open(f'{BASE}/data/meta.json') as f:
    meta = json.load(f)
LABEL = meta['label']
y_test = test[LABEL].values

hitl_df = pd.read_csv(f'{RESULTS}/s4_hitl_queue_detail.csv')
rng = np.random.default_rng(42)

# S4 Auto decisions
# We can't immediately reconstruct exactly without running the rule logic, 
# but wait, let's just run hybrid_hitl logic for 90%
