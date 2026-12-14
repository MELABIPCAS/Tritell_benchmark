#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same-protocol in-domain baseline for exp1->exp2 transfer:
Train on exp2 fixed-split train+val subjects (videomae-large pooled 2048d) -> test on the same fixed-test 79 segments.
logreg + StandardScaler, same as the transfer probe. Outputs IN_DOMAIN_79_DONE"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

E2FE = Path(DECEPTION_WORK + '/features')
meta2 = pd.read_csv(E2FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')
X, keep = [], []
for _, r in meta2.iterrows():
    sid, trial = int(r['subject_id']), f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}"
    f = E2FE / 'videomae_seg' / str(sid) / trial / (r['seg_id'].split('/')[-1] + '.npy')
    if f.exists():
        X.append(np.load(f)); keep.append(True)
    else:
        X.append(np.full(2048, np.nan)); keep.append(False)
X = np.array(X); meta2 = meta2[np.array(keep)].reset_index(drop=True); X = X[np.array(keep)]
fixed2 = {int(r['subject_id']): r['split'] for r in csv.DictReader(
    open(DECEPTION_WORK + '/splits/split_fixed.csv', encoding='utf-8-sig'))}
split = meta2['subject_id'].map(lambda s: fixed2.get(s))
tr = (split == 'train') | (split == 'val')
te = split == 'test'
print(f'train={tr.sum()} test={te.sum()}', flush=True)
for task in ['T1', 'T2']:
    if task == 'T1':
        y = meta2['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 1}).values
    else:
        y = meta2['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 2}).values
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(X[tr], y[tr])
    p = clf.predict(X[te])
    print(f"[in-domain/{task}] n_test={te.sum()} acc={round(accuracy_score(y[te], p),4)} "
          f"F1={round(f1_score(y[te], p, average='macro'),4)}", flush=True)
print('IN_DOMAIN_79_DONE', flush=True)
