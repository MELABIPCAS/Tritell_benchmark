#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v62 cross-acquisition-layout segment-level controls (segment-level companion to v35 Part D):
train = 17-78 layout (369 segments), test = 1-16 layout (97 segments).
config A3=videomae-large 2048d; B1=A3+opensmile acoustics. Tasks T1/T2/CSvsZQ/ZQvsJQ.
outputs /home/lijt/seg_crosslayout_results.csv; ends with SEG_XLAYOUT_DONE"""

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

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
meta = pd.read_csv(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')
print('meta cols:', list(meta.columns), flush=True)
batch = meta['subject_id'].map(lambda s: '1-16' if int(s) <= 16 else '17-78')
print(batch.value_counts().to_dict(), flush=True)

# features: videomae_seg (A3)
def load_vm(df):
    X, keep = [], []
    for _, r in df.iterrows():
        sid, trial = int(r['subject_id']), f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}"
        f = FE / 'videomae_seg' / str(sid) / trial / (r['seg_id'].split('/')[-1] + '.npy')
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(2048, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

X_vm, k = load_vm(meta)
meta = meta[k].reset_index(drop=True); X_vm = X_vm[k]; batch = batch[k].reset_index(drop=True)
print('videomae loaded:', len(meta), flush=True)

# opensmile acoustics (B1 increment)
osm = pd.read_csv(FE / 'opensmile_seg.csv', encoding='utf-8-sig') if (FE / 'opensmile_seg.csv').exists() else None
if osm is None:
    osm = pd.read_csv(WORK / 'opensmile_seg.csv', encoding='utf-8-sig')
osm_cols = [c for c in osm.columns if c != 'seg_id']
osm_map = {r['seg_id']: pd.to_numeric(r[osm_cols], errors='coerce').values.astype(np.float32)
           for _, r in osm.iterrows()}
X_os = np.array([np.nan_to_num(osm_map.get(s, np.full(len(osm_cols), np.nan, dtype=np.float32)))
                 for s in meta['seg_id']])
has_os = np.array([s in osm_map for s in meta['seg_id']])
print('opensmile coverage:', has_os.sum(), flush=True)

def labels(df, task):
    m3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
    if task == 'T1':
        return df['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 1}).values
    return df['strategy_code'].map(m3).values

rows = []
tr_m = (batch == '17-78').values; te_m = (batch == '1-16').values
for cfg, X in [('A3-videomae', X_vm), ('B1-A3+acoustic', np.concatenate([X_vm, X_os], 1))]:
    for task in ['T1', 'T2', 'CSvsZQ', 'ZQvsJQ']:
        y = labels(meta, task)
        if task == 'CSvsZQ':
            sel = meta['strategy_code'].isin(['CS', 'ZQ']).values
            y = meta['strategy_code'].map({'CS': 0, 'ZQ': 1}).values
        elif task == 'ZQvsJQ':
            sel = meta['strategy_code'].isin(['ZQ', 'JQ']).values
            y = meta['strategy_code'].map({'ZQ': 0, 'JQ': 1}).values
        else:
            sel = np.ones(len(meta), bool)
        tr = tr_m & sel; te = te_m & sel
        if cfg.startswith('B1'):
            te = te & has_os
        if tr.sum() < 10 or te.sum() < 5:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X[tr], y[tr])
        p = clf.predict(X[te])
        rows.append(dict(config=cfg, task=task, direction='17-78→1-16',
                         n_train=int(tr.sum()), n_test=int(te.sum()),
                         acc=round(accuracy_score(y[te], p), 4),
                         f1=round(f1_score(y[te], p, average='macro'), 4),
                         prior_f1=round(f1_score(y[te].astype(int), np.full(te.sum(), int(np.bincount(y[tr].astype(int)).argmax())), average='macro'), 4)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv('/home/lijt/seg_crosslayout_results.csv', index=False, encoding='utf-8-sig')
print('SEG_XLAYOUT_DONE', flush=True)
