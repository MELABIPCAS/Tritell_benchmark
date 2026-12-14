#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1<->Exp2 cross-dataset transfer (videomae-large 2048-d aligned feature space)
direction A: train on Exp2 (466 segments) -> test on Exp1 (360 samples)
direction B: train on Exp1 (fixed train, 28 subjects) -> test on Exp2 (fixed-test subjects)
tasks: T1 (CS vs ZQ+JQ), T2 (3-class). logreg + StandardScaler, same as the main-table probes.
output: /home/lijt/exp1/transfer_results.csv  ends with EXP1_TRANSFER_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, csv
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

E2FE = Path(DECEPTION_WORK + '/features')
E1 = Path(EXP1_OUT)

meta2 = pd.read_csv(E2FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')
meta1 = pd.read_csv(E1 / 'exp1_seg_meta.csv', encoding='utf-8-sig')

def load_e2(df):
    X, keep = [], []
    for _, r in df.iterrows():
        sid, trial = int(r['subject_id']), f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}"
        f = E2FE / 'videomae_seg' / str(sid) / trial / (r['seg_id'].split('/')[-1] + '.npy')
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(2048, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

def load_e1(df):
    X, keep = [], []
    for _, r in df.iterrows():
        f = E1 / 'feats_videomae_large' / f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__seg0.npy"
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(2048, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

X2, k2 = load_e2(meta2)
X1, k1 = load_e1(meta1)
meta2 = meta2[k2].reset_index(drop=True); X2 = X2[k2]
meta1 = meta1[k1].reset_index(drop=True); X1 = X1[k1]
print(f'exp2 samples: {len(X2)} | exp1 samples: {len(X1)}', flush=True)

fixed1 = {int(r['subject_id']): r['split'] for r in csv.DictReader(open(E1 / 'split_exp1_fixed.csv', encoding='utf-8-sig'))}
fixed2 = {int(r['subject_id']): r['split'] for r in csv.DictReader(
    open(DECEPTION_WORK + '/splits/split_fixed.csv', encoding='utf-8-sig'))}

def labels(df, task):
    if task == 'T1':
        return df['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 1}).values
    return df['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 2}).values

rows = []
for task in ['T1', 'T2']:
    y2 = labels(meta2, task); y1 = labels(meta1, task)
    # direction A: train on all of exp2 -> test on all of exp1
    Xtr, ytr, Xte, yte = X2, y2, X1, y1
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(Xtr, ytr)
    p = clf.predict(Xte)
    row = dict(direction='exp2->exp1', task=task, n_train=len(ytr), n_test=len(yte),
               acc=round(accuracy_score(yte, p), 4),
               f1=round(f1_score(yte, p, average='macro'), 4))
    rows.append(row)
    print(f"[exp2->exp1/{task}] train={row['n_train']} test={row['n_test']} "
          f"acc={row['acc']} F1={row['f1']}", flush=True)
    # direction B: train on exp1 fixed train (28 subjects + val 6) -> test on exp2 fixed-test subjects
    tr1 = meta1['subject_id'].map(lambda s: fixed1[s] in ('train', 'val')).values
    te2 = meta2['subject_id'].map(lambda s: fixed2.get(s) == 'test').values
    if tr1.sum() > 10 and te2.sum() > 5:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        clf.fit(X1[tr1], y1[tr1])
        p = clf.predict(X2[te2])
        row = dict(direction='exp1->exp2', task=task, n_train=int(tr1.sum()), n_test=int(te2.sum()),
                   acc=round(accuracy_score(y2[te2], p), 4),
                   f1=round(f1_score(y2[te2], p, average='macro'), 4))
        rows.append(row)
        print(f"[exp1->exp2/{task}] train={row['n_train']} test={row['n_test']} "
              f"acc={row['acc']} F1={row['f1']}", flush=True)

pd.DataFrame(rows).to_csv(E1 / 'transfer_results.csv', index=False, encoding='utf-8-sig')
print('EXP1_TRANSFER_DONE', flush=True)
