#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v17c: segment-level openSMILE acoustic feature classification (539 segments, subject-level 5fold/LOSO) + KW analysis"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score

WORK = Path(DECEPTION_WORK)
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

df = pd.read_csv(WORK / 'features/opensmile_seg.csv', encoding='utf-8-sig')
FEATS = [c for c in df.columns if c not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
# drop all-NaN columns; fill remaining NaNs with the column median (pitch-related features are unmeasurable in short/unvoiced segments)
df[FEATS] = df[FEATS].dropna(axis=1, how='all')
FEATS = [c for c in df.columns if c not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
df[FEATS] = df[FEATS].fillna(df[FEATS].median(numeric_only=True))
X = df[FEATS].values.astype(np.float32)
sids = df.subject_id.values.astype(int)
y2 = df.strategy_code.map(LABEL2).values
y3 = df.strategy_code.map(LABEL3).values
print(f'n={len(df)} subjects={len(set(sids))} dims={len(FEATS)}', flush=True)

CLFS = {'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
        'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((128,), max_iter=2000, random_state=0))}
for tag, yt in (('T1', y2), ('T2', y3)):
    for cn, mk in CLFS.items():
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        accs, f1s = [], []
        for tr, te in skf.split(X, yt, groups=sids):
            clf = mk(); clf.fit(X[tr], yt[tr])
            p = clf.predict(X[te])
            accs.append(accuracy_score(yt[te], p)); f1s.append(f1_score(yt[te], p, average='macro'))
        print(f'[SEG-eGeMAPS/{tag}/{cn}/5fold] acc={np.mean(accs):.3f}±{np.std(accs):.3f} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

# KW segment-level
kw_rows = []
for c in FEATS:
    g = [df.loc[df.strategy_code == s, c].values.astype(float) for s in ('CS', 'ZQ', 'JQ')]
    if all(len(x) > 1 for x in g):
        H, p = stats.kruskal(*g)
        kw_rows.append({'feature': c, 'H': round(H, 3), 'p': p,
                        'CS_med': round(float(np.median(g[0])), 4),
                        'ZQ_med': round(float(np.median(g[1])), 4),
                        'JQ_med': round(float(np.median(g[2])), 4)})
kw = pd.DataFrame(kw_rows).sort_values('p')
m = len(kw); q = np.empty(m); prev = 1.0
for i in range(m - 1, -1, -1):
    prev = min(prev, kw.iloc[i]['p'] * m / (i + 1)); q[i] = prev
kw['q'] = np.round(q, 5)
kw.to_csv(WORK / 'features/acoustic_kw_seg.csv', index=False, encoding='utf-8-sig')
print('segment-level Top-8 discriminative acoustic features:', flush=True)
print(kw.head(8).to_string(index=False), flush=True)
print(f'segment-level FDR significant: {(kw.q < 0.05).sum()}/{m}', flush=True)
print('SEG_ACOUSTIC_DONE', flush=True)
