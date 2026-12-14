#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v17b: acoustic features (eGeMAPS 88d) classification comparison + acoustic interpretability analysis
1) trial-level speech-pool T1/T2: eGeMAPS vs WavLM(2048d) vs concat, LogReg/SVM/MLP, fixed/5fold/LOSO
2) acoustic analysis: per-feature KW tests (across strategy groups) + BH-FDR; output the top discriminative acoustic features
output: features/acoustic_v17b_summary.csv, features/acoustic_kw.csv; the log ends with ACOUSTIC_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import re, csv
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score

WORK = Path(DECEPTION_WORK)
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
FEATS = None

df = pd.read_csv(WORK / 'features/opensmile_trial.csv', encoding='utf-8-sig')
df = df[df.strategy_code.isin(['CS', 'ZQ', 'JQ'])].reset_index(drop=True)
FEATS = [c for c in df.columns if c not in ('trial', 'subject_id', 'strategy_code')]
split = {int(r['subject_id']): r['split']
         for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}

# WavLM control features
def load_wavlm(trial):
    sid, code = trial.split('-')[:2]
    root = '1-16' if int(sid) <= 16 else '17-78'
    p = WORK / f'features/wavlm/standalone/{root}/{sid}/{trial}/{trial}.npy'
    if not p.exists():
        return None
    a = np.load(p).astype(np.float32)
    return a.mean(axis=0) if a.ndim > 1 else a

Xg = df[FEATS].values.astype(np.float32)
Xw = np.stack([load_wavlm(t) if load_wavlm(t) is not None else np.full(2048, np.nan) for t in df.trial])
has_w = ~np.isnan(Xw).any(axis=1)
sids = df.subject_id.values.astype(int)
y2 = df.strategy_code.map(LABEL2).values
y3 = df.strategy_code.map(LABEL3).values
splits = np.array([split.get(s, 'none') for s in sids])
print(f'n={len(df)} (with WavLM: {has_w.sum()})', flush=True)

CLFS = {'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
        'SVM': lambda: make_pipeline(StandardScaler(), SVC(C=0.1)),
        'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((128,), max_iter=2000, random_state=0))}
rows = []

def eval_protocol(name, X, mask=None):
    if mask is None:
        mask = np.ones(len(X), bool)
    Xm, ym2, ym3, sm, spm = X[mask], y2[mask], y3[mask], sids[mask], splits[mask]
    for tag, yt in (('T1', ym2), ('T2', ym3)):
        # fixed
        mtr, mte = spm == 'train', spm == 'test'
        if mtr.sum() and mte.sum():
            for cn, mk in CLFS.items():
                clf = mk(); clf.fit(Xm[mtr], yt[mtr])
                p = clf.predict(Xm[mte])
                print(f'[{name}/{tag}/{cn}/fixed] acc={accuracy_score(yt[mte],p):.3f} F1={f1_score(yt[mte],p,average="macro"):.3f}', flush=True)
                rows.append(dict(feature=name, task=tag, clf=cn, protocol='fixed',
                                 acc=round(accuracy_score(yt[mte], p), 4), f1=round(f1_score(yt[mte], p, average='macro'), 4)))
        # 5fold
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        for cn, mk in CLFS.items():
            accs, f1s = [], []
            for tr, te in skf.split(Xm, yt, groups=sm):
                clf = mk(); clf.fit(Xm[tr], yt[tr])
                p = clf.predict(Xm[te])
                accs.append(accuracy_score(yt[te], p)); f1s.append(f1_score(yt[te], p, average='macro'))
            print(f'[{name}/{tag}/{cn}/5fold] acc={np.mean(accs):.3f}±{np.std(accs):.3f} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)
            rows.append(dict(feature=name, task=tag, clf=cn, protocol='5fold',
                             acc=f'{np.mean(accs):.4f}±{np.std(accs):.4f}', f1=f'{np.mean(f1s):.4f}±{np.std(f1s):.4f}'))

eval_protocol('eGeMAPS', Xg)
eval_protocol('WavLM', Xw, has_w)
eval_protocol('eGeMAPS+WavLM', np.concatenate([Xg, Xw], axis=1), has_w)

# ---------- Acoustic interpretability analysis ----------
kw_rows = []
for c in FEATS:
    groups = [df.loc[df.strategy_code == s, c].values.astype(float) for s in ('CS', 'ZQ', 'JQ')]
    if all(len(g) > 1 for g in groups):
        H, p = stats.kruskal(*groups)
        kw_rows.append({'feature': c, 'H': round(H, 3), 'p': p,
                        'CS_med': round(float(np.median(groups[0])), 4),
                        'ZQ_med': round(float(np.median(groups[1])), 4),
                        'JQ_med': round(float(np.median(groups[2])), 4)})
kw = pd.DataFrame(kw_rows).sort_values('p')
q = np.empty(len(kw)); prev = 1.0
m = len(kw)
for i in range(m - 1, -1, -1):
    prev = min(prev, kw.iloc[i]['p'] * m / (i + 1))
    q[i] = prev
kw['q'] = np.round(q, 5)
kw.to_csv(WORK / 'features/acoustic_kw.csv', index=False, encoding='utf-8-sig')
print('Top-10 discriminative acoustic features (by q):', flush=True)
print(kw.head(10).to_string(index=False), flush=True)
n_sig = int((kw.q < 0.05).sum())
print(f'FDR-significant features: {n_sig}/{m}', flush=True)

pd.DataFrame(rows).to_csv(WORK / 'features/acoustic_v17b_summary.csv', index=False, encoding='utf-8-sig')
print('ACOUSTIC_DONE', flush=True)
