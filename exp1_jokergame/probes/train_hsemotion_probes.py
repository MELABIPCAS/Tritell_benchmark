#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 HSEmotion feature-probe main table (T1/T2/CvsZ/ZvsJ x fixed/5fold x prob/emb variants)
features: feats_hsemotion/{name}.npz (prob_mean8/prob_meanmax16/emb_mean1280/emb_meanmax2560)
output: /home/lijt/exp1/exp1_hsemotion_table.csv  ends with EXP1_HSEM_PROBE_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import csv
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

E1 = Path(EXP1_OUT)
meta = pd.read_csv(E1 / 'exp1_seg_meta.csv', encoding='utf-8-sig')
meta['name'] = meta['subject_id'].astype(str) + '-' + meta['strategy_code'] + '-' + meta['modality'] + '__seg0'
fixed = {int(r['subject_id']): r['split'] for r in csv.DictReader(open(E1 / 'split_exp1_fixed.csv', encoding='utf-8-sig'))}
folds = {int(r['subject_id']): int(r['fold']) for r in csv.DictReader(open(E1 / 'split_exp1_5fold.csv', encoding='utf-8-sig'))}

DIMS = {'prob_mean': 8, 'prob_meanmax': 16, 'emb_mean': 1280, 'emb_meanmax': 2560}

def load(key, df):
    X, keep = [], []
    for _, r in df.iterrows():
        f = E1 / 'feats_hsemotion' / f"{r['name']}.npz"
        if f.exists():
            X.append(np.load(f)[key]); keep.append(True)
        else:
            X.append(np.full(DIMS[key], np.nan)); keep.append(False)
    X = np.array(X)
    return X, keep & np.isfinite(X).all(axis=1)

results = []
for key in DIMS:
    for mod in ('static', 'dyn_silent', 'dyn_speech', 'pooled'):
        df = meta if mod == 'pooled' else meta[meta.modality == mod]
        X, keep = load(key, df)
        for task in ('T1', 'T2', 'CvsZ', 'ZvsJ'):
            if task == 'CvsZ':
                sel = df.strategy_code.isin(['CS', 'ZQ']).values
            elif task == 'ZvsJ':
                sel = df.strategy_code.isin(['ZQ', 'JQ']).values
            else:
                sel = np.ones(len(df), bool)
            ok = sel & keep
            if task == 'T1':
                y = np.array(['CS' if c == 'CS' else 'DEC' for c in df.strategy_code.values[ok]])
            else:
                y = df.strategy_code.values[ok]
            Xk = X[ok]
            sids = df.subject_id.values[ok]
            if len(np.unique(y)) < 2:
                continue
            for proto in ('fixed', '5fold'):
                accs, f1s = [], []
                if proto == 'fixed':
                    iters = [(np.array([fixed[s] == 'train' for s in sids]),
                              np.array([fixed[s] == 'test' for s in sids]))]
                else:
                    iters = [(np.array([folds[s] != k for s in sids]),
                              np.array([folds[s] == k for s in sids])) for k in range(5)]
                for tr, te in iters:
                    if tr.sum() < 5 or te.sum() < 3:
                        continue
                    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                    clf.fit(Xk[tr], y[tr])
                    p = clf.predict(Xk[te])
                    accs.append(accuracy_score(y[te], p))
                    f1s.append(f1_score(y[te], p, average='macro'))
                if not accs:
                    continue
                row = dict(config=f'hsem-{key}-{mod}', task=task, proto=proto,
                           n=int(ok.sum()), acc=round(float(np.mean(accs)), 4),
                           f1=round(float(np.mean(f1s)), 4))
                results.append(row)
                print(f"[hsem-{key}-{mod}/{task}/{proto}] n={row['n']} acc={row['acc']} F1={row['f1']}", flush=True)

pd.DataFrame(results).to_csv(E1 / 'exp1_hsemotion_table.csv', index=False, encoding='utf-8-sig')
print('EXP1_HSEM_PROBE_DONE', flush=True)
