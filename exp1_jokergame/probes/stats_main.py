#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 stage 3: probes for T1/T2/CvsZ/ZvsJ detection tasks (same protocol as Exp2)
features: (1) VideoMAE-CLS (360 samples, all modalities)  (2) OpenFace-AU (240 dynamic samples)
stratified by modality: static / dyn_silent / dyn_speech / pooled (merged)
protocol: fixed (28/6/6) + 5fold (5x8 subjects), subject-level, logreg probes
output: /home/lijt/exp1/stats_preds/exp1_{cfg}_{task}_{proto}.npz (y,pred,sids,seg_ids, same schema as v62)
ends with EXP1_STATS_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, csv, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

E1 = Path(EXP1_OUT)
OUT = E1 / 'stats_preds'
OUT.mkdir(exist_ok=True)

meta = pd.read_csv(E1 / 'exp1_seg_meta.csv', encoding='utf-8-sig')
meta['name'] = meta['subject_id'].astype(str) + '-' + meta['strategy_code'] + '-' + meta['modality'] + '__seg0'
fixed = {int(r['subject_id']): r['split'] for r in csv.DictReader(open(E1 / 'split_exp1_fixed.csv', encoding='utf-8-sig'))}
folds = {int(r['subject_id']): int(r['fold']) for r in csv.DictReader(open(E1 / 'split_exp1_5fold.csv', encoding='utf-8-sig'))}

# ---------- Feature assembly ----------
def load_videomae(df):
    X, keep = [], []
    for _, r in df.iterrows():
        f = E1 / 'feats_videomae' / f"{r['name']}.npy"
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(768, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

of = pd.read_csv(E1 / 'openface_au_features.csv', encoding='utf-8-sig')
of_feat_cols = [c for c in of.columns if c not in ('name', 'n_frames', 'valid_ratio')]
of_map = {r['name']: r[of_feat_cols].values.astype(float) for _, r in of.iterrows()}

def load_openface(df):
    X, keep = [], []
    for _, r in df.iterrows():
        if r['name'] in of_map:
            X.append(of_map[r['name']]); keep.append(True)
        else:
            X.append(np.full(len(of_feat_cols), np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

def load_videomae_large(df):
    X, keep = [], []
    for _, r in df.iterrows():
        f = E1 / 'feats_videomae_large' / f"{r['name']}.npy"
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(2048, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

FEATURES = {'videomae': load_videomae, 'openface-au': load_openface, 'videomae-large': load_videomae_large}

LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}          # class order consistent with Exp2 T2
PAIRS = {'CvsZ': ('CS', 'ZQ'), 'ZvsJ': ('ZQ', 'JQ')}

def task_labels(df, task):
    if task == 'T1':
        return df['strategy_code'].map({'CS': 0, 'ZQ': 1, 'JQ': 1}).values
    if task == 'T2':
        return df['strategy_code'].map(LABEL3).values
    pair = PAIRS[task]
    m = df['strategy_code'].isin(pair).values
    y = df['strategy_code'].map({pair[0]: 0, pair[1]: 1}).values
    return y, m

MODS = ['static', 'dyn_silent', 'dyn_speech', 'pooled']
TASKS = ['T1', 'T2', 'CvsZ', 'ZvsJ']
results = []

for cfg_name, loader in FEATURES.items():
    for mod in MODS:
        sub = meta if mod == 'pooled' else meta[meta['modality'] == mod]
        for task in TASKS:
            lab = task_labels(sub, task)
            if isinstance(lab, tuple):
                y_all, mask = lab
                sub2 = sub[mask].reset_index(drop=True)
                y_all = y_all[mask]
            else:
                sub2 = sub.reset_index(drop=True)
                y_all = lab
            X, keep = loader(sub2)
            if len(X) == 0 or keep.sum() < 10 or len(np.unique(y_all[keep])) < 2:
                continue
            Xk = X[keep]; yk = y_all[keep]
            sids = sub2['subject_id'].values[keep]
            seg_ids = sub2['seg_id'].values[keep]
            cfg_tag = f'{cfg_name}-{mod}'
            for proto in ['fixed', '5fold']:
                if proto == 'fixed':
                    tr = np.array([fixed[s] == 'train' for s in sids])
                    va = np.array([fixed[s] == 'val' for s in sids])
                    te = np.array([fixed[s] == 'test' for s in sids])
                    trf = tr | va  # no early stopping for probes; merge train+val
                    splits_iter = [('fixed', trf, te)]
                else:
                    splits_iter = [(f'fold{k}', np.array([folds[s] != k for s in sids]),
                                    np.array([folds[s] == k for s in sids])) for k in range(5)]
                preds_full = np.full(len(yk), -1, dtype=int)
                accs, f1s = [], []
                from sklearn.metrics import accuracy_score, f1_score
                for tag, tr_i, te_i in splits_iter:
                    if tr_i.sum() < 5 or te_i.sum() < 3:
                        continue
                    clf = make_pipeline(StandardScaler(),
                                        LogisticRegression(max_iter=2000, C=1.0))
                    clf.fit(Xk[tr_i], yk[tr_i])
                    p = clf.predict(Xk[te_i])
                    preds_full[te_i] = p
                    accs.append(accuracy_score(yk[te_i], p))
                    f1s.append(f1_score(yk[te_i], p, average='macro'))
                if not accs:
                    continue
                np.savez_compressed(OUT / f'exp1_{cfg_tag}_{task}_{proto}.npz',
                                    y=yk, pred=preds_full, sids=sids, seg_ids=seg_ids)
                row = dict(config=cfg_tag, task=task, proto=proto,
                           n=int((preds_full != -1).sum()),
                           acc=round(float(np.mean(accs)), 4),
                           f1=round(float(np.mean(f1s)), 4))
                results.append(row)
                print(f"[{cfg_tag}/{task}/{proto}] n={row['n']} acc={row['acc']} F1={row['f1']}", flush=True)

pd.DataFrame(results).to_csv(E1 / 'exp1_main_table.csv', index=False, encoding='utf-8-sig')
print('EXP1_STATS_DONE', flush=True)
