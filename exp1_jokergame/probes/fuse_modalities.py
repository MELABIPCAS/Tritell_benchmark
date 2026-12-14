#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 three-modality fusion configs (static/dyn_silent/dyn_speech probability averaging -> all-modality rows)
the three modality sample vectors of the same subject and condition each go through a logreg probe; argmax over averaged softmax probabilities.
features: feats_videomae (768 CLS) / feats_videomae_large (2048 mean+std) / openface (two dynamic modalities; static missing)
protocol: fixed + 5fold (subject-level, same split set as the main table)
output: /home/lijt/exp1/exp1_fusion_table.csv  ends with EXP1_FUSION_DONE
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
meta['split'] = meta.subject_id.map(fixed)
meta['fold'] = meta.subject_id.map(folds)

of = pd.read_csv(E1 / 'openface_au_features.csv', encoding='utf-8-sig')
of_cols = [c for c in of.columns if c not in ('name', 'n_frames', 'valid_ratio')]
of_map = {r['name']: r[of_cols].values.astype(float) for _, r in of.iterrows()}

def load(cfg):
    X, keep = [], []
    for _, r in meta.iterrows():
        if cfg == 'videomae':
            f = E1 / 'feats_videomae' / f'{r["name"]}.npy'
        elif cfg == 'videomae-large':
            f = E1 / 'feats_videomae_large' / f'{r["name"]}.npy'
        else:
            f = None
        if cfg == 'openface':
            if r['name'] in of_map:
                X.append(of_map[r['name']]); keep.append(True)
            else:
                X.append(np.full(len(of_cols), np.nan)); keep.append(False)
        elif f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(768 if cfg == 'videomae' else 2048, np.nan)); keep.append(False)
    X = np.array(X)
    return X, keep & np.isfinite(X).all(axis=1)

TASKS = {
    'T1': lambda c: ['CS' if x == 'CS' else 'DEC' for x in c],
    'T2': lambda c: list(c),
    'CvsZ': lambda c: [x for x in c],
    'ZvsJ': lambda c: [x for x in c],
}

results = []
for cfg in ('videomae', 'videomae-large', 'openface'):
    X, keep = load(cfg)
    for task, labfn in TASKS.items():
        if task == 'CvsZ':
            sel = meta.strategy_code.isin(['CS', 'ZQ']).values
        elif task == 'ZvsJ':
            sel = meta.strategy_code.isin(['ZQ', 'JQ']).values
        else:
            sel = np.ones(len(meta), bool)
        idx = np.where(sel & keep)[0]
        y3 = np.array(labfn(meta.strategy_code.values[idx]))
        sub = meta.iloc[idx]
        classes = sorted(set(y3))
        for proto in ('fixed', '5fold'):
            if proto == 'fixed':
                iters = [('fixed', (sub.split == 'train').values, (sub.split == 'test').values)]
            else:
                iters = [(f'fold{k}', (sub.fold != k).values, (sub.fold == k).values) for k in range(5)]
            fused_y, fused_p = [], []
            accs, f1s = [], []
            for tag, tr, te in iters:
                if tr.sum() < 5 or te.sum() < 3:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                clf.fit(X[idx][tr], y3[tr])
                proba = clf.predict_proba(X[idx][te])
                # fusion: average the three modality probabilities within each (subject, strategy) group
                df_te = sub.iloc[np.where(te)[0]][['subject_id', 'strategy_code']].reset_index(drop=True)
                df_te['y'] = y3[te]
                df_te['pi'] = range(len(df_te))
                gy, gp = [], []
                for (_, _), g in df_te.groupby(['subject_id', 'strategy_code']):
                    avg = proba[list(g.pi)].mean(0)
                    gy.append(g.y.iloc[0])
                    gp.append(classes[int(np.argmax(avg))])
                accs.append(accuracy_score(gy, gp))
                f1s.append(f1_score(gy, gp, average='macro'))
                fused_y += gy; fused_p += gp
            if not accs:
                continue
            row = dict(config=f'fusion3-{cfg}', task=task, proto=proto,
                       n=len(fused_y), acc=round(float(np.mean(accs)), 4),
                       f1=round(float(np.mean(f1s)), 4))
            results.append(row)
            print(f"[{cfg}/fusion/{task}/{proto}] n={row['n']} acc={row['acc']} F1={row['f1']}", flush=True)

pd.DataFrame(results).to_csv(E1 / 'exp1_fusion_table.csv', index=False, encoding='utf-8-sig')
print('EXP1_FUSION_DONE', flush=True)
