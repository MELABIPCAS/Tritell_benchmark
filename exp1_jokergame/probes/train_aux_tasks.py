#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 auxiliary tasks (aligned with the Exp2 v5 trio): E1 valence 3-class / E2 emotion 3-class / E3 AU detection Top8
features: events-videomae(768) / events-videomae-large(2048) / events-openface (dynamic subset)
protocol: fixed (28/6/6 subject-level) + 5fold (5x8 subjects), logreg + StandardScaler, same protocol as the main table
output: /home/lijt/exp1/exp1_aux_tasks.csv + aux_preds/*.npz  ends with EXP1_AUX_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

E1 = Path(EXP1_OUT)
OUT = E1 / 'aux_preds'
OUT.mkdir(exist_ok=True)

em = pd.read_csv(E1 / 'exp1_event_meta.csv', encoding='utf-8-sig')

# ---------- Labels ----------
V3 = {'positive', 'neutral', 'negative'}
E3EMO = {'happy', 'neutral', 'disgust'}
em['y_valence'] = em.valence.where(em.valence.isin(V3))
em['y_emotion'] = em.emotion.where(em.emotion.isin(E3EMO))

def split_au(s):
    if pd.isna(s):
        return []
    return [int(x) for x in re.split(r'[、,，;；\s]+', str(s)) if x.strip().isdigit()]

em['au_set'] = em['au_list'].apply(split_au)
au_counts = {}
for s in em.au_set:
    for a in s:
        au_counts[a] = au_counts.get(a, 0) + 1
TOP8 = [a for a, c in sorted(au_counts.items(), key=lambda x: -x[1])[:8]]
print('E3 Top8 AU:', [(a, au_counts[a]) for a in TOP8], flush=True)

# ---------- Feature assembly ----------
def load_vecd(feat_dir, df, dim):
    X, keep = [], []
    for _, r in df.iterrows():
        f = Path(feat_dir) / f"{r.event_id}.npy"
        if f.exists():
            X.append(np.load(f)); keep.append(True)
        else:
            X.append(np.full(dim, np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

of = pd.read_csv(E1 / 'openface_au_event_features.csv', encoding='utf-8-sig')
of_cols = [c for c in of.columns if c not in ('name', 'n_frames', 'valid_ratio')]
of_map = {r['name']: r[of_cols].values.astype(float) for _, r in of.iterrows()}

def load_of(df):
    X, keep = [], []
    for _, r in df.iterrows():
        if r.event_id in of_map:
            X.append(of_map[r.event_id]); keep.append(True)
        else:
            X.append(np.full(len(of_cols), np.nan)); keep.append(False)
    return np.array(X), np.array(keep)

CONFIGS = {
    'events-videomae': lambda df: load_vecd(E1 / 'feats_events_videomae', df, 768),
    'events-videomae-large': lambda df: load_vecd(E1 / 'feats_events_videomae_large', df, 2048),
    'events-openface': load_of,
}

results = []

def run_single(cfg, task, df, y):
    X, keep = CONFIGS[cfg](df)
    ok = keep & pd.notna(y).values & np.isfinite(X).all(axis=1)
    Xk, yk = X[ok], y[ok].astype(str).values
    sids = df.subject_id.values[ok]
    eids = df.event_id.values[ok]
    if len(np.unique(yk)) < 2:
        return
    splits = [('fixed', sids, df.split.values[ok])]
    for proto in ('fixed', '5fold'):
        accs, f1s = [], []
        preds_full = np.full(len(yk), '', dtype=object)
        if proto == 'fixed':
            tr = np.array([s == 'train' for s in df.split.values[ok]])
            te = np.array([s == 'test' for s in df.split.values[ok]])
            iters = [('fixed', tr, te)]
        else:
            iters = [(f'fold{k}', np.array([f != k for f in df.fold.values[ok]]),
                      np.array([f == k for f in df.fold.values[ok]])) for k in range(5)]
        for tag, tr_i, te_i in iters:
            if tr_i.sum() < 5 or te_i.sum() < 3:
                continue
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            clf.fit(Xk[tr_i], yk[tr_i])
            p = clf.predict(Xk[te_i])
            preds_full[te_i] = p
            accs.append(accuracy_score(yk[te_i], p))
            f1s.append(f1_score(yk[te_i], p, average='macro'))
        if not accs:
            continue
        np.savez_compressed(OUT / f'exp1aux_{cfg}_{task}_{proto}.npz',
                            y=yk, pred=preds_full, sids=sids, event_ids=eids)
        row = dict(config=cfg, task=task, proto=proto, n=int((preds_full != '').sum()),
                   acc=round(float(np.mean(accs)), 4), f1=round(float(np.mean(f1s)), 4))
        results.append(row)
        print(f"[{cfg}/{task}/{proto}] n={row['n']} acc={row['acc']} F1={row['f1']}", flush=True)

for cfg in CONFIGS:
    dv = em[em.y_valence.notna()]
    run_single(cfg, 'E1_valence', dv, dv.y_valence)
    de = em[em.y_emotion.notna()]
    run_single(cfg, 'E2_emotion', de, de.y_emotion)

# ---------- E3 AU detection Top8 (multi-label binarization, micro/macro F1) ----------
for cfg in CONFIGS:
    X, keep = CONFIGS[cfg](em)
    keep = keep & np.isfinite(X).all(axis=1)
    for au in TOP8:
        y = np.array([1 if au in s else 0 for s in em.au_set])
        for proto in ('fixed', '5fold'):
            accs, f1s = [], []
            if proto == 'fixed':
                iters = [('fixed', (em.split == 'train').values, (em.split == 'test').values)]
            else:
                iters = [(f'fold{k}', (em.fold != k).values, (em.fold == k).values) for k in range(5)]
            ok = keep
            for tag, tr_i, te_i in iters:
                tr_i, te_i = tr_i & ok, te_i & ok
                if tr_i.sum() < 5 or te_i.sum() < 3 or y[tr_i].sum() < 2 or y[te_i].sum() < 1:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                clf.fit(X[tr_i], y[tr_i])
                p = clf.predict(X[te_i])
                f1s.append(f1_score(y[te_i], p, average='binary', zero_division=0))
            if not f1s:
                continue
            results.append(dict(config=cfg, task=f'E3_AU{au}', proto=proto,
                                n=int((keep & ((em.split == 'test') if proto == 'fixed' else True)).sum()),
                                acc=np.nan, f1=round(float(np.mean(f1s)), 4)))
    # micro/macro summary (fixed + 5fold, all Top8 unions)
    for proto in ('fixed', '5fold'):
        Ytrue, Ypred = [], []
        if proto == 'fixed':
            iters = [('fixed', (em.split == 'train').values, (em.split == 'test').values)]
        else:
            iters = [(f'fold{k}', (em.fold != k).values, (em.fold == k).values) for k in range(5)]
        for tag, tr_i, te_i in iters:
            tr_i, te_i = tr_i & keep, te_i & keep
            if tr_i.sum() < 5 or te_i.sum() < 3:
                continue
            Yt = np.stack([[1 if au in s else 0 for au in TOP8] for s in em.au_set.values[te_i]])
            Yp = np.zeros_like(Yt)
            for j, au in enumerate(TOP8):
                y = np.array([1 if au in s else 0 for s in em.au_set])
                if y[tr_i].sum() < 2:
                    continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
                clf.fit(X[tr_i], y[tr_i])
                Yp[:, j] = clf.predict(X[te_i])
            Ytrue.append(Yt); Ypred.append(Yp)
        if not Ytrue:
            continue
        Yt = np.concatenate(Ytrue); Yp = np.concatenate(Ypred)
        micro = f1_score(Yt.ravel(), Yp.ravel(), zero_division=0)
        macro = f1_score(Yt, Yp, average='macro', zero_division=0)
        results.append(dict(config=cfg, task='E3_microF1', proto=proto, n=int(Yt.shape[0]),
                            acc=np.nan, f1=round(float(micro), 4)))
        results.append(dict(config=cfg, task='E3_macroF1', proto=proto, n=int(Yt.shape[0]),
                            acc=np.nan, f1=round(float(macro), 4)))
        print(f'[{cfg}/E3/{proto}] n={Yt.shape[0]} microF1={micro:.4f} macroF1={macro:.4f}', flush=True)

pd.DataFrame(results).to_csv(E1 / 'exp1_aux_tasks.csv', index=False, encoding='utf-8-sig')
print('EXP1_AUX_DONE', flush=True)
