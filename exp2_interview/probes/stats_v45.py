#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v45: repeated cross-validation of B1 vs B1+dual-window (10 seeds x 5 folds, paired splits)
statistics protocol consistent with v26/v34 -- the unit of analysis is the fold/repeat (not the sample), avoiding pseudo-replication:
  outputs macro F1 of both configs per fold per repeat, for local Wilcoxon (repeat means) + NB corrected t-test.
splits: generated the same way as split_5fold (subject-level random), seeds 0..9; the two configs share the same splits (paired).
tasks: T1, CSvsZQ (the two tasks where the v43 gain lives).
output: features/stats_preds/v45_rep_folds.csv (seed, fold, cfg, task, acc, f1); ends with V45_DONE
usage: echo melab123 | sudo -S venv/bin/python stats_v45.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

def load_npy(p):
    try:
        a = np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return a.mean(axis=0) if a.ndim > 1 else a
    except Exception:
        return None

# ---- Segment-level B1 block + dual-window broadcast block (same as v43 Part B) ----
segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
samples = [{'sid': int(r['subject_id']), 'code': r['strategy_code'], 'mod': r['modality'],
            'seg_id': r['seg_id'],
            'name': f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}"}
           for r in segs_meta]

def npy_loader(d, key=None, pool=None):
    def f(s):
        p = d / f"{s['name']}.npy"
        if p.exists():
            return np.load(p).astype(np.float32)
        p2 = d / f"{s['name']}.npz"
        if p2.exists():
            z = np.load(p2)
            a = z[key] if key else z[list(z.keys())[0]]
            if pool == 'mean':
                return a.mean(0).astype(np.float32)
            if pool == 'meanmax':
                return np.concatenate([a.mean(0), a.max(0)]).astype(np.float32)
            return a.astype(np.float32)
        return None
    return f

blocks = {}
blocks['marlin'] = [npy_loader(FE / 'marlin_seg')(s) for s in samples]
blocks['maedfer'] = [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples]
blocks['hsem_emb'] = [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples]
blocks['maedfer_dfew'] = [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples]
blocks['AU'] = [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples]
df_os = pd.read_csv(FE / 'opensmile_seg.csv')
seg2row = {str(r['seg_id']): r for _, r in df_os.iterrows()}
os_cols = [c for c in df_os.columns if c not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
blocks['opensmile'] = [
    None if seg2row.get(s['seg_id']) is None else
    np.nan_to_num(pd.to_numeric(seg2row[s['seg_id']][os_cols], errors='coerce').values.astype(np.float32))
    for s in samples]

wavlm_stmt_a, os_stmt_a = {}, {}
for npy in (FE / 'wavlm/statement_windows/all').glob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-all-stmt$', npy.stem)
    if m:
        wavlm_stmt_a[(int(m.group(1)), m.group(2))] = load_npy(npy)
df_st = pd.read_csv(FE / 'opensmile_stmt.csv', encoding='utf-8-sig')
st_cols = [c for c in df_st.columns if c not in ('trial', 'sid', 'code', 'mod', 'dur')]
for _, r in df_st[df_st['mod'] == 'all'].iterrows():
    v = pd.to_numeric(r[st_cols], errors='coerce').values.astype(np.float32)
    os_stmt_a[(int(r['sid']), r['code'])] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
blocks['wavlm_stmt'] = [wavlm_stmt_a.get((s['sid'], s['code'])) if s['mod'] == 'all' else None for s in samples]
blocks['os_stmt'] = [os_stmt_a.get((s['sid'], s['code'])) if s['mod'] == 'all' else None for s in samples]

B1 = ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile']
CFGS = {'B1': B1, 'B1+stmt2': B1 + ['wavlm_stmt', 'os_stmt']}

# common subset (all condition with all blocks available)
ok_idx = [i for i, s in enumerate(samples)
          if s['mod'] == 'all' and all(blocks[b][i] is not None for b in CFGS['B1+stmt2'])]
print('common subset:', len(ok_idx), flush=True)
sids = np.array(sorted({samples[i]['sid'] for i in ok_idx}))
NSEEDS, K = 10, 5

rows = []
for seed in range(NSEEDS):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(sids)
    fold_of = {int(s): int(k) for k in range(K) for s in np.array_split(perm, K)[k]}
    for task in ('T1', 'CSvsZQ'):
        if task == 'T1':
            t_idx = ok_idx
            y = np.array([LABEL2[samples[i]['code']] for i in t_idx])
        else:
            t_idx = [i for i in ok_idx if samples[i]['code'] in ('CS', 'ZQ')]
            y = np.array([0 if samples[i]['code'] == 'CS' else 1 for i in t_idx])
        g = np.array([samples[i]['sid'] for i in t_idx])
        for fold in range(K):
            tr = np.array([fold_of[x] != fold for x in g])
            te = ~tr
            tri, tei = np.where(tr)[0], np.where(te)[0]
            for cfg, bnames in CFGS.items():
                btr = [np.stack([blocks[b][t_idx[i]] for i in tri]) for b in bnames]
                bte = [np.stack([blocks[b][t_idx[i]] for i in tei]) for b in bnames]
                Xtr = np.concatenate([StandardScaler().fit(btr[b]).transform(btr[b]) for b in range(len(bnames))], 1)
                Xte = np.concatenate([StandardScaler().fit(btr[b]).transform(bte[b]) for b in range(len(bnames))], 1)
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr])
                pred = clf.predict(Xte)
                rows.append(dict(seed=seed, fold=fold, cfg=cfg, task=task,
                                 acc=accuracy_score(y[te], pred),
                                 f1=f1_score(y[te], pred, average='macro'), n_test=int(te.sum())))
        print(f'seed {seed} {task} done', flush=True)

df = pd.DataFrame(rows)
df.to_csv(FE / 'stats_preds/v45_rep_folds.csv', index=False, encoding='utf-8-sig')
piv = df.pivot_table(index=['seed', 'task'], columns='cfg', values='f1', aggfunc='mean')
piv['diff'] = piv['B1+stmt2'] - piv['B1']
print(piv.round(4).to_string(), flush=True)
print('V45_DONE', flush=True)
