#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v47: all cached-feature methods x pairwise classification (CSvsZQ / ZQvsJQ) completion
motivation: v34 only did pairwise classification for the 6 fusion configs; reviewers may ask "what about other comparison methods".
this script runs T1/T2/CSvsZQ/ZQvsJQ x fixed/5fold for every method with cached segment-level features,
protocol exactly the same as v34 (LogReg C=1.0 max_iter=3000, StandardScaler fit on training folds,
subject-level splits, with masks built from each method's own available segments).
additionally, 10x5 repeated CV (v45 protocol) for the two pairwise tasks gives robust mean +/- sd.
end-to-end methods (DFER-CLIP/HTNet/STSTNet/BCDNN/MMNet/FGRL) have no cached features and are not in this table.
output: /home/lijt/v47_pair_all.csv, /home/lijt/v47_pair_all_repcv.csv; ends with V47_DONE
usage: /home/lijt/deception_work/venv/bin/python stats_v47_pair_all.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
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
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
PAIR_TASKS = {'CSvsZQ': ('CS', 'ZQ'), 'ZQvsJQ': ('ZQ', 'JQ')}

segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
samples = [{'sid': int(r['subject_id']), 'code': r['strategy_code'], 'mod': r['modality'],
            'seg_id': r['seg_id'], 'trial': r['seg_id'].split('/')[0],
            'segname': r['seg_id'].split('/')[-1],
            'name': f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}"}
           for r in segs_meta]

def load_npy(p):
    try:
        a = np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return a
    except Exception:
        return None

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

def videomae_loader(s):
    return load_npy(FE / 'videomae_seg' / str(s['sid']) / s['trial'] / f"{s['segname']}.npy")

def csv_block(path, drop_cols):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop_cols]
    return [None if seg2row.get(s['seg_id']) is None else
            np.nan_to_num(pd.to_numeric(seg2row[s['seg_id']][cols], errors='coerce').values.astype(np.float32))
            for s in samples]

blocks = {
    'VideoMAE': [videomae_loader(s) for s in samples],
    'MARLIN': [npy_loader(FE / 'marlin_seg')(s) for s in samples],
    'MAE-DFER': [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples],
    'MAE-DFER-DFEW': [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples],
    'HSEmotion': [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples],
    'AU94': [npy_loader(FE / 'face_v15_seg')(s) for s in samples],
    'openSMILE': csv_block(FE / 'opensmile_seg.csv', ['seg_id', 'subject_id', 'strategy_code', 'modality']),
    'Physio21': csv_block(FE / 'physio_seg_features.csv',
                          ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end']),
}
for k, v in blocks.items():
    print(k, 'avail:', sum(x is not None for x in v), flush=True)

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
tr_s = {s for s, v in split_fixed.items() if v == 'train'}
te_s = {s for s, v in split_fixed.items() if v == 'test'}

def labels_for(task, idxs):
    codes = [samples[i]['code'] for i in idxs]
    if task == 'T1':
        return np.array([LABEL2[c] for c in codes])
    if task == 'T2':
        return np.array([LABEL3[c] for c in codes])
    ca, cb = PAIR_TASKS[task]
    return np.array([0 if c == ca else 1 for c in codes])

TASKS = ['T1', 'T2', 'CSvsZQ', 'ZQvsJQ']
rows = []
for mname, blk in blocks.items():
    for task in TASKS:
        pair = PAIR_TASKS.get(task)
        ok = [i for i in range(len(samples)) if blk[i] is not None
              and (pair is None or samples[i]['code'] in pair)]
        y = labels_for(task, ok)
        g = np.array([samples[i]['sid'] for i in ok])
        X = np.stack([blk[i] for i in ok]).astype(np.float32)
        prior_acc = np.bincount(y).max() / len(y)
        split_defs = [('fixed', [(np.array([x in tr_s for x in g]),
                                  np.array([x in te_s for x in g]))])]
        split_defs.append(('5fold', [(np.array([folds_5.get(x, -1) != k for x in g]),
                                      np.array([folds_5.get(x, -1) == k for x in g]))
                                     for k in K5]))
        for proto, fdefs in split_defs:
            facc, ff1 = [], []
            for tr_m, te_m in fdefs:
                if tr_m.sum() == 0 or te_m.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr_m])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr_m]), y[tr_m])
                pred = clf.predict(sc.transform(X[te_m]))
                facc.append(accuracy_score(y[te_m], pred))
                ff1.append(f1_score(y[te_m], pred, average='macro'))
            rows.append(dict(method=mname, task=task, proto=proto, n=len(y),
                             prior=round(prior_acc, 4),
                             acc=round(np.mean(facc), 4), acc_sd=round(np.std(facc), 4),
                             f1=round(np.mean(ff1), 4), f1_sd=round(np.std(ff1), 4)))
        print(f'{mname}/{task} done', flush=True)

pd.DataFrame(rows).to_csv('/home/lijt/v47_pair_all.csv', index=False, encoding='utf-8-sig')

# ---- 10x5 repeated CV for pairwise tasks (v45 protocol; unit of analysis = fold) ----
rep_rows = []
NSEEDS, K = 10, 5
for mname, blk in blocks.items():
    for task, pair in PAIR_TASKS.items():
        ok = [i for i in range(len(samples)) if blk[i] is not None and samples[i]['code'] in pair]
        y = labels_for(task, ok)
        g = np.array([samples[i]['sid'] for i in ok])
        X = np.stack([blk[i] for i in ok]).astype(np.float32)
        sids = np.array(sorted(set(g.tolist())))
        for seed in range(NSEEDS):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(sids)
            fold_of = {int(s): int(k) for k in range(K) for s in np.array_split(perm, K)[k]}
            for fold in range(K):
                tr = np.array([fold_of[x] != fold for x in g])
                te = ~tr
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                rep_rows.append(dict(method=mname, task=task, seed=seed, fold=fold,
                                     n_test=int(te.sum()),
                                     acc=accuracy_score(y[te], pred),
                                     f1=f1_score(y[te], pred, average='macro')))
        print(f'repCV {mname}/{task} done', flush=True)

df_r = pd.DataFrame(rep_rows)
df_r.to_csv('/home/lijt/v47_pair_all_repcv.csv', index=False, encoding='utf-8-sig')
summ = df_r.groupby(['method', 'task'])['f1'].agg(['mean', 'std', 'median']).round(4)
print(summ.to_string(), flush=True)
print('V47_DONE', flush=True)
