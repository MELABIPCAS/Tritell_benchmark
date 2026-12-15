#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v54: per-sample out-of-fold predictions of the six main baselines on 10x5 repeated-CV frozen splits
motivation: GenLie/PECL significant pairwise claims must be verified on the same set of repcv splits (two-stage gate).
splits: repcv_partitions.json (10 repeats x 5-fold subject splits, seed 9100+r,
      same file as train_genlie_repcv_v52 / train_pecl_repcv_v53).
recipe: exactly the same as stats_preds_v34 -- feature blocks maedfer_dfew/hsem_emb/marlin/maedfer/AU/
      opensmile/physio; per fold, StandardScaler fit per block on the training folds, then concat; LogReg C=1.0
      max_iter=3000。
output: $DECEPTION_WORK/repcv_baselines/{cfg}_{task}.npz
      (names(n,) y(n,) sids(n,) pred(50,n) prob(50,n,C); non-test samples have pred=-1/prob=nan)
ends with BASELINE_REPCV_DONE
usage: python run_baseline_repcv_v54.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
OUT = Path(os.environ.get('REPCV_BASELINE_OUT', WORK / 'repcv_baselines'))
OUT.mkdir(parents=True, exist_ok=True)
PART_F = Path(__file__).resolve().with_name('repcv_partitions.json')
PARTS = json.loads(PART_F.read_text(encoding='utf-8'))
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
PAIR_TASKS = {'CSvsZQ': ('CS', 'ZQ'), 'ZQvsJQ': ('ZQ', 'JQ')}

segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')))
samples = [{'sid': int(r['subject_id']), 'code': r['strategy_code'],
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

def csv_block(path, drop_cols):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop_cols]
    return [None if seg2row.get(s['seg_id']) is None else
            np.nan_to_num(pd.to_numeric(seg2row[s['seg_id']][cols], errors='coerce').values.astype(np.float32))
            for s in samples]

blocks = {
    'maedfer_dfew': [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples],
    'hsem_emb': [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples],
    'marlin': [npy_loader(FE / 'marlin_seg')(s) for s in samples],
    'maedfer': [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples],
    'AU': [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples],
    'opensmile': csv_block(FE / 'opensmile_seg.csv',
                           ['seg_id', 'subject_id', 'strategy_code', 'modality']),
    'physio': csv_block(FE / 'physio_seg_features.csv',
                        ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end']),
}
for k, v in blocks.items():
    print(k, 'avail:', sum(x is not None for x in v), flush=True)

VIS = ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU']
CONFIGS = {
    'S0-maedfer_dfew': ['maedfer_dfew'],
    'S1-hsem_emb': ['hsem_emb'],
    'A2-visual4': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew'],
    'B1-A3+acoustic': VIS + ['opensmile'],
    'B2-A3+physio': VIS + ['physio'],
    'B3-A3+acoustic+physio': VIS + ['opensmile', 'physio'],
}
TASKS = ['T1', 'T2', 'CSvsZQ', 'ZQvsJQ']

def labels_for(task, idxs):
    codes = [samples[i]['code'] for i in idxs]
    if task == 'T1':
        return np.array([LABEL2[c] for c in codes])
    if task == 'T2':
        return np.array([LABEL3[c] for c in codes])
    ca, cb = PAIR_TASKS[task]
    return np.array([0 if c == ca else 1 for c in codes])

for cfg, bnames in CONFIGS.items():
    for task in TASKS:
        outp = OUT / f'{cfg}_{task}.npz'
        if outp.exists():
            print(f'skip {cfg}/{task}', flush=True)
            continue
        pair = PAIR_TASKS.get(task)
        ok = np.array([all(blocks[b][i] is not None for b in bnames)
                       and (pair is None or samples[i]['code'] in pair)
                       for i in range(len(samples))])
        idxs = np.where(ok)[0]
        y = labels_for(task, idxs)
        g = np.array([samples[i]['sid'] for i in idxs])
        names = np.array([samples[i]['name'] for i in idxs])
        ncls = len(set(y.tolist()))
        Bm = {b: np.stack([blocks[b][i] for i in idxs]).astype(np.float32) for b in bnames}
        pred_all = np.full((50, len(idxs)), -1, dtype=np.int64)
        prob_all = np.full((50, len(idxs), ncls), np.nan, dtype=np.float32)
        for r in range(10):
            folds = PARTS[str(r)]
            for k in range(5):
                te_sids = set(folds[k])
                te = np.array([x in te_sids for x in g])
                tr = ~te
                if te.sum() == 0 or tr.sum() == 0:
                    continue
                Xtr = np.concatenate([StandardScaler().fit(Bm[b][tr]).transform(Bm[b][tr])
                                      for b in bnames], 1)
                Xte = np.concatenate([StandardScaler().fit(Bm[b][tr]).transform(Bm[b][te])
                                      for b in bnames], 1)
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr])
                pred_all[r * 5 + k, te] = clf.predict(Xte)
                prob_all[r * 5 + k, te, :] = clf.predict_proba(Xte)[:, :ncls]
            print(f'{cfg}/{task} rep{r} done', flush=True)
        np.savez_compressed(outp, names=names, y=y, sids=g,
                            pred=pred_all, prob=prob_all,
                            config=dict(cfg=cfg, task=task, blocks=bnames,
                                        protocol='repcv 10x5 frozen partitions seed9100+r',
                                        clf='LogReg C=1.0 max_iter=3000 per-block StandardScaler'))
        print(f'[saved] {outp.name} n={len(idxs)}', flush=True)
print('BASELINE_REPCV_DONE', flush=True)
