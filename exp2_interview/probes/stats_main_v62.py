#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stats_main_v62: Exp2 (subjects 2-78) frozen features + shallow probes main table (v62 protocol; Exp1 subjects removed)
export per-sample predictions of the 6 key configs on T1/T2/CSvsZQ/ZQvsJQ (fixed test-set predictions + 5-fold out-of-fold predictions,
exactly one test prediction per sample):
  (1) per-fold Acc/F1 of each config
  (2) export out-of-fold predictions for paired tests: McNemar (corrected binomial test) + Wilcoxon signed-rank
configs: S0=MAE-DFER-DFEW emb_avg (best single feature), S1=HSEmotion emb,
      A2=4-way visual, B1=A3+acoustic, B2=A3+physio, B3=A3+acoustic+physio
output: features/stats_preds/v62_{tag}{config}_{task}_{proto}.npz (y, pred, sids, seg_ids)
ends with STATS_DONE v62
usage: venv/bin/python stats_main_v62.py <gpu>
(the docstring is inherited from the v26 statistics script; the v62 version's body has been changed to the exp2-only protocol and the v62_ output prefix)
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, json
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from itertools import combinations
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binomtest, wilcoxon
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
OUTP = FE / 'stats_preds'
OUTP.mkdir(exist_ok=True)
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
# Table 6 pools predictions on matched clips after training on both batches.
manifest = os.environ.get('SEG_META', 'videomae_seg_meta.csv')
known = {'videomae_seg_meta.csv': ('ball_', 466),
         'videomae_seg_meta_1778.csv': ('b1778_', 369)}
default_tag, expected = known.get(Path(manifest).name, ('custom_', None))
tag = os.environ.get('TAG', default_tag)
with (FE / manifest).open(encoding='utf-8-sig') as handle:
    segs_meta = list(csv.DictReader(handle))
if expected and len(segs_meta) != expected:
    raise ValueError(f'{manifest}: expected {expected} clips, found {len(segs_meta)}')
if tag in {'ball_', 'b1778_'} and tag != default_tag:
    raise ValueError(f'TAG={tag} does not match {manifest}')
print(f'Training manifest: {manifest}, output prefix: v62_{tag}')

samples = [{'sid': int(r['subject_id']), 'code': r['strategy_code'],
            'emotion': r['emotion'], 'seg_id': r['seg_id'],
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
blocks['maedfer_dfew'] = [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples]
blocks['hsem_emb'] = [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples]
blocks['marlin'] = [npy_loader(FE / 'marlin_seg')(s) for s in samples]
blocks['maedfer'] = [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples]
blocks['AU'] = [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples]

def csv_block(path, drop_cols):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop_cols]
    X = []
    for s in samples:
        r = seg2row.get(s['seg_id'])
        X.append(None if r is None else
                  np.nan_to_num(pd.to_numeric(r[cols], errors='coerce').values.astype(np.float32)))
    return X

blocks['opensmile'] = csv_block(FE / 'opensmile_seg.csv',
                                ['seg_id', 'subject_id', 'strategy_code', 'modality'])
blocks['physio'] = csv_block(FE / 'physio_seg_features.csv',
                             ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end'])

VIS = ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU']
CONFIGS = {
    'S0-maedfer_dfew': ['maedfer_dfew'],
    'S1-hsem_emb': ['hsem_emb'],
    'A2-visual4': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew'],
    'B1-A3+acoustic': VIS + ['opensmile'],
    'B2-A3+physio': VIS + ['physio'],
    'B3-A3+acoustic+physio': VIS + ['opensmile', 'physio'],
}

def mlp_fit_pred(Xtr, ytr, Xte, ncls, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(256, ncls)).cuda()
    cnt = Counter(ytr.tolist())
    w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(ncls)],
                     dtype=torch.float32).cuda()
    ce = nn.CrossEntropyLoss(weight=w / w.sum() * ncls)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr).cuda(); ytr_t = torch.from_numpy(ytr).long().cuda()
    n = len(Xtr)
    for ep in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            loss = ce(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.from_numpy(Xte).cuda()).argmax(1).cpu().numpy()

results = {}  # (cfg, task, proto) -> dict(y, pred, sids, fold_stats)

def run_config(cfg, bnames, task, labels, num_classes):
    y_all = np.array(labels)
    g_all = np.array([s['sid'] for s in samples])
    ok = np.array([all(blocks[b][i] is not None for b in bnames) for i in range(len(samples))])
    idxs = np.where(ok)[0]
    y, g = y_all[idxs], g_all[idxs]
    Bm_list = {b: np.stack([blocks[b][i] for i in idxs]).astype(np.float32) for b in bnames}

    # fixed
    tr_s = {s2 for s2, v in split_fixed.items() if v == 'train'}
    te_s = {s2 for s2, v in split_fixed.items() if v == 'test'}
    tr = np.array([x in tr_s for x in g]); te = np.array([x in te_s for x in g])
    for proto, fold_list in [('fixed', [(tr, te, 0)])]:
        pass
    # unified handling of fixed + 5fold
    split_defs = [('fixed', [(tr, te, 0)])] + [
        ('5fold', [(np.array([x in {s2 for s2, f in folds_5.items() if f != k} for x in g]),
                    np.array([x in {s2 for s2, f in folds_5.items() if f == k} for x in g]), k)
                   for k in K5])]
    for proto, fdefs in split_defs:
        # out-of-fold predictions (5fold: one test prediction per sample; fixed: test-set predictions)
        oof = np.full(len(y), -1)
        fold_f1, fold_acc = [], []
        for tr_m, te_m, k in fdefs:
            if tr_m.sum() == 0 or te_m.sum() == 0:
                continue
            Xtr = np.concatenate([StandardScaler().fit(Bm_list[b][tr_m]).transform(Bm_list[b][tr_m]) for b in bnames], 1)
            Xte = np.concatenate([StandardScaler().fit(Bm_list[b][tr_m]).transform(Bm_list[b][te_m]) for b in bnames], 1)
            clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr_m])
            pred = clf.predict(Xte)
            oof[te_m] = pred
            fold_acc.append(accuracy_score(y[te_m], pred))
            fold_f1.append(f1_score(y[te_m], pred, average='macro'))
        seg_ids = np.array([samples[i]['seg_id'] for i in idxs])
        results[(cfg, task, proto)] = {
            'y': y, 'pred': oof, 'sids': g, 'seg_ids': seg_ids,
            'fold_acc': fold_acc, 'fold_f1': fold_f1}
        np.savez_compressed(OUTP / f'v62_{tag}{cfg}_{task}_{proto}.npz',
                            y=y, pred=oof, sids=g, seg_ids=seg_ids)
        fa, ff = np.mean(fold_acc), np.mean(fold_f1)
        print(f'[{cfg}/{task}/{proto}] n={len(y)} acc={fa:.3f}±{np.std(fold_acc):.3f} '
              f'F1={ff:.3f}+/-{np.std(fold_f1):.3f} (LogReg verification)', flush=True)

y2 = [LABEL2[s['code']] for s in samples]
y3 = [LABEL3[s['code']] for s in samples]
codes = [s['code'] for s in samples]
# T2 pairwise binary tasks: CS vs ZQ, ZQ vs JQ (rerun within each subset)
PAIR_TASKS = {'CSvsZQ': ('CS', 'ZQ'), 'ZQvsJQ': ('ZQ', 'JQ')}

for cfg, bnames in CONFIGS.items():
    run_config(cfg, bnames, 'T1', y2, 2)
    run_config(cfg, bnames, 'T2', y3, 3)
    for tname, (ca, cb) in PAIR_TASKS.items():
        sub = np.array([c in (ca, cb) for c in codes])
        # temporarily rewrite at samples granularity: run with the masked version
        y_pair = [0 if c == ca else 1 for c in codes]
        # back up the original samples-level label mapping, implemented via a global mask
        import builtins
        orig_samples = samples
        sub_idx = np.where(sub)[0]
        samples_bak = globals().get('samples')
        globals()['samples'] = [orig_samples[i] for i in sub_idx]
        # blocks need the same mask applied
        blocks_bak = {k: v for k, v in blocks.items()}
        for k in blocks:
            blocks[k] = [blocks_bak[k][i] for i in sub_idx]
        run_config(cfg, bnames, tname, [y_pair[i] for i in sub_idx], 2)
        globals()['samples'] = samples_bak
        for k in blocks:
            blocks[k] = blocks_bak[k]

print('STATS_DONE v62 (exp2 only, n=%d)' % len(samples), flush=True)
