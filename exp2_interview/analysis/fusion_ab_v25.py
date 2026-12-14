#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v25: A/B two-group fusion experiments (segment-level, n<=549)
Group A visual multi-representation fusion (single modality, multiple priors):
  A0 single-feature reference: marlin(768) / maedfer(512) / maedfer_dfew(512) / hsem_emb(1280)
  A1: marlin+maedfer+hsem_emb
  A2: A1+maedfer_dfew
  A3: A2+AU(mean+max, 40)
Group B cross-modal fusion (on top of the A3 visual block):
  B1: +opensmile(88)   B2: +physio(~20)   B3: +opensmile+physio
  reference: opensmile / physio alone
each feature block z-score standardized on the training set then concatenated; LogReg(C=1) + MLP(256, 3 seeds)
tasks: T1/T2/emotion x fixed/5fold; ends with FUSION_AB_DONE
usage: venv/bin/python fusion_ab_v25.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')))

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    name = f"{trial}__{seg}"
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'seg_id': r['seg_id'], 'name': name})
print('meta:', len(samples), flush=True)

def load_block(name, loader):
    # return a list as long as samples, None for missing, keeping cross-block index alignment
    return [loader(s) for s in samples]

def npy_loader(d, key=None, pool=None):
    def f(s):
        p = d / f"{s['name']}.npy"
        if p.exists():
            return np.load(p).astype(np.float32)
        p2 = d / f"{s['name']}.npz"
        if p2.exists():
            z = np.load(p2)
            a = z[key] if key else z[list(z.keys())[0]]
            if pool == 'mean': return a.mean(0).astype(np.float32)
            if pool == 'meanmax': return np.concatenate([a.mean(0), a.max(0)]).astype(np.float32)
            return a.astype(np.float32)
        return None
    return f

blocks = {}
blocks['marlin'] = load_block('marlin', npy_loader(FE / 'marlin_seg'))
blocks['maedfer'] = load_block('maedfer', npy_loader(FE / 'maedfer_seg', key='emb'))
blocks['maedfer_dfew'] = load_block('maedfer_dfew', npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean'))
blocks['hsem_emb'] = load_block('hsem_emb', npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean'))
blocks['AU'] = load_block('AU', npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax'))

# csv block
def csv_block(path, drop_cols):
    df = pd.read_csv(path)
    seg2row = {}
    for _, r in df.iterrows():
        seg2row[str(r['seg_id'])] = r
    cols = [c for c in df.columns if c not in drop_cols]
    X = []
    for s in samples:
        r = seg2row.get(s['seg_id'])
        if r is None:
            X.append(None)
        else:
            v = pd.to_numeric(r[cols], errors='coerce').values.astype(np.float32)
            X.append(np.nan_to_num(v))
    return X

blocks['opensmile'] = csv_block(FE / 'opensmile_seg.csv',
                                ['seg_id', 'subject_id', 'strategy_code', 'modality'])
blocks['physio'] = csv_block(FE / 'physio_seg_features.csv',
                             ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end'])

for k in blocks:
    dims = {v.shape for v in blocks[k] if v is not None}
    print(f'block {k}: n={sum(v is not None for v in blocks[k])}, dims={dims}', flush=True)

GROUPS = {
    'A0-marlin': ['marlin'], 'A0-maedfer': ['maedfer'], 'A0-maedfer_dfew': ['maedfer_dfew'],
    'A0-hsem_emb': ['hsem_emb'],
    'A1-marlin+maedfer+hsem': ['marlin', 'maedfer', 'hsem_emb'],
    'A2-A1+maedfer_dfew': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew'],
    'A3-A2+AU': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU'],
    'B0-opensmile': ['opensmile'], 'B0-physio': ['physio'],
    'B1-A3+acoustic': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile'],
    'B2-A3+physio': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'physio'],
    'B3-A3+acoustic+physio': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile', 'physio'],
}

def mlp_probe(Xtr, ytr, Xte, yte, ncls, seed):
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
        pred = net(torch.from_numpy(Xte).cuda()).argmax(1).cpu().numpy()
    return accuracy_score(yte, pred), f1_score(yte, pred, average='macro')

def run_group(gname, bnames, tag, labels, num_classes, idx_map):
    y_all = np.array(labels)
    g_all = np.array([s['sid'] for s in samples])
    ok = np.array([all(bl[i] is not None for bl in (blocks[b] for b in bnames))
                   for i in range(len(samples))])
    ok &= np.array([i in idx_map for i in range(len(samples))])
    idxs = np.where(ok)[0]
    if len(idxs) == 0:
        return
    y, g = y_all[idxs], g_all[idxs]
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        accs, f1s = [], []
        for tr_s, te_s in folds:
            tr = np.array([x in tr_s for x in g]); te = np.array([x in te_s for x in g])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            # standardize each block on the training set before concatenation
            Xtr_parts, Xte_parts = [], []
            for b in bnames:
                Bm = np.stack([blocks[b][i] for i in idxs]).astype(np.float32)
                sc = StandardScaler().fit(Bm[tr])
                Xtr_parts.append(sc.transform(Bm[tr])); Xte_parts.append(sc.transform(Bm[te]))
            Xtr = np.concatenate(Xtr_parts, 1); Xte = np.concatenate(Xte_parts, 1)
            clf = LogisticRegression(C=1.0, max_iter=3000)
            clf.fit(Xtr, y[tr])
            pred = clf.predict(Xte)
            a_lr = accuracy_score(y[te], pred); f_lr = f1_score(y[te], pred, average='macro')
            sa = [mlp_probe(Xtr, y[tr], Xte, y[te], num_classes, sd) for sd in (42, 1, 7)]
            accs.append((a_lr, np.mean([x[0] for x in sa])))
            f1s.append((f_lr, np.mean([x[1] for x in sa])))
        accs = np.array(accs); f1s = np.array(f1s)
        print(f'[{gname}/{tag}/{proto}] n={len(y)} '
              f'LogReg acc={accs[:,0].mean():.3f}±{accs[:,0].std():.3f} F1={f1s[:,0].mean():.3f}±{f1s[:,0].std():.3f} | '
              f'MLP acc={accs[:,1].mean():.3f}±{accs[:,1].std():.3f} F1={f1s[:,1].mean():.3f}±{f1s[:,1].std():.3f}',
              flush=True)

def run_all_tasks(idx_map_builder):
    for gname, bnames in GROUPS.items():
        y2 = [LABEL2[s['code']] for s in samples]
        run_group(gname, bnames, 'T1 binary', y2, 2, idx_map_builder(None))
        y3 = [LABEL3[s['code']] for s in samples]
        run_group(gname, bnames, 'T2 3-class', y3, 3, idx_map_builder(None))

all_idx = lambda _ : {i for i in range(len(samples))}
run_all_tasks(all_idx)

emo_cnt = Counter(s['emotion'] for s in samples)
emos = sorted([e for e, c in emo_cnt.items() if c >= 10])
if len(emos) >= 2:
    EMAP = {e: i for i, e in enumerate(emos)}
    emo_set = {i for i, s in enumerate(samples) if s['emotion'] in EMAP}
    print('emotion classes:', {e: emo_cnt[e] for e in emos}, flush=True)
    for gname, bnames in GROUPS.items():
        ye = [EMAP.get(s['emotion'], -1) for s in samples]
        run_group(gname, bnames, 'emotion recognition', ye, len(emos), emo_set)

print('\nFUSION_AB_DONE', flush=True)
