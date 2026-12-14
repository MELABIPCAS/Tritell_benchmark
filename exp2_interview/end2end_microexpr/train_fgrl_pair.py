#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20d: FGRL (CVPRW 2021, facial graph representation learning + AU fusion) adapted to this dataset
input: features/fgrl_patches/{name}.npy (30x7x7, MagNet magnification + mediapipe 30-node patch cache)
adjacency matrix: 9x9 AU co-occurrence matrix (AU_CODE=[1,2,4,10,12,14,15,17,25]), following the official compute_adj.py
         normalization (co-occurrence counts / per-AU occurrence counts), generated from training-set statistics for each split
model: models/FMER.py FMER (graph learning + AU-GCN + fusion)
training: Adam lr=1e-4, 100 epochs, batch 64, class-weighted CE, 3 seeds
tasks: T1/T2/emotion x fixed/5fold; ends with FGRL_DONE
usage: venv/bin/python train_fgrl_v20d.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '8'
sys.path.insert(0, '/home/lijt/repos/soat/FGRL')
os.chdir('/home/lijt/repos/soat/FGRL')
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from models.FMER import FMER
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
PATCH = WORK / 'features/fgrl_patches'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
AU_CODE = [1, 2, 4, 10, 12, 14, 15, 17, 25]
AU_IDX = {a: i for i, a in enumerate(AU_CODE)}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

def split_aus(s):
    return [int(x) for x in re.findall(r'\d+', s or '')]

samples, X = [], []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    name = f"{trial}__{r['seg_id'].split('/')[-1]}"
    p = PATCH / f'{name}.npy'
    if not p.exists():
        continue
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'aus': split_aus(r['au_list'])})
    X.append(np.load(p))
X = torch.from_numpy(np.stack(X)).float()  # (N,30,7,7)
print('usable:', len(samples), flush=True)

def adj_from_train(tr_mask):
    cnt = np.zeros((9, 9), np.float32)
    cnt_au = np.zeros(9, np.float32)
    for s, m in zip(samples, tr_mask):
        if not m:
            continue
        aus = [a for a in dict.fromkeys(s['aus']) if a in AU_IDX]
        for a in aus:
            cnt_au[AU_IDX[a]] += 1
        for i in range(len(aus)):
            for j in range(i + 1, len(aus)):
                cnt[AU_IDX[aus[i]], AU_IDX[aus[j]]] += 1
                cnt[AU_IDX[aus[j]], AU_IDX[aus[i]]] += 1
    cnt_au = np.where(cnt_au == 0, 1, cnt_au)
    return torch.tensor(cnt / cnt_au.reshape(-1, 1), dtype=torch.float32).to(DEV)

def run_task(tag, labels, num_classes):
    y = np.array(labels)
    g = np.array([s['sid'] for s in samples])
    yt = torch.from_numpy(y).long()
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        accs, f1s = [], []
        for tr_s, te_s in folds:
            tr = np.array([s in tr_s for s in g]); te = np.array([s in te_s for s in g])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            adj = adj_from_train(tr)
            seed_a, seed_f = [], []
            for seed in (42, 1, 7):
                torch.manual_seed(seed); np.random.seed(seed)
                model = FMER(adj_matrix=adj, num_classes=num_classes, device=DEV).to(DEV)
                opt = torch.optim.Adam(model.parameters(), lr=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0/max(cnt.get(c, 1), 1) for c in range(num_classes)],
                                 dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w/w.sum()*num_classes)
                dl = DataLoader(TensorDataset(X[tr], yt[tr]), batch_size=64, shuffle=True)
                Xe = X[te].to(DEV)
                for ep in range(100):
                    model.train()
                    for xb, yb in dl:
                        xb, yb = xb.to(DEV), yb.to(DEV)
                        opt.zero_grad()
                        loss = ce(model(xb), yb)
                        loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Xe).argmax(1).cpu().numpy()
                seed_a.append(accuracy_score(y[te], pred))
                seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        print(f'[FGRL/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)


# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print('\nFGRL_PAIR_DONE', flush=True)
