#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20b: BCDNN/BDCNN (Block Division CNN, TMM 2023) adapted to this dataset
input: u/v/os from the shared optical-flow cache features/flow_full/*.npz (minmax->[0,1], duplicated to 3 channels)
     + vis (HSV optical-flow visualization /255), 4 channels total (3,120,120), same as official train_split.py
model: models/BDCNN.py BDCNN(size=10) (official default size=10) + Linear(128, nc)
note: the official training pairs ISDA implicit data augmentation; here we use class-weighted CE first (consistent with the rest of the experiments), leaving ISDA for ablation
training: Adam lr=1e-4 wd=1e-4, 100 epochs, batch 64, 3 seeds
tasks: T1/T2/emotion x fixed/5fold; ends with BCDNN_DONE
usage: venv/bin/python train_bcdnn_v20b.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '6'
sys.path.insert(0, '/home/lijt/repos/soat/BCDNN/code')
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from models.BDCNN import BDCNN
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FLOW = WORK / 'features/flow_full'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

def minmax(a):
    a = a.astype(np.float32)
    a = a - a.min()
    m = a.max()
    return a / m if m > 0 else a

def bcdnn_input(name):
    p = FLOW / f'{name}.npz'
    if not p.exists():
        return None
    z = np.load(p)
    outs = []
    for k in ('u', 'v', 'os'):
        m = minmax(z[k].astype(np.float32))
        m = cv2.resize(m, (120, 120), interpolation=cv2.INTER_AREA)
        chans = np.stack([m, m, m], 0)  # (3,120,120)
        outs.append(chans)
    vis = z['vis'].astype(np.float32) / 255.0          # (120?,224,224,3) BGR uint8
    vis = cv2.resize(vis, (120, 120), interpolation=cv2.INTER_AREA)
    outs.append(vis.transpose(2, 0, 1))                 # (3,120,120)
    return np.stack(outs).astype(np.float32)            # (4,3,120,120)

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'name': f'{trial}__{seg}'})

X, keep = [], []
for i, s in enumerate(samples):
    v = bcdnn_input(s['name'])
    if v is not None:
        X.append(v); keep.append(s)
    if (i+1) % 100 == 0:
        print(f'load {i+1}/{len(samples)}', flush=True)
samples = keep
X = torch.from_numpy(np.stack(X))  # (N,4,3,120,120)
print('usable:', len(samples), flush=True)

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
            seed_a, seed_f = [], []
            for seed in (42, 1, 7):
                torch.manual_seed(seed); np.random.seed(seed)
                model = BDCNN(10).to(DEV)
                fc = nn.Linear(128, num_classes).to(DEV)
                opt = torch.optim.Adam(list(model.parameters()) + list(fc.parameters()),
                                       lr=1e-4, weight_decay=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0/max(cnt.get(c, 1), 1) for c in range(num_classes)],
                                 dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w/w.sum()*num_classes)
                dl = DataLoader(TensorDataset(X[tr], yt[tr]), batch_size=64, shuffle=True)
                Xte = X[te].to(DEV)
                for ep in range(100):
                    model.train(); fc.train()
                    for xb, yb in dl:
                        xb, yb = xb.to(DEV), yb.to(DEV)
                        opt.zero_grad()
                        feat = model(xb[:, 0], xb[:, 1], xb[:, 2], xb[:, 3])
                        loss = ce(fc(feat), yb)
                        loss.backward(); opt.step()
                model.eval(); fc.eval()
                Xe = X[te].to(DEV)
                with torch.no_grad():
                    pred = fc(model(Xe[:, 0], Xe[:, 1], Xe[:, 2], Xe[:, 3])).argmax(1).cpu().numpy()
                seed_a.append(accuracy_score(y[te], pred))
                seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        print(f'[BCDNN/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)


# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print('\nBCDNN_PAIR_DONE', flush=True)
