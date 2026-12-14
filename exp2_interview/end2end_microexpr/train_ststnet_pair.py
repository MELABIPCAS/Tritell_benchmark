#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20a: STSTNet (classic shallow MER network, Liong et al. 2019) adapted to this dataset
input: (u, v, os) from the shared optical-flow cache features/flow_full/*.npz, each minmax->[0,1],
     resize to 28x28, then crop the HTNet-style four blocks (left eye/left lips/right eye/right lips) at 14x14 and reassemble to 28x28x3
model: FR/reproduce/STSTNet.py original version (3-stream conv + fc)
training: Adam lr=1e-3 wd=1e-4, 100 epochs, batch 64, class-weighted CE, 3 seeds
tasks: T1/T2/emotion x fixed/5fold
ends with STSTNET_DONE
usage: venv/bin/python train_ststnet_v20a.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '5'
sys.path.insert(0, '/home/lijt/repos/soat/FR/reproduce')
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from STSTNet import STSTNet
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FLOW = WORK / 'features/flow_full'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
PTS = {'l_eye': (9.5, 11.1), 'l_lips': (21.4, 10.9), 'nose': (15.4, 17.4),
       'r_eye': (10.3, 22.1), 'r_lips': (20.6, 22.3)}
ORDER = ['l_eye', 'l_lips', 'r_eye', 'r_lips']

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

def stst_input(name):
    p = FLOW / f'{name}.npz'
    if not p.exists():
        return None
    z = np.load(p)
    chans = []
    for k in ('u', 'v', 'os'):
        m = minmax(z[k].astype(np.float32))
        m = cv2.resize(m, (28, 28), interpolation=cv2.INTER_AREA)
        chans.append(m)
    img = np.stack(chans, -1)  # (28,28,3)
    blocks = []
    for k in ORDER:
        r, c = PTS[k]
        r, c = int(min(max(r, 7), 21)), int(min(max(c, 7), 21))
        blocks.append(img[r-7:r+7, c-7:c+7])
    top = np.concatenate([blocks[0], blocks[1]], axis=1)
    bot = np.concatenate([blocks[2], blocks[3]], axis=1)
    return np.concatenate([top, bot], axis=0).astype(np.float32)

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'name': f'{trial}__{seg}'})

X, keep = [], []
for s in samples:
    v = stst_input(s['name'])
    if v is not None:
        X.append(v); keep.append(s)
samples = keep
X = torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).float()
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
                model = STSTNet(in_channels=3, out_channels=num_classes).to(DEV)
                opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0/max(cnt.get(c, 1), 1) for c in range(num_classes)],
                                 dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w/w.sum()*num_classes)
                dl = DataLoader(TensorDataset(X[tr], yt[tr]), batch_size=64, shuffle=True)
                Xt = X[te].to(DEV)
                for ep in range(100):
                    model.train()
                    for xb, yb in dl:
                        xb, yb = xb.to(DEV), yb.to(DEV)
                        opt.zero_grad()
                        loss = ce(model(xb), yb)
                        loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Xt).argmax(1).cpu().numpy()
                seed_a.append(accuracy_score(y[te], pred))
                seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        print(f'[STSTNet/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)


# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print('\nSTSTNET_PAIR_DONE', flush=True)
