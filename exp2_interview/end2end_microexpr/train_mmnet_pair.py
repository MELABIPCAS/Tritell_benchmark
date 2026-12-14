#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20c: MMNet (IJCAI 2022, muscle motion-guided network) adapted to this dataset
input: onset (first frame) and apex (max AU-magnitude frame) color images from face_crops_224,
     ImageNet normalization, (3,224,224), same as official MMNet/dataset.py
model: FR/reproduce/MMNet.py (timm dependency confirmed available in the venv),
     main_branch.fc output dimension replaced per the task class count (the original hardcodes 5 classes)
training: Adam lr=1e-4 wd=1e-4, 60 epochs, batch 32, class-weighted CE, 3 seeds
tasks: T1/T2/emotion x fixed/5fold; ends with MMNET_DONE
usage: venv/bin/python train_mmnet_v20c.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '7'
sys.path.insert(0, '/home/lijt/repos/soat/FR/reproduce')
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from MMNet import MMNet
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224'
FRAMES = WORK / 'features/face_v15_seg_frames'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

def apex_index(name, n):
    npz = FRAMES / f'{name}.npz'
    if npz.exists():
        try:
            aus = np.load(npz)['aus']
            if len(aus) == n and n > 1:
                return int(np.argmax(np.abs(aus - aus[0]).sum(1)))
        except Exception:
            pass
    return n // 2

def load_pair(name, trial, seg):
    d = CROPS / trial / seg
    files = sorted(d.glob('*.jpg'))
    if len(files) < 4:
        return None
    ai = apex_index(name, len(files))
    onset = cv2.imread(str(files[0]))
    apex = cv2.imread(str(files[ai]))
    if onset is None or apex is None:
        return None
    out = []
    for img in (onset, apex):
        img = cv2.resize(img, (224, 224))[:, :, ::-1].astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        out.append(img.transpose(2, 0, 1))
    return np.stack(out)  # (2,3,224,224)

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'name': f'{trial}__{seg}',
                    'trial': trial, 'seg': seg})

X, keep = [], []
for i, s in enumerate(samples):
    v = load_pair(s['name'], s['trial'], s['seg'])
    if v is not None:
        X.append(v); keep.append(s)
    if (i+1) % 100 == 0:
        print(f'load {i+1}/{len(samples)}', flush=True)
samples = keep
X = torch.from_numpy(np.stack(X)).float()  # (N,2,3,224,224)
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
                model = MMNet().to(DEV)
                model.main_branch.fc = nn.Linear(512 * 196, num_classes).to(DEV)
                opt = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0/max(cnt.get(c, 1), 1) for c in range(num_classes)],
                                 dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w/w.sum()*num_classes)
                dl = DataLoader(TensorDataset(X[tr], yt[tr]), batch_size=32, shuffle=True)
                Xe = X[te].to(DEV)
                for ep in range(60):
                    model.train()
                    for xb, yb in dl:
                        xb, yb = xb.to(DEV), yb.to(DEV)
                        opt.zero_grad()
                        loss = ce(model(xb[:, 0], xb[:, 1]), yb)
                        loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Xe[:, 0], Xe[:, 1]).argmax(1).cpu().numpy()
                seed_a.append(accuracy_score(y[te], pred))
                seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        print(f'[MMNet/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)


# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print('\nMMNET_PAIR_DONE', flush=True)
