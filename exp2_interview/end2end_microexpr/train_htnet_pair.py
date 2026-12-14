#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v19b: HTNet (Neurocomputing 2024, micro-expression recognition baseline network) adapted to this dataset
Approach:
  - input construction replicates the HTNet pipeline: onset=segment first frame, apex=frame with max AU magnitude (face_v15_seg_frames
    fall back to the middle frame when no npz); Farneback dense optical flow onset->apex, normalized to [0,1] three channels
    (u,v,mag), resize 28x28; crop four 14x14 blocks at the 5-point coordinates hardcoded in HTNet
    (left eye/left lips/right eye/right lips; our crops are already aligned and cut accordingly), reassembled to 28x28x3
  - model: HTNet(image_size=28, patch_size=7, dim=256, heads=3,
    num_hierarchies=3, block_repeats=(2,2,10)), same as the paper
  - tasks: T1 deception binary / T2 deception 3-class / E emotion recognition (categories with >=10 samples)
  - protocols: fixed + 5fold (subject-level), averaged over 3 seeds
log lines [HTNet/...] result rows; ends with HTNET_DONE; optical-flow cache features/htnet_flow/
usage: venv_face/bin/python train_htnet_v19b.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '5'
sys.path.insert(0, '/home/lijt/repos/HTNet')
import numpy as np
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from Model import HTNet
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224'
FLOW_CACHE = WORK / 'features/htnet_flow'
FLOW_CACHE.mkdir(exist_ok=True)
FRAMES_DIR = WORK / 'features/face_v15_seg_frames'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
# HTNet hardcodes the mean of 5 points (row=y, col=x, in the 28x28 coordinate system)
PTS = {'l_eye': (9.5, 11.1), 'l_lips': (21.4, 10.9), 'nose': (15.4, 17.4),
       'r_eye': (10.3, 22.1), 'r_lips': (20.6, 22.3)}
ORDER = ['l_eye', 'l_lips', 'r_eye', 'r_lips']  # nose unused

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

def apex_index(name, n_frames):
    npz = FRAMES_DIR / f'{name}.npz'
    if npz.exists():
        try:
            aus = np.load(npz)['aus']
            if len(aus) == n_frames and len(aus) > 1:
                return int(np.argmax(np.abs(aus - aus[0]).sum(1)))
        except Exception:
            pass
    return n_frames // 2

def flow_input(trial_dir, seg, name):
    cache = FLOW_CACHE / f'{name}.npy'
    if cache.exists():
        return np.load(cache)
    d = CROPS / trial_dir / seg
    files = sorted(d.glob('*.jpg'))
    if len(files) < 4:
        return None
    ai = apex_index(name, len(files))
    # Farneback is sensitive to input intensity scale: must use 0-255; [0,1] degenerates the optical flow to zero
    onset = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    apex = cv2.imread(str(files[ai]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    flow = cv2.calcOpticalFlowFarneback(onset, apex, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    u = np.clip(flow[..., 0], -20, 20) / 20 * 0.5 + 0.5
    v = np.clip(flow[..., 1], -20, 20) / 20 * 0.5 + 0.5
    mag = np.clip(np.linalg.norm(flow, axis=2), 0, 20) / 20
    img = np.stack([u, v, mag], -1).astype(np.float32)
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    blocks = []
    for k in ORDER:
        r, c = PTS[k]
        r, c = int(min(max(r, 7), 21)), int(min(max(c, 7), 21))
        blocks.append(img[r-7:r+7, c-7:c+7])
    top = np.concatenate([blocks[0], blocks[1]], axis=1)
    bot = np.concatenate([blocks[2], blocks[3]], axis=1)
    out = np.concatenate([top, bot], axis=0)          # (28,28,3)
    np.save(cache, out)
    return out

# ---------------- Assemble samples ----------------
samples = []
for r in segs_meta:
    sid, code = int(r['subject_id']), r['strategy_code']
    trial = f"{sid}-{code}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    name = f'{trial}__{seg}'
    samples.append({'sid': sid, 'code': code, 'emotion': r['emotion'],
                    'trial': trial, 'seg': seg, 'name': name})
print('meta samples:', len(samples), flush=True)

X, keep = [], []
for i, s in enumerate(samples):
    v = flow_input(s['trial'], s['seg'], s['name'])
    if v is not None:
        X.append(v); keep.append(i)
    if (i+1) % 100 == 0:
        print(f'flow {i+1}/{len(samples)}', flush=True)
X = torch.from_numpy(np.stack(X)).permute(0, 3, 1, 2).float() * 255.0  # (N,3,28,28), matching the official 0-255 scale
samples = [samples[i] for i in keep]
print('usable:', len(samples), flush=True)
DEBUG = os.environ.get('HTNET_DEBUG') == '1'

def run_task(tag, labels, num_classes):
    y = np.array(labels)
    g = np.array([s['sid'] for s in samples])
    yt = torch.from_numpy(y).long()
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        if DEBUG and proto != 'fixed':
            continue
        accs, f1s = [], []
        for tr_s, te_s in folds:
            tr = np.array([s in tr_s for s in g]); te = np.array([s in te_s for s in g])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            seed_a, seed_f = [], []
            seeds = (42,) if DEBUG else (42, 1, 7)
            for seed in seeds:
                torch.manual_seed(seed); np.random.seed(seed)
                model = HTNet(image_size=28, patch_size=7, num_classes=num_classes,
                              dim=256, heads=3, num_hierarchies=3,
                              block_repeats=(2, 2, 10)).to(DEV)
                opt = torch.optim.Adam(model.parameters(), lr=5e-5, weight_decay=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0/max(cnt.get(c, 1), 1) for c in range(num_classes)],
                                 dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w/w.sum()*num_classes)
                dl = DataLoader(TensorDataset(X[tr], yt[tr]), batch_size=64, shuffle=True)
                Xt, yte = X[te].to(DEV), yt[te]
                epochs = 200
                for ep in range(epochs):
                    model.train()
                    ep_loss, ep_n = 0.0, 0
                    for xb, yb in dl:
                        xb, yb = xb.to(DEV), yb.to(DEV)
                        opt.zero_grad()
                        loss = ce(model(xb), yb)
                        loss.backward(); opt.step()
                        ep_loss += loss.item() * len(xb); ep_n += len(xb)
                    if DEBUG and (ep % 10 == 0 or ep == epochs - 1):
                        print(f'  [debug] ep{ep} loss={ep_loss/max(ep_n,1):.4f}', flush=True)
                model.eval()
                with torch.no_grad():
                    logits = model(Xt)
                    pred = logits.argmax(1).cpu().numpy()
                if DEBUG:
                    print('  [debug] pred dist:', Counter(pred.tolist()),
                          'true dist:', Counter(y[te].tolist()), flush=True)
                seed_a.append(accuracy_score(y[te], pred))
                seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        print(f'[HTNet/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print()
print('HTNET_PAIR_DONE', flush=True)
