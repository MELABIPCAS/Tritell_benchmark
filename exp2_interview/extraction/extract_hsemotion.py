#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v22: HSEmotion/EmotiEffNet (TIM 2023, AffectNet-pretrained static FER model) feature extraction + probe
model: enet_b0_8_best_vgaf (EfficientNet-B0, AffectNet 8 classes, local weights at ~/.hsemotion)
input: features/face_crops_224/{trial}/{seg}/f*.jpg (12 frames, 224x224)
output: features/hsemotion_seg/{trial}__{seg}.npz (emb 12x1280, prob 12x8)
probes: emb_mean(1280) / emb_meanmax(2560) / prob_meanmax(16) x LogReg(C=1) / MLP(256)
tasks: T1/T2/emotion x fixed/5fold, MLP 3 seeds; ends with HSEMOTION_DONE
usage: venv/bin/python extract_probe_hsemotion_v22.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '2'
import numpy as np
import torch
from pathlib import Path
from collections import Counter
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# torch 2.15 defaults to weights_only=True; HSEmotion weights are whole-model pickles, so disable it;
# weights serialized with old timm; the new DepthwiseSeparableConv.forward references attributes missing on old instances
# conv_s2d attribute: after loading, fill None for missing instances (object.__setattr__ bypasses nn.Module logic)
_orig_load = torch.load
def _patched_load(*a, **k):
    k.setdefault('weights_only', False)
    m = _orig_load(*a, **k)
    try:
        for mod in m.modules():
            if type(mod).__name__ in ('DepthwiseSeparableConv', 'InvertedResidual'):
                if 'conv_s2d' not in mod._modules and 'conv_s2d' not in mod.__dict__:
                    object.__setattr__(mod, 'conv_s2d', None)
                if 'aa' not in mod._modules and 'aa' not in mod.__dict__:
                    object.__setattr__(mod, 'aa', torch.nn.Identity())
    except Exception:
        pass
    return m
torch.load = _patched_load
from hsemotion.facial_emotions import HSEmotionRecognizer

WORK = Path(DECEPTION_WORK)
CROP = WORK / 'features/face_crops_224'
OUT = WORK / 'features/hsemotion_seg'
OUT.mkdir(exist_ok=True)
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    d = CROP / trial / seg
    if d.is_dir() and len(list(d.glob('f*.jpg'))) >= 4:
        samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                        'emotion': r['emotion'], 'dir': d,
                        'name': f"{trial}__{seg}"})
print('usable:', len(samples), flush=True)

# ---------- 1. feature extraction ----------
rec = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf', device='cuda')
rec.model = rec.model.half()  # half precision for speed
import torchvision.transforms as T
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
todo = [s for s in samples if not (OUT / f"{s['name']}.npz").exists()]
print('to extract:', len(todo), flush=True)
with torch.no_grad():
    for i, s in enumerate(todo):
        fs = sorted(s['dir'].glob('f*.jpg'))
        imgs = torch.stack([tf(Image.open(f).convert('RGB')) for f in fs]).half().cuda()
        emb = rec.model(imgs).float().cpu().numpy()          # (F,1280)
        logits = emb @ rec.classifier_weights.T + rec.classifier_bias
        prob = torch.softmax(torch.from_numpy(logits), 1).numpy()  # (F,8)
        np.savez_compressed(OUT / f"{s['name']}.npz", emb=emb, prob=prob)
        if (i + 1) % 50 == 0:
            print(f'extract {i+1}/{len(todo)}', flush=True)

# ---------- 2. assemble pooled features ----------
F = {'emb_mean': [], 'emb_meanmax': [], 'prob_meanmax': []}
keep = []
for s in samples:
    p = OUT / f"{s['name']}.npz"
    if not p.exists():
        continue
    d = np.load(p)
    em, pr = d['emb'], d['prob']
    F['emb_mean'].append(em.mean(0))
    F['emb_meanmax'].append(np.concatenate([em.mean(0), em.max(0)]))
    F['prob_meanmax'].append(np.concatenate([pr.mean(0), pr.max(0)]))
    keep.append(s)
samples = keep
for k in F:
    F[k] = np.stack(F[k]).astype(np.float32)
print('feature shapes:', {k: v.shape for k, v in F.items()}, flush=True)

# ---------- 3. probes ----------
def mlp_probe(Xtr, ytr, Xte, yte, ncls, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = torch.nn.Sequential(
        torch.nn.Linear(Xtr.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Dropout(0.3), torch.nn.Linear(256, ncls)).cuda()
    cnt = Counter(ytr.tolist())
    w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(ncls)],
                     dtype=torch.float32).cuda()
    ce = torch.nn.CrossEntropyLoss(weight=w / w.sum() * ncls)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xtr_t = torch.from_numpy(Xtr).cuda(); ytr_t = torch.from_numpy(ytr).long().cuda()
    n = len(Xtr); bs = 64
    for ep in range(100):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = ce(net(Xtr_t[idx]), ytr_t[idx])
            loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(Xte).cuda()).argmax(1).cpu().numpy()
    return accuracy_score(yte, pred), f1_score(yte, pred, average='macro')

def run_task(tag, labels, num_classes):
    y = np.array(labels)
    g = np.array([s['sid'] for s in samples])
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        for fname, X in F.items():
            accs, f1s = [], []
            for tr_s, te_s in folds:
                tr = np.array([s in tr_s for s in g]); te = np.array([s in te_s for s in g])
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                # LogReg
                clf = LogisticRegression(C=1.0, max_iter=2000)
                clf.fit(X[tr], y[tr])
                pred = clf.predict(X[te])
                a_lr = accuracy_score(y[te], pred)
                f_lr = f1_score(y[te], pred, average='macro')
                # MLP 3 seeds
                sa = [mlp_probe(X[tr], y[tr], X[te], y[te], num_classes, sd) for sd in (42, 1, 7)]
                a_mlp = np.mean([x[0] for x in sa]); f_mlp = np.mean([x[1] for x in sa])
                accs.append((a_lr, a_mlp)); f1s.append((f_lr, f_mlp))
            accs = np.array(accs); f1s = np.array(f1s)
            print(f'[HSEmotion/{tag}/{proto}/{fname}] n={len(y)} '
                  f'LogReg acc={accs[:,0].mean():.3f}±{accs[:,0].std():.3f} F1={f1s[:,0].mean():.3f}±{f1s[:,0].std():.3f} | '
                  f'MLP acc={accs[:,1].mean():.3f}±{accs[:,1].std():.3f} F1={f1s[:,1].mean():.3f}±{f1s[:,1].std():.3f}',
                  flush=True)

run_task('T1 binary', [LABEL2[s['code']] for s in samples], 2)
run_task('T2 3-class', [LABEL3[s['code']] for s in samples], 3)
emo_cnt = Counter(s['emotion'] for s in samples)
emos = sorted([e for e, c in emo_cnt.items() if c >= 10])
if len(emos) >= 2:
    EMAP = {e: i for i, e in enumerate(emos)}
    idx = [i for i, s in enumerate(samples) if s['emotion'] in EMAP]
    samples = [samples[i] for i in idx]
    for k in F:
        F[k] = F[k][idx]
    print('emotion classes:', {e: emo_cnt[e] for e in emos}, flush=True)
    run_task('emotion recognition', [EMAP[s['emotion']] for s in samples], len(emos))

print('\nHSEMOTION_DONE', flush=True)
