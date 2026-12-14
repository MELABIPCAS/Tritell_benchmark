#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v24: MAE-DFER supervised version (DFEW 5-fold fine-tuned weights) frozen features + probe
same model architecture as v23 (VoxCeleb2 self-supervised); the only difference is the DFEW 7-class emotion-supervised fine-tuned weights.
features: each of the 5 fold models extracts emb(512) and 7-class probabilities -> emb_avg(512)/emb_cat(2560)/prob_avg(7)/prob_cat(35)
probes: LogReg(C=1) / MLP(256), T1/T2/emotion x fixed/5fold, MLP 3 seeds
ends with MAEDFER_DFEW_DONE
usage: venv/bin/python extract_probe_maedfer_dfew_v24.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, types
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

import timm.layers as _tl
_m = types.ModuleType('timm.models.layers')
for _a in ('drop_path', 'to_2tuple', 'trunc_normal_', 'DropPath'):
    if hasattr(_tl, _a):
        setattr(_m, _a, getattr(_tl, _a))
sys.modules['timm.models.layers'] = _m

REPO = '/home/lijt/repos/MAE-DFER-master'
sys.path.insert(0, REPO)
from modeling_finetune import vit_base_dim512_no_depth_patch16_160

WORK = Path(DECEPTION_WORK)
CROP = WORK / 'features/face_crops_224'
OUT = WORK / 'features/maedfer_dfew_seg'
OUT.mkdir(exist_ok=True)
CKPTS = [f'{REPO}/saved/model/finetuning/dfew_supervised/dfew_fd{i}.pth' for i in range(1, 6)]
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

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
                        'emotion': r['emotion'], 'dir': d, 'name': f"{trial}__{seg}"})
print('usable:', len(samples), flush=True)

def load_model(ckpt_path):
    model = vit_base_dim512_no_depth_patch16_160(
        num_classes=7, depth=16, all_frames=16, tubelet_size=2,
        attn_type='local_global', lg_region_size=(2, 5, 10),
        lg_classify_token_type='region', use_mean_pooling=True)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['model'] if 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return model.eval().cuda().half(), missing, unexpected

def load_clip(d):
    fs = sorted(d.glob('f*.jpg'))
    idx = np.linspace(0, len(fs) - 1, 16).round().astype(int)
    frames = []
    for j in idx:
        im = Image.open(fs[j]).convert('RGB').resize((160, 160), Image.BILINEAR)
        a = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0
        frames.append(a)
    v = torch.stack(frames)
    v = (v - MEAN) / STD
    return v.permute(1, 0, 2, 3)

todo = [s for s in samples if not (OUT / f"{s['name']}.npz").exists()]
print('to extract:', len(todo), flush=True)
B = 8
for mi, cp in enumerate(CKPTS):
    model, missing, unexpected = load_model(cp)
    print(f'model fd{mi+1}: missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    with torch.no_grad():
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            x = torch.stack([load_clip(s['dir']) for s in batch]).half().cuda()
            feat_t = model.forward_features(x)                        # tensor (b,512)
            logits = model.head(feat_t)
            prob = torch.softmax(logits.float(), 1).cpu().numpy()     # (b,7)
            feat = feat_t.float().cpu().numpy()
            for s, f, p in zip(batch, feat, prob):
                pth = OUT / f"{s['name']}.npz"
                if pth.exists():
                    d0 = np.load(pth)
                    if d0['emb'].shape[0] != mi:  # on resume, skip samples that already contain this fold
                        continue
                    emb = np.concatenate([d0['emb'], f[None]], 0)
                    prb = np.concatenate([d0['prob'], p[None]], 0)
                else:
                    emb, prb = f[None], p[None]
                np.savez_compressed(pth, emb=emb, prob=prb)
            if (i // B + 1) % 30 == 0:
                print(f'fd{mi+1} extract {min(i+B, len(todo))}/{len(todo)}', flush=True)
    del model
    torch.cuda.empty_cache()

# ---------- Assembly ----------
F = {'emb_avg': [], 'emb_cat': [], 'prob_avg': [], 'prob_cat': []}
keep = []
for s in samples:
    p = OUT / f"{s['name']}.npz"
    if not p.exists():
        continue
    d = np.load(p)
    if d['emb'].shape[0] != 5:
        continue
    F['emb_avg'].append(d['emb'].mean(0))
    F['emb_cat'].append(d['emb'].reshape(-1))
    F['prob_avg'].append(d['prob'].mean(0))
    F['prob_cat'].append(d['prob'].reshape(-1))
    keep.append(s)
samples = keep
for k in F:
    F[k] = np.stack(F[k]).astype(np.float32)
print('feature shapes:', {k: v.shape for k, v in F.items()}, flush=True)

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
                clf = LogisticRegression(C=1.0, max_iter=2000)
                clf.fit(X[tr], y[tr])
                pred = clf.predict(X[te])
                a_lr = accuracy_score(y[te], pred); f_lr = f1_score(y[te], pred, average='macro')
                sa = [mlp_probe(X[tr], y[tr], X[te], y[te], num_classes, sd) for sd in (42, 1, 7)]
                accs.append((a_lr, np.mean([x[0] for x in sa])))
                f1s.append((f_lr, np.mean([x[1] for x in sa])))
            accs = np.array(accs); f1s = np.array(f1s)
            print(f'[MAE-DFER-DFEW/{tag}/{proto}/{fname}] n={len(y)} '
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

print('\nMAEDFER_DFEW_DONE', flush=True)
