#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v8b：AU 动态特征（py-feat）在欺骗检测中的利用
A. face_v7 94d 单独 → T1/T2
B. face_v7 + 视频片段 融合
C. face_v7 + 视频 + 音频 + 生理Δ 全融合
D. 多任务学习：M2-FiLM + AU 标注辅助头（λ=0.3）vs M2 对照
协议：split_fixed + 5fold
用法: venv/bin/python train_au_v8b.py <gpu_id>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '3'
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
DEV = 'cuda'

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# AU 标注词表（与 v8a 一致，≥5 次）
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
def split_aus(s):
    return [x.strip() for x in re.split(r'[、,，;；\s]+', s or '') if x.strip()]
au_cnt = Counter(a for r in segs_meta for a in split_aus(r['au_list']))
AUS = sorted([a for a, c in au_cnt.items() if c >= 5], key=lambda x: int(x) if x.isdigit() else 999)
AUIDX = {a: i for i, a in enumerate(AUS)}

physio, pkeys = {}, None
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pkeys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = np.array(
            [float(r[k]) if r[k] not in ('', None) else 0.0 for k in pkeys], dtype=np.float32)
rest_sum, rest_cnt = defaultdict(lambda: np.zeros(len(pkeys))), Counter()
for (sid, code, mod), v in physio.items():
    if code == 'JX':
        rest_sum[sid] += v; rest_cnt[sid] += 1
rest = {sid: (rest_sum[sid] / rest_cnt[sid]).astype(np.float32) for sid in rest_sum}

def load(p):
    try:
        return np.load(p)
    except Exception:
        return None

samples = []
for r in segs_meta:
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    segname = r['seg_id'].split('/')[-1]
    fv = load(WORK / 'features/face_v7' / str(sid) / f'{sid}-{code}-{sfx}' / f'{segname}.npy')
    if fv is None:
        continue
    vv = load(WORK / 'features/videomae_seg' / str(sid) / f'{sid}-{code}-{sfx}' / f'{segname}.npy')
    if sfx == 'voice':
        ap = WORK / 'features/wavlm/standalone/17-78' / str(sid) / f'{sid}-{code}-voice' / f'{sid}-{code}-voice.npy'
    else:
        ap = WORK / 'features/wavlm/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.npy'
    aud = load(ap)
    pv, rs = physio.get((sid, code, sfx)), rest.get(sid)
    pd = None if pv is None or rs is None else pv - rs
    auv = np.zeros(len(AUS), np.float32)
    for a in split_aus(r['au_list']):
        if a in AUIDX:
            auv[AUIDX[a]] = 1.0
    samples.append({'sid': sid, 'code': code, 'mod': sfx, 'face': fv, 'video': vv,
                    'audio': aud, 'physio_d': pd, 'au_label': auv})
print('样本:', len(samples), flush=True)

def fuse(keys):
    def fn(s):
        parts = []
        for k in keys:
            v = s.get(k)
            if v is None:
                return None
            parts.append(v)
        return np.concatenate(parts)
    return fn

def run_sklearn(tag, subset, feat_fn, lmap):
    X, y, g = [], [], []
    for s in subset:
        if s['code'] not in lmap:
            continue
        f = feat_fn(s)
        if f is None:
            continue
        X.append(f); y.append(lmap[s['code']]); g.append(s['sid'])
    X, y, g = np.array(X), np.array(y), np.array(g)
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        for cname, mk in [('LogReg', lambda: LogisticRegression(max_iter=3000)),
                          ('SVM', lambda: SVC(kernel='rbf')),
                          ('MLP', lambda: MLPClassifier((256,), max_iter=400, random_state=42))]:
            accs, f1s = [], []
            for tr_s, te_s in folds:
                tr = np.array([s in tr_s for s in g]); te = np.array([s in te_s for s in g])
                sc = StandardScaler().fit(X[tr])
                clf = mk(); clf.fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                accs.append(accuracy_score(y[te], pred)); f1s.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{cname}/{proto}] n={len(X)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

# ---- 多任务模型 ----
H = 256
class FiLM_MT(nn.Module):
    """M2-FiLM + 可选 AU 辅助头"""
    def __init__(self, dv, dp, nc, n_au, use_au):
        super().__init__()
        self.vp = nn.Linear(dv, H)
        self.film = nn.Sequential(nn.Linear(dp, 128), nn.ReLU(), nn.Linear(128, 2 * H))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, nc))
        self.use_au = use_au
        if use_au:
            self.au_head = nn.Sequential(nn.ReLU(), nn.Linear(H, n_au))
    def forward(self, v, ph):
        z = torch.relu(self.vp(v))
        gb = self.film(ph); g_, b = gb[:, :H], gb[:, H:]
        z = z * (1 + g_) + b
        out = self.head(z)
        return (out, self.au_head(z)) if self.use_au else (out, None)

def run_multitask(lmap, use_au, epochs=80, lam=0.3):
    sub = [s for s in samples if s['code'] in lmap and s['video'] is not None and s['physio_d'] is not None]
    nc = len(set(lmap.values()))
    folds = [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                         {s2 for s2, v in split_fixed.items() if v == 'test'})]),
             ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                         {sid for sid, f in folds_5.items() if f == k}) for k in K5])]
    for proto, fl in folds:
        accs, f1s = [], []
        for tr_s, te_s in fl:
            tr = [i for i, s in enumerate(sub) if s['sid'] in tr_s]
            te = [i for i, s in enumerate(sub) if s['sid'] in te_s]
            if not tr or not te:
                continue
            y = np.array([lmap[s['code']] for s in sub])
            V = np.stack([s['video'] for s in sub]); P = np.stack([s['physio_d'] for s in sub])
            AUL = np.stack([s['au_label'] for s in sub])
            scv, scp = StandardScaler().fit(V[tr]), StandardScaler().fit(P[tr])
            V, P = scv.transform(V), scp.transform(P)
            seed_a, seed_f = [], []
            for seed in (42, 1, 7):
                torch.manual_seed(seed); np.random.seed(seed)
                model = FiLM_MT(V.shape[1], P.shape[1], nc, len(AUS), use_au).to(DEV)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                cnt = Counter(y[tr].tolist())
                w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(nc)], dtype=torch.float32).to(DEV)
                ce = nn.CrossEntropyLoss(weight=w / w.sum() * nc)
                bce = nn.BCEWithLogitsLoss()
                Vt = torch.tensor(V, dtype=torch.float32).to(DEV)
                Pt = torch.tensor(P, dtype=torch.float32).to(DEV)
                Yt = torch.tensor(y, dtype=torch.long).to(DEV)
                At = torch.tensor(AUL, dtype=torch.float32).to(DEV)
                for ep in range(epochs):
                    model.train(); opt.zero_grad()
                    out, au_out = model(Vt[tr], Pt[tr])
                    loss = ce(out, Yt[tr])
                    if use_au:
                        loss = loss + lam * bce(au_out, At[tr])
                    loss.backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    pred = model(Vt[te], Pt[te])[0].argmax(1).cpu().numpy()
                seed_a.append(accuracy_score(y[te], pred)); seed_f.append(f1_score(y[te], pred, average='macro'))
            accs.append(np.mean(seed_a)); f1s.append(np.mean(seed_f))
        tag = 'FiLM+AU辅助' if use_au else 'FiLM对照'
        print(f'[{tag}/{proto}] n={len(sub)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

for task, lmap in [('T1二分类', LABEL2), ('T2三分类', LABEL3)]:
    print(f'\n================ {task} ================', flush=True)
    run_sklearn('A-AU动态单独', samples, fuse(['face']), lmap)
    run_sklearn('B-AU动态+视频', samples, fuse(['face', 'video']), lmap)
    allmod = [s for s in samples if s['audio'] is not None and s['physio_d'] is not None]
    run_sklearn('C-全融合+AU动态', allmod, fuse(['face', 'video', 'audio', 'physio_d']), lmap)
    run_multitask(lmap, use_au=False)
    run_multitask(lmap, use_au=True)

print('\nAU_V8B_DONE')
