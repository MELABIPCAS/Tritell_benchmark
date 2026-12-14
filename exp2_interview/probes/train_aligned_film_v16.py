#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v16：片段级对齐底座融合实验（统一 seg_id 粒度）
特征底座（全部片段级，键 = seg_id 如 17-CS-expression/seg0）：
  face    : features/face_v15_seg/{seg_id}.npy（94d，mediapipe 对齐 224×224 + py-feat）
  video   : features/videomae_seg/{sid}/{trial}/{seg}.npy（1024d VideoMAE-large）
  audio   : features/opensmile_seg.csv（88d eGeMAPS）
  physio  : features/physio_seg_features.csv（21d，片段级，含 delta_rest）
  physio_trialΔ : features/physio_features.csv（试次级，静息归一化，对照用）
实验组（T1 二分类 / T2 三分类 × fixed/5fold × LogReg/SVM/MLP）：
  A. face 单独（对齐人脸 AU）
  B. face + video
  C. face + video + audio + physio_seg        ← 全对齐片段级融合（主结果）
  D. video + audio + physio_seg（无 face）    ← AU 增益对照
  E. face + video + audio + physio_trialΔ     ← 片段级 vs 试次级生理对照
  F. 多任务 FiLM（video + physio_seg + AU 辅助头 vs 无辅助对照）
附：1-16 v2 融合（voice + face_1_16_v2，复刻 v11b 换对齐人脸）
用法: venv/bin/python train_aligned_v16.py <gpu_id>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold, LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# ---- AU 标注词表 ----
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
def split_aus(s):
    return [x.strip() for x in re.split(r'[、,，;；\s]+', s or '') if x.strip()]
au_cnt = Counter(a for r in segs_meta for a in split_aus(r['au_list']))
AUS = sorted([a for a, c in au_cnt.items() if c >= 5], key=lambda x: int(x) if x.isdigit() else 999)
AUIDX = {a: i for i, a in enumerate(AUS)}

def safe_row(r, keys):
    vals = []
    for k in keys:
        try:
            v = float(r[k])
            if not np.isfinite(v):
                v = 0.0
        except (TypeError, ValueError):
            v = 0.0
        vals.append(v)
    return np.array(vals, dtype=np.float32)

# ---- 片段级生理 ----
physio_seg, ps_keys = {}, None
with open(WORK / 'features/physio_seg_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    ps_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality',
                                                     't_start', 't_end')]
    for r in rd:
        physio_seg[r['seg_id']] = safe_row(r, ps_keys)

# ---- 片段级声学（eGeMAPS） ----
opensmile, os_keys = {}, None
with open(WORK / 'features/opensmile_seg.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    os_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
    for r in rd:
        opensmile[r['seg_id']] = safe_row(r, os_keys)

# ---- 试次级生理Δ（对照） ----
physio_t, pt_keys = {}, None
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pt_keys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        physio_t[(int(r['subject_id']), r['strategy_code'], r['modality'])] = safe_row(r, pt_keys)
rest_sum, rest_cnt = defaultdict(lambda: np.zeros(len(pt_keys))), Counter()
for (sid, code, mod), v in physio_t.items():
    if code == 'JX':
        rest_sum[sid] += v; rest_cnt[sid] += 1
rest = {sid: (rest_sum[sid] / rest_cnt[sid]).astype(np.float32) for sid in rest_sum}

def load(p):
    try:
        return np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None

def safe_row(r, keys):
    vals = []
    for k in keys:
        try:
            v = float(r[k])
            if not np.isfinite(v):
                v = 0.0
        except (TypeError, ValueError):
            v = 0.0
        vals.append(v)
    return np.array(vals, dtype=np.float32)

samples = []
for r in segs_meta:
    sid, code, mod = int(r['subject_id']), r['strategy_code'], r['modality']
    seg_id = r['seg_id']
    segname = seg_id.split('/')[-1]
    fv = load(WORK / 'features/face_v15_seg' / f"{seg_id.replace('/', '__')}.npy")
    vv = load(WORK / 'features/videomae_seg' / str(sid) / f'{sid}-{code}-{mod}' / f'{segname}.npy')
    aud = opensmile.get(seg_id)
    pseg = physio_seg.get(seg_id)
    pt, rs = physio_t.get((sid, code, mod)), rest.get(sid)
    ptrial = None if pt is None or rs is None else pt - rs
    auv = np.zeros(len(AUS), np.float32)
    for a in split_aus(r['au_list']):
        if a in AUIDX:
            auv[AUIDX[a]] = 1.0
    samples.append({'sid': sid, 'code': code, 'mod': mod, 'face': fv, 'video': vv,
                    'audio': aud, 'physio_seg': pseg, 'physio_trial': ptrial, 'au_label': auv})
print('样本:', len(samples),
      'face=', sum(s['face'] is not None for s in samples),
      'video=', sum(s['video'] is not None for s in samples),
      'audio=', sum(s['audio'] is not None for s in samples),
      'physio_seg=', sum(s['physio_seg'] is not None for s in samples),
      'physio_trial=', sum(s['physio_trial'] is not None for s in samples), flush=True)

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
    if len(X) == 0:
        return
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
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = mk(); clf.fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                accs.append(accuracy_score(y[te], pred)); f1s.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{cname}/{proto}] n={len(X)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

# ---- 多任务 FiLM（video + physio_seg + AU 辅助头） ----
H = 256
class FiLM_MT(nn.Module):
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
    sub = [s for s in samples if s['code'] in lmap and s['video'] is not None and s['physio_seg'] is not None]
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
            V = np.stack([s['video'] for s in sub]); P = np.stack([s['physio_seg'] for s in sub])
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
        tag = 'FiLMseg+AU辅助' if use_au else 'FiLMseg对照'
        print(f'[{tag}/{proto}] n={len(sub)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

for task, lmap in [('T1二分类', LABEL2), ('T2三分类', LABEL3)]:
    print(f'\n================ {task} ================', flush=True)
    run_sklearn('A-face_v15seg单独', samples, fuse(['face']), lmap)
    run_sklearn('B-face+video', samples, fuse(['face', 'video']), lmap)
    run_sklearn('C-全对齐融合', samples, fuse(['face', 'video', 'audio', 'physio_seg']), lmap)
    run_sklearn('D-无face对照', samples, fuse(['video', 'audio', 'physio_seg']), lmap)
    run_sklearn('E-试次级生理对照', samples, fuse(['face', 'video', 'audio', 'physio_trial']), lmap)
    run_multitask(lmap, use_au=False)
    run_multitask(lmap, use_au=True)

# ================= 1-16 v2 融合（对齐人脸版，复刻 v11b） =================
print('\n================ 1-16 v2（voice + face_1_16_v2） ================', flush=True)
def load_wavlm(p):
    a = np.load(p).astype(np.float32)
    return a.mean(axis=0) if a.ndim > 1 else a

voice = {}
for npy in (WORK / 'features/wavlm/standalone/1-16').rglob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', npy.stem)
    if m:
        voice[(int(m.group(1)), m.group(2))] = load_wavlm(npy)
face116 = {}
for npy in sorted((WORK / 'features/face_1_16_v2').glob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-expression\.npy', npy.name)
    if m:
        face116[(int(m.group(1)), m.group(2))] = np.load(npy)
keys116 = sorted(set(voice) | set(face116))
print(f'voice={len(voice)} face_v2={len(face116)} both={len(set(voice)&set(face116))} '
      f'subjects={len({k[0] for k in keys116})}', flush=True)

def run116(name, feat_fn, avail):
    X = np.stack([feat_fn(k) for k in avail])
    sids = np.array([k[0] for k in avail])
    for tag, lmap in (('T1', LABEL2), ('T2', LABEL3)):
        yt = np.array([lmap[k[1]] for k in avail])
        for cname, mk in {'LogReg': lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
                          'SVM': lambda: make_pipeline(StandardScaler(), SVC(C=0.1)),
                          'MLP': lambda: make_pipeline(StandardScaler(), MLPClassifier((128,), max_iter=2000, random_state=0))}.items():
            skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
            accs, f1s = [], []
            for tr, te in skf.split(X, yt, groups=sids):
                clf = mk(); clf.fit(X[tr], yt[tr])
                p = clf.predict(X[te])
                accs.append(accuracy_score(yt[te], p)); f1s.append(f1_score(yt[te], p, average='macro'))
            print(f'[{name}/{tag}/{cname}/5fold] n={len(yt)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)
            logo = LeaveOneGroupOut()
            accs, f1s = [], []
            for tr, te in logo.split(X, yt, groups=sids):
                clf = mk(); clf.fit(X[tr], yt[tr])
                p = clf.predict(X[te])
                accs.append(accuracy_score(yt[te], p)); f1s.append(f1_score(yt[te], p, average='macro'))
            print(f'[{name}/{tag}/{cname}/LOSO] folds={len(accs)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

run116('FACE_V2', lambda k: face116[k], [k for k in keys116 if k in face116])
both116 = [k for k in keys116 if k in voice and k in face116]
run116('FUSION_V2', lambda k: np.concatenate([voice[k], face116[k]]), both116)

print('\nV16_DONE', flush=True)
