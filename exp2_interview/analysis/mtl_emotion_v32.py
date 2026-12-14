# -*- coding: utf-8 -*-
"""v32: module C multi-task synergy -- does emotion as an auxiliary task benefit deception detection?
shared MLP(256) trunk + dual heads (deception T1/T2 + emotion 3-class, samples missing emotion are masked),
L = L_dec + lambda*L_emo, lambda in {0, 0.1, 0.3, 1.0}, class-weighted CE, 3 seeds, fixed+5fold.
configs: S0=maedfer_dfew / B1=A3+acoustic. Prints output + /home/lijt/v32_results.csv; ends with V32_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

torch.manual_seed(0); np.random.seed(0)
WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
L3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
L2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
EMO = {'neutral': 0, 'happy': 1, 'disgust': 2}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}

segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
samples = []
for r in segs_meta:
    name = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}"
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'name': name})
N = len(samples)
y_task = {'T1': np.array([L2[s['code']] for s in samples]),
          'T2': np.array([L3[s['code']] for s in samples])}
ye = np.array([EMO.get(s['emotion'], -1) for s in samples])

def npy_loader(d, key=None, pool=None):
    def f(s):
        p = d / f"{s['name']}.npy"
        if p.exists():
            return np.load(p).astype(np.float32)
        p2 = d / f"{s['name']}.npz"
        if p2.exists():
            z = np.load(p2)
            a = z[key] if key else z[list(z.keys())[0]]
            if pool == 'mean':
                return a.mean(0).astype(np.float32)
            if pool == 'meanmax':
                return np.concatenate([a.mean(0), a.max(0)]).astype(np.float32)
            return a.astype(np.float32)
        return None
    return f

def csv_block(path, drop):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop]
    out = []
    for r in segs_meta:
        row = seg2row.get(r['seg_id'])
        out.append(None if row is None else
                    np.nan_to_num(pd.to_numeric(row[cols], errors='coerce').values.astype(np.float32)))
    return out

B = {
    'marlin': [npy_loader(FE / 'marlin_seg')(s) for s in samples],
    'maedfer': [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples],
    'maedfer_dfew': [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples],
    'hsem_emb': [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples],
    'AU': [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples],
    'opensmile': csv_block(FE / 'opensmile_seg.csv', ['seg_id', 'subject_id', 'strategy_code', 'modality']),
}
CONFIGS = {'S0-maedfer_dfew': ['maedfer_dfew'],
           'B1-A3+acoustic': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile']}

def build(keys, idx, fit_idx):
    parts = []
    for k in keys:
        sc = StandardScaler().fit(np.vstack([B[k][i] for i in fit_idx]))
        parts.append(sc.transform(np.vstack([B[k][i] for i in idx])))
    return np.concatenate(parts, axis=1)

class TwoHead(nn.Module):
    def __init__(self, d, n_dec):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3))
        self.dec = nn.Linear(256, n_dec)
        self.emo = nn.Linear(256, 3)
    def forward(self, x):
        h = self.trunk(x)
        return self.dec(h), self.emo(h)

def train_eval(Xtr, ytr, etr, Xte, n_dec, lam, seed):
    torch.manual_seed(seed)
    model = TwoHead(Xtr.shape[1], n_dec)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cw_dec = torch.bincount(torch.tensor(ytr), minlength=n_dec).float()
    cw_dec = (cw_dec.sum() / (n_dec * cw_dec.clamp(min=1)))
    em = etr >= 0
    cw_emo = torch.bincount(torch.tensor(etr[em]), minlength=3).float()
    cw_emo = (cw_emo.sum() / (3 * cw_emo.clamp(min=1)))
    ce_dec = nn.CrossEntropyLoss(weight=cw_dec)
    ce_emo = nn.CrossEntropyLoss(weight=cw_emo)
    Xtr_t = torch.tensor(Xtr); ytr_t = torch.tensor(ytr)
    etr_t = torch.tensor(np.where(em, etr, 0)); em_t = torch.tensor(em)
    for _ in range(80):
        model.train()
        opt.zero_grad()
        ld, le = model(Xtr_t)
        loss = ce_dec(ld, ytr_t)
        if lam > 0 and em_t.any():
            loss = loss + lam * ce_emo(le[em_t], etr_t[em_t])
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pd_, pe_ = model(torch.tensor(Xte))
    return pd_.argmax(1).numpy(), pe_.argmax(1).numpy()

rows = []
te_fixed = np.array([i for i in range(N) if split_fixed.get(samples[i]['sid']) == 'test'])
tr_fixed = np.array([i for i in range(N) if split_fixed.get(samples[i]['sid']) == 'train'])
protos = [('fixed', [(tr_fixed, te_fixed)])]
cv = []
for k in sorted(set(folds_5.values())):
    te5 = np.array([i for i in range(N) if folds_5.get(samples[i]['sid']) == k])
    tr5 = np.array([i for i in range(N) if folds_5.get(samples[i]['sid']) not in (k, None)])
    cv.append((tr5, te5))
protos.append(('5fold', cv))

for cfg, keys in CONFIGS.items():
    for task, y in y_task.items():
        n_dec = 2 if task == 'T1' else 3
        for proto, splits in protos:
            for lam in [0.0, 0.1, 0.3, 1.0]:
                fd, fe = [], []
                for tr_i, te_i in splits:
                    ok_tr = [i for i in tr_i if all(B[k][i] is not None for k in keys)]
                    ok_te = [i for i in te_i if all(B[k][i] is not None for k in keys)]
                    Xtr, Xte = build(keys, ok_tr, ok_tr), build(keys, ok_te, ok_tr)
                    fd_s, fe_s = [], []
                    for seed in range(3):
                        pd_, pe_ = train_eval(Xtr, y[ok_tr], ye[ok_tr], Xte, n_dec, lam, seed)
                        fd_s.append(f1_score(y[ok_te], pd_, average='macro'))
                        em_te = ye[ok_te] >= 0
                        fe_s.append(f1_score(ye[ok_te][em_te], pe_[em_te], average='macro'))
                    fd.append(np.mean(fd_s)); fe.append(np.mean(fe_s))
                r = (cfg, task, proto, lam, np.mean(fd), np.std(fd), np.mean(fe))
                rows.append(r)
                print(f'[{cfg}|{task}|{proto}|lambda={lam}] deceptionF1={np.mean(fd):.4f}+/-{np.std(fd):.4f} '
                      f'emotionF1={np.mean(fe):.4f}', flush=True)

with open('/home/lijt/v32_results.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['cfg', 'task', 'proto', 'lambda', 'dec_F1_mean', 'dec_F1_std', 'emo_F1_mean'])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], f'{r[4]:.4f}', f'{r[5]:.4f}', f'{r[6]:.4f}'])
print('V32_DONE')
