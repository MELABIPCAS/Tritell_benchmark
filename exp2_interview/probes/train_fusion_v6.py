#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6: innovative fusion method (torch, GPU)
M1 MLP-Concat        : mean-pooled clips + audio + physio-delta concat -> MLP (reference)
M2 FiLM physio-anchored      : physio-delta -> (gamma,beta) modulates the joint [video,audio] embedding (proposed anchoring mechanism)
M3 CrossAttn         : physio-delta as query over [video,audio] tokens in cross-attention
M4 TemporalFormer    : clip sequence (4x1024) -> Transformer encoder -> masked pooling (pure video temporal)
M5 TF+FiLM (full method)  : temporal video + audio + physio-delta FiLM fusion
protocol: split_fixed + 5fold, averaged over 3 seeds, T1 binary + T2 3-class
usage: python train_fusion_v6.py <gpu_id>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '3'
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
DEV = 'cuda'
SEEDS = [42, 1, 7]
EPOCHS = 80

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# ---------- Features ----------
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
for r in csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    segname = r['seg_id'].split('/')[-1]
    base = WORK / 'features/videomae_clips' / str(sid) / f'{sid}-{code}-{sfx}' / f'{segname}.npy'
    mbase = WORK / 'features/videomae_clips_mask' / str(sid) / f'{sid}-{code}-{sfx}' / f'{segname}.npy'
    clips, mask = load(base), load(mbase)
    if clips is None or mask is None:
        continue
    # audio: whole-segment WavLM of the same (sid,code,sfx)
    if sfx == 'voice':
        ap = WORK / 'features/wavlm/standalone/17-78' / str(sid) / f'{sid}-{code}-voice' / f'{sid}-{code}-voice.npy'
    else:
        ap = WORK / 'features/wavlm/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.npy'
    aud = load(ap)
    pv, pr = physio.get((sid, code, sfx)), rest.get(sid)
    pd = None if pv is None or pr is None else pv - pr
    samples.append({'sid': sid, 'code': code, 'clips': clips.astype(np.float32),
                    'mask': mask.astype(np.float32), 'audio': aud, 'physio_d': pd})
print('samples:', len(samples), dict(Counter(s['code'] for s in samples)), flush=True)
print('with audio:', sum(1 for s in samples if s['audio'] is not None),
      'with physio delta:', sum(1 for s in samples if s['physio_d'] is not None), flush=True)

# ---------- Model ----------
H = 256
class MLPConcat(nn.Module):
    def __init__(self, dv, da, dp, nc):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dv + da + dp, H), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(H, nc))
    def forward(self, clips, mask, aud, ph):
        v = (clips * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.net(torch.cat([v, aud, ph], -1))

class FiLM(nn.Module):
    def __init__(self, dv, da, dp, nc):
        super().__init__()
        self.vp = nn.Linear(dv, H); self.ap = nn.Linear(da, H)
        self.film = nn.Sequential(nn.Linear(dp, 128), nn.ReLU(), nn.Linear(128, 2 * H))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, nc))
    def forward(self, clips, mask, aud, ph):
        v = (clips * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        z = torch.relu(self.vp(v)) + torch.relu(self.ap(aud))
        gb = self.film(ph); g, b = gb[:, :H], gb[:, H:]
        return self.head(z * (1 + g) + b)

class CrossAttn(nn.Module):
    def __init__(self, dv, da, dp, nc):
        super().__init__()
        self.vp = nn.Linear(dv, H); self.ap = nn.Linear(da, H); self.pp = nn.Linear(dp, H)
        self.attn = nn.MultiheadAttention(H, 4, batch_first=True)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, nc))
    def forward(self, clips, mask, aud, ph):
        v = (clips * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        toks = torch.stack([self.vp(v), self.ap(aud)], 1)          # B,2,H
        q = self.pp(ph).unsqueeze(1)                                # B,1,H
        o, _ = self.attn(toks, toks, toks)
        o = torch.cat([q, o], 1).mean(1)
        return self.head(o)

class TemporalFormer(nn.Module):
    def __init__(self, dv, nc, dp=0, da=0):
        super().__init__()
        self.inp = nn.Linear(dv, H)
        layer = nn.TransformerEncoderLayer(H, 4, H * 2, dropout=0.2, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.use_film = dp > 0
        if self.use_film:
            self.ap = nn.Linear(da, H)
            self.film = nn.Sequential(nn.Linear(dp, 128), nn.ReLU(), nn.Linear(128, 2 * H))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(0.3), nn.Linear(H, nc))
    def forward(self, clips, mask, aud, ph):
        z = self.enc(self.inp(clips), src_key_padding_mask=(mask < 0.5))
        v = (z * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        if self.use_film:
            z2 = v + torch.relu(self.ap(aud))
            gb = self.film(ph); g, b = gb[:, :H], gb[:, H:]
            v = z2 * (1 + g) + b
        return self.head(v)

MODELS = {
    'M1-MLP-concat':    lambda dv, da, dp, nc: MLPConcat(dv, da, dp, nc),
    'M2-FiLM-anchored':   lambda dv, da, dp, nc: FiLM(dv, da, dp, nc),
    'M3-cross-attention':  lambda dv, da, dp, nc: CrossAttn(dv, da, dp, nc),
    'M4-temporal-Transformer': lambda dv, da, dp, nc: TemporalFormer(dv, nc),
    'M5-temporal+FiLM-all': lambda dv, da, dp, nc: TemporalFormer(dv, nc, dp=dp, da=da),
}
NEED = {'M1-MLP-concat': ('audio', 'physio_d'), 'M2-FiLM-anchored': ('audio', 'physio_d'),
        'M3-cross-attention': ('audio', 'physio_d'), 'M4-temporal-Transformer': (),
        'M5-temporal+FiLM-all': ('audio', 'physio_d')}

def train_eval(name, sub, lmap, folds):
    nc = len(set(lmap.values()))
    accs, f1s = [], []
    for tr_sids, te_sids in folds:
        tr_idx = [i for i, s in enumerate(sub) if s['sid'] in tr_sids]
        te_idx = [i for i, s in enumerate(sub) if s['sid'] in te_sids]
        if not tr_idx or not te_idx:
            continue
        y = np.array([lmap[s['code']] for s in sub])
        # re-standardize within each fold
        def flat(get):
            return np.stack([get(sub[i]) for i in range(len(sub))])
        clips = flat(lambda s: s['clips']); mask = flat(lambda s: s['mask'])
        aud = flat(lambda s: s['audio'] if s['audio'] is not None else np.zeros(2048, np.float32))
        ph = flat(lambda s: s['physio_d'] if s['physio_d'] is not None else np.zeros(len(pkeys), np.float32))
        scs = []
        for arr in (clips.reshape(len(sub), -1), aud, ph):
            sc = StandardScaler().fit(arr[tr_idx])
            scs.append(sc)
        clips = scs[0].transform(clips.reshape(len(sub), -1)).reshape(clips.shape)
        aud = scs[1].transform(aud); ph = scs[2].transform(ph)
        dv, da, dp = clips.shape[-1], aud.shape[-1], ph.shape[-1]
        seed_accs, seed_f1s = [], []
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = MODELS[name](dv, da, dp, nc).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            cnt = Counter(y[tr_idx].tolist())
            w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(nc)], dtype=torch.float32).to(DEV)
            crit = nn.CrossEntropyLoss(weight=w / w.sum() * nc)
            Xc = torch.tensor(clips, dtype=torch.float32).to(DEV)
            Xm = torch.tensor(mask, dtype=torch.float32).to(DEV)
            Xa = torch.tensor(aud, dtype=torch.float32).to(DEV)
            Xp = torch.tensor(ph, dtype=torch.float32).to(DEV)
            Yt = torch.tensor(y, dtype=torch.long).to(DEV)
            tr_t, te_t = torch.tensor(tr_idx), torch.tensor(te_idx)
            for ep in range(EPOCHS):
                model.train()
                opt.zero_grad()
                out = model(Xc[tr_t], Xm[tr_t], Xa[tr_t], Xp[tr_t])
                loss = crit(out, Yt[tr_t])
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pred = model(Xc[te_t], Xm[te_t], Xa[te_t], Xp[te_t]).argmax(1).cpu().numpy()
            seed_accs.append(accuracy_score(y[te_idx], pred))
            seed_f1s.append(f1_score(y[te_idx], pred, average='macro'))
        accs.append(np.mean(seed_accs)); f1s.append(np.mean(seed_f1s))
    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)

fixed_fold = [({s for s, v in split_fixed.items() if v == 'train'},
               {s for s, v in split_fixed.items() if v == 'test'})]
five_folds = [({sid for sid, f in folds_5.items() if f != k},
               {sid for sid, f in folds_5.items() if f == k}) for k in K5]

for task, lmap in [('T1 binary', LABEL2), ('T2 3-class', LABEL3)]:
    print(f'\n================ {task} ================', flush=True)
    for name in MODELS:
        sub = [s for s in samples if s['code'] in lmap
               and all(s.get(k) is not None for k in NEED[name])]
        for proto, folds in [('fixed', fixed_fold), ('5fold', five_folds)]:
            a, asd, f, fsd = train_eval(name, sub, lmap, folds)
            print(f'[{name}/{proto}] n={len(sub)} acc={a:.3f}±{asd:.3f} F1={f:.3f}±{fsd:.3f}', flush=True)

print('\nFUSION_V6_DONE')
