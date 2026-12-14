#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v35: cached-feature probe experiments from the IJCV execution checklist
Part A (checklist 8): same-sample visual ablation -- compared on the same set of "audio+physio" samples
   face(MARLIN)/audio/AV/AVP/VideoMAE-full/VideoMAE-mask(face-masked background)/HSEmotion-single-frame/HSEmotion-mean
Part B (checklist 9): confound baselines -- segment duration alone / segment index alone / duration+index
Part C (checklist 12): physio-anchoring increment -- AV / AVP-real / AVP-permuted (5 seeds) / AVP-mean-placeholder / P alone
Part D (checklist 11): true cross-batch -- train on the main batch (17-78) -> test on the 1-16 pilot batch (speech WavLM / face MARLIN / py-feat v2)
output: features/stats_preds/v35_{tag}_{task}_{proto}.npz (y, pred, sids, seg_ids)
ends with V35_DONE
usage: venv/bin/python stats_v35.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import re, csv
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
OUTP = FE / 'stats_preds'
OUTP.mkdir(exist_ok=True)
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))

def safe_row(r, keys):
    out = []
    for k in keys:
        try:
            v = float(r[k])
            if not np.isfinite(v):
                v = 0.0
        except (TypeError, ValueError):
            v = 0.0
        out.append(v)
    return np.array(out, dtype=np.float32)

physio_seg = {}
with open(FE / 'physio_seg_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    ps_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end')]
    for r in rd:
        physio_seg[r['seg_id']] = safe_row(r, ps_keys)
opensmile = {}
with open(FE / 'opensmile_seg.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    os_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
    for r in rd:
        opensmile[r['seg_id']] = safe_row(r, os_keys)

def load(p):
    try:
        return np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        return None

def load_hsem(p, mode):
    try:
        z = np.load(p)
        emb = z['emb']  # (n, 1280)
        v = emb[0] if mode == 'frame1' else emb.mean(0)
        return np.nan_to_num(v, nan=0.0).astype(np.float32)
    except Exception:
        return None

samples = []
for r in segs_meta:
    sid, code, mod = r['subject_id'] and int(r['subject_id']), r['strategy_code'], r['modality']
    seg_id, segname = r['seg_id'], r['seg_id'].split('/')[-1]
    samples.append({
        'sid': sid, 'code': code, 'mod': mod, 'seg_id': seg_id,
        'dur': float(r['t_end']) - float(r['t_start']),
        'seg_idx': int(segname.replace('seg', '')),
        'marlin': load(FE / 'marlin_seg' / f"{seg_id.replace('/', '__')}.npy"),
        'vm': load(FE / 'videomae_seg' / str(sid) / f'{sid}-{code}-{mod}' / f'{segname}.npy'),
        'vm_mask': load(FE / 'videomae_clips_mask' / str(sid) / f'{sid}-{code}-{mod}' / f'{segname}.npy'),
        'hsem1': load_hsem(FE / 'hsemotion_seg' / f"{seg_id.replace('/', '__')}.npz", 'frame1'),
        'hsemM': load_hsem(FE / 'hsemotion_seg' / f"{seg_id.replace('/', '__')}.npz", 'mean'),
        'audio': opensmile.get(seg_id),
        'physio': physio_seg.get(seg_id)})
print('n=', len(samples),
      ' marlin=', sum(s['marlin'] is not None for s in samples),
      ' vm=', sum(s['vm'] is not None for s in samples),
      ' vm_mask=', sum(s['vm_mask'] is not None for s in samples),
      ' hsem=', sum(s['hsem1'] is not None for s in samples),
      ' audio=', sum(s['audio'] is not None for s in samples),
      ' physio=', sum(s['physio'] is not None for s in samples), flush=True)

def proto_folds(g):
    tr_s = {s2 for s2, v in split_fixed.items() if v == 'train'}
    te_s = {s2 for s2, v in split_fixed.items() if v == 'test'}
    yield 'fixed', [(np.array([x in tr_s for x in g]), np.array([x in te_s for x in g]))]
    yield '5fold', [(np.array([x in {s2 for s2, f in folds_5.items() if f != k} for x in g]),
                     np.array([x in {s2 for s2, f in folds_5.items() if f == k} for x in g])) for k in K5]

def run(tag, feat_fn, tasks=('T1', 'T2'), subset=None, save=True):
    """feat_fn: sample dict -> vector or None; subset: extra filter function"""
    for task in tasks:
        lmap = LABEL2 if task == 'T1' else LABEL3
        X, y, g, ids = [], [], [], []
        for s in samples:
            if subset is not None and not subset(s):
                continue
            f = feat_fn(s)
            if f is None:
                continue
            X.append(f); y.append(lmap[s['code']]); g.append(s['sid']); ids.append(s['seg_id'])
        if not X:
            print(f'[{tag}/{task}] no data', flush=True); continue
        X, y, g, ids = np.array(X), np.array(y), np.array(g), np.array(ids)
        for proto, fdefs in proto_folds(g):
            oof = np.full(len(y), -1)
            facc, ff1 = [], []
            for tr, te in fdefs:
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                oof[te] = pred
                facc.append(accuracy_score(y[te], pred)); ff1.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{task}/{proto}] n={len(y)} acc={np.mean(facc):.3f}±{np.std(facc):.3f} '
                  f'F1={np.mean(ff1):.3f}±{np.std(ff1):.3f}', flush=True)
            if save:
                np.savez_compressed(OUTP / f'v35_{tag}_{task}_{proto}.npz', y=y, pred=oof, sids=g, seg_ids=ids)

def fuse(*ks):
    def fn(s):
        parts = [s.get(k) for k in ks]
        if any(v is None for v in parts):
            return None
        return np.concatenate(parts)
    return fn

print('\n===== Part A same-sample visual ablation =====', flush=True)
voiced = lambda s: s['audio'] is not None
for tag, fn in [('A1-face', fuse('marlin')), ('A2-audio', fuse('audio')), ('A3-AV', fuse('marlin', 'audio')),
                ('A4-AVP', fuse('marlin', 'audio', 'physio')),
                ('A5-VMfull', fuse('vm')), ('A6-VMmask', fuse('vm_mask')),
                ('A7-hsemFrame1', fuse('hsem1')), ('A8-hsemMean', fuse('hsemM'))]:
    run(tag, fn, subset=lambda s: all(s[k] is not None for k in ('marlin', 'audio', 'physio', 'vm', 'vm_mask', 'hsem1')))

print('\n===== Part B confound baselines =====', flush=True)
run('B1-duration', lambda s: np.array([s['dur']], dtype=np.float32))
run('B2-segidx', lambda s: np.array([s['seg_idx']], dtype=np.float32))
run('B3-dur+idx', lambda s: np.array([s['dur'], s['seg_idx']], dtype=np.float32))

print('\n===== Part C physio-anchoring controls =====', flush=True)
common = lambda s: all(s[k] is not None for k in ('marlin', 'audio', 'physio'))
run('C1-AV', fuse('marlin', 'audio'), subset=common)
run('C2-AVP-real', fuse('marlin', 'audio', 'physio'), subset=common)
run('C5-P-only', fuse('physio'), subset=common)
# permutation and mean placeholder (implemented manually on the common subset)
idxs = [i for i, s in enumerate(samples) if common(s)]
Xav = {i: np.concatenate([samples[i]['marlin'], samples[i]['audio']]) for i in idxs}
Pmat = np.stack([samples[i]['physio'] for i in idxs])
# permutations (5 seeds) and mean-placeholder controls, implemented directly on the common-subset indices:
def run_perm(tag, perm_map, tasks=('T1', 'T2')):
    for task in tasks:
        lmap = LABEL2 if task == 'T1' else LABEL3
        X = np.stack([np.concatenate([Xav[i], perm_map[i]]) for i in idxs])
        y = np.array([lmap[samples[i]['code']] for i in idxs])
        g = np.array([samples[i]['sid'] for i in idxs])
        ids = np.array([samples[i]['seg_id'] for i in idxs])
        for proto, fdefs in proto_folds(g):
            oof = np.full(len(y), -1); facc, ff1 = [], []
            for tr, te in fdefs:
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                oof[te] = pred
                facc.append(accuracy_score(y[te], pred)); ff1.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{task}/{proto}] n={len(y)} acc={np.mean(facc):.3f}±{np.std(facc):.3f} '
                  f'F1={np.mean(ff1):.3f}±{np.std(ff1):.3f}', flush=True)
            np.savez_compressed(OUTP / f'v35_{tag}_{task}_{proto}.npz', y=y, pred=oof, sids=g, seg_ids=ids)

for seed in range(5):
    r = np.random.default_rng(seed)
    perm = r.permutation(len(idxs))
    run_perm(f'C3-AVP-perm{seed}', {idxs[i]: Pmat[perm[i]] for i in range(len(idxs))})
# mean placeholder: every sample's physio vector = the global mean (dimension unchanged, zero information; controls the "extra input dimension" effect)
run_perm('C4-AVP-meanpad', {i: Pmat.mean(0) for i in idxs})

print('\n===== Part D cross-batch: train 17-78 -> test 1-16 =====', flush=True)
def load_wavlm(p):
    a = load(p)
    return None if a is None else (a.mean(axis=0) if a.ndim > 1 else a).astype(np.float32)

# 1-16 trial-level features
pilot = {}
for npy in (FE / 'wavlm/standalone/1-16').rglob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', npy.stem)
    if m:
        pilot.setdefault((int(m.group(1)), m.group(2), 'voice'), {})['wavlm'] = load_wavlm(npy)
for npy in sorted((FE / 'marlin_1_16').glob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-expression\.npy', npy.name)
    if m:
        pilot.setdefault((int(m.group(1)), m.group(2), 'expression'), {})['marlin'] = load(npy)
for npy in sorted((FE / 'face_1_16_v2').glob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-expression\.npy', npy.name)
    if m:
        pilot.setdefault((int(m.group(1)), m.group(2), 'expression'), {})['pyfeat'] = load(npy)
print('pilot trials:', len(pilot), {k: sum(1 for v in pilot.values() if k in v) for k in ('wavlm', 'marlin', 'pyfeat')}, flush=True)

# main batch trial-level: WavLM voice / MARLIN expression mean / py-feat expression mean
main_voice = {}
for npy in (FE / 'wavlm/standalone/17-78').rglob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', npy.stem)
    if m:
        main_voice[(int(m.group(1)), m.group(2))] = load_wavlm(npy)
agg = {}
for s in samples:
    if s['marlin'] is not None and s['mod'] == 'expression':
        agg.setdefault((s['sid'], s['code']), {}).setdefault('marlin', []).append(s['marlin'])
    if s['seg_id'] and s['mod'] == 'expression':
        fv = load(FE / 'face_v15_seg' / f"{s['seg_id'].replace('/', '__')}.npy")
        if fv is not None:
            agg.setdefault((s['sid'], s['code']), {}).setdefault('pyfeat', []).append(fv)
main_face = {k: {m: np.mean(vs, 0) for m, vs in d.items()} for k, d in agg.items()}
print('main voice trials:', len(main_voice), ' main face trials:', len(main_face), flush=True)

def cross_batch(tag, main_feats, pilot_key, mod):
    for task, lmap in [('T1', LABEL2), ('T2', LABEL3)]:
        tr_k = sorted(main_feats.keys())
        Xtr = np.stack([main_feats[k] for k in tr_k]); ytr = np.array([lmap[k[1]] for k in tr_k])
        te_k = sorted(k for k in pilot if pilot[k].get(pilot_key) is not None and k[2] == mod)
        if not te_k:
            print(f'[D-{tag}/{task}] no pilot data', flush=True); continue
        Xte = np.stack([pilot[k][pilot_key] for k in te_k]); yte = np.array([lmap[k[1]] for k in te_k])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(Xtr), ytr)
        pred = clf.predict(sc.transform(Xte))
        acc = accuracy_score(yte, pred); f1 = f1_score(yte, pred, average='macro')
        ntr = len(Xtr)
        print(f'[D-{tag}/{task}/crossbatch] train={ntr}(17-78) test={len(yte)}(1-16) acc={acc:.3f} F1={f1:.3f}', flush=True)
        np.savez_compressed(OUTP / f'v35_D-{tag}_{task}_crossbatch.npz',
                            y=yte, pred=pred, sids=np.array([k[0] for k in te_k]),
                            seg_ids=np.array([f'{k[0]}-{k[1]}-{k[2]}' for k in te_k]))

cross_batch('voice-wavlm', main_voice, 'wavlm', 'voice')
cross_batch('face-marlin', {k: v['marlin'] for k, v in main_face.items() if 'marlin' in v}, 'marlin', 'expression')
cross_batch('face-pyfeat', {k: v['pyfeat'] for k, v in main_face.items() if 'pyfeat' in v}, 'pyfeat', 'expression')

print('\nV35_DONE', flush=True)
