#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v19d: evaluation of MARLIN features with linear probes / fusion classification (vs VideoMAE and py-feat AU)
unified segment-level backbone (key=seg_id):
  marlin : features/marlin_seg/{seg_id}.npy (768d, face-specific SSL)
  videomae_seg (1024d, generic video SSL) / face_v15_seg (94d AU) /
  opensmile_seg（88d）/ physio_seg（21d）
experiment groups (T1/T2 x fixed/5fold x LogReg/SVM/MLP):
  M1. marlin alone
  M2. marlin + audio + physio_seg
  M3. videomae alone (control, already in v16; recomputed here under the same conditions)
  M4. marlin + videomae + audio + physio_seg (dual-visual fusion)
  M5. marlin + AU(face_v15_seg)
ends with MARLIN_EVAL_DONE
usage: venv/bin/python train_marlin_v19d.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
from pathlib import Path
from collections import Counter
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

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))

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

physio_seg, ps_keys = {}, None
with open(WORK / 'features/physio_seg_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    ps_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality',
                                                     't_start', 't_end')]
    for r in rd:
        physio_seg[r['seg_id']] = safe_row(r, ps_keys)
opensmile, os_keys = {}, None
with open(WORK / 'features/opensmile_seg.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    os_keys = [k for k in rd.fieldnames if k not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
    for r in rd:
        opensmile[r['seg_id']] = safe_row(r, os_keys)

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
    seg_id, segname = r['seg_id'], r['seg_id'].split('/')[-1]
    samples.append({
        'sid': sid, 'code': code,
        'marlin': load(WORK / 'features/marlin_seg' / f"{seg_id.replace('/', '__')}.npy"),
        'video': load(WORK / 'features/videomae_seg' / str(sid) / f'{sid}-{code}-{mod}' / f'{segname}.npy'),
        'au': load(WORK / 'features/face_v15_seg' / f"{seg_id.replace('/', '__')}.npy"),
        'audio': opensmile.get(seg_id),
        'physio': physio_seg.get(seg_id)})
print('n=', len(samples),
      'marlin=', sum(s['marlin'] is not None for s in samples),
      'video=', sum(s['video'] is not None for s in samples),
      'au=', sum(s['au'] is not None for s in samples), flush=True)

def fuse(keys):
    def fn(s):
        parts = [s.get(k) for k in keys]
        if any(v is None for v in parts):
            return None
        return np.concatenate(parts)
    return fn

def run(tag, feat_fn, lmap):
    X, y, g = [], [], []
    for s in samples:
        if s['code'] not in lmap:
            continue
        f = feat_fn(s)
        if f is None:
            continue
        X.append(f); y.append(lmap[s['code']]); g.append(s['sid'])
    if not X:
        print(f'[{tag}] no data', flush=True); return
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
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                sc = StandardScaler().fit(X[tr])
                clf = mk(); clf.fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te]))
                accs.append(accuracy_score(y[te], pred)); f1s.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{cname}/{proto}] n={len(X)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

for task, lmap in [('T1 binary', LABEL2), ('T2 3-class', LABEL3)]:
    print(f'\n================ {task} ================', flush=True)
    run('M1-marlin-alone', fuse(['marlin']), lmap)
    run('M2-marlin+audio+physio', fuse(['marlin', 'audio', 'physio']), lmap)
    run('M3-videomae-alone', fuse(['video']), lmap)
    run('M4-marlin+videomae+audio+physio', fuse(['marlin', 'video', 'audio', 'physio']), lmap)
    run('M5-marlin+AU', fuse(['marlin', 'au']), lmap)

print('\nMARLIN_EVAL_DONE', flush=True)
