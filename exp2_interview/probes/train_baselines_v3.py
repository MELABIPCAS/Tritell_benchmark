#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline v3: rerun the v2 feature combinations under split_5fold (5-fold) and split_loso (leave-one-subject-out) protocols.
- 5fold: LogReg / SVM / MLP, 9 feature combinations x 2 tasks
- LOSO : LogReg / SVM (MLP skipped to save time), same configs
output: print mean+/-std for each combination; ends with BASELINES_V3_DONE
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

# ---------- Splits ----------
folds_5 = {}
for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig')):
    folds_5[int(r['subject_id'])] = int(r['fold'])
K5 = sorted(set(folds_5.values()))

loso_rows = list(csv.DictReader(open(WORK / 'splits/split_loso.csv', encoding='utf-8-sig')))

# ---------- Feature loading (same as v2) ----------
physio = {}
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pkeys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        vec = [float(r[k]) if r[k] not in ('', None) else 0.0 for k in pkeys]
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = np.array(vec, dtype=np.float32)

def load(p):
    try:
        return np.load(p)
    except Exception:
        return None

samples = []
for npy in sorted((WORK / 'features/videomae').rglob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-(all|expression|voice)$', npy.stem)
    if not m:
        continue
    sid, code, sfx = int(m.group(1)), m.group(2), m.group(3)
    ap = WORK / 'features/wavlm/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.npy'
    samples.append({'kind': 'video_whole', 'sid': sid, 'code': code, 'mod': sfx,
                    'video': load(npy), 'audio_vt': load(ap),
                    'physio': physio.get((sid, code, sfx))})

seg_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
for r in seg_meta:
    p = WORK / 'features/videomae_seg' / r['subject_id'] / f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}" / (r['seg_id'].split('/')[-1] + '.npy')
    v = load(p)
    if v is None:
        continue
    samples.append({'kind': 'video_seg', 'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'mod': r['modality'], 'video': v, 'audio_vt': None,
                    'physio': physio.get((int(r['subject_id']), r['strategy_code'], r['modality']))})

for npy in sorted((WORK / 'features/wavlm/standalone/17-78').rglob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-voice$', npy.stem)
    if not m:
        continue
    sid, code = int(m.group(1)), m.group(2)
    samples.append({'kind': 'audio_voice', 'sid': sid, 'code': code, 'mod': 'voice',
                    'video': None, 'audio_vt': None, 'audio_voice': load(npy),
                    'physio': physio.get((sid, code, 'voice'))})
for npy in sorted((WORK / 'features/wavlm/video_tracks/17-78').rglob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-(all|expression)$', npy.stem)
    if not m:
        continue
    sid, code, sfx = int(m.group(1)), m.group(2), m.group(3)
    samples.append({'kind': 'audio_track', 'sid': sid, 'code': code, 'mod': sfx,
                    'video': None, 'audio_track': load(npy), 'audio_vt': None,
                    'physio': physio.get((sid, code, sfx))})
print('sample distribution:', dict(Counter(s['kind'] for s in samples)), flush=True)

def fuse(mods):
    def fn(s):
        parts = []
        for m in mods:
            f = s.get(m)
            if f is None:
                return None
            parts.append(f)
        return np.concatenate(parts)
    return fn

vwhole = [s for s in samples if s['kind'] == 'video_whole']
vseg = [s for s in samples if s['kind'] == 'video_seg']
avoice = [s for s in samples if s['kind'] == 'audio_voice']
atrack = [s for s in samples if s['kind'] == 'audio_track']
a_all = avoice + atrack

CONFIGS = [
    ('video-whole', vwhole, fuse(['video'])),
    ('video-segment', vseg, fuse(['video'])),
    ('speech-voice-only', avoice, fuse(['audio_voice'])),
    ('speech-video-audio-track', atrack, fuse(['audio_track'])),
    ('speech-combined', a_all, lambda s: s.get('audio_voice') if s.get('audio_voice') is not None else s.get('audio_track')),
    ('fusion-whole video+audio track+physio', vwhole, fuse(['video', 'audio_vt', 'physio'])),
    ('fusion-segment video+physio', vseg, fuse(['video', 'physio'])),
    ('fusion-voice-only+physio', avoice, fuse(['audio_voice', 'physio'])),
]

def build_xy(subset, feat_fn, label_map):
    X, y, g = [], [], []
    for s in subset:
        if s['code'] not in label_map:
            continue
        f = feat_fn(s)
        if f is None:
            continue
        X.append(f); y.append(label_map[s['code']]); g.append(s['sid'])
    return np.array(X), np.array(y), np.array(g)

def make_clfs(with_mlp):
    clfs = [('LogReg', lambda: LogisticRegression(max_iter=3000)),
            ('SVM', lambda: SVC(kernel='rbf'))]
    if with_mlp:
        clfs.append(('MLP', lambda: MLPClassifier((256,), max_iter=400, random_state=42)))
    return clfs

def run_cv(proto, fold_iter, subset, feat_fn, label_map, with_mlp):
    """fold_iter: iterate over (train_sid_set, test_sid_set)"""
    X, y, g = build_xy(subset, feat_fn, label_map)
    if len(X) < 30:
        return
    for cname, mk in make_clfs(with_mlp):
        accs, f1s = [], []
        for tr_sids, te_sids in fold_iter:
            tr = np.array([s in tr_sids for s in g])
            te = np.array([s in te_sids for s in g])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = mk()
            clf.fit(sc.transform(X[tr]), y[tr])
            pred = clf.predict(sc.transform(X[te]))
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average='macro'))
        if accs:
            print(f'[{proto}] n={len(X)} folds={len(accs)} {cname}: '
                  f'acc={np.mean(accs):.3f}±{np.std(accs):.3f} F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

def folds_5_iter():
    for k in K5:
        te = {sid for sid, f in folds_5.items() if f == k}
        tr = set(folds_5) - te
        yield tr, te

def loso_iter():
    for r in loso_rows:
        te = {int(r['test_subject'])}
        tr = {int(x) for x in r['train_subjects'].split(';')}
        yield tr, te

for task, lmap in [('T1 binary', LABEL2), ('T2 3-class', LABEL3)]:
    print(f'\n================ {task} / 5fold ================', flush=True)
    for name, subset, fn in CONFIGS:
        print(f'-- {name}', flush=True)
        run_cv('5fold', folds_5_iter(), subset, fn, lmap, with_mlp=True)
    print(f'\n================ {task} / LOSO ================', flush=True)
    for name, subset, fn in CONFIGS:
        print(f'-- {name}', flush=True)
        run_cv('LOSO', loso_iter(), subset, fn, lmap, with_mlp=False)

print('\nBASELINES_V3_DONE')
