#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v5: expression / emotion / micro-expression (AU) classification tasks
- E1 valence 3-class (positive/neutral/negative)
- E2 emotion 3-class (neutral/happy/disgust; other categories dropped for too few samples)
- E3 AU multi-label detection (Top AU, micro-expression proxy metric)
features: VideoMAE segment features (2048d), optionally + physio delta
protocol: split_fixed + 5fold
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# physio delta (same as v4)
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

def physio_delta(sid, code, mod):
    v, r = physio.get((sid, code, mod)), rest.get(sid)
    return None if v is None or r is None else v - r

def load(p):
    try:
        return np.load(p)
    except Exception:
        return None

# segment samples
samples = []
for r in csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')):
    p = WORK / 'features/videomae_seg' / r['subject_id'] / f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}" / (r['seg_id'].split('/')[-1] + '.npy')
    v = load(p)
    if v is None:
        continue
    sid = int(r['subject_id'])
    aus = [x.strip() for x in re.split(r'[、,，;；\s]+', r['au_list'] or '') if x.strip()]
    samples.append({'seg_id': r['seg_id'], 'sid': sid, 'code': r['strategy_code'],
                    'mod': r['modality'], 'video': v,
                    'physio_d': physio_delta(sid, r['strategy_code'], r['modality']),
                    'emotion': r['emotion'], 'valence': r['valence'], 'aus': aus})
print(f'segment samples: {len(samples)}')
print('valence distribution:', Counter(s['valence'] for s in samples))
print('emotion distribution:', Counter(s['emotion'] for s in samples).most_common())

def feats(s, use_physio):
    if use_physio:
        if s['physio_d'] is None:
            return None
        return np.concatenate([s['video'], s['physio_d']])
    return s['video']

def cv_eval(X, y, g, label, make_clf, multi=False):
    """split_fixed + 5fold"""
    for proto, folds in [('fixed', [({s for s, v in split_fixed.items() if v == 'train'},
                                     {s for s, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        accs, f1m, f1mi = [], [], []
        for tr_sids, te_sids in folds:
            tr = np.array([s in tr_sids for s in g]); te = np.array([s in te_sids for s in g])
            if tr.sum() < 10 or te.sum() == 0:
                continue
            sc = StandardScaler().fit(X[tr])
            clf = make_clf()
            clf.fit(sc.transform(X[tr]), y[tr])
            pred = clf.predict(sc.transform(X[te]))
            accs.append(accuracy_score(y[te], pred))
            f1m.append(f1_score(y[te], pred, average='macro', zero_division=0))
            f1mi.append(f1_score(y[te], pred, average='micro', zero_division=0))
        if multi:
            print(f'  [{label}/{proto}] n={len(X)} folds={len(accs)} microF1={np.mean(f1mi):.3f}±{np.std(f1mi):.3f} macroF1={np.mean(f1m):.3f}±{np.std(f1m):.3f}', flush=True)
        else:
            print(f'  [{label}/{proto}] n={len(X)} folds={len(accs)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} macroF1={np.mean(f1m):.3f}±{np.std(f1m):.3f}', flush=True)

mk_logreg = lambda: LogisticRegression(max_iter=3000)

# ---- E1 valence ----
print('\n== E1 valence 3-class ==')
for use_p in (False, True):
    sub = [(feats(s, use_p), s['valence'], s['sid']) for s in samples if s['valence'] in ('positive', 'neutral', 'negative')]
    sub = [x for x in sub if x[0] is not None]
    X = np.array([x[0] for x in sub]); y = np.array([x[1] for x in sub]); g = np.array([x[2] for x in sub])
    cv_eval(X, y, g, f'E1-valence/{"video+physio-delta" if use_p else "video"}', mk_logreg)

# ---- E2 emotion ----
print('\n== E2 emotion 3-class (neutral/happy/disgust) ==')
for use_p in (False, True):
    sub = [(feats(s, use_p), s['emotion'], s['sid']) for s in samples if s['emotion'] in ('neutral', 'happy', 'disgust')]
    sub = [x for x in sub if x[0] is not None]
    X = np.array([x[0] for x in sub]); y = np.array([x[1] for x in sub]); g = np.array([x[2] for x in sub])
    cv_eval(X, y, g, f'E2-emotion/{"video+physio-delta" if use_p else "video"}', mk_logreg)

# ---- E3 AU multi-label (micro-expression proxy) ----
print('\n== E3 AU multi-label detection ==')
TOP_AUS = [a for a, _ in Counter(a for s in samples for a in s['aus']).most_common(8)]
print('Top-8 AU:', TOP_AUS)
Y = np.array([[1 if a in s['aus'] else 0 for a in TOP_AUS] for s in samples])
for use_p in (False, True):
    keep = [(feats(s, use_p), i, s['sid']) for i, s in enumerate(samples)]
    keep = [x for x in keep if x[0] is not None]
    X = np.array([x[0] for x in keep]); Yi = Y[[x[1] for x in keep]]; g = np.array([x[2] for x in keep])
    cv_eval(X, Yi, g, f'E3-AU8/{"video+physio-delta" if use_p else "video"}',
            lambda: OneVsRestClassifier(LogisticRegression(max_iter=2000)), multi=True)
    # per-AU F1 (fixed protocol)
    tr_sids = {s for s, v in split_fixed.items() if v == 'train'}
    te_sids = {s for s, v in split_fixed.items() if v == 'test'}
    tr = np.array([s in tr_sids for s in g]); te = np.array([s in te_sids for s in g])
    sc = StandardScaler().fit(X[tr])
    clf = OneVsRestClassifier(LogisticRegression(max_iter=2000)).fit(sc.transform(X[tr]), Yi[tr])
    pred = clf.predict(sc.transform(X[te]))
    per = {a: round(f1_score(Yi[te][:, j], pred[:, j], zero_division=0), 3) for j, a in enumerate(TOP_AUS)}
    print(f'    per-AU F1 (fixed, {"video+physio-delta" if use_p else "video"}): {per}', flush=True)

print('\nEMOTION_V5_DONE')
