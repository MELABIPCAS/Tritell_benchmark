#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Baseline v4:
A. rest-normalized physio features (delta = task state - subject rest mean) ablation
B. duration confound control: duration alone / video features+duration
protocol: split_fixed + 5fold + LOSO (LogReg/SVM)
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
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

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
loso_rows = list(csv.DictReader(open(WORK / 'splits/split_loso.csv', encoding='utf-8-sig')))

# ---------- Physio (raw + rest-normalized delta) ----------
physio = {}
pkeys = None
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pkeys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        vec = np.array([float(r[k]) if r[k] not in ('', None) else 0.0 for k in pkeys], dtype=np.float32)
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = vec

# each subject's rest baseline = the mean of all that subject's JX records
rest_sum, rest_cnt = defaultdict(lambda: np.zeros(len(pkeys), dtype=np.float64)), Counter()
for (sid, code, mod), v in physio.items():
    if code == 'JX':
        rest_sum[sid] += v; rest_cnt[sid] += 1
rest = {sid: (rest_sum[sid] / rest_cnt[sid]).astype(np.float32) for sid in rest_sum}
print(f'subjects with rest baseline: {len(rest)}', flush=True)

def physio_delta(sid, code, mod):
    v = physio.get((sid, code, mod))
    r = rest.get(sid)
    if v is None or r is None:
        return None
    return v - r

def load(p):
    try:
        return np.load(p)
    except Exception:
        return None

# ---------- Segment duration ----------
seg_dur = {}
for r in csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')):
    seg_dur[r['seg_id']] = float(r['t_end']) - float(r['t_start'])

samples = []
for npy in sorted((WORK / 'features/videomae').rglob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-(all|expression|voice)$', npy.stem)
    if not m:
        continue
    sid, code, sfx = int(m.group(1)), m.group(2), m.group(3)
    ap = WORK / 'features/wavlm/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.npy'
    samples.append({'kind': 'video_whole', 'sid': sid, 'code': code, 'mod': sfx,
                    'video': load(npy), 'audio_vt': load(ap),
                    'physio': physio.get((sid, code, sfx)), 'physio_d': physio_delta(sid, code, sfx),
                    'dur': None})

for r in csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')):
    p = WORK / 'features/videomae_seg' / r['subject_id'] / f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}" / (r['seg_id'].split('/')[-1] + '.npy')
    v = load(p)
    if v is None:
        continue
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    samples.append({'kind': 'video_seg', 'sid': sid, 'code': code, 'mod': sfx,
                    'video': v, 'audio_vt': None,
                    'physio': physio.get((sid, code, sfx)), 'physio_d': physio_delta(sid, code, sfx),
                    'dur': np.array([seg_dur[r['seg_id']]], dtype=np.float32)})

for npy in sorted((WORK / 'features/wavlm/standalone/17-78').rglob('*.npy')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-voice$', npy.stem)
    if not m:
        continue
    sid, code = int(m.group(1)), m.group(2)
    samples.append({'kind': 'audio_voice', 'sid': sid, 'code': code, 'mod': 'voice',
                    'audio_voice': load(npy),
                    'physio': physio.get((sid, code, 'voice')), 'physio_d': physio_delta(sid, code, 'voice'),
                    'dur': None})
print('sample distribution:', dict(Counter(s['kind'] for s in samples)), flush=True)

def fuse(mods):
    def fn(s):
        parts = []
        for m in mods:
            f = s.get(m)
            if f is None:
                return None
            parts.append(np.atleast_1d(f))
        return np.concatenate(parts)
    return fn

vwhole = [s for s in samples if s['kind'] == 'video_whole']
vseg = [s for s in samples if s['kind'] == 'video_seg']
avoice = [s for s in samples if s['kind'] == 'audio_voice']

CONFIGS = [
    ('physio-raw', [s for s in samples if s.get('physio') is not None], fuse(['physio'])),
    ('physio-rest-delta', [s for s in samples if s.get('physio_d') is not None], fuse(['physio_d'])),
    ('fusion-voice-only+physio raw', avoice, fuse(['audio_voice', 'physio'])),
    ('fusion-voice-only+physio delta', avoice, fuse(['audio_voice', 'physio_d'])),
    ('fusion-segment video+physio raw', vseg, fuse(['video', 'physio'])),
    ('fusion-segment video+physio delta', vseg, fuse(['video', 'physio_d'])),
    ('fusion-whole video+audio track+physio raw', vwhole, fuse(['video', 'audio_vt', 'physio'])),
    ('fusion-whole video+audio track+physio delta', vwhole, fuse(['video', 'audio_vt', 'physio_d'])),
    ('duration-alone', vseg, fuse(['dur'])),
    ('video segment+duration', vseg, fuse(['video', 'dur'])),
    ('video segment-control', vseg, fuse(['video'])),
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

def fixed_iter():
    tr = {s for s, v in split_fixed.items() if v == 'train'}
    te = {s for s, v in split_fixed.items() if v == 'test'}
    yield tr, te

def folds_5_iter():
    for k in K5:
        te = {sid for sid, f in folds_5.items() if f == k}
        yield set(folds_5) - te, te

def loso_iter():
    for r in loso_rows:
        yield {int(x) for x in r['train_subjects'].split(';')}, {int(r['test_subject'])}

for task, lmap in [('T1 binary', LABEL2), ('T2 3-class', LABEL3)]:
    for proto, it_fn, wmlp in [('fixed', fixed_iter, True), ('5fold', folds_5_iter, True), ('LOSO', loso_iter, False)]:
        print(f'\n================ {task} / {proto} ================', flush=True)
        for name, subset, fn in CONFIGS:
            print(f'-- {name}', flush=True)
            run_cv(proto, it_fn(), subset, fn, lmap, with_mlp=wmlp)

print('\nBASELINES_V4_DONE')
