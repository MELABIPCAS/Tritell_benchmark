#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v37: window/temporal control probes (model side of checklist items 8/10)
  W1: manually annotated-window MARLIN (464 common subset)
  W2: fixed-window MARLIN (equal-length random windows within the same subject's same video)
  S1: original-order MARLIN (549 subset)
  S2: shuffled-frame MARLIN (frame order shuffled within the same segments; static-appearance control)
outputs stats_preds/v37_*.npz; ends with V37_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings; warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK); FE = WORK/'features'
LABEL2 = {'CS':0,'ZQ':1,'JQ':1}; LABEL3 = {'CS':0,'ZQ':1,'JQ':2}
split_fixed = {int(r['subject_id']): r['split'] for r in csv.DictReader(open(WORK/'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold']) for r in csv.DictReader(open(WORK/'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs = list(csv.DictReader(open(FE/'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))

def load(p):
    try: return np.nan_to_num(np.load(p), nan=0.0).astype(np.float32)
    except Exception: return None

samples = []
for r in segs:
    seg_id = r['seg_id']; name = seg_id.replace('/','__')
    samples.append(dict(sid=int(r['subject_id']), code=r['strategy_code'], seg_id=seg_id,
        marlin=load(FE/'marlin_seg'/f'{name}.npy'),
        marlin_fw=load(FE/'marlin_seg_fixedwin'/f'{name}.npy'),
        marlin_shuf=load(FE/'marlin_seg_shuffled'/f'{name}.npy')))
print('n=', len(samples), ' marlin=', sum(s['marlin'] is not None for s in samples),
      ' fw=', sum(s['marlin_fw'] is not None for s in samples),
      ' shuf=', sum(s['marlin_shuf'] is not None for s in samples), flush=True)

def proto_folds(g):
    tr_s = {x for x,v in split_fixed.items() if v=='train'}; te_s = {x for x,v in split_fixed.items() if v=='test'}
    yield 'fixed', [(np.array([x in tr_s for x in g]), np.array([x in te_s for x in g]))]
    yield '5fold', [(np.array([x in {s for s,f in folds_5.items() if f!=k} for x in g]),
                     np.array([x in {s for s,f in folds_5.items() if f==k} for x in g])) for k in K5]

def run(tag, key, require):
    for task, lmap in [('T1', LABEL2), ('T2', LABEL3)]:
        sub = [s for s in samples if all(s[k] is not None for k in require)]
        X = np.stack([s[key] for s in sub]); y = np.array([lmap[s['code']] for s in sub])
        g = np.array([s['sid'] for s in sub]); ids = np.array([s['seg_id'] for s in sub])
        for proto, fdefs in proto_folds(g):
            oof = np.full(len(y), -1); facc, ff1 = [], []
            for tr, te in fdefs:
                if tr.sum()==0 or te.sum()==0: continue
                sc = StandardScaler().fit(X[tr])
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
                pred = clf.predict(sc.transform(X[te])); oof[te] = pred
                facc.append(accuracy_score(y[te], pred)); ff1.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{task}/{proto}] n={len(y)} acc={np.mean(facc):.3f}±{np.std(facc):.3f} F1={np.mean(ff1):.3f}±{np.std(ff1):.3f}', flush=True)
            np.savez_compressed(FE/f'stats_preds/v37_{tag}_{task}_{proto}.npz', y=y, pred=oof, sids=g, seg_ids=ids)

run('W1-human-win', 'marlin', ['marlin','marlin_fw'])
run('W2-fixed-win', 'marlin_fw', ['marlin','marlin_fw'])
run('S1-orig-order', 'marlin', ['marlin','marlin_shuf'])
run('S2-shuffled', 'marlin_shuf', ['marlin','marlin_shuf'])
print('V37_DONE', flush=True)
