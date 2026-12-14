# -*- coding: utf-8 -*-
"""v29: class-separability metrics of the four visual representations in the original feature space (silhouette / Davies-Bouldin /
linear-probe macro-F1 over 10 resamples), a quantitative companion answering "t-SNE shows no clusters".
outputs /home/lijt/separability_v29.csv
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
from pathlib import Path
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import f1_score

WORK = Path(DECEPTION_WORK)
FEAT = WORK / 'features'

meta = {}
with open(FEAT / 'videomae_seg_meta.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        meta[r['seg_id'].replace('/', '__')] = r

def load_set(name):
    rows, keys = [], []
    for p in sorted((FEAT / name).glob('*')):
        key = p.name.rsplit('.', 1)[0]
        if key not in meta:
            continue
        if p.suffix == '.npy':
            v = np.load(p)
        else:
            v = np.load(p)['emb']
        if v.ndim == 2:
            v = v.mean(axis=0)
        rows.append(v.astype(np.float32)); keys.append(key)
    return keys, np.vstack(rows)

L3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
out = open('/home/lijt/separability_v29.csv', 'w', newline='', encoding='utf-8-sig')
w = csv.writer(out)
w.writerow(['method', 'label', 'n', 'silhouette', 'davies_bouldin', 'probe_cv_macroF1'])

for name, disp in [('marlin_seg', 'MARLIN'), ('maedfer_seg', 'MAE-DFER(ssl)'),
                   ('maedfer_dfew_seg', 'MAE-DFER(DFEW)'), ('hsemotion_seg', 'HSEmotion')]:
    keys, X = load_set(name)
    Xs = StandardScaler().fit_transform(X)
    for label in ['strategy', 'emotion']:
        if label == 'strategy':
            y = np.array([L3[meta[k]['strategy_code']] for k in keys])
            mask = np.ones(len(y), bool)
        else:
            keep = {'neutral': 0, 'happy': 1, 'disgust': 2}
            mask = np.array([meta[k]['emotion'] in keep for k in keys])
            y = np.array([keep.get(meta[k]['emotion'], -1) for k in keys])
        X2, y2 = Xs[mask], y[mask]
        sil = silhouette_score(X2, y2)
        db = davies_bouldin_score(X2, y2)
        cv = StratifiedKFold(5, shuffle=True, random_state=42)
        pr = cross_val_predict(LogisticRegression(C=1, max_iter=2000), X2, y2, cv=cv)
        f1 = f1_score(y2, pr, average='macro')
        w.writerow([disp, label, len(y2), f'{sil:.4f}', f'{db:.3f}', f'{f1:.3f}'])
        print(f'{disp:16s} {label:9s} n={len(y2)} sil={sil:+.4f} DB={db:.3f} probeCV-F1={f1:.3f}')
out.close()
print('saved /home/lijt/separability_v29.csv')
