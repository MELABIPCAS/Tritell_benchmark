# -*- coding: utf-8 -*-
"""v27: t-SNE over the four visual features; export coordinate CSVs for paper plotting.
methods: MARLIN(768) / MAE-DFER self-supervised(512) / MAE-DFER-DFEW supervised(512) / HSEmotion(1280, emb_mean)
labels: strategy(CS/ZQ/JQ), emotion, valence from videomae_seg_meta.csv
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
from pathlib import Path
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

WORK = Path(DECEPTION_WORK)
FEAT = WORK / 'features'

# metadata: key = seg_id with '/' replaced by '__'
meta = {}
with open(FEAT / 'videomae_seg_meta.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        meta[r['seg_id'].replace('/', '__')] = r

def load_set(name):
    d = FEAT / name
    rows, keys = [], []
    for p in sorted(d.glob('*')):
        key = p.name.rsplit('.', 1)[0]
        try:
            if p.suffix == '.npy':
                v = np.load(p)
            else:
                z = np.load(p)
                v = z['emb']
            if v.ndim == 2:
                v = v.mean(axis=0)
            rows.append(v.astype(np.float32)); keys.append(key)
        except Exception as e:
            print('skip', p.name, e)
    return keys, np.vstack(rows)

out = open('/home/lijt/tsne_coords.csv', 'w', newline='', encoding='utf-8-sig')
w = csv.writer(out)
w.writerow(['method', 'seg_id', 'subject_id', 'strategy', 'modality', 'emotion', 'valence', 'x', 'y'])

for name, disp in [('marlin_seg', 'MARLIN'), ('maedfer_seg', 'MAE-DFER(ssl)'),
                   ('maedfer_dfew_seg', 'MAE-DFER(DFEW)'), ('hsemotion_seg', 'HSEmotion')]:
    keys, X = load_set(name)
    Xs = StandardScaler().fit_transform(X)
    perp = min(30, len(Xs) - 1)
    ts = TSNE(n_components=2, perplexity=perp, init='pca', random_state=42, learning_rate='auto')
    Z = ts.fit_transform(Xs)
    n_lab = 0
    for k, (x, y) in zip(keys, Z):
        m = meta.get(k)
        if m:
            n_lab += 1
            sid, code, mod = m['subject_id'], m['strategy_code'], m['modality']
            emo, val = m['emotion'], m['valence']
        else:
            parts = k.split('__')[0].split('-')
            sid, code, mod = parts[0], parts[1] if len(parts) > 1 else '', parts[2] if len(parts) > 2 else ''
            emo, val = '', ''
        w.writerow([disp, k, sid, code, mod, emo, val, f'{x:.4f}', f'{y:.4f}'])
    print(f'{disp}: n={len(keys)} with emotion labels={n_lab}')
out.close()
print('saved', FEAT / 'tsne_coords.csv')
