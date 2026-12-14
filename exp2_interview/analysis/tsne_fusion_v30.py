# -*- coding: utf-8 -*-
"""v30: t-SNE + silhouette scores for acoustic / physio / AU / fusion features (A2/B1/B3); protocol same as v25/v29.
outputs /home/lijt/tsne_coords_v30.csv and /home/lijt/separability_v30.csv
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'

segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')))
samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    name = f"{trial}__{r['seg_id'].split('/')[-1]}"
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'seg_id': r['seg_id'], 'name': name})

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

def csv_block(path, drop_cols):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop_cols]
    X = []
    for s in samples:
        r = seg2row.get(s['seg_id'])
        if r is None:
            X.append(None)
        else:
            v = pd.to_numeric(r[cols], errors='coerce').values.astype(np.float32)
            X.append(np.nan_to_num(v))
    return X

blocks = {
    'marlin': [npy_loader(FE / 'marlin_seg')(s) for s in samples],
    'maedfer': [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples],
    'maedfer_dfew': [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples],
    'hsem_emb': [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples],
    'AU': [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples],
    'opensmile': csv_block(FE / 'opensmile_seg.csv', ['seg_id', 'subject_id', 'strategy_code', 'modality']),
    'physio': csv_block(FE / 'physio_seg_features.csv',
                        ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end']),
}

CONFIGS = {
    'AU': ['AU'],
    'openSMILE (acoustic)': ['opensmile'],
    'physio': ['physio'],
    'A2-visual4': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew'],
    'B1-A3+acoustic': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile'],
    'B3-A3+acoustic+physio': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile', 'physio'],
}

L3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
KEEP_EMO = {'neutral': 0, 'happy': 1, 'disgust': 2}

f1 = open('/home/lijt/tsne_coords_v30.csv', 'w', newline='', encoding='utf-8-sig')
w1 = csv.writer(f1)
w1.writerow(['method', 'seg_id', 'subject_id', 'strategy', 'emotion', 'x', 'y'])
f2 = open('/home/lijt/separability_v30.csv', 'w', newline='', encoding='utf-8-sig')
w2 = csv.writer(f2)
w2.writerow(['config', 'label', 'n', 'dim', 'silhouette', 'davies_bouldin'])

for disp, keys_needed in CONFIGS.items():
    valid = [i for i in range(len(samples))
             if all(blocks[k][i] is not None for k in keys_needed)]
    parts = []
    for k in keys_needed:
        B = np.vstack([blocks[k][i] for i in valid])
        parts.append(StandardScaler().fit_transform(B))  # visualization protocol: z-score over all samples
    X = np.concatenate(parts, axis=1)
    perp = min(30, len(X) - 1)
    Z = TSNE(n_components=2, perplexity=perp, init='pca', random_state=42,
             learning_rate='auto').fit_transform(X)
    for row, i in zip(Z, valid):
        s = samples[i]
        w1.writerow([disp, s['seg_id'], s['sid'], s['code'], s['emotion'],
                     f'{row[0]:.4f}', f'{row[1]:.4f}'])
    for label in ['strategy', 'emotion']:
        if label == 'strategy':
            y = np.array([L3[samples[i]['code']] for i in valid])
            m = np.ones(len(y), bool)
        else:
            y = np.array([KEEP_EMO.get(samples[i]['emotion'], -1) for i in valid])
            m = y >= 0
        X2, y2 = X[m], y[m]
        sil = silhouette_score(X2, y2)
        db = davies_bouldin_score(X2, y2)
        w2.writerow([disp, label, int(m.sum()), X.shape[1], f'{sil:.4f}', f'{db:.3f}'])
        print(f'{disp:18s} {label:9s} n={m.sum()} dim={X.shape[1]} sil={sil:+.4f} DB={db:.2f}',
              flush=True)
f1.close(); f2.close()
print('saved tsne_coords_v30.csv & separability_v30.csv')
