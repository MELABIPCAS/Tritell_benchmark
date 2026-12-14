#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v51c: merge FERV39k shard features -> AFFAKT source-domain HDF5
HDF5 structure (AFFAKT README convention): features (N,512), labels (N,), probs (N,1,7)
label mapping (alphabetical): Angry0 Disgust1 Fear2 Happy3 Neutral4 Sad5 Surprise6
ends with HDF5_DONE
"""
import numpy as np
import h5py
from pathlib import Path
from collections import Counter

D = Path('/home/lijt/ferv39k_feats_official')
parts = sorted(D.glob('part_w*.npz'))
print('parts:', [p.name for p in parts], flush=True)
keys, labels, embs, probs = [], [], [], []
seen = set()
for p in parts:
    d = np.load(p, allow_pickle=True)
    for k, l, e, pr in zip(d['keys'], d['labels'], d['emb'], d['prob']):
        if k in seen:
            continue
        seen.add(k)
        keys.append(k); labels.append(int(l)); embs.append(e); probs.append(pr)
emb = np.stack(embs).astype(np.float32)
prb = np.stack(probs).astype(np.float32).reshape(-1, 1, 7)
lab = np.array(labels, dtype=np.int64)
print('N =', len(lab), 'emb', emb.shape, 'prob', prb.shape, flush=True)
print('class dist:', dict(sorted(Counter(lab.tolist()).items())), flush=True)
with h5py.File(D / 'ferv39k_source.h5', 'w') as f:
    f.create_dataset('features', data=emb)
    f.create_dataset('labels', data=lab)
    f.create_dataset('probs', data=prb)
    f.create_dataset('keys', data=np.array(keys, dtype=h5py.string_dtype('utf-8')))
print('HDF5_DONE', flush=True)
