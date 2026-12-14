#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v40: whether ASR content-level acoustic statistics (speaking duration / response latency / segment duration) support automatic recognition
feature source: features/transcripts_v39.csv (v39, whisper large-v3 transcription + alignment statistics)
3 effective dimensions: speech_dur (speaking duration s), onset_latency (response latency s), duration (segment duration s)
  -- speech_rate ~ 7/speech_dur is perfectly collinear with speaking duration (the statement is always 7 characters); n_pauses is all 0; both dropped.
E1: content metrics alone (trial-level LogReg probe), three subsets all / voice / both, T1/T2 x fixed/5fold
E2: voice trial-level WavLM vs WavLM+content metrics (testing the increment of content statistics beyond acoustic embeddings)
E3: all-condition segment-level, B1 fusion (5-way visual+opensmile) vs B1+content metrics (trial values broadcast to segments)
   -- replicates the per-block StandardScaler + LogReg protocol of v34 run_config, comparable to the main table
output: features/stats_preds/v40_*.npz (y, pred, sids, seg_ids)
ends with V40_DONE
usage: venv/bin/python stats_v40.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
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
CONTENT_KEYS = ['speech_dur', 'onset_latency', 'duration']

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# ---- Trial-level content metrics ----
# Exclude 3 voice trials contaminated by experimenter instructions (58-ZQ / 61-JQ / 75-ZQ, speech_dur 38-100s,
# transcriptions containing long stretches of experimenter instruction, not subject statement behavior); threshold speech_dur<=10s keeps genuine behavior such as countdowns/false starts
trial_feat = {}   # (sid, code, mod) -> 3-dim vector
n_contam = 0
with open(FE / 'transcripts_v39.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        v = []
        ok = True
        for k in CONTENT_KEYS:
            try:
                x = float(r[k])
                if not np.isfinite(x):
                    ok = False
                    break
            except (TypeError, ValueError):
                ok = False
                break
            v.append(x)
        if ok and v[0] > 10.0:
            n_contam += 1
            ok = False
        if ok:
            trial_feat[(int(r['sid']), r['code'], r['mod'])] = np.array(v, dtype=np.float32)
print('trial content feats:', len(trial_feat), f'(excluded contaminated trials {n_contam})',
      {m: sum(1 for k in trial_feat if k[2] == m) for m in ('all', 'voice')}, flush=True)

def proto_folds(g):
    tr_s = {s2 for s2, v in split_fixed.items() if v == 'train'}
    te_s = {s2 for s2, v in split_fixed.items() if v == 'test'}
    yield 'fixed', [(np.array([x in tr_s for x in g]), np.array([x in te_s for x in g]))]
    yield '5fold', [(np.array([x in {s2 for s2, f in folds_5.items() if f != k} for x in g]),
                     np.array([x in {s2 for s2, f in folds_5.items() if f == k} for x in g])) for k in K5]

def run_blocks(tag, entries, tasks=('T1', 'T2'), save=True):
    """entries: list of (blocks(list of np.array), code, sid, id_str); per-block scaler + LogReg (same as v34)"""
    for task in tasks:
        lmap = LABEL2 if task == 'T1' else LABEL3
        y = np.array([lmap[c] for _, c, _, _ in entries])
        g = np.array([s for _, _, s, _ in entries])
        ids = np.array([i for _, _, _, i in entries])
        nb = len(entries[0][0])
        for proto, fdefs in proto_folds(g):
            oof = np.full(len(y), -1)
            facc, ff1 = [], []
            for tr, te in fdefs:
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                Xtr = np.concatenate(
                    [StandardScaler().fit(np.stack([entries[i][0][b] for i in np.where(tr)[0]])).transform(
                        np.stack([entries[i][0][b] for i in np.where(tr)[0]])) for b in range(nb)], 1)
                Xte = np.concatenate(
                    [StandardScaler().fit(np.stack([entries[i][0][b] for i in np.where(tr)[0]])).transform(
                        np.stack([entries[i][0][b] for i in np.where(te)[0]])) for b in range(nb)], 1)
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr])
                pred = clf.predict(Xte)
                oof[te] = pred
                facc.append(accuracy_score(y[te], pred)); ff1.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{task}/{proto}] n={len(y)} acc={np.mean(facc):.3f}±{np.std(facc):.3f} '
                  f'F1={np.mean(ff1):.3f}±{np.std(ff1):.3f}', flush=True)
            if save:
                np.savez_compressed(OUTP / f'v40_{tag}_{task}_{proto}.npz', y=y, pred=oof, sids=g, seg_ids=ids)

# ================= E1: content metrics alone (trial-level) =================
print('\n===== E1 content metrics alone (trial-level) =====', flush=True)
for mod_tag, mods in [('all', ('all',)), ('voice', ('voice',)), ('both', ('all', 'voice'))]:
    entries = []
    for (sid, code, mod), v in sorted(trial_feat.items()):
        if mod in mods and sid in split_fixed:
            entries.append(([v], code, sid, f'{sid}-{code}-{mod}'))
    run_blocks(f'E1-content-{mod_tag}', entries)

# ================= E2: voice trial-level WavLM vs WavLM+content =================
print('\n===== E2 voice WavLM vs WavLM+content =====', flush=True)
def load_wavlm(p):
    try:
        a = np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return a.mean(axis=0) if a.ndim > 1 else a
    except Exception:
        return None

wavlm_voice = {}
for npy in (FE / 'wavlm/standalone/17-78').rglob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', npy.stem)
    if m:
        wavlm_voice[(int(m.group(1)), m.group(2))] = load_wavlm(npy)
print('wavlm voice trials:', len(wavlm_voice), flush=True)

e2_base, e2_fuse = [], []
for (sid, code), w in sorted(wavlm_voice.items()):
    c = trial_feat.get((sid, code, 'voice'))
    if w is None or c is None or sid not in split_fixed:
        continue
    idstr = f'{sid}-{code}-voice'
    e2_base.append(([w], code, sid, idstr))
    e2_fuse.append(([w, c], code, sid, idstr))
print('E2 n =', len(e2_base), flush=True)
run_blocks('E2-wavlm', e2_base)
run_blocks('E2-wavlm+content', e2_fuse)

# ================= E3: all segment-level B1 vs B1+content (broadcast) =================
print('\n===== E3 segment-level B1 vs B1+content (all condition, replicating v34 protocol) =====', flush=True)
segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
samples = [{'sid': int(r['subject_id']), 'code': r['strategy_code'], 'mod': r['modality'],
            'seg_id': r['seg_id'],
            'name': f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}"}
           for r in segs_meta]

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

blocks = {}
blocks['maedfer_dfew'] = [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples]
blocks['hsem_emb'] = [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples]
blocks['marlin'] = [npy_loader(FE / 'marlin_seg')(s) for s in samples]
blocks['maedfer'] = [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples]
blocks['AU'] = [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples]

import pandas as pd
df_os = pd.read_csv(FE / 'opensmile_seg.csv')
seg2row = {str(r['seg_id']): r for _, r in df_os.iterrows()}
os_cols = [c for c in df_os.columns if c not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
blocks['opensmile'] = [
    None if seg2row.get(s['seg_id']) is None else
    np.nan_to_num(pd.to_numeric(seg2row[s['seg_id']][os_cols], errors='coerce').values.astype(np.float32))
    for s in samples]
# content block: trial value broadcast to all segments of that trial (transcription stats only exist for the all condition)
blocks['content'] = [trial_feat.get((s['sid'], s['code'], s['mod'])) if s['mod'] == 'all' else None
                     for s in samples]

B1 = ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile']
n_content = sum(b is not None for b in blocks['content'])
print('E3 content-broadcast segs:', n_content, '/', len(samples), flush=True)

def build_entries(bnames, require_content):
    entries = []
    for i, s in enumerate(samples):
        if require_content and s['mod'] != 'all':
            continue
        vecs = [blocks[b][i] for b in bnames]
        if any(v is None for v in vecs):
            continue
        entries.append((vecs, s['code'], s['sid'], s['seg_id']))
    return entries

e3_base = build_entries(B1, require_content=True)          # B1 on the content-available subset (fair control)
e3_fuse = build_entries(B1 + ['content'], require_content=True)
print('E3 n =', len(e3_base), flush=True)
run_blocks('E3-B1subset', e3_base)
run_blocks('E3-B1+content', e3_fuse)

print('\nV40_DONE', flush=True)
