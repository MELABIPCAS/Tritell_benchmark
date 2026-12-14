#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v43: dual-window acoustic-branch fusion (full-segment context + statement-only articulation)
motivation: v42c found a signal-localization dissociation -- CSvsZQ relies on timing (whole segment strong), ZQvsJQ on articulation (statement-only strong).
Part A (voice trial-level LogReg): single-window vs dual-window vs +content-timing 3d (onset/speech_dur/duration)
Part B (all segment-level, replicating the v34/v40 protocol): B1 (5-visual+opensmile) +/- trial-level dual-window acoustic broadcast
tasks: T1 / T2 / CSvsZQ / ZQvsJQ x fixed/5fold
output: features/stats_preds/v43_*.npz; ends with V43_DONE
usage: echo melab123 | sudo -S venv/bin/python stats_v43.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
OUTP = FE / 'stats_preds'
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
PAIRS = {'CSvsZQ': ('CS', 'ZQ'), 'ZQvsJQ': ('ZQ', 'JQ')}
CONTAM = {(58, 'ZQ'), (61, 'JQ'), (75, 'ZQ')}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

def proto_folds(g):
    tr_s = {s2 for s2, v in split_fixed.items() if v == 'train'}
    te_s = {s2 for s2, v in split_fixed.items() if v == 'test'}
    yield 'fixed', [(np.array([x in tr_s for x in g]), np.array([x in te_s for x in g]))]
    yield '5fold', [(np.array([x in {s2 for s2, f in folds_5.items() if f != k} for x in g]),
                     np.array([x in {s2 for s2, f in folds_5.items() if f == k} for x in g])) for k in K5]

def run(tag, entries, tasks=('T1', 'T2', 'CSvsZQ', 'ZQvsJQ')):
    for task in tasks:
        if task in PAIRS:
            ca, cb = PAIRS[task]
            ents = [e for e in entries if e[1] in (ca, cb)]
            y = np.array([0 if e[1] == ca else 1 for e in ents])
        else:
            ents = entries
            lmap = LABEL2 if task == 'T1' else LABEL3
            y = np.array([lmap[e[1]] for e in ents])
        if not ents:
            continue
        g = np.array([e[2] for e in ents]); ids = np.array([e[3] for e in ents])
        nb = len(ents[0][0])
        for proto, fdefs in proto_folds(g):
            oof = np.full(len(y), -1); facc, ff1 = [], []
            for tr, te in fdefs:
                if tr.sum() == 0 or te.sum() == 0:
                    continue
                tri, tei = np.where(tr)[0], np.where(te)[0]
                btr = [np.stack([ents[i][0][b] for i in tri]) for b in range(nb)]
                bte = [np.stack([ents[i][0][b] for i in tei]) for b in range(nb)]
                Xtr = np.concatenate([StandardScaler().fit(btr[b]).transform(btr[b]) for b in range(nb)], 1)
                Xte = np.concatenate([StandardScaler().fit(btr[b]).transform(bte[b]) for b in range(nb)], 1)
                clf = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, y[tr])
                pred = clf.predict(Xte)
                oof[te] = pred
                facc.append(accuracy_score(y[te], pred)); ff1.append(f1_score(y[te], pred, average='macro'))
            print(f'[{tag}/{task}/{proto}] n={len(y)} acc={np.mean(facc):.3f}±{np.std(facc):.3f} '
                  f'F1={np.mean(ff1):.3f}±{np.std(ff1):.3f}', flush=True)
            np.savez_compressed(OUTP / f'v43_{tag}_{task}_{proto}.npz', y=y, pred=oof, sids=g, seg_ids=ids)

def load_npy(p):
    try:
        a = np.nan_to_num(np.load(p), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return a.mean(axis=0) if a.ndim > 1 else a
    except Exception:
        return None

# ============ Shared feature loading (trial-level, voice + all) ============
content3 = {}
with open(FE / 'transcripts_v39.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        try:
            v = [float(r['onset_latency']), float(r['speech_dur']), float(r['duration'])]
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(v)) or v[1] > 10:
            continue
        content3[(int(r['sid']), r['code'], r['mod'])] = np.array(v, dtype=np.float32)

def load_os_stmt(mod):
    df = pd.read_csv(FE / 'opensmile_stmt.csv', encoding='utf-8-sig')
    cols = [c for c in df.columns if c not in ('trial', 'sid', 'code', 'mod', 'dur')]
    out = {}
    for _, r in df[df['mod'] == mod].iterrows():
        v = pd.to_numeric(r[cols], errors='coerce').values.astype(np.float32)
        out[(int(r['sid']), r['code'])] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return out

wavlm_full_v, wavlm_stmt_v, wavlm_stmt_a = {}, {}, {}
for npy in (FE / 'wavlm/standalone/17-78').rglob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', npy.stem)
    if m:
        wavlm_full_v[(int(m.group(1)), m.group(2))] = load_npy(npy)
for npy in (FE / 'wavlm/statement_windows/voice').glob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice-stmt$', npy.stem)
    if m:
        wavlm_stmt_v[(int(m.group(1)), m.group(2))] = load_npy(npy)
for npy in (FE / 'wavlm/statement_windows/all').glob('*.npy'):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-all-stmt$', npy.stem)
    if m:
        wavlm_stmt_a[(int(m.group(1)), m.group(2))] = load_npy(npy)
os_stmt_v = load_os_stmt('voice')
os_stmt_a = load_os_stmt('all')

def load_os_full_trial():
    df = pd.read_csv(FE / 'opensmile_trial.csv', encoding='utf-8-sig')
    cols = [c for c in df.columns if c not in ('trial', 'subject_id', 'strategy_code')]
    out = {}
    for _, r in df.iterrows():
        m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice$', str(r['trial']))
        if m:
            v = pd.to_numeric(r[cols], errors='coerce').values.astype(np.float32)
            out[(int(m.group(1)), m.group(2))] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
    return out
os_full_v = load_os_full_trial()
print('loaded: wavlm_full_v', len(wavlm_full_v), 'wavlm_stmt_v', len(wavlm_stmt_v),
      'wavlm_stmt_a', len(wavlm_stmt_a), 'os_full_v', len(os_full_v),
      'os_stmt_v', len(os_stmt_v), 'os_stmt_a', len(os_stmt_a), flush=True)

# ============ Part A: voice trial-level dual-window ============
print('\n===== Part A voice trial-level dual-window =====', flush=True)
keys = sorted(set(wavlm_stmt_v) & set(wavlm_full_v) & set(os_stmt_v) & set(os_full_v)
              & {k2 for k2 in content3 if k2[2] == 'voice'} - CONTAM)
keys = [k for k in keys if (k[0], k[1], 'voice') in content3]
print('PartA n =', len(keys), flush=True)

def pa_entries(fn):
    out = []
    for k in keys:
        vecs = fn(k)
        if any(v is None for v in vecs):
            continue
        out.append((vecs, k[1], k[0], f'{k[0]}-{k[1]}-voice'))
    return out

c3v = lambda k: content3.get((k[0], k[1], 'voice'))
run('A-dual-wavlm', pa_entries(lambda k: [wavlm_full_v.get(k), wavlm_stmt_v.get(k)]))
run('A-dual-os', pa_entries(lambda k: [os_full_v.get(k), os_stmt_v.get(k)]))
run('A-dual-all4', pa_entries(lambda k: [wavlm_full_v.get(k), wavlm_stmt_v.get(k),
                                         os_full_v.get(k), os_stmt_v.get(k)]))
run('A-stmt+content3', pa_entries(lambda k: [wavlm_stmt_v.get(k), c3v(k)]))
run('A-dual+content3', pa_entries(lambda k: [wavlm_full_v.get(k), wavlm_stmt_v.get(k), c3v(k)]))
run('A-all4+content3', pa_entries(lambda k: [wavlm_full_v.get(k), wavlm_stmt_v.get(k),
                                             os_full_v.get(k), os_stmt_v.get(k), c3v(k)]))

# ============ Part B: all segment-level B1 +/- dual-window broadcast ============
print('\n===== Part B all segment-level B1 +/- dual-window broadcast =====', flush=True)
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
blocks['marlin'] = [npy_loader(FE / 'marlin_seg')(s) for s in samples]
blocks['maedfer'] = [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples]
blocks['hsem_emb'] = [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples]
blocks['maedfer_dfew'] = [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples]
blocks['AU'] = [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples]
df_os = pd.read_csv(FE / 'opensmile_seg.csv')
seg2row = {str(r['seg_id']): r for _, r in df_os.iterrows()}
os_cols = [c for c in df_os.columns if c not in ('seg_id', 'subject_id', 'strategy_code', 'modality')]
blocks['opensmile'] = [
    None if seg2row.get(s['seg_id']) is None else
    np.nan_to_num(pd.to_numeric(seg2row[s['seg_id']][os_cols], errors='coerce').values.astype(np.float32))
    for s in samples]
# trial-level broadcast block (all condition only)
def broadcast(trial_map):
    return [trial_map.get((s['sid'], s['code'])) if s['mod'] == 'all' else None for s in samples]
blocks['wavlm_stmt'] = broadcast(wavlm_stmt_a)
blocks['os_stmt'] = broadcast(os_stmt_a)
blocks['content3'] = [content3.get((s['sid'], s['code'], 'all')) if s['mod'] == 'all' else None
                      for s in samples]

B1 = ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile']

def build_entries(bnames):
    entries = []
    for i, s in enumerate(samples):
        if s['mod'] != 'all':
            continue
        vecs = [blocks[b][i] for b in bnames]
        if any(v is None for v in vecs):
            continue
        entries.append((vecs, s['code'], s['sid'], s['seg_id']))
    return entries

n_all = len(build_entries(B1))
print('PartB B1 (all condition) n =', n_all, flush=True)
run('B-B1all', build_entries(B1))
run('B-B1+stmt2', build_entries(B1 + ['wavlm_stmt', 'os_stmt']))
run('B-B1+stmt2+content3', build_entries(B1 + ['wavlm_stmt', 'os_stmt', 'content3']))

print('\nV43_DONE', flush=True)
