# -*- coding: utf-8 -*-
"""v31: synergy/dissociation analysis of emotion recognition x deception detection (module A coupling diagnostics + module B transfer/subspace)
configs: S0=maedfer_dfew / S1=hsem_emb / B1=A3+acoustic (same protocol as v25/v26, LogReg C=1, block-level z-score)
prints output + /home/lijt/v31_results.csv; ends with V31_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
L3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
L2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
EMO = {'neutral': 0, 'happy': 1, 'disgust': 2}
EMO_NAME = {0: 'neutral', 1: 'happy', 2: 'disgust'}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}

segs_meta = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))
samples = []
for r in segs_meta:
    name = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}"
    samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                    'emotion': r['emotion'], 'name': name})
N = len(samples)
y2 = np.array([L2[s['code']] for s in samples])
y3 = np.array([L3[s['code']] for s in samples])
ye = np.array([EMO.get(s['emotion'], -1) for s in samples])
sids = np.array([s['sid'] for s in samples])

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

def csv_block(path, drop):
    df = pd.read_csv(path)
    seg2row = {str(r['seg_id']): r for _, r in df.iterrows()}
    cols = [c for c in df.columns if c not in drop]
    out = []
    for r in segs_meta:
        row = seg2row.get(r['seg_id'])
        out.append(None if row is None else
                    np.nan_to_num(pd.to_numeric(row[cols], errors='coerce').values.astype(np.float32)))
    return out

B = {
    'marlin': [npy_loader(FE / 'marlin_seg')(s) for s in samples],
    'maedfer': [npy_loader(FE / 'maedfer_seg', key='emb')(s) for s in samples],
    'maedfer_dfew': [npy_loader(FE / 'maedfer_dfew_seg', key='emb', pool='mean')(s) for s in samples],
    'hsem_emb': [npy_loader(FE / 'hsemotion_seg', key='emb', pool='mean')(s) for s in samples],
    'AU': [npy_loader(FE / 'face_v15_seg_frames', key='aus', pool='meanmax')(s) for s in samples],
    'opensmile': csv_block(FE / 'opensmile_seg.csv', ['seg_id', 'subject_id', 'strategy_code', 'modality']),
}
CONFIGS = {'S0-maedfer_dfew': ['maedfer_dfew'], 'S1-hsem_emb': ['hsem_emb'],
           'B1-A3+acoustic': ['marlin', 'maedfer', 'hsem_emb', 'maedfer_dfew', 'AU', 'opensmile']}

def build(keys, idx, scaler_fit_idx):
    parts = []
    for k in keys:
        M = np.vstack([B[k][i] for i in idx])
        sc = StandardScaler().fit(np.vstack([B[k][i] for i in scaler_fit_idx]))
        parts.append(sc.transform(M))
    return np.concatenate(parts, axis=1)

rows = []
def log(cfg, analysis, task, proto, metric, value, note=''):
    rows.append([cfg, analysis, task, proto, metric, f'{value:.4f}', note])
    print(f'[{cfg}|{analysis}|{task}|{proto}] {metric}={value:.4f} {note}', flush=True)

# ===== A0: emotion x strategy joint distribution (full sample, emotion-annotated subset) =====
m = ye >= 0
ct = pd.crosstab(pd.Series(y3[m], name='strategy'), pd.Series(ye[m], name='emotion'))
print('=== A0 emotion x strategy joint distribution ===')
print(ct, flush=True)
n = ct.values.sum()
chi2 = ((ct.values - np.outer(ct.sum(1), ct.sum(0)) / n) ** 2 /
        (np.outer(ct.sum(1), ct.sum(0)) / n)).sum()
cramv = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
print(f'chi2={chi2:.2f} CramérV={cramv:.3f}', flush=True)
rows.append(['-', 'A0-joint-distribution', 'T2', '-', 'CramerV', f'{cramv:.4f}', f'chi2={chi2:.2f},n={n}'])

fold_splits = []
te = np.array([i for i in range(N) if split_fixed.get(samples[i]['sid']) == 'test'])
tr = np.array([i for i in range(N) if split_fixed.get(samples[i]['sid']) == 'train'])
fold_splits.append(('fixed', [(tr, te)]))
cv = []
for k in sorted(set(folds_5.values())):
    te5 = np.array([i for i in range(N) if folds_5.get(samples[i]['sid']) == k])
    tr5 = np.array([i for i in range(N) if folds_5.get(samples[i]['sid']) not in (k, None)])
    cv.append((tr5, te5))
fold_splits.append(('5fold', cv))

for cfg, keys in CONFIGS.items():
    for task, y in [('T1', y2), ('T2', y3)]:
        for proto, splits in fold_splits:
            # collect all OOF/test predictions (including emotion-probe / erased / emotion-only variants)
            P_orig, P_erase, P_emoonly, P_logit = [], [], [], []
            Y_true, E_true, I_idx = [], [], []
            W_emo_all, W_dec_all = [], []
            for tr_i, te_i in splits:
                ok_tr = [i for i in tr_i if all(B[k][i] is not None for k in keys)]
                ok_te = [i for i in te_i if all(B[k][i] is not None for k in keys)]
                Xtr, Xte = build(keys, ok_tr, ok_tr), build(keys, ok_te, ok_tr)
                clf = LogisticRegression(C=1, max_iter=2000).fit(Xtr, y[ok_tr])
                P_orig.extend(clf.predict(Xte))
                # emotion probe (for those annotated within the training set)
                em_tr = [j for j, i in enumerate(ok_tr) if ye[i] >= 0]
                clf_e = LogisticRegression(C=1, max_iter=2000).fit(Xtr[em_tr], ye[[ok_tr[j] for j in em_tr]])
                # linear erasure: null-space projection of the emotion weight row space
                W = clf_e.coef_                      # (2 or 3, d)
                u, s, vt = np.linalg.svd(W, full_matrices=True)
                rank = int((s > 1e-6 * s[0]).sum())
                Q = vt[rank:].T                       # d × (d-rank)
                Xtr_e, Xte_e = Xtr @ Q, Xte @ Q
                clf2 = LogisticRegression(C=1, max_iter=2000).fit(Xtr_e, y[ok_tr])
                P_erase.extend(clf2.predict(Xte_e))
                # emotion logits as the only features -> deception
                Ltr, Lte = clf_e.decision_function(Xtr), clf_e.decision_function(Xte)
                clf3 = LogisticRegression(C=1, max_iter=2000).fit(Ltr, y[ok_tr])
                P_logit.extend(clf3.predict(Lte))
                # emotion one-hot only -> deception
                em_tr_lab = ye[ok_tr]
                oh_tr = np.zeros((len(ok_tr), 3)); oh_te = np.zeros((len(ok_te), 3))
                for j, i in enumerate(ok_tr):
                    if ye[i] >= 0: oh_tr[j, ye[i]] = 1
                for j, i in enumerate(ok_te):
                    if ye[i] >= 0: oh_te[j, ye[i]] = 1
                clf4 = LogisticRegression(C=1, max_iter=2000).fit(oh_tr[em_tr_lab >= 0], y[ok_tr][em_tr_lab >= 0])
                P_emoonly.extend(clf4.predict(oh_te))
                # subspace overlap (principal-direction cosine of W_emo x W_dec)
                Wd = clf.coef_ if clf.coef_.shape[0] > 1 else np.vstack([-clf.coef_, clf.coef_])
                M = W @ Wd.T
                sv = np.linalg.svd(M, compute_uv=False)
                W_emo_all.append(sv[0] / (np.linalg.norm(W, 'fro') * np.linalg.norm(Wd, 'fro') + 1e-9))
                Y_true.extend(y[ok_te]); E_true.extend(ye[ok_te]); I_idx.extend(ok_te)
            Y_true, E_true = np.array(Y_true), np.array(E_true)
            P_orig, P_erase, P_emoonly, P_logit = map(np.array, (P_orig, P_erase, P_emoonly, P_logit))
            f1o = f1_score(Y_true, P_orig, average='macro')
            f1e = f1_score(Y_true, P_erase, average='macro')
            log(cfg, 'A4-original', task, proto, 'macroF1', f1o, f'n={len(Y_true)}')
            log(cfg, 'A4-after-emotion-erasure', task, proto, 'macroF1', f1e, f'emotion-mediated proportion={(f1o - f1e) / max(f1o - (1/len(np.unique(Y_true))), 1e-9):.1%}')
            log(cfg, 'A2-emotion-onehot-only', task, proto, 'macroF1', f1_score(Y_true, P_emoonly, average='macro'))
            log(cfg, 'B2-emotion-logits->deception', task, proto, 'macroF1', f1_score(Y_true, P_logit, average='macro'))
            log(cfg, 'B1-subspace-overlap', task, proto, 'top1 principal-direction cosine', float(np.mean(W_emo_all)), 'mean (per fold)')
            # A1: emotion-stratified performance
            for e in [0, 1, 2]:
                mm = E_true == e
                if mm.sum() >= 10:
                    log(cfg, f'A1-stratified[{EMO_NAME[e]}]', task, proto, 'macroF1',
                        f1_score(Y_true[mm], P_orig[mm], average='macro'), f'n={mm.sum()}')
                    log(cfg, f'A1-stratified[{EMO_NAME[e]}]', task, proto, 'recall per class',
                        recall_score(Y_true[mm], P_orig[mm], average='macro'), '')

with open('/home/lijt/v31_results.csv', 'w', newline='', encoding='utf-8-sig') as f:
    csv.writer(f).writerows([['cfg', 'analysis', 'task', 'proto', 'metric', 'value', 'note']] + rows)
print('V31_DONE')
