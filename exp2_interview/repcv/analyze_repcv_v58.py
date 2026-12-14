#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v55: 10x5 repeated-CV verification analysis of the significant pairwise claims for GenLie / PECL
input:
  data_checklist/repcv_oof/GenLie_{task}_repcv_r{R}f{K}_seed42.npz (200 files)
  data_checklist/repcv_oof/PECL_T2_repcv_r{R}f{K}_seed42.npz (50 files)
  data_checklist/repcv_baselines/{cfg}_{task}.npz (v54 output, pred/prob (50,n))
method (same protocol as v45/v46):
  for each (r,k) split, compute macro F1 on the common test samples of A and B -> Delta = F1_A - F1_B;
  50 deltas aggregated to the repeat level (mean of 5 folds per repeat -> 10 values), Wilcoxon signed-rank test;
  also report mean +/- sd, median, and the fraction Delta>0 over the 50 fold deltas.
protocol note: significant claims = pairwise comparisons reported as significant by fixed/5fold in the paper; verification only looks at the corresponding task.
output: data_checklist/v58_repcv_recheck_all.csv + console conclusions
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent / 'data_checklist'
BASELINES = ['A2-visual4', 'B1-A3+acoustic', 'B2-A3+physio', 'B3-A3+acoustic+physio',
             'S0-maedfer_dfew', 'S1-hsem_emb']
# claims to verify (v50 pairwise analysis with sig_ci=True and belonging to the six main baselines; fixed/5fold map to the same task verification)
CLAIMS = [
    # (B method, task, list of A baselines)
    ('GenLie', 'T1', BASELINES),
    ('GenLie', 'T2', ['B1-A3+acoustic', 'B3-A3+acoustic+physio', 'S0-maedfer_dfew']),
    ('GenLie', 'CSvsZQ', BASELINES),
    ('PECL', 'T2', ['B1-A3+acoustic', 'B3-A3+acoustic+physio', 'S0-maedfer_dfew']),
    ('AFFAKT', 'T1', BASELINES),
    ('AFFAKT', 'T2', ['S1-hsem_emb']),
    ('AFFAKT', 'CSvsZQ', ['A2-visual4', 'B1-A3+acoustic', 'B2-A3+physio', 'B3-A3+acoustic+physio', 'S0-maedfer_dfew']),
    ('AFFAKT', 'ZQvsJQ', BASELINES),
]
MIN_COMMON = 10

def load_B_oof(method, task):
    """Return { (r,k): (names, y) } and prob; None when missing"""
    out = {}
    for r in range(10):
        for k in range(5):
            p = ROOT / 'repcv_oof' / f'{method}_{task}_repcv_r{r}f{k}_seed42.npz'
            if not p.exists():
                return None
            z = np.load(p, allow_pickle=True)
            out[(r, k)] = (z['names'].astype(str), z['y'].astype(int),
                           z['prob'].astype(float))
    return out

def load_A(cfg, task):
    p = ROOT / 'repcv_baselines' / f'{cfg}_{task}.npz'
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return dict(names=z['names'].astype(str), y=z['y'].astype(int),
                pred=z['pred'])

rows = []
for method, task, baselines in CLAIMS:
    B = load_B_oof(method, task)
    if B is None:
        print(f'!! missing {method}/{task} OOF', flush=True)
        continue
    for cfg in baselines:
        A = load_A(cfg, task)
        if A is None:
            print(f'!! missing baseline {cfg}/{task}', flush=True)
            continue
        aidx = {n: i for i, n in enumerate(A['names'])}
        deltas, f1as, f1bs, ncs = [], [], [], []
        for (r, k), (bn, by, bp) in B.items():
            bidx = {n: i for i, n in enumerate(bn)}
            common = [n for n in bn if n in aidx]
            # The A side must be the test samples of this split
            ai = [aidx[n] for n in common]
            bi = [bidx[n] for n in common]
            te_mask = A['pred'][r * 5 + k, ai] >= 0
            ai = [a for a, m in zip(ai, te_mask) if m]
            bi = [b for b, m in zip(bi, te_mask) if m]
            if len(ai) < MIN_COMMON:
                continue
            ya = A['y'][ai]
            yb = by[bi]
            assert (ya == yb).all(), f'label mismatch {cfg} vs {method} {task} r{r}f{k}'
            pa = A['pred'][r * 5 + k, ai]
            pb = bp[bi].argmax(1)
            fa = f1_score(ya, pa, average='macro')
            fb = f1_score(yb, pb, average='macro')
            deltas.append(fa - fb); f1as.append(fa); f1bs.append(fb); ncs.append(len(ai))
        deltas = np.array(deltas)
        rep_means = np.array([deltas[r * 5:(r + 1) * 5].mean() for r in range(10)
                              if len(deltas) >= (r + 1) * 5])
        stat, p = (wilcoxon(rep_means) if len(rep_means) >= 6
                   and not np.allclose(rep_means, 0) else (np.nan, np.nan))
        rows.append(dict(B=method, task=task, A=cfg,
                         n_splits=len(deltas), n_common_med=int(np.median(ncs)),
                         f1_A=np.mean(f1as), f1_B=np.mean(f1bs),
                         d_mean=deltas.mean(), d_sd=deltas.std(),
                         d_med=np.median(deltas),
                         frac_pos=(deltas > 0).mean(),
                         rep_means=';'.join(f'{x:.4f}' for x in rep_means),
                         wilcoxon_p=p,
                         verdict=('verification passed (A>B)' if (p == p and p < 0.05 and deltas.mean() > 0)
                                  else ('verification passed (A<B)' if (p == p and p < 0.05)
                                        else 'verification does not support a significant difference'))))
        print(f'{method}/{task} vs {cfg}: Δ={deltas.mean():+.4f}±{deltas.std():.4f} '
              f'med={np.median(deltas):+.4f} pos={(deltas > 0).mean():.2f} '
              f'wilcoxon_p={p:.4f} ({rows[-1]["verdict"]})', flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / 'v58_repcv_recheck_all.csv', index=False, encoding='utf-8-sig')
print('\nsaved data_checklist/v58_repcv_recheck_all.csv', flush=True)
print(df[['B', 'task', 'A', 'd_mean', 'd_sd', 'frac_pos', 'wilcoxon_p', 'verdict']]
      .to_string(index=False), flush=True)
