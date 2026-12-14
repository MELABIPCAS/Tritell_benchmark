#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v59: group comparison of expression/AU activation counts and intensities between deceptive and HTT conditions
question: are expressions/micro-expressions (proxied by AU activations and expression switches) more frequent when lying?
data: face_v15_seg_frames/*.npz (549 segments x 12 frames: aus(12,20) probabilities, emos(12,7))
metrics (per segment):
  au_events   = total number of 0->1 transitions in the 0/1 (>0.5) sequences of the 20 AUs (activation events)
  au_density  = mean number of active AUs per frame (p>0.5)
  au_breadth  = number of distinct AUs ever activated within the segment
  au_intens   = mean of summed AU intensities
  emo_switches= number of argmax-expression switches over 12 frames (expression changes)
  emo_nonneut = proportion of non-neutral frames
  emo_intens  = mean of the max expression probability per frame
tests: CS vs (ZQ+JQ) Mann-Whitney + subject-level paired Wilcoxon (CS/ZQ, CS/JQ, CS/deception means);
      three-strategy Kruskal-Wallis + BH-FDR; stratified by modality (all/expression).
output: /home/lijt/v59_expr_counts.csv + console summary; ends with V59_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, glob
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal, wilcoxon
def multipletests(pvals, method='fdr_bh'):
    """Built-in BH-FDR implementation (statsmodels not available on the server)"""
    p = np.asarray(pvals, dtype=float); n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n); q[order] = np.minimum(ranked, 1.0)
    return q <= 0.05, q, None, None
import warnings
warnings.filterwarnings('ignore')

FE = DECEPTION_WORK + '/features'
meta = {f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}":
        dict(sid=int(r['subject_id']), code=r['strategy_code'], mod=r['modality'])
        for r in csv.DictReader(open(f'{FE}/videomae_seg_meta.csv', encoding='utf-8-sig'))}
NEUTRAL_IDX = 6  # py-feat: anger disgust fear happiness sadness surprise neutral

rows = []
for f in sorted(glob.glob(f'{FE}/face_v15_seg_frames/*.npz')):
    name = f.split('/')[-1][:-4]
    m = meta.get(name)
    if m is None:
        continue
    z = np.load(f)
    aus, emos = z['aus'], z['emos']
    act = aus > 0.5
    au_events = int(sum(int((~act[:-1, j] & act[1:, j]).sum()) for j in range(act.shape[1])))
    emo_lab = emos.argmax(1)
    rows.append(dict(name=name, sid=m['sid'], code=m['code'], mod=m['mod'],
                     au_events=au_events,
                     au_density=float(act.sum(1).mean()),
                     au_breadth=int((act.any(0)).sum()),
                     au_intens=float(aus.sum(1).mean()),
                     emo_switches=int((emo_lab[1:] != emo_lab[:-1]).sum()),
                     emo_nonneut=float((emo_lab != NEUTRAL_IDX).mean()),
                     emo_intens=float(emos.max(1).mean())))

df = pd.DataFrame(rows)
print('n =', len(df), ' strategy distribution:', df.code.value_counts().to_dict(), flush=True)
df['grp'] = np.where(df.code == 'CS', 'truth', 'deception')
METRICS = ['au_events', 'au_density', 'au_breadth', 'au_intens',
           'emo_switches', 'emo_nonneut', 'emo_intens']

# descriptive statistics (median)
desc = df.groupby('code')[METRICS].median().round(3)
print('\n== medians by strategy ==\n', desc.to_string(), flush=True)

# three-strategy KW + FDR
p_kw = []
for m in METRICS:
    gs = [df.loc[df.code == c, m] for c in ['CS', 'ZQ', 'JQ']]
    p_kw.append(kruskal(*gs).pvalue)
rej, p_fdr, _, _ = multipletests(p_kw, method='fdr_bh')
print('\n== three-strategy Kruskal-Wallis (BH-FDR) ==', flush=True)
for m, p, q, r in zip(METRICS, p_kw, p_fdr, rej):
    print(f'  {m:14s} p={p:.4f} q={q:.4f} {"*" if r else ""}', flush=True)

# lying vs HTT Mann-Whitney + subject-paired Wilcoxon
print('\n== honest truth-telling (CS) vs lying (ZQ+JQ) ==', flush=True)
p_mw = []
for m in METRICS:
    a = df.loc[df.grp == 'truth', m]; b = df.loc[df.grp == 'deception', m]
    p_mw.append(mannwhitneyu(a, b).pvalue)
    print(f'  {m:14s} median {a.median():.3f} vs {b.median():.3f}  MW p={p_mw[-1]:.4f}', flush=True)
rej, p_fdr2, _, _ = multipletests(p_mw, method='fdr_bh')
for m, q, r in zip(METRICS, p_fdr2, rej):
    print(f'    {m:14s} q={q:.4f} {"*" if r else ""}', flush=True)

print('\n== subject-level pairing (per-person strategy means, Wilcoxon) ==', flush=True)
piv = df.pivot_table(index='sid', columns='code', values=METRICS, aggfunc='mean')
for m in METRICS:
    line = f'  {m:14s}'
    for pair in [('CS', 'ZQ'), ('CS', 'JQ')]:
        sub = piv[(m, pair[0])].notna() & piv[(m, pair[1])].notna()
        a = piv.loc[sub, (m, pair[0])]; b = piv.loc[sub, (m, pair[1])]
        if len(a) >= 8 and not np.allclose(a - b, 0):
            w = wilcoxon(a, b)
            line += f'  {pair[0]}vs{pair[1]}: {a.median():.2f}→{b.median():.2f} p={w.pvalue:.4f} (n={len(a)})'
    print(line, flush=True)

# by modality
print('\n== by modality: lying-honest median difference (deception - truth) ==', flush=True)
for mod in ['all', 'expression']:
    sub = df[df['mod'] == mod]
    if len(sub) < 30:
        continue
    line = f'  {mod:11s}'
    for m in METRICS:
        d = sub.loc[sub.grp == 'deception', m].median() - sub.loc[sub.grp == 'truth', m].median()
        line += f'  {m}:{d:+.3f}'
    print(line, flush=True)

df.to_csv('/home/lijt/v59_expr_counts.csv', index=False, encoding='utf-8-sig')
print('\nV59_DONE', flush=True)
