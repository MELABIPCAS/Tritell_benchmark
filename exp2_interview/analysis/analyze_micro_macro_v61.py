# -*- coding: utf-8 -*-
"""v61: paper tables of micro- (<500ms) / macro- (>=500ms) expressions x strategy x emotion distribution
data: 750 annotated expression events with complete t_start/t_end in annotations_unified.csv (76 subjects).
output:
  (1) strategy x micro/macro counts and micro-expression proportions (pooled event-level + subject-level ratios);
  (2) between-strategy comparison of micro-expression proportions (subject-level Wilcoxon + pooled chi-square);
  (3) emotion-category distributions within each strategy and each micro/macro class (counts + proportions);
  (4) chi-square independence tests of emotion distribution x strategy (tested separately within micro/macro; small counts disclosed via Fisher expected frequencies).
output: data_checklist/v61_paper_tables.csv (long table) + console.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, chi2_contingency

df = pd.read_csv('data_checklist/annotations_unified.csv')
df['t0'] = pd.to_numeric(df.t_start, errors='coerce')
df['t1'] = pd.to_numeric(df.t_end, errors='coerce')
df = df[df.t0.notna() & df.t1.notna()].copy()
df['dur'] = (df.t1 - df.t0).abs()
df = df[df.dur > 0]
SMAP = {'honest truth-telling': 'CS', 'deceptive truth-telling': 'ZQ', 'falsehood-based deception': 'JQ'}
df['code'] = df.strategy.map(SMAP)
df['kind'] = np.where(df.dur < 0.5, 'micro', 'macro')
df['emotion'] = df.emotion.astype(str)
print(f'events {len(df)}, subjects {df.subject_id.nunique()}')

# (1) counts and proportions (pooled)
piv = df.pivot_table(index='code', columns='kind', values='dur', aggfunc='count').fillna(0).astype(int)
piv['total'] = piv.sum(1)
piv['micro_pct'] = (piv.get('micro', 0) / piv['total'] * 100).round(1)
print('\n== strategy x micro/macro counts (pooled event-level) ==')
print(piv.to_string())

# (2) micro-expression proportion comparison: pooled chi-square + subject-level Wilcoxon
ct = np.array([[piv.loc[c, 'micro'], piv.loc[c, 'macro']] for c in ['CS', 'ZQ', 'JQ']])
chi2, p_chi, _, exp = chi2_contingency(ct)
print(f'\nmicro/macro composition x strategy chi2={chi2:.3f} p={p_chi:.4f} (min expected {exp.min():.1f})')

sub = df.groupby(['subject_id', 'code', 'kind']).size().unstack(fill_value=0)
sub['total'] = sub.sum(1)
sub = sub[sub['total'] > 0]
sub['micro_prop'] = sub.get('micro', 0) / sub['total']
pp = sub['micro'].unstack if False else None
prop = sub.reset_index().pivot_table(index='subject_id', columns='code', values='micro_prop')
print('\n== micro-expression proportion (subject-level, median) ==')
print(prop.median().round(3).to_string())
for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
    ok = prop[a].notna() & prop[b].notna()
    x, y = prop.loc[ok, a], prop.loc[ok, b]
    if np.allclose(x - y, 0):
        print(f'  {a} vs {b}: all-zero differences, ns'); continue
    w = wilcoxon(x, y)
    print(f'  {a} vs {b}: {x.median():.3f} → {y.median():.3f}  Wilcoxon p={w.pvalue:.4f} (n={ok.sum()})')

# subject-level total micro-expression count comparison (alongside proportions)
cnt_micro = sub.reset_index().pivot_table(index='subject_id', columns='code',
                                          values='micro', aggfunc='sum').fillna(0)
print('\n== micro-expression total counts (subject-level, median) ==')
print(cnt_micro.median().to_string())
for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
    x, y = cnt_micro[a], cnt_micro[b]
    if np.allclose(x - y, 0):
        print(f'  {a} vs {b}: all-zero differences, ns'); continue
    w = wilcoxon(x, y)
    print(f'  {a} vs {b}: {x.median():.2f} → {y.median():.2f}  Wilcoxon p={w.pvalue:.4f} (n={len(x)})')

# (3) emotion distribution x strategy x micro/macro
print('\n== emotion category distribution (counts, row=strategy x micro/macro) ==')
emo = df.pivot_table(index=['code', 'kind'], columns='emotion', values='dur',
                     aggfunc='count', fill_value=0)
emo_pct = (emo.T / emo.sum(1) * 100).T.round(1)
print(emo.to_string())
print('\n== emotion category distribution (within-row %) ==')
print(emo_pct.to_string())

# (4) emotion x strategy chi-square within each micro/macro group
for kind in ['micro', 'macro']:
    t = df[df.kind == kind].pivot_table(index='code', columns='emotion',
                                        values='dur', aggfunc='count', fill_value=0)
    if t.shape[0] < 2:
        continue
    chi2, p, _, exp = chi2_contingency(t)
    print(f'\n[{kind}] emotion x strategy chi2={chi2:.3f} p={p:.4f} (cells {t.size}, min expected {exp.min():.2f})')

# write the long table to disk
out = []
for code in ['CS', 'ZQ', 'JQ']:
    for kind in ['micro', 'macro']:
        g = df[(df.code == code) & (df.kind == kind)]
        out.append(dict(strategy=code, kind=kind, n=len(g),
                        n_subjects=g.subject_id.nunique(),
                        dur_med=round(g.dur.median(), 2) if len(g) else None,
                        **{f'emo_{k}': int(v) for k, v in g.emotion.value_counts().items()}))
pd.DataFrame(out).to_csv('data_checklist/v61_paper_tables.csv', index=False, encoding='utf-8-sig')
print('\nsaved data_checklist/v61_paper_tables.csv')
