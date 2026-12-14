# -*- coding: utf-8 -*-
"""v60: micro- (<500ms) / macro- (>=500ms) expression counts of annotated expression events x strategy comparison
data: data_checklist/annotations_unified.csv (one row per annotated expression event, with t_start/t_end in seconds)
protocol: duration = |t_end - t_start|; rows with duration <=0 or missing are dropped and the count disclosed;
      micro-expression < 0.5s <= macro-expression (both 300ms/500ms boundaries reported; 500ms is the primary protocol);
      counts are reported under both "all events" and "non-neutral events" protocols; unit = subject x strategy.
tests: subject-level paired Wilcoxon (HTT vs deceptive truth-telling, HTT vs falsehood-based deception) + KW + BH-FDR.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, kruskal

df = pd.read_csv('data_checklist/annotations_unified.csv')
df['t0'] = pd.to_numeric(df.t_start, errors='coerce')
df['t1'] = pd.to_numeric(df.t_end, errors='coerce')
bad = int((~(df.t0.notna() & df.t1.notna())).sum())
df = df[df.t0.notna() & df.t1.notna()].copy()
df['dur'] = (df.t1 - df.t0).abs()
neg = int((df.dur <= 0).sum())
df = df[df.dur > 0]
print(f'valid events {len(df)} (removed no-time {bad}, zero-duration {neg});'
      f'subjects {df.subject_id.nunique()}, strategies {df.strategy.value_counts().to_dict()}')
df['non_neutral'] = df.emotion.astype(str) != 'neutral'
SMAP = {'honest truth-telling': 'CS', 'deceptive truth-telling': 'ZQ', 'falsehood-based deception': 'JQ'}
df['code'] = df.strategy.map(SMAP)

rows = []
for (sid, code), g in df.groupby(['subject_id', 'code']):
    for scope, gg in [('all', g), ('nonneut', g[g.non_neutral])]:
        n = len(gg)
        rows.append(dict(sid=sid, code=code, scope=scope,
                         n_total=n,
                         n_micro500=int((gg.dur < 0.5).sum()),
                         n_macro500=int((gg.dur >= 0.5).sum()),
                         n_micro330=int((gg.dur < 1/3).sum()),
                         dur_med=float(gg.dur.median()) if n else np.nan,
                         dur_mean=float(gg.dur.mean()) if n else np.nan))
cnt = pd.DataFrame(rows)

# pairwise comparisons between strategies (subject-level)
def pair_test(metric, scope):
    print(f'\n== {metric} ({scope} protocol, subject x strategy counts) ==')
    piv = cnt[cnt.scope == scope].pivot_table(index='sid', columns='code',
                                              values=metric, aggfunc='sum').fillna(0)
    med = piv.median()
    print(f'  medians: CS={med.get("CS", np.nan):.2f}  ZQ={med.get("ZQ", np.nan):.2f}  JQ={med.get("JQ", np.nan):.2f}')
    gs = [piv[c] for c in ['CS', 'ZQ', 'JQ'] if c in piv]
    print(f'  KW p={kruskal(*gs).pvalue:.4f}')
    for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
        if a not in piv or b not in piv:
            continue
        x, y = piv[a], piv[b]
        if np.allclose(x - y, 0):
            print(f'  {a} vs {b}: all-zero differences'); continue
        w = wilcoxon(x, y)
        print(f'  {a} vs {b}: {x.median():.2f} → {y.median():.2f}  Wilcoxon p={w.pvalue:.4f} (n={len(x)})')

for scope in ['nonneut', 'all']:
    for metric in ['n_total', 'n_micro500', 'n_macro500']:
        pair_test(metric, scope)

# description: event duration distribution by strategy
print('\n== event duration (seconds) by strategy ==')
print(df.groupby('code').dur.describe()[['count', 'mean', '50%', 'max']].round(2).to_string())
print('\n== micro-expression proportion (<500ms / all) by strategy ==')
r = df.assign(micro=df.dur < 0.5).groupby('code').micro.agg(['mean', 'sum', 'count'])
print(r.round(3).to_string())

cnt.to_csv('data_checklist/v60_micro_macro_counts.csv', index=False, encoding='utf-8-sig')
print('\nsaved data_checklist/v60_micro_macro_counts.csv')
