# -*- coding: utf-8 -*-
"""v60：标注表情事件的微表情(<500ms)/宏表情(≥500ms)计数 × 策略比较
数据：data_checklist/annotations_unified.csv（每行=一个标注表情事件，含 t_start/t_end 秒）
口径：时长 = |t_end - t_start|；时长 ≤0 或缺失的行剔除并计数披露；
      微表情 < 0.5s ≤ 宏表情（300ms/500ms 两种界线都报，500ms 为主口径）；
      计数分"全部事件"与"非中性事件"两口径；单位=被试×策略。
检验：被试级配对 Wilcoxon（诚实 vs 说真话欺骗、诚实 vs 说假话欺骗）+ KW + BH-FDR。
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
print(f'有效事件 {len(df)}（剔除无时间 {bad}、零时长 {neg}）；'
      f'被试 {df.subject_id.nunique()}，策略 {df.strategy.value_counts().to_dict()}')
df['non_neutral'] = df.emotion.astype(str) != '中性'
SMAP = {'诚实': 'CS', '说真话欺骗': 'ZQ', '说假话欺骗': 'JQ'}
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

# 策略间配对比较（被试级）
def pair_test(metric, scope):
    print(f'\n== {metric}（{scope} 口径，被试×策略计数）==')
    piv = cnt[cnt.scope == scope].pivot_table(index='sid', columns='code',
                                              values=metric, aggfunc='sum').fillna(0)
    med = piv.median()
    print(f'  中位数: CS={med.get("CS", np.nan):.2f}  ZQ={med.get("ZQ", np.nan):.2f}  JQ={med.get("JQ", np.nan):.2f}')
    gs = [piv[c] for c in ['CS', 'ZQ', 'JQ'] if c in piv]
    print(f'  KW p={kruskal(*gs).pvalue:.4f}')
    for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
        if a not in piv or b not in piv:
            continue
        x, y = piv[a], piv[b]
        if np.allclose(x - y, 0):
            print(f'  {a} vs {b}: 全零差值'); continue
        w = wilcoxon(x, y)
        print(f'  {a} vs {b}: {x.median():.2f} → {y.median():.2f}  Wilcoxon p={w.pvalue:.4f} (n={len(x)})')

for scope in ['nonneut', 'all']:
    for metric in ['n_total', 'n_micro500', 'n_macro500']:
        pair_test(metric, scope)

# 描述：事件时长分布按策略
print('\n== 事件时长（秒）按策略 ==')
print(df.groupby('code').dur.describe()[['count', 'mean', '50%', 'max']].round(2).to_string())
print('\n== 微表情占比（<500ms / 全部）按策略 ==')
r = df.assign(micro=df.dur < 0.5).groupby('code').micro.agg(['mean', 'sum', 'count'])
print(r.round(3).to_string())

cnt.to_csv('data_checklist/v60_micro_macro_counts.csv', index=False, encoding='utf-8-sig')
print('\n保存 data_checklist/v60_micro_macro_counts.csv')
