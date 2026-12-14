# -*- coding: utf-8 -*-
"""v61：微表情(<500ms)/宏表情(≥500ms) × 策略 × 情绪分布的论文报表
数据：annotations_unified.csv 中 t_start/t_end 齐全的 750 个标注表情事件（76 人）。
输出：
  ① 策略 × 微/宏 计数与微表情占比（池化事件级 + 被试级比例）；
  ② 微表情占比的策略间比较（被试级 Wilcoxon + 池化卡方）；
  ③ 各策略下、各微/宏分类内的情绪类别分布（计数+占比）；
  ④ 情绪分布 × 策略的卡方独立性（分微/宏各自检验，小计数以 Fisher 期望频数披露）。
输出：data_checklist/v61_paper_tables.csv（长表）+ 控制台。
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
SMAP = {'诚实': 'CS', '说真话欺骗': 'ZQ', '说假话欺骗': 'JQ'}
df['code'] = df.strategy.map(SMAP)
df['kind'] = np.where(df.dur < 0.5, 'micro', 'macro')
df['emotion'] = df.emotion.astype(str)
print(f'事件 {len(df)}，被试 {df.subject_id.nunique()}')

# ① 计数与占比（池化）
piv = df.pivot_table(index='code', columns='kind', values='dur', aggfunc='count').fillna(0).astype(int)
piv['total'] = piv.sum(1)
piv['micro_pct'] = (piv.get('micro', 0) / piv['total'] * 100).round(1)
print('\n== 策略 × 微/宏 计数（池化事件级）==')
print(piv.to_string())

# ② 微表情占比比较：池化卡方 + 被试级 Wilcoxon
ct = np.array([[piv.loc[c, 'micro'], piv.loc[c, 'macro']] for c in ['CS', 'ZQ', 'JQ']])
chi2, p_chi, _, exp = chi2_contingency(ct)
print(f'\n微/宏构成 × 策略 卡方={chi2:.3f} p={p_chi:.4f}（期望最小 {exp.min():.1f}）')

sub = df.groupby(['subject_id', 'code', 'kind']).size().unstack(fill_value=0)
sub['total'] = sub.sum(1)
sub = sub[sub['total'] > 0]
sub['micro_prop'] = sub.get('micro', 0) / sub['total']
pp = sub['micro'].unstack if False else None
prop = sub.reset_index().pivot_table(index='subject_id', columns='code', values='micro_prop')
print('\n== 微表情占比（被试级，中位数）==')
print(prop.median().round(3).to_string())
for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
    ok = prop[a].notna() & prop[b].notna()
    x, y = prop.loc[ok, a], prop.loc[ok, b]
    if np.allclose(x - y, 0):
        print(f'  {a} vs {b}: 全零差值 ns'); continue
    w = wilcoxon(x, y)
    print(f'  {a} vs {b}: {x.median():.3f} → {y.median():.3f}  Wilcoxon p={w.pvalue:.4f} (n={ok.sum()})')

# 被试级微表情总数比较（与占比并列）
cnt_micro = sub.reset_index().pivot_table(index='subject_id', columns='code',
                                          values='micro', aggfunc='sum').fillna(0)
print('\n== 微表情总数（被试级，中位数）==')
print(cnt_micro.median().to_string())
for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
    x, y = cnt_micro[a], cnt_micro[b]
    if np.allclose(x - y, 0):
        print(f'  {a} vs {b}: 全零差值 ns'); continue
    w = wilcoxon(x, y)
    print(f'  {a} vs {b}: {x.median():.2f} → {y.median():.2f}  Wilcoxon p={w.pvalue:.4f} (n={len(x)})')

# ③ 情绪分布 × 策略 × 微/宏
print('\n== 情绪类别分布（计数，行=策略×微宏）==')
emo = df.pivot_table(index=['code', 'kind'], columns='emotion', values='dur',
                     aggfunc='count', fill_value=0)
emo_pct = (emo.T / emo.sum(1) * 100).T.round(1)
print(emo.to_string())
print('\n== 情绪类别分布（行内占比 %）==')
print(emo_pct.to_string())

# ④ 各微/宏内 情绪×策略 卡方
for kind in ['micro', 'macro']:
    t = df[df.kind == kind].pivot_table(index='code', columns='emotion',
                                        values='dur', aggfunc='count', fill_value=0)
    if t.shape[0] < 2:
        continue
    chi2, p, _, exp = chi2_contingency(t)
    print(f'\n[{kind}] 情绪 × 策略 卡方={chi2:.3f} p={p:.4f}（单元格 {t.size}，期望最小 {exp.min():.2f}）')

# 长表落盘
out = []
for code in ['CS', 'ZQ', 'JQ']:
    for kind in ['micro', 'macro']:
        g = df[(df.code == code) & (df.kind == kind)]
        out.append(dict(strategy=code, kind=kind, n=len(g),
                        n_subjects=g.subject_id.nunique(),
                        dur_med=round(g.dur.median(), 2) if len(g) else None,
                        **{f'emo_{k}': int(v) for k, v in g.emotion.value_counts().items()}))
pd.DataFrame(out).to_csv('data_checklist/v61_paper_tables.csv', index=False, encoding='utf-8-sig')
print('\n保存 data_checklist/v61_paper_tables.csv')
