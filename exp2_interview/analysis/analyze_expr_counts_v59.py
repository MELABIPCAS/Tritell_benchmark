#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v59：说谎 vs 诚实条件下表情/AU 激活次数与强度的组间比较
问题：说谎时表情/微表情（以 AU 激活与表情切换为代理）次数是否更多？
数据：face_v15_seg_frames/*.npz（549 段 × 12 帧：aus(12,20) 概率、emos(12,7)）
指标（每段）：
  au_events   = 20 个 AU 的 0/1(>0.5) 序列中 0→1 跳变总数（激活事件次数）
  au_density  = 每帧平均激活 AU 数（p>0.5）
  au_breadth  = 段内曾激活的 AU 种类数
  au_intens   = AU 强度总和均值
  emo_switches= 12 帧 argmax 表情的切换次数（表情变化次数）
  emo_nonneut = 非中性帧比例
  emo_intens  = 每帧最大表情概率均值
检验：CS vs (ZQ+JQ) Mann-Whitney + 被试级配对 Wilcoxon（CS/ZQ、CS/JQ、CS/ deception 均值）；
      三策略 Kruskal-Wallis + BH-FDR；按 modality（all/expression）分层。
输出：/home/lijt/v59_expr_counts.csv + 控制台汇总；结尾 V59_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, glob
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal, wilcoxon
def multipletests(pvals, method='fdr_bh'):
    """BH-FDR 内置实现（服务器无 statsmodels）"""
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
print('n =', len(df), ' 策略分布:', df.code.value_counts().to_dict(), flush=True)
df['grp'] = np.where(df.code == 'CS', 'truth', 'deception')
METRICS = ['au_events', 'au_density', 'au_breadth', 'au_intens',
           'emo_switches', 'emo_nonneut', 'emo_intens']

# 描述统计（中位数）
desc = df.groupby('code')[METRICS].median().round(3)
print('\n== 各策略中位数 ==\n', desc.to_string(), flush=True)

# 三策略 KW + FDR
p_kw = []
for m in METRICS:
    gs = [df.loc[df.code == c, m] for c in ['CS', 'ZQ', 'JQ']]
    p_kw.append(kruskal(*gs).pvalue)
rej, p_fdr, _, _ = multipletests(p_kw, method='fdr_bh')
print('\n== 三策略 Kruskal-Wallis（BH-FDR） ==', flush=True)
for m, p, q, r in zip(METRICS, p_kw, p_fdr, rej):
    print(f'  {m:14s} p={p:.4f} q={q:.4f} {"*" if r else ""}', flush=True)

# 说谎 vs 诚实 Mann-Whitney + 被试配对 Wilcoxon
print('\n== 诚实(CS) vs 说谎(ZQ+JQ) ==', flush=True)
p_mw = []
for m in METRICS:
    a = df.loc[df.grp == 'truth', m]; b = df.loc[df.grp == 'deception', m]
    p_mw.append(mannwhitneyu(a, b).pvalue)
    print(f'  {m:14s} 中位 {a.median():.3f} vs {b.median():.3f}  MW p={p_mw[-1]:.4f}', flush=True)
rej, p_fdr2, _, _ = multipletests(p_mw, method='fdr_bh')
for m, q, r in zip(METRICS, p_fdr2, rej):
    print(f'    {m:14s} q={q:.4f} {"*" if r else ""}', flush=True)

print('\n== 被试级配对（每人策略均值，Wilcoxon） ==', flush=True)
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

# 分模态
print('\n== 分模态：说谎-诚实 中位差（deception − truth） ==', flush=True)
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
