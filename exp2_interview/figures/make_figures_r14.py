# -*- coding: utf-8 -*-
"""fig_r14：ASR 内容级声学统计（发言时长/响应延迟/语速）× 欺骗策略
数据：data_checklist/transcripts_v39.csv（v39，364 试次，whisper large-v3）
版式：2 行（all / voice 条件）× 3 列指标，被试均值箱线+散点，标注 CS vs ZQ 的 Wilcoxon 检验。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

WS = Path(r'D:\周星辰老师\21-04-40-637ec2ad')
df = pd.read_csv(WS / 'data_checklist' / 'transcripts_v39.csv', encoding='utf-8-sig')
# 剔除 3 个被主试指导语污染的 voice 试次（speech_dur 38–100s，非被试陈述行为）
n0 = len(df)
df = df[df['speech_dur'] <= 10]
print(f'剔除污染试次 {n0 - len(df)}，剩余 {len(df)}')

STRAT = {'CS': ('诚实 CS', '#4C72B0'), 'ZQ': ('说真话欺骗 ZQ', '#DD8452'), 'JQ': ('说假话欺骗 JQ', '#C44E52')}
METRICS = [('speech_dur', '发言时长 (s)'), ('onset_latency', '响应延迟 (s)'), ('speech_rate', '语速 (字/s)')]
MODS = [('all', '全部模态条件（all）'), ('voice', '语音条件（voice）')]

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
for row, (mod, mod_lab) in enumerate(MODS):
    sub = df[df['mod'] == mod]
    # 被试×策略 中位数（与 v39b 统计口径一致）
    agg = sub.groupby(['sid', 'code'])[['speech_dur', 'onset_latency', 'speech_rate']].median().reset_index()
    for col, (mkey, mlab) in enumerate(METRICS):
        ax = axes[row, col]
        data = [agg.loc[agg['code'] == c, mkey].dropna().values for c in STRAT]
        bp = ax.boxplot(data, positions=[1, 2, 3], widths=0.52, patch_artist=True,
                        showfliers=False, medianprops=dict(color='black', lw=1.4),
                        whiskerprops=dict(color='#888888'), capprops=dict(color='#888888'))
        for patch, (c, (lab, colr)) in zip(bp['boxes'], STRAT.items()):
            patch.set_facecolor(colr); patch.set_alpha(0.35); patch.set_edgecolor(colr)
        rng = np.random.default_rng(7)
        for i, (c, (lab, colr)) in enumerate(STRAT.items()):
            x = rng.normal(i + 1, 0.055, len(data[i]))
            ax.scatter(x, data[i], s=11, c=colr, alpha=0.75, edgecolors='none', label=lab)
        # CS vs ZQ Wilcoxon（被试配对）
        a = agg[agg['code'] == 'CS'].set_index('sid')[mkey]
        b = agg[agg['code'] == 'ZQ'].set_index('sid')[mkey]
        common = a.index.intersection(b.index)
        if len(common) > 5:
            w = wilcoxon(a[common], b[common])
            z = (w.statistic - len(common) * (len(common) + 1) / 4) / np.sqrt(len(common) * (len(common) + 1) * (2 * len(common) + 1) / 24)
            r_eff = abs(z) / np.sqrt(len(common))
            ax.text(0.03, 0.97, f'CS vs ZQ: p={w.pvalue:.4f}, r={r_eff:.2f}',
                    transform=ax.transAxes, fontsize=8.6, va='top', color='#333333',
                    bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#CCCCCC', alpha=0.92))
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([v[0] for v in STRAT.values()], fontsize=9)
        if col == 0:
            ax.set_ylabel(f'{mod_lab}\n{mlab}', fontsize=10.5)
        else:
            ax.set_ylabel(mlab, fontsize=10.5)
        if row == 0:
            ax.set_title(mlab, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)

fig.suptitle('图R14  陈述内容受控下的内容级声学统计（每试次陈述恒为"这张牌是安全的"，被试×策略中位数；\n'
             '剔除 3 个含主试指导语的污染试次）voice 条件效应最强：ZQ 发言更长、语速更慢、响应更迟——"说真话误导"的言语行为代价',
             fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(WS / 'figures' / 'fig_r14_speech_content.png', dpi=300, bbox_inches='tight')
fig.savefig(WS / 'figures' / 'fig_r14_speech_content.pdf', bbox_inches='tight')
print('fig_r14 ok')
