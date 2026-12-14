# -*- coding: utf-8 -*-
"""v30 绘图：手工/跨模态/融合特征的 t-SNE（fig_r11），与 fig_r5 同一版式。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import pandas as pd
import matplotlib.pyplot as plt

WS = Path(r'D:\周星辰老师\21-04-40-637ec2ad')
df = pd.read_csv(WS / 'tsne_coords_v30.csv')
methods = ['AU', 'openSMILE(声学)', '生理', 'A2-视觉4路', 'B1-A3+声学', 'B3-A3+声学+生理']
SIL = {'AU': (-0.040, +0.002), 'openSMILE(声学)': (-0.008, -0.031), '生理': (-0.010, -0.011),
       'A2-视觉4路': (-0.008, +0.005), 'B1-A3+声学': (-0.008, +0.005), 'B3-A3+声学+生理': (-0.008, +0.005)}
STRAT = {'CS': ('诚实 CS', '#4C72B0'), 'ZQ': ('说真话欺骗 ZQ', '#DD8452'), 'JQ': ('说假话欺骗 JQ', '#C44E52')}
EMO = {'中性': ('中性', '#8C8C8C'), '高兴': ('高兴', '#55A868'), '厌恶': ('厌恶', '#C44E52')}

fig, axes = plt.subplots(2, 6, figsize=(24, 8.6))
for col, m in enumerate(methods):
    sub = df[df['method'] == m]
    for row, (key, mapping, ylab) in enumerate([('strategy', STRAT, '按欺骗策略着色'),
                                                ('emotion', EMO, '按情绪着色')]):
        ax = axes[row, col]
        for k, (lab, c) in mapping.items():
            s2 = sub[sub[key] == k]
            ax.scatter(s2['x'], s2['y'], s=9, c=c, alpha=0.65, label=lab, edgecolors='none')
        ax.set_xticks([]); ax.set_yticks([])
        sil = SIL[m][row]
        ax.text(0.02, 0.03, f'轮廓系数={sil:+.3f}', transform=ax.transAxes, fontsize=8.5,
                color='#444444',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CCCCCC', alpha=0.9))
        if row == 0:
            ax.set_title(m, fontsize=12, fontweight='bold')
        if col == 0:
            ax.set_ylabel(ylab, fontsize=11.5)
        ax.legend(fontsize=7.5, loc='upper right', framealpha=0.85, markerscale=1.3, borderpad=0.3)
fig.suptitle('图R11  手工特征 / 跨模态 / 融合特征的 t-SNE（块级 z-score 后拼接，TSNE perplexity=30）\n'
             '结论与视觉表征一致：无簇结构（轮廓系数≈0），融合并未产生几何上可分的语义簇',
             fontsize=13.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(WS / 'figures' / 'fig_r11_tsne_fusion.png', dpi=300, bbox_inches='tight')
print('fig_r11 ok')
