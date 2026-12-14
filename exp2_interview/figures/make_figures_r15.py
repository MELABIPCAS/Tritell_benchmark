# -*- coding: utf-8 -*-
"""fig_r15：双窗口 T1 增益的重复交叉验证（v45）
(a) 10 次重复配对连线图（T1）；(b) 50 折差值分布（T1 vs CSvsZQ）；(c) CSvsZQ 配对连线（对照=否决）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WS = Path(r'D:\周星辰老师\21-04-40-637ec2ad')
df = pd.read_csv(WS / 'data_checklist/v45_rep_folds.csv', encoding='utf-8-sig')

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={'width_ratios': [1.15, 1, 1.15]})

CB1, CB2 = '#4C72B0', '#DD8452'

def paired_panel(ax, task, title, sig_note):
    d = df[df['task'] == task]
    rep = d.pivot_table(index='seed', columns='cfg', values='f1', aggfunc='mean')
    x = [0, 1]
    for seed, row in rep.iterrows():
        ax.plot(x, [row['B1'], row['B1+stmt2']], '-o', color='#999999', lw=1.2, ms=4, alpha=0.55, zorder=2)
    m = rep.mean()
    ax.plot(x, [m['B1'], m['B1+stmt2']], '-o', color='#222222', lw=2.6, ms=8, zorder=3,
            markeredgecolor='white', markeredgewidth=1.2)
    ax.scatter(np.zeros(len(rep)), rep['B1'], s=26, c=CB1, alpha=0.75, zorder=3, edgecolors='none')
    ax.scatter(np.ones(len(rep)), rep['B1+stmt2'], s=26, c=CB2, alpha=0.75, zorder=3, edgecolors='none')
    ax.set_xticks(x); ax.set_xticklabels(['B1\n（5视觉+声学）', 'B1+双窗口\n（+纯陈述声学）'], fontsize=10)
    ax.set_ylabel('宏 F1（重复均值）', fontsize=10.5)
    ax.set_title(title, fontsize=11.5, fontweight='bold')
    ax.text(0.5, 0.025, sig_note, transform=ax.transAxes, ha='center', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#CCCCCC', alpha=0.95))
    ax.grid(axis='y', alpha=0.25, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(-0.35, 1.35)

paired_panel(axes[0], 'T1', '(a) T1 二分类：10/10 重复全部为正', 'Wilcoxon(10重复) p=0.002，r=0.89\n中位增益 +7.6 点，95%CI [+5.3, +8.3]')
paired_panel(axes[2], 'CSvsZQ', '(c) CSvsZQ 配对：增益被否决', 'Wilcoxon(10重复) p=0.695\n中位 +0.2 点，95%CI [−2.2, +1.2]')

ax = axes[1]
for i, (task, lab, c) in enumerate([('T1', 'T1', '#55A868'), ('CSvsZQ', 'CSvsZQ', '#8172B3')]):
    d = df[df['task'] == task]
    piv = d.pivot_table(index=['seed', 'fold'], columns='cfg', values='f1')
    diffs = (piv['B1+stmt2'] - piv['B1']).values
    parts = ax.violinplot([diffs], positions=[i], widths=0.62, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor(c); pc.set_alpha(0.4)
    parts['cmedians'].set_color(c)
    rng = np.random.default_rng(3)
    ax.scatter(rng.normal(i, 0.045, len(diffs)), diffs, s=9, c=c, alpha=0.6, edgecolors='none', label=f'{lab}（50 折）')
ax.axhline(0, color='#888888', lw=1.0, ls='--')
ax.set_xticks([0, 1]); ax.set_xticklabels(['T1', 'CSvsZQ'], fontsize=10)
ax.set_ylabel('ΔF1（B1+双窗口 − B1）', fontsize=10.5)
ax.set_title('(b) 折级增益分布（50 折）', fontsize=11.5, fontweight='bold')
ax.grid(axis='y', alpha=0.25, lw=0.6); ax.set_axisbelow(True)

fig.suptitle('图R15  双窗口声学分支增益的重复交叉验证（10 seeds × 5 folds 配对划分，B1 vs B1+纯陈述声学）\n'
             'T1 增益跨划分稳定（10/10 为正）→ 可进主表；CSvsZQ 跨划分≈0 → 判定为划分运气',
             fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.88])
fig.savefig(WS / 'figures' / 'fig_r15_dual_window.png', dpi=300, bbox_inches='tight')
fig.savefig(WS / 'figures' / 'fig_r15_dual_window.pdf', bbox_inches='tight')
print('fig_r15 ok')
