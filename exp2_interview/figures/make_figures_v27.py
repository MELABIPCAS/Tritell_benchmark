# -*- coding: utf-8 -*-
"""v27 论文结果图：主结果柱状 / 表征梯度 / 融合+显著性 / T2混淆矩阵 / t-SNE
数据来源：统计分析报告.md §19-23、方法描述与实验章节.md §5.11-5.12（均为已验证数值）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

OUT = Path(r'D:\周星辰老师\21-04-40-637ec2ad\figures')
OUT.mkdir(exist_ok=True)
DPI = 300

C_FIXED = '#4C72B0'   # fixed 协议
C_FOLD = '#DD8452'    # 5-fold 协议
PALETTE = ['#8172B3', '#4C72B0', '#55A868', '#C44E52', '#DD8452', '#937860', '#64B5CD']

# ============ Fig R1: 主结果分组柱状图 ============
methods = ['VideoMAE\n通用SSL', 'MARLIN\n人脸SSL', 'MAE-DFER\n表情SSL',
           'MAE-DFER\nDFEW监督', 'HSEmotion\n监督FER静态', 'DFER-CLIP\nV-L端到端',
           'B1融合\n视觉+声学']
data = {
    'T1 诚实vs欺骗': dict(
        fixed=[0.522, 0.552, 0.521, 0.603, 0.621, 0.419, 0.635],
        fold=[0.520, 0.498, 0.516, 0.554, 0.538, 0.417, 0.541]),
    'T2 三分类(CS/ZQ/JQ)': dict(
        fixed=[0.446, 0.500, 0.448, 0.488, 0.493, None, 0.542],
        fold=[None, 0.378, 0.378, 0.433, 0.412, 0.317, 0.382]),
    '情绪三分类(辅助任务)': dict(
        fixed=[None, 0.347, 0.679, 0.600, 0.745, 0.516, None],
        fold=[None, 0.362, 0.458, 0.440, 0.434, 0.397, None]),
}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
x = np.arange(len(methods)); w = 0.38
legend_locs = {'T1 诚实vs欺骗': 'lower right', 'T2 三分类(CS/ZQ/JQ)': 'upper left', '情绪三分类(辅助任务)': 'upper left'}
for ax, (task, d) in zip(axes, data.items()):
    for i, (vals, c, lab) in enumerate([(d['fixed'], C_FIXED, 'fixed 协议'), (d['fold'], C_FOLD, '5-fold 协议')]):
        xs, ys = [], []
        for j, v in enumerate(vals):
            if v is not None:
                xs.append(x[j] + (i - 0.5) * w); ys.append(v)
        bars = ax.bar(xs, ys, w * 0.92, color=c, label=lab, edgecolor='white', linewidth=0.5)
        for bx, by in zip(xs, ys):
            ax.text(bx, by + 0.008, f'{by:.3f}', ha='center', va='bottom', fontsize=7.5, rotation=90)
    best = max(v for v in d['fixed'] + d['fold'] if v is not None)
    ax.set_title(task, fontsize=13, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8)
    ax.set_ylim(0.25, 0.85); ax.set_ylabel('macro-F1', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
    ax.legend(fontsize=9, loc=legend_locs[task])
fig.suptitle('图R1  片段级视觉表征方法与融合的主结果（macro-F1，被试独立）', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / 'fig_r1_main_results.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r1 ok')

# ============ Fig R2: 表征梯度图 ============
tiers = ['VideoMAE\n通用视频SSL', 'MAE-DFER\n表情视频SSL', 'MARLIN\n人脸SSL',
         'MAE-DFER-DFEW\n监督FER·视频', 'HSEmotion\n监督FER·静态', 'DFER-CLIP\n监督FER·时序V-L']
t1 = [0.522, 0.521, 0.552, 0.603, 0.621, 0.419]
t2 = [0.446, 0.448, 0.500, 0.488, 0.493, None]
emo = [None, 0.679, 0.347, 0.600, 0.745, 0.516]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
for vals, lab, c, mk in [(t1, 'T1 欺骗检测（fixed F1）', '#C44E52', 'o'),
                         (t2, 'T2 策略三分类（fixed F1）', '#4C72B0', 's'),
                         (emo, '情绪三分类（fixed F1）', '#55A868', '^')]:
    xs = [i for i, v in enumerate(vals) if v is not None]
    ys = [v for v in vals if v is not None]
    ax.plot(xs, ys, mk + '-', color=c, label=lab, markersize=9, linewidth=2, alpha=0.9)
    for xi, yi in zip(xs, ys):
        ax.annotate(f'{yi:.3f}', (xi, yi), textcoords='offset points', xytext=(0, 10),
                    ha='center', fontsize=9, color=c)
ax.set_xticks(range(len(tiers))); ax.set_xticklabels(tiers, fontsize=10)
ax.set_ylabel('macro-F1（fixed 协议）', fontsize=12)
ax.set_ylim(0.25, 0.85)
ax.set_title('图R2  视觉表征"表情专精度"梯度：预训练先验 × 下游任务', fontsize=13.5, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
ax.legend(fontsize=10.5, loc='upper left')
ax.annotate('欺骗检测：监督FER > 人脸SSL > 通用SSL\n情绪识别：情绪语义预训练最优\n→ 没有单一表征通吃，需多先验融合',
            xy=(0.985, 0.03), xycoords='axes fraction', ha='right', va='bottom', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.45', fc='#FFF7E6', ec='#DD8452', alpha=0.95))
fig.tight_layout()
fig.savefig(OUT / 'fig_r2_gradient.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r2 ok')

# ============ Fig R3: 融合 + McNemar 显著性 ============
cfgs = ['S0\nMAE-DFER-DFEW\n(单特征)', 'S1\nHSEmotion\n(单特征)', 'A2\n视觉4路', 'B1\nA3+声学', 'B2\nA3+生理', 'B3\nA3+声学+生理']
fus = {
    ('T1 二分类', 'fixed 协议'): dict(v=[0.540, 0.624, 0.630, 0.635, 0.601, 0.597],
                                     p=[None, 0.0009, 0.0009, 0.0009, 0.0009, 0.0009]),
    ('T1 二分类', '5-fold 协议'): dict(v=[0.551, 0.525, 0.528, 0.541, 0.532, 0.534],
                                       p=[None, 0.2823, 0.0000, 0.0002, 0.0000, 0.0011]),
    ('T2 三分类', 'fixed 协议'): dict(v=[0.449, 0.368, 0.475, 0.542, 0.510, 0.529],
                                      p=[None, 0.0000, 0.0002, 0.0000, 0.0000, 0.0000]),
    ('T2 三分类', '5-fold 协议'): dict(v=[0.441, 0.355, 0.381, 0.382, 0.396, 0.369],
                                       p=[None, 0.0019, 0.0733, 0.5212, 0.0025, 1.0000]),
}
def stars(p):
    if p is None: return ''
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return 'n.s.'
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
x = np.arange(len(cfgs))
for ax, ((task, proto), d) in zip(axes.flat, fus.items()):
    base = d['v'][0]
    cols = ['#937860'] + [('#55A868' if v > base else '#C44E52') for v in d['v'][1:]]
    bars = ax.bar(x, d['v'], 0.62, color=cols, edgecolor='white')
    for xi, (v, p) in enumerate(zip(d['v'], d['p'])):
        ax.text(xi, v + 0.006, f'{v:.3f}', ha='center', va='bottom', fontsize=9)
        if p is not None:
            ax.text(xi, v + 0.042, stars(p), ha='center', va='bottom', fontsize=10,
                    color='#333333', fontweight='bold')
    ax.axhline(base, color='#937860', linestyle='--', linewidth=1.2, alpha=0.8)
    ax.set_title(f'{task} · {proto}', fontsize=12.5, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(cfgs, fontsize=8.5)
    ax.set_ylim(min(d['v']) - 0.09, max(d['v']) + 0.075)
    ax.set_ylabel('macro-F1', fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
axes[0, 0].text(0.02, 0.96, '星号为与 S0 的 McNemar 配对检验（绿=显著优于 S0，红=显著劣于 S0，虚线=S0）',
                transform=axes[0, 0].transAxes, fontsize=9, va='top', color='#555555')
fig.suptitle('图R3  多表征融合与跨模态融合：macro-F1 与配对显著性（v25/v26）', fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(OUT / 'fig_r3_fusion_stats.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r3 ok')

# ============ Fig R4: T2 混淆矩阵 ============
CLS = ['诚实\nCS', '说真话欺骗\nZQ', '说假话欺骗\nJQ']
def cm_from_npz(p):
    z = np.load(p, allow_pickle=True)
    y, pr = z['y'].astype(int), z['pred'].astype(int)
    m = pr >= 0          # fixed 协议仅测试集有预测，-1 为训练集占位
    y, pr = y[m], pr[m]
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(y, pr):
        cm[a, b] += 1
    return cm
panels = [
    ('S0 单特征(MAE-DFER-DFEW)\nfixed 协议', 'S0_T2_fixed.npz'),
    ('S0 单特征(MAE-DFER-DFEW)\n5-fold 折外', 'S0_T2_5fold.npz'),
    ('B1 融合(视觉+AU+声学)\nfixed 协议', 'B1_T2_fixed.npz'),
    ('B1 融合(视觉+AU+声学)\n5-fold 折外', 'B1_T2_5fold.npz'),
]
fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6))
for ax, (title, f) in zip(axes, panels):
    cm = cm_from_npz(Path(r'D:\周星辰老师\21-04-40-637ec2ad') / f)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i, j]}\n({cmn[i, j]:.0%})', ha='center', va='center',
                    fontsize=10, color='white' if cmn[i, j] > 0.55 else '#222222')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(CLS, fontsize=9); ax.set_yticklabels(CLS, fontsize=9)
    ax.set_xlabel('预测', fontsize=10.5); ax.set_ylabel('真实', fontsize=10.5)
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f'{title}\nn={cm.sum()}, Acc={acc:.3f}', fontsize=11, fontweight='bold')
fig.suptitle('图R4  T2 三分类混淆矩阵：最优单特征 vs 跨模态融合（v26 预测文件）', fontsize=13.5, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT / 'fig_r4_confusion_T2.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r4 ok')

# ============ Fig R5: t-SNE ============
df = pd.read_csv(Path(r'D:\周星辰老师\21-04-40-637ec2ad') / 'tsne_coords.csv')
methods_tsne = ['MARLIN', 'MAE-DFER(ssl)', 'MAE-DFER(DFEW)', 'HSEmotion']
# v29 原始特征空间轮廓系数（strategy / emotion）
SIL = {'MARLIN': (-0.007, -0.005), 'MAE-DFER(ssl)': (-0.005, +0.004),
       'MAE-DFER(DFEW)': (-0.011, -0.003), 'HSEmotion': (-0.013, +0.003)}
fig, axes = plt.subplots(2, 4, figsize=(19, 9.6))
STRAT = {'CS': ('诚实 CS', '#4C72B0'), 'ZQ': ('说真话欺骗 ZQ', '#DD8452'), 'JQ': ('说假话欺骗 JQ', '#C44E52')}
EMO = {'中性': ('中性', '#8C8C8C'), '高兴': ('高兴', '#55A868'), '厌恶': ('厌恶', '#C44E52')}
for col, m in enumerate(methods_tsne):
    sub = df[df['method'] == m]
    for row, (key, mapping, title) in enumerate([('strategy', STRAT, '按欺骗策略着色'), ('emotion', EMO, '按情绪着色')]):
        ax = axes[row, col]
        for k, (lab, c) in mapping.items():
            s2 = sub[sub[key] == k]
            ax.scatter(s2['x'], s2['y'], s=9, c=c, alpha=0.65, label=lab, edgecolors='none')
        ax.set_xticks([]); ax.set_yticks([])
        sil = SIL[m][row]
        ax.text(0.02, 0.03, f'轮廓系数={sil:+.3f}（≈0：无簇结构）', transform=ax.transAxes,
                fontsize=8.5, color='#444444',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CCCCCC', alpha=0.9))
        if row == 0:
            ax.set_title(m, fontsize=12.5, fontweight='bold')
        if col == 0:
            ax.set_ylabel(title, fontsize=11.5)
        ax.legend(fontsize=8, loc='upper right', framealpha=0.85, markerscale=1.4, borderpad=0.3)
fig.suptitle('图R5  四种视觉表征的 t-SNE 结构（549 片段，StandardScaler + TSNE perplexity=30）',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT / 'fig_r5_tsne.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r5 ok')
print('ALL DONE')
