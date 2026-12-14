# -*- coding: utf-8 -*-
import os
"""v27 paper result figures: main-result bars / representation gradient / fusion+significance / T2 confusion matrix / t-SNE
data sources: statistical analysis report sections 19-23, methods-and-experiments chapter sections 5.11-5.12 (all verified values)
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

OUT = Path(os.environ.get('BENCH_FIGS', 'figures'))
OUT.mkdir(exist_ok=True)
DPI = 300

C_FIXED = '#4C72B0'   # fixed protocol
C_FOLD = '#DD8452'    # 5-fold protocol
PALETTE = ['#8172B3', '#4C72B0', '#55A868', '#C44E52', '#DD8452', '#937860', '#64B5CD']

# ============ Fig R1: grouped bar chart of main results ============
methods = ['VideoMAE\ngeneric SSL', 'MARLIN\nface SSL', 'MAE-DFER\nexpression SSL',
           'MAE-DFER\nDFEW-supervised', 'HSEmotion\nsupervised FER static', 'DFER-CLIP\nV-L end-to-end',
           'B1 fusion\nvisual+acoustic']
data = {
    'T1 HTT vs deception': dict(
        fixed=[0.522, 0.552, 0.521, 0.603, 0.621, 0.419, 0.635],
        fold=[0.520, 0.498, 0.516, 0.554, 0.538, 0.417, 0.541]),
    'T2 3-class (CS/ZQ/JQ)': dict(
        fixed=[0.446, 0.500, 0.448, 0.488, 0.493, None, 0.542],
        fold=[None, 0.378, 0.378, 0.433, 0.412, 0.317, 0.382]),
    'emotion 3-class (auxiliary task)': dict(
        fixed=[None, 0.347, 0.679, 0.600, 0.745, 0.516, None],
        fold=[None, 0.362, 0.458, 0.440, 0.434, 0.397, None]),
}
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
x = np.arange(len(methods)); w = 0.38
legend_locs = {'T1 HTT vs deception': 'lower right', 'T2 3-class (CS/ZQ/JQ)': 'upper left', 'emotion 3-class (auxiliary task)': 'upper left'}
for ax, (task, d) in zip(axes, data.items()):
    for i, (vals, c, lab) in enumerate([(d['fixed'], C_FIXED, 'fixed protocol'), (d['fold'], C_FOLD, '5-fold protocol')]):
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
fig.suptitle('Fig R1  main results of segment-level visual representation methods and fusion (macro-F1, subject-independent)', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUT / 'fig_r1_main_results.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r1 ok')

# ============ Fig R2: representation gradient ============
tiers = ['VideoMAE\ngeneric video SSL', 'MAE-DFER\nexpression video SSL', 'MARLIN\nface SSL',
         'MAE-DFER-DFEW\nsupervised FER video', 'HSEmotion\nsupervised FER static', 'DFER-CLIP\nsupervised FER temporal V-L']
t1 = [0.522, 0.521, 0.552, 0.603, 0.621, 0.419]
t2 = [0.446, 0.448, 0.500, 0.488, 0.493, None]
emo = [None, 0.679, 0.347, 0.600, 0.745, 0.516]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
for vals, lab, c, mk in [(t1, 'T1 deception detection (fixed F1)', '#C44E52', 'o'),
                         (t2, 'T2 strategy 3-class (fixed F1)', '#4C72B0', 's'),
                         (emo, 'emotion 3-class (fixed F1)', '#55A868', '^')]:
    xs = [i for i, v in enumerate(vals) if v is not None]
    ys = [v for v in vals if v is not None]
    ax.plot(xs, ys, mk + '-', color=c, label=lab, markersize=9, linewidth=2, alpha=0.9)
    for xi, yi in zip(xs, ys):
        ax.annotate(f'{yi:.3f}', (xi, yi), textcoords='offset points', xytext=(0, 10),
                    ha='center', fontsize=9, color=c)
ax.set_xticks(range(len(tiers))); ax.set_xticklabels(tiers, fontsize=10)
ax.set_ylabel('macro-F1 (fixed protocol)', fontsize=12)
ax.set_ylim(0.25, 0.85)
ax.set_title('Fig R2  gradient of "expression specificity" across visual representations: pretraining prior x downstream task', fontsize=13.5, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
ax.legend(fontsize=10.5, loc='upper left')
ax.annotate('deception detection: supervised FER > face SSL > generic SSL\nemotion recognition: emotion-semantic pretraining is best\n-> no single representation wins everywhere; multi-prior fusion is needed',
            xy=(0.985, 0.03), xycoords='axes fraction', ha='right', va='bottom', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.45', fc='#FFF7E6', ec='#DD8452', alpha=0.95))
fig.tight_layout()
fig.savefig(OUT / 'fig_r2_gradient.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r2 ok')

# ============ Fig R3: fusion + McNemar significance ============
cfgs = ['S0\nMAE-DFER-DFEW\n(single feature)', 'S1\nHSEmotion\n(single feature)', 'A2\nvisual4', 'B1\nA3+acoustic', 'B2\nA3+physio', 'B3\nA3+acoustic+physio']
fus = {
    ('T1 binary', 'fixed protocol'): dict(v=[0.540, 0.624, 0.630, 0.635, 0.601, 0.597],
                                     p=[None, 0.0009, 0.0009, 0.0009, 0.0009, 0.0009]),
    ('T1 binary', '5-fold protocol'): dict(v=[0.551, 0.525, 0.528, 0.541, 0.532, 0.534],
                                       p=[None, 0.2823, 0.0000, 0.0002, 0.0000, 0.0011]),
    ('T2 3-class', 'fixed protocol'): dict(v=[0.449, 0.368, 0.475, 0.542, 0.510, 0.529],
                                      p=[None, 0.0000, 0.0002, 0.0000, 0.0000, 0.0000]),
    ('T2 3-class', '5-fold protocol'): dict(v=[0.441, 0.355, 0.381, 0.382, 0.396, 0.369],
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
axes[0, 0].text(0.02, 0.96, 'asterisks: McNemar paired tests vs S0 (green=significantly better than S0, red=significantly worse, dashed=S0)',
                transform=axes[0, 0].transAxes, fontsize=9, va='top', color='#555555')
fig.suptitle('Fig R3  multi-representation fusion and cross-modal fusion: macro-F1 and paired significance (v25/v26)', fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(OUT / 'fig_r3_fusion_stats.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r3 ok')

# ============ Fig R4: T2 confusion matrix ============
CLS = ['HTT (honest truth-telling)\nCS', 'DTT (deceptive truth-telling)\nZQ', 'FBD (falsehood-based deception)\nJQ']
def cm_from_npz(p):
    z = np.load(p, allow_pickle=True)
    y, pr = z['y'].astype(int), z['pred'].astype(int)
    m = pr >= 0          # only the test set has predictions under the fixed protocol; -1 is the train placeholder
    y, pr = y[m], pr[m]
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(y, pr):
        cm[a, b] += 1
    return cm
panels = [
    ('S0 single feature (MAE-DFER-DFEW)\nfixed protocol', 'S0_T2_fixed.npz'),
    ('S0 single feature (MAE-DFER-DFEW)\n5-fold out-of-fold', 'S0_T2_5fold.npz'),
    ('B1 fusion (visual+AU+acoustic)\nfixed protocol', 'B1_T2_fixed.npz'),
    ('B1 fusion (visual+AU+acoustic)\n5-fold out-of-fold', 'B1_T2_5fold.npz'),
]
fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.6))
for ax, (title, f) in zip(axes, panels):
    cm = cm_from_npz(Path(os.environ.get('BENCH_WORK', '.')) / f)
    cmn = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f'{cm[i, j]}\n({cmn[i, j]:.0%})', ha='center', va='center',
                    fontsize=10, color='white' if cmn[i, j] > 0.55 else '#222222')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(CLS, fontsize=9); ax.set_yticklabels(CLS, fontsize=9)
    ax.set_xlabel('predicted', fontsize=10.5); ax.set_ylabel('true', fontsize=10.5)
    acc = np.trace(cm) / cm.sum()
    ax.set_title(f'{title}\nn={cm.sum()}, Acc={acc:.3f}', fontsize=11, fontweight='bold')
fig.suptitle('Fig R4  T2 3-class confusion matrices: best single feature vs cross-modal fusion (v26 prediction files)', fontsize=13.5, fontweight='bold', y=1.02)
fig.tight_layout()
fig.savefig(OUT / 'fig_r4_confusion_T2.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r4 ok')

# ============ Fig R5: t-SNE ============
df = pd.read_csv(Path(os.environ.get('BENCH_WORK', '.')) / 'tsne_coords.csv')
methods_tsne = ['MARLIN', 'MAE-DFER(ssl)', 'MAE-DFER(DFEW)', 'HSEmotion']
# v29 silhouette scores in the original feature space (strategy / emotion)
SIL = {'MARLIN': (-0.007, -0.005), 'MAE-DFER(ssl)': (-0.005, +0.004),
       'MAE-DFER(DFEW)': (-0.011, -0.003), 'HSEmotion': (-0.013, +0.003)}
fig, axes = plt.subplots(2, 4, figsize=(19, 9.6))
STRAT = {'CS': ('HTT (honest truth-telling)', '#4C72B0'), 'ZQ': ('deceptive truth-telling (DTT)', '#DD8452'), 'JQ': ('falsehood-based deception (FBD)', '#C44E52')}
EMO = {'neutral': ('neutral', '#8C8C8C'), 'happy': ('happy', '#55A868'), 'disgust': ('disgust', '#C44E52')}
for col, m in enumerate(methods_tsne):
    sub = df[df['method'] == m]
    for row, (key, mapping, title) in enumerate([('strategy', STRAT, 'colored by deception strategy'), ('emotion', EMO, 'colored by emotion')]):
        ax = axes[row, col]
        for k, (lab, c) in mapping.items():
            s2 = sub[sub[key] == k]
            ax.scatter(s2['x'], s2['y'], s=9, c=c, alpha=0.65, label=lab, edgecolors='none')
        ax.set_xticks([]); ax.set_yticks([])
        sil = SIL[m][row]
        ax.text(0.02, 0.03, f'silhouette={sil:+.3f} (~0: no cluster structure)', transform=ax.transAxes,
                fontsize=8.5, color='#444444',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CCCCCC', alpha=0.9))
        if row == 0:
            ax.set_title(m, fontsize=12.5, fontweight='bold')
        if col == 0:
            ax.set_ylabel(title, fontsize=11.5)
        ax.legend(fontsize=8, loc='upper right', framealpha=0.85, markerscale=1.4, borderpad=0.3)
fig.suptitle('Fig R5  t-SNE structure of the four visual representations (549 segments, StandardScaler + TSNE perplexity=30)',
             fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.955])
fig.savefig(OUT / 'fig_r5_tsne.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r5 ok')
print('ALL DONE')
