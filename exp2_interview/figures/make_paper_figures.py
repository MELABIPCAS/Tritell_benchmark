#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
"""Generate publication figures for the IJCV submission (English labels, 300dpi PNG + PDF) into figures/"""
import sys, csv
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from daimon_runtime import setup_plot
setup_plot()

WS = Path(os.environ.get('BENCH_WORK', '.'))
OUT = WS / 'figures'; OUT.mkdir(exist_ok=True)
C = {'CS': '#4C9F70', 'ZQ': '#E8A33D', 'JQ': '#C0504D',
     'base': '#8C8C8C', 'film': '#3B7DBF', 'qwen': '#7B5EA7', 'sft': '#C0504D'}
STRAT = ['CS', 'ZQ', 'JQ']
STRAT_EN = {'CS': 'Honest', 'ZQ': 'Truthful\nDeception', 'JQ': 'Lying\nDeception'}

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('saved', name)

# ============ Fig 1 method framework ============
fig, ax = plt.subplots(figsize=(11.5, 6.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')

def box(x, y, w, h, text, fc, ec='#444', fs=10.5, tc='black', lw=1.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.6,rounding_size=1.2',
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, color=tc,
            fontweight='bold' if bold else 'normal', linespacing=1.35)

def arrow(x1, y1, x2, y2, color='#555', lw=1.6, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                                 color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2))

# input layer
box(1, 46, 16, 10, 'Video\n(annotated segments)', '#DCE9F5', fs=10)
box(1, 30, 16, 10, 'Audio\n(speech track)', '#DCE9F5', fs=10)
box(1, 14, 16, 10, 'Finger clip\nPPG / HR / SpO$_2$', '#F5E6D3', fs=10)
ax.text(9, 59.5, 'Input', ha='center', fontsize=11.5, fontweight='bold', color='#333')

# encoder layers
box(24, 46, 17, 10, 'VideoMAE\nsegment encoder', '#EAF3EA', fs=10)
box(24, 30, 17, 10, 'HuBERT\nspeech encoder', '#EAF3EA', fs=10)
box(24, 14, 17, 10, 'Rest-normalized\nphysio stats ($\\Delta$HR …)', '#FDEBD3', fs=9.5)
ax.text(32.5, 59.5, 'Unimodal encoding', ha='center', fontsize=11, fontweight='bold', color='#333')

for y in (51, 35, 19):
    arrow(17.6, y, 23.4, y)

# Path A: FiLM fusion
box(49, 34, 20, 16, 'Physiology-anchored\nfusion (FiLM)\n$\\gamma,\\beta = f(\\mathbf{z}_{physio})$', '#D6E4F0', fs=10, bold=True)
box(24, 4.5, 20, 6.5, 'Affective cues: AU dynamics\n(py-feat) + emotion', '#EFEFEF', fs=9)
ax.text(59, 53.5, 'Path A: supervised fusion', ha='center', fontsize=11, fontweight='bold', color='#3B7DBF')
arrow(41.6, 51, 46, 50.5); arrow(41.6, 35, 43.4, 39)
arrow(41.6, 17.5, 48, 33.4, color='#C9862B', lw=2)
ax.plot([26, 30], [2.2, 2.2], color='#C9862B', lw=2)
ax.text(31, 2.2, '= physiology anchor', fontsize=9, color='#B87333', va='center')

box(75, 34, 12, 16, 'MLP /\nTemporal\nTransformer\nhead', '#EAF3EA', fs=9.5)
arrow(69.6, 42, 74.4, 42)
box(92, 36.5, 7.5, 11, 'Honest /\nTruthful-D /\nLying-D', '#F7E6E6', fs=8.5)
arrow(87.6, 42, 91.4, 42)

# Path B: Qwen3-Omni + physio prompts
ax.text(68, 8.2, 'Path B: physiology-anchored MLLM reasoning', ha='center', fontsize=11,
        fontweight='bold', color='#7B5EA7')
box(49, 12, 26, 11, 'Qwen3-Omni-30B (Thinker) LoRA-SFT\nframes + audio + physio-text prompt (AVP)',
    '#E9E1F4', fs=9, bold=True)
arrow(41.6, 49, 52, 23.6, color='#7B5EA7', ls='--')
arrow(41.6, 32.5, 50, 23.2, color='#7B5EA7', ls='--')
arrow(41.6, 14.5, 48.4, 15.5, color='#C9862B', lw=2)
box(81, 13.5, 14, 9, '3-way verdict\nCS / ZQ / JQ', '#F7E6E6', fs=9.5)
arrow(75.6, 17.5, 80.4, 17.8)

ax.set_title('Physiology-Anchored Multimodal Deception Detection Framework',
             fontsize=13, fontweight='bold', pad=10)
save(fig, 'fig1_framework')

# ============ Fig 2 dataset statistics ============
segs = list(csv.DictReader(open(WS / 'videomae_seg_meta.csv', encoding='utf-8-sig')))
dur = {s: [] for s in STRAT}
for r in segs:
    dur[r['strategy_code']].append(float(r['t_end']) - float(r['t_start']))

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
# (a) duration
ax = axes[0]
bp = ax.boxplot([dur[s] for s in STRAT], tick_labels=[STRAT_EN[s] for s in STRAT],
                patch_artist=True, showfliers=False, medianprops=dict(color='black'))
for p, s in zip(bp['boxes'], STRAT):
    p.set_facecolor(C[s]); p.set_alpha(0.75)
ax.set_ylabel('Segment duration (s)')
ax.set_title('(a) Duration by strategy\nKW $H$=30.10, $p$<0.0001', fontsize=10.5)

# (b) emotion x strategy
ax = axes[1]
emo = np.array([[57.2, 39.3, 3.5], [25.8, 67.7, 6.5], [54.1, 33.5, 12.4]])
bot = np.zeros(3)
for j, (lab, col) in enumerate(zip(['Neutral', 'Happy', 'Disgust'], ['#9BB7D4', '#E8A33D', '#7D7D7D'])):
    ax.bar([STRAT_EN[s] for s in STRAT], emo[:, j], bottom=bot, label=lab, color=col, alpha=0.85)
    bot += emo[:, j]
ax.set_ylabel('Proportion (%)'); ax.set_ylim(0, 100)
ax.legend(fontsize=8.5, frameon=False, loc='lower left')
ax.set_title('(b) Emotion annotation × strategy\n$\\chi^2$(4)=60.41, $p$<0.0001', fontsize=10.5)

# (c) AU occurrence rate
ax = axes[2]
aus = ['AU6', 'AU12', 'AU4', 'AU15', 'AU25']
rates = {'CS': [0.42, 0.43, 0.04, 0.01, 0.02],
         'ZQ': [0.62, 0.63, 0.13, 0.04, 0.08],
         'JQ': [0.34, 0.45, 0.08, 0.01, 0.03]}
x = np.arange(len(aus)); w = 0.26
for i, s in enumerate(STRAT):
    ax.bar(x + (i - 1) * w, rates[s], w, label=STRAT_EN[s].replace('\n', ' '), color=C[s], alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(aus)
ax.set_ylabel('Annotation rate')
ax.legend(fontsize=8.5, frameon=False)
ax.set_title('(c) AU presence by strategy\nAU6/AU12: FDR $q$≤0.001', fontsize=10.5)
fig.tight_layout()
save(fig, 'fig2_dataset')

# ============ Fig 3 main results ============
methods = ['LogReg\nvideo', 'LogReg\naudio', 'LogReg\nfusion+Δ', 'FiLM anchor\n(M2, v6)',
           'Temp+FiLM\n(M5, v6)', 'Qwen ZS\nAVP', 'Qwen SFT\nAVP (ours)']
t1_fixed = [0.529, 0.625, 0.724, 0.680, 0.645, 0.513, 0.478]
t1_5fold = [0.514, 0.601, 0.644, 0.567, 0.579, np.nan, np.nan]
colors = [C['base'], C['base'], '#5B8C5A', C['film'], C['film'], C['qwen'], C['sft']]

fig, ax = plt.subplots(figsize=(9.5, 4.2))
x = np.arange(len(methods))
b1 = ax.bar(x - 0.19, t1_fixed, 0.36, label='Subject-fixed split', color=colors, alpha=0.95)
b2 = ax.bar(x + 0.19, [v if not np.isnan(v) else 0 for v in t1_5fold], 0.36,
            label='5-fold CV', color=colors, alpha=0.45, hatch='//')
for xi, v in zip(x, t1_fixed):
    ax.text(xi - 0.19, v + 0.012, f'{v:.3f}', ha='center', fontsize=8)
for xi, v in zip(x, t1_5fold):
    if not np.isnan(v):
        ax.text(xi + 0.19, v + 0.012, f'{v:.3f}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(methods, fontsize=8.8)
ax.set_ylabel('T1 binary F1 (macro)')
ax.set_ylim(0, 0.82)
ax.axhline(0.41, ls=':', color='#888', lw=1)
ax.text(6.4, 0.425, 'majority', fontsize=8, color='#666', ha='right')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc='#666', label='fixed split'), Patch(fc='#666', alpha=0.45, hatch='//', label='5-fold CV')],
          fontsize=9, frameon=False, loc='upper right')
ax.set_title('T1 (Honest vs Deception) F1 across methods', fontsize=11.5, fontweight='bold')
fig.tight_layout()
save(fig, 'fig3_main_results')

# ============ Fig 4 physio-anchoring effect ============
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax = axes[0]
conds = ['V', 'A', 'AV', 'AVP']
zs_f1_2 = [0.320, 0.495, 0.302, 0.513]
bars = ax.bar(conds, zs_f1_2, color=[C['base'], C['base'], C['base'], C['qwen']], alpha=0.9)
for b, v in zip(bars, zs_f1_2):
    ax.text(b.get_x() + b.get_width()/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=9)
ax.set_ylabel('Binary F1 (macro)')
ax.set_title('(a) Zero-shot: adding physio prompt (AVP)\nprevents collapse & beats V/AV', fontsize=10.5)
ax.set_ylim(0, 0.62)

ax = axes[1]
labels = ['ZS', 'SFT ep0', 'SFT ep1']
av_f1 = [0.302, 0.436, 0.396]
avp_f1 = [0.513, 0.235, 0.478]
x = np.arange(3); w = 0.34
ax.bar(x - w/2, av_f1, w, label='AV (no physio)', color='#8C8C8C', alpha=0.9)
ax.bar(x + w/2, avp_f1, w, label='AVP (physio-anchored)', color=C['sft'], alpha=0.9)
for xi, v in zip(x, av_f1):
    ax.text(xi - w/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=8.5)
for xi, v in zip(x, avp_f1):
    ax.text(xi + w/2, v + 0.01, f'{v:.3f}', ha='center', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('Binary F1 (macro)')
ax.legend(fontsize=9, frameon=False)
ax.set_title('(b) SFT: AVP vs AV on identical test subjects\nep1: +8.2 F1 pts from physio anchor', fontsize=10.5)
ax.set_ylim(0, 0.62)
fig.tight_layout()
save(fig, 'fig4_physio_anchor')

# ============ Fig 5 confusion matrix ============
from sklearn.metrics import confusion_matrix
L3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

def cm_from_rows(rows):
    y = [L3[r['true'] if 'true' in r else r['strategy_code']] for r in rows]
    p = [L3.get(r['pred3'], 0) for r in rows]
    return confusion_matrix(y, p, labels=[0, 1, 2])

zs = [r for r in csv.DictReader(open(WS / 'qwen_zeroshot_results.csv', encoding='utf-8-sig'))
      if r['split'] == 'test' and r['pred3'] in L3]
cms = [
    ('ZS  AV (collapsed)', cm_from_rows([r for r in zs if r['condition'] == 'AV'])),
    ('ZS  AVP', cm_from_rows([r for r in zs if r['condition'] == 'AVP'])),
    ('SFT  AV (ep1)', cm_from_rows(list(csv.DictReader(open(WS / 'preds_AV.csv', encoding='utf-8-sig'))))),
    ('SFT  AVP (ep1)', cm_from_rows(list(csv.DictReader(open(WS / 'preds_AVP.csv', encoding='utf-8-sig'))))),
]
fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6))
for ax, (title, cm) in zip(axes, cms):
    im = ax.imshow(cm, cmap='Blues', vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=11,
                    color='white' if cm[i, j] > cm.max() / 2 else 'black')
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(['CS', 'ZQ', 'JQ']); ax.set_yticklabels(['CS', 'ZQ', 'JQ'])
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(title, fontsize=10.5)
fig.suptitle('Confusion matrices on the held-out test subjects', fontsize=12, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.94])
save(fig, 'fig5_confusion')

print('ALL FIGS DONE')
