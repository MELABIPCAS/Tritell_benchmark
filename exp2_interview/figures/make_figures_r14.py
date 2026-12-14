# -*- coding: utf-8 -*-
import os
"""fig_r14: ASR content-level acoustic statistics (speaking duration / response latency / speech rate) x deception strategy
data: data_checklist/transcripts_v39.csv (v39, 364 trials, whisper large-v3)
layout: 2 rows (all / voice conditions) x 3 metric columns, subject-mean boxplots + scatter, with CS vs ZQ Wilcoxon tests annotated.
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

WS = Path(os.environ.get('BENCH_WORK', '.'))
df = pd.read_csv(WS / 'data_checklist' / 'transcripts_v39.csv', encoding='utf-8-sig')
# Exclude 3 voice trials contaminated by experimenter instructions (speech_dur 38-100s, not subject statement behavior)
n0 = len(df)
df = df[df['speech_dur'] <= 10]
print(f'excluded contaminated trials {n0 - len(df)}, remaining {len(df)}')

STRAT = {'CS': ('HTT (honest truth-telling)', '#4C72B0'), 'ZQ': ('deceptive truth-telling (DTT)', '#DD8452'), 'JQ': ('falsehood-based deception (FBD)', '#C44E52')}
METRICS = [('speech_dur', 'speaking duration (s)'), ('onset_latency', 'response latency (s)'), ('speech_rate', 'speech rate (chars/s)')]
MODS = [('all', 'all modality conditions (all)'), ('voice', 'voice condition (voice)')]

fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
for row, (mod, mod_lab) in enumerate(MODS):
    sub = df[df['mod'] == mod]
    # subject x strategy median (same statistics protocol as v39b)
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
        # CS vs ZQ Wilcoxon (subject-paired)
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

fig.suptitle('Fig R14  content-level acoustic statistics with statement content controlled (statement is always "this card is safe"; subject x strategy medians;\n'
             '3 contaminated trials with experimenter instructions removed) the voice condition shows the strongest effect: ZQ speaks longer, slower, and responds later -- the speech-behavior cost of "truthful misleading"',
             fontsize=12.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.90])
fig.savefig(WS / 'figures' / 'fig_r14_speech_content.png', dpi=300, bbox_inches='tight')
fig.savefig(WS / 'figures' / 'fig_r14_speech_content.pdf', bbox_inches='tight')
print('fig_r14 ok')
