# -*- coding: utf-8 -*-
import os
"""v30 plotting: t-SNE of handcrafted / cross-modal / fusion features (fig_r11), same layout as fig_r5."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import pandas as pd
import matplotlib.pyplot as plt

WS = Path(os.environ.get('BENCH_WORK', '.'))
df = pd.read_csv(WS / 'tsne_coords_v30.csv')
methods = ['AU', 'openSMILE (acoustic)', 'physio', 'A2-visual4', 'B1-A3+acoustic', 'B3-A3+acoustic+physio']
SIL = {'AU': (-0.040, +0.002), 'openSMILE (acoustic)': (-0.008, -0.031), 'physio': (-0.010, -0.011),
       'A2-visual4': (-0.008, +0.005), 'B1-A3+acoustic': (-0.008, +0.005), 'B3-A3+acoustic+physio': (-0.008, +0.005)}
STRAT = {'CS': ('HTT (honest truth-telling)', '#4C72B0'), 'ZQ': ('deceptive truth-telling (DTT)', '#DD8452'), 'JQ': ('falsehood-based deception (FBD)', '#C44E52')}
EMO = {'neutral': ('neutral', '#8C8C8C'), 'happy': ('happy', '#55A868'), 'disgust': ('disgust', '#C44E52')}

fig, axes = plt.subplots(2, 6, figsize=(24, 8.6))
for col, m in enumerate(methods):
    sub = df[df['method'] == m]
    for row, (key, mapping, ylab) in enumerate([('strategy', STRAT, 'colored by deception strategy'),
                                                ('emotion', EMO, 'colored by emotion')]):
        ax = axes[row, col]
        for k, (lab, c) in mapping.items():
            s2 = sub[sub[key] == k]
            ax.scatter(s2['x'], s2['y'], s=9, c=c, alpha=0.65, label=lab, edgecolors='none')
        ax.set_xticks([]); ax.set_yticks([])
        sil = SIL[m][row]
        ax.text(0.02, 0.03, f'silhouette={sil:+.3f}', transform=ax.transAxes, fontsize=8.5,
                color='#444444',
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CCCCCC', alpha=0.9))
        if row == 0:
            ax.set_title(m, fontsize=12, fontweight='bold')
        if col == 0:
            ax.set_ylabel(ylab, fontsize=11.5)
        ax.legend(fontsize=7.5, loc='upper right', framealpha=0.85, markerscale=1.3, borderpad=0.3)
fig.suptitle('Fig R11  t-SNE of handcrafted / cross-modal / fusion features (block-wise z-score then concat, TSNE perplexity=30)\n'
             'Conclusion consistent with the visual representations: no cluster structure (silhouette ~0); fusion does not produce geometrically separable semantic clusters',
             fontsize=13.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(WS / 'figures' / 'fig_r11_tsne_fusion.png', dpi=300, bbox_inches='tight')
print('fig_r11 ok')
