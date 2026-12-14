# -*- coding: utf-8 -*-
"""v28 结果可视化第二批：
R6 AU×策略热图 + AU6&12共现率 | R7 多任务雷达 | R8 逐级融合消融
R9 声学关键特征箱线 | R10 语音潜伏期/停顿结构
数据：videomae_seg_meta.csv / opensmile_seg.csv / voice_pause_v18b.csv（服务器原始特征）
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
from daimon_runtime import setup_plot
setup_plot()

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WS = Path(r'D:\周星辰老师\21-04-40-637ec2ad')
OUT = WS / 'figures'
DPI = 300
STRAT_C = {'CS': '#4C72B0', 'ZQ': '#DD8452', 'JQ': '#C44E52'}
STRAT_L = {'CS': '诚实 CS', 'ZQ': '说真话欺骗 ZQ', 'JQ': '说假话欺骗 JQ'}

meta = pd.read_csv(WS / 'videomae_seg_meta.csv')

# ============ Fig R6: AU×策略热图 + AU6&12 共现 ============
def parse_aus(s):
    if not isinstance(s, str):
        return []
    out = []
    for tok in re.split(r'[、,，;；\s]+', s):
        m = re.match(r'(\d+)', tok.strip())
        if m:
            out.append(int(m.group(1)))
    return out

meta['aus'] = meta['au_list'].apply(parse_aus)
meta = meta[meta['strategy_code'].isin(STRAT_C)]
from collections import Counter
cnt = Counter()
for aus in meta['aus']:
    cnt.update(set(aus))
top_au = [au for au, _ in cnt.most_common(12)]

rate = np.zeros((len(top_au), 3))
for j, code in enumerate(['CS', 'ZQ', 'JQ']):
    sub = meta[meta['strategy_code'] == code]
    for i, au in enumerate(top_au):
        rate[i, j] = np.mean([au in aus for aus in sub['aus']])

co = {c: np.mean([(6 in aus) and (12 in aus) for aus in meta[meta['strategy_code'] == c]['aus']])
      for c in ['CS', 'ZQ', 'JQ']}
print('AU6&12 共现率:', {k: round(v, 3) for k, v in co.items()})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6), gridspec_kw={'width_ratios': [1.5, 1]})
im = ax1.imshow(rate, cmap='YlOrRd', aspect='auto', vmin=0, vmax=rate.max())
for i in range(len(top_au)):
    for j in range(3):
        ax1.text(j, i, f'{rate[i, j]:.0%}', ha='center', va='center', fontsize=10,
                 color='white' if rate[i, j] > rate.max() * 0.6 else '#333333')
ax1.set_xticks(range(3)); ax1.set_xticklabels([STRAT_L[c] for c in ['CS', 'ZQ', 'JQ']], fontsize=10.5)
ax1.set_yticks(range(len(top_au))); ax1.set_yticklabels([f'AU{au}' for au in top_au], fontsize=10.5)
ax1.set_title('(a) Top-12 AU 片段出现率 × 策略', fontsize=12.5, fontweight='bold')
fig.colorbar(im, ax=ax1, fraction=0.035, pad=0.02, label='出现率')

bars = ax2.bar(range(3), [co[c] for c in ['CS', 'ZQ', 'JQ']], 0.55,
               color=[STRAT_C[c] for c in ['CS', 'ZQ', 'JQ']], edgecolor='white')
for i, c in enumerate(['CS', 'ZQ', 'JQ']):
    ax2.text(i, co[c] + 0.012, f'{co[c]:.1%}', ha='center', fontsize=11, fontweight='bold')
ax2.set_xticks(range(3)); ax2.set_xticklabels([STRAT_L[c] for c in ['CS', 'ZQ', 'JQ']], fontsize=10.5)
ax2.set_ylim(0, max(co.values()) * 1.25)
ax2.set_ylabel('AU6+AU12 共现率', fontsize=11)
ax2.set_title('(b) 微笑组合 AU6+AU12 共现率\n（说真话欺骗 ZQ 显著最高）', fontsize=12.5, fontweight='bold')
ax2.grid(axis='y', alpha=0.3, linestyle='--'); ax2.set_axisbelow(True)
fig.suptitle('图R6  AU 标注的判别结构（n=%d 片段）' % len(meta), fontsize=14, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(OUT / 'fig_r6_au_heatmap.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r6 ok')

# ============ Fig R7: 多任务雷达 ============
dims = ['T1 fixed', 'T1 5-fold', 'T2 fixed', 'T2 5-fold', '情绪 fixed']
radar_data = {
    'MARLIN（人脸SSL）': [0.552, 0.498, 0.500, 0.378, 0.347],
    'MAE-DFER（表情SSL）': [0.521, 0.516, 0.448, 0.378, 0.679],
    'MAE-DFER-DFEW（监督FER视频）': [0.603, 0.554, 0.488, 0.433, 0.600],
    'HSEmotion（监督FER静态）': [0.621, 0.538, 0.493, 0.412, 0.745],
}
ang = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
ang += ang[:1]
fig, ax = plt.subplots(figsize=(7.6, 7.2), subplot_kw=dict(polar=True))
for (lab, vals), c in zip(radar_data.items(), ['#4C72B0', '#55A868', '#C44E52', '#8172B3']):
    v = vals + vals[:1]
    ax.plot(ang, v, 'o-', color=c, label=lab, linewidth=2, markersize=5)
    ax.fill(ang, v, color=c, alpha=0.07)
ax.set_xticks(ang[:-1]); ax.set_xticklabels(dims, fontsize=12)
ax.set_ylim(0.3, 0.8); ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8])
ax.set_yticklabels(['0.4', '0.5', '0.6', '0.7', '0.8'], fontsize=9)
ax.set_title('图R7  四种视觉表征的多任务能力雷达（macro-F1）', fontsize=13.5, fontweight='bold', pad=22)
ax.legend(fontsize=10, loc='lower center', bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
ax.grid(alpha=0.4, linestyle='--')
fig.tight_layout()
fig.savefig(OUT / 'fig_r7_radar.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r7 ok')

# ============ Fig R8: 逐级融合消融 ============
steps = ['A0\nMARLIN', 'A1\n+MAE-DFER\n+HSEmotion', 'A2\n+MAE-DFER\n-DFEW', 'A3\n+AU', 'B1\n+声学', 'B3\n+生理']
t1 = [0.542, 0.567, 0.630, 0.618, 0.635, 0.597]
t2 = [0.372, 0.417, 0.475, 0.485, 0.542, 0.529]
fig, ax = plt.subplots(figsize=(10.5, 5.6))
for vals, lab, c, mk in [(t1, 'T1 诚实vs欺骗', '#C44E52', 'o'), (t2, 'T2 策略三分类', '#4C72B0', 's')]:
    ax.plot(range(len(steps)), vals, mk + '-', color=c, label=lab, markersize=9, linewidth=2.2)
    for i, v in enumerate(vals):
        ax.annotate(f'{v:.3f}', (i, v), textcoords='offset points', xytext=(0, 11),
                    ha='center', fontsize=9, color=c)
ax.axvspan(3.5, 5.5, color='#FFF3E0', alpha=0.7, zorder=0)
ax.text(4.5, 0.60, '跨模态区', ha='center', fontsize=11, color='#DD8452', fontweight='bold')
ax.axvspan(-0.5, 3.5, color='#E8F0FE', alpha=0.5, zorder=0)
ax.text(1.5, 0.60, '视觉多表征区', ha='center', fontsize=11, color='#4C72B0', fontweight='bold')
ax.set_xticks(range(len(steps))); ax.set_xticklabels(steps, fontsize=9.5)
ax.set_ylabel('macro-F1（fixed 协议，LogReg）', fontsize=11.5)
ax.set_ylim(0.34, 0.70)
ax.set_title('图R8  逐级融合消融：视觉多表征 → 跨模态（v25）', fontsize=13.5, fontweight='bold')
ax.grid(alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
ax.legend(fontsize=11, loc='lower right')
fig.tight_layout()
fig.savefig(OUT / 'fig_r8_ablation.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r8 ok')

# ============ Fig R9: 声学关键特征 ============
osm = pd.read_csv(WS / 'opensmile_seg.csv')
osm = osm[osm['strategy_code'].isin(STRAT_C)]
feat = 'loudnessPeaksPerSec'
fig, ax = plt.subplots(figsize=(7.2, 5.6))
data = [osm[osm['strategy_code'] == c][feat].dropna() for c in ['CS', 'ZQ', 'JQ']]
bp = ax.boxplot(data, tick_labels=[STRAT_L[c] for c in ['CS', 'ZQ', 'JQ']], patch_artist=True,
                widths=0.5, showfliers=False, medianprops=dict(color='black', linewidth=1.8))
for patch, c in zip(bp['boxes'], ['CS', 'ZQ', 'JQ']):
    patch.set_facecolor(STRAT_C[c]); patch.set_alpha(0.75)
for i, d in enumerate(data):
    ax.scatter(np.random.default_rng(7).normal(i + 1, 0.06, len(d)), d, s=6, alpha=0.25,
               color=STRAT_C[['CS', 'ZQ', 'JQ'][i]], edgecolors='none')
    ax.text(i + 1, np.median(d) + 0.25, f'中位 {np.median(d):.2f}', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('loudnessPeaksPerSec（每秒响度峰数）', fontsize=11.5)
ax.set_title('图R9  声学关键发现：响度峰率 × 策略\n（KW p=0.003→BH-FDR q=0.017 显著，n=%d）' % len(osm),
             fontsize=12.5, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
ax.annotate('ZQ 响度峰显著更少：语音更"平"、刻意控制', xy=(0.03, 0.04), xycoords='axes fraction',
            fontsize=10, color='#555555')
fig.tight_layout()
fig.savefig(OUT / 'fig_r9_acoustic.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r9 ok')

# ============ Fig R10: 语音结构 ============
vp = pd.read_csv(WS / 'voice_pause_v18b.csv')
vp = vp[(vp['strategy_code'].isin(STRAT_C)) & (vp['source'] == 'voice-17-78')]
panels = [('speech_total', '语音总时长 (s)', 'q=0.0003 *显著*'),
          ('burst_dur', '语音突及时长 (s)', 'q=0.0038 *显著*'),
          ('onset_delay', '应答潜伏期代理 (s)', 'q=0.189 n.s.')]
onset = pd.read_csv(WS / 'speech_onset_v18b.csv')
onset = onset[(onset['strategy_code'].isin(STRAT_C)) & (onset['source'] == 'voice-17-78')]
fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
for ax, (col, lab, sig) in zip(axes, panels):
    src = onset if col == 'onset_delay' else vp
    data = [src[src['strategy_code'] == c][col].dropna() for c in ['CS', 'ZQ', 'JQ']]
    bp = ax.boxplot(data, tick_labels=['CS', 'ZQ', 'JQ'], patch_artist=True, widths=0.5,
                    showfliers=False, medianprops=dict(color='black', linewidth=1.8))
    for patch, c in zip(bp['boxes'], ['CS', 'ZQ', 'JQ']):
        patch.set_facecolor(STRAT_C[c]); patch.set_alpha(0.75)
    for i, d in enumerate(data):
        ax.scatter(np.random.default_rng(3).normal(i + 1, 0.06, len(d)), d, s=5, alpha=0.2,
                   color=STRAT_C[['CS', 'ZQ', 'JQ'][i]], edgecolors='none')
    ax.set_title(f'{lab}\n（{sig}）', fontsize=11.5, fontweight='bold')
    allv = pd.concat(data)
    cap = np.percentile(allv, 95)
    ax.set_ylim(0, cap * 1.15)
    for i, d in enumerate(data):
        ax.text(i + 1, np.median(d) + cap * 0.04, f'{np.median(d):.2f}', ha='center',
                fontsize=10, fontweight='bold', color='#222222',
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.7))
    ax.text(0.02, 0.97, f'（y 轴截断于 P95={cap:.1f}s，离群点未显示）', transform=ax.transAxes,
            fontsize=8, va='top', color='#888888')
    ax.grid(axis='y', alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
fig.suptitle('图R10  回答的语音时序结构 × 策略（voice 音轨，silero-vad，n=%d）' % len(vp),
             fontsize=13.5, fontweight='bold')
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT / 'fig_r10_speech.png', dpi=DPI, bbox_inches='tight'); plt.close(fig)
print('fig_r10 ok')
print('ALL DONE')
