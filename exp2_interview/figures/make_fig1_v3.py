#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
"""CVPR/ICLR-style [network architecture diagram] v3: layered modality streams + tensor bars + operator nodes + FiLM details
difference from v2 (flowchart): this draws the "network structure" -- encoder stack blocks, embedding tensor bars, element-wise operators
circles (multiply/add/concat), tensor-dimension annotations, LoRA adapter mounting, multi-task AU auxiliary head.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))
import matplotlib
matplotlib.use('Agg')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from daimon_runtime import setup_plot
setup_plot()

WS = Path(os.environ.get('BENCH_WORK', '.'))
OUT = WS / 'figures'; OUT.mkdir(exist_ok=True)

# muted colorblind-safe palette commonly used at top venues
C_VID  = '#4C72B0'   # blue - video
C_AUD  = '#55A868'   # green - audio
C_PHY  = '#DD8452'   # orange - physio
C_FUSE = '#8172B3'   # purple - fusion
C_OUT  = '#C44E52'   # red - output
C_GRAY = '#5A6B7B'
C_INK  = '#1a1a1a'

def tint(hexc, a=0.14):
    r, g, b = (int(hexc[i:i+2], 16) for i in (1, 3, 5))
    return (r/255, g/255, b/255, a)

fig, ax = plt.subplots(figsize=(14, 8.2))
ax.set_xlim(0, 140); ax.set_ylim(0, 84); ax.axis('off')
fig.patch.set_facecolor('white')

# ---------------- Base primitives ----------------
def rbox(x, y, w, h, fc, ec, lw=1.3, rs=1.2, ls='-'):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.02,rounding_size={rs}',
                       fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=3)
    ax.add_patch(p); return p

def box(x, y, w, h, title, color, sub=None, tfs=10, sfs=8, ls='-', lw=1.3, tc=C_INK):
    rbox(x, y, w, h, tint(color, 0.13), color, lw=lw, ls=ls)
    if sub:
        ax.text(x+w/2, y+h*0.62, title, ha='center', va='center', fontsize=tfs,
                color=tc, fontweight='bold', zorder=4)
        ax.text(x+w/2, y+h*0.30, sub, ha='center', va='center', fontsize=sfs,
                color='#44505c', zorder=4, linespacing=1.35)
    else:
        ax.text(x+w/2, y+h/2, title, ha='center', va='center', fontsize=tfs,
                color=tc, fontweight='bold', zorder=4, linespacing=1.3)

def tensor(x, y, w, h, color, label=None, dim=None, n=6):
    """Embedding tensor bar: rounded bar + vertical stripes"""
    rbox(x, y, w, h, tint(color, 0.30), color, lw=1.2, rs=0.5)
    for i in range(1, n):
        xi = x + w*i/n
        ax.plot([xi, xi], [y+0.35, y+h-0.35], color=color, lw=0.7, alpha=0.55, zorder=4)
    if label:
        ax.text(x+w/2, y+h+1.1, label, ha='center', va='bottom', fontsize=8,
                color=C_INK, fontweight='bold', zorder=4)
    if dim:
        ax.text(x+w/2, y-1.0, dim, ha='center', va='top', fontsize=7.5,
                color=C_GRAY, zorder=4, family='monospace')

def encstack(x, y, w, h, color, title, sub):
    """Encoder stack block (three offset layers to suggest depth)"""
    for k in (2, 1):
        rbox(x+k*1.1, y+k*1.1, w, h, tint(color, 0.08+0.05*k), color, lw=0.9)
    rbox(x, y, w, h, tint(color, 0.22), color, lw=1.4)
    ax.text(x+w/2, y+h*0.64, title, ha='center', va='center', fontsize=10,
            color=C_INK, fontweight='bold', zorder=5)
    ax.text(x+w/2, y+h*0.30, sub, ha='center', va='center', fontsize=7.5,
            color='#44505c', zorder=5)

def op(x, y, sym, r=2.0, color=C_FUSE):
    ax.add_patch(Circle((x, y), r, fc='white', ec=color, lw=1.6, zorder=5))
    ax.text(x, y-0.15, sym, ha='center', va='center', fontsize=11, color=color,
            fontweight='bold', zorder=6)

def arrow(x1, y1, x2, y2, color=C_GRAY, lw=1.5, ls='-', cs=None, z=2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=11,
                                 color=color, lw=lw, linestyle=ls, shrinkA=1, shrinkB=1,
                                 connectionstyle=cs, zorder=z))

def dimlab(x, y, text):
    ax.text(x, y, text, ha='center', va='center', fontsize=7.5, color=C_GRAY,
            family='monospace', zorder=4)

# ---------------- Panel labels ----------------
ax.text(2, 81.2, '(a) Path A · Supervised Physiology-Anchored Fusion Network',
        fontsize=11.5, color=C_INK, fontweight='bold', va='center')

# ---------------- Path A lane background ----------------
for y0, y1, c in ((64.5, 79, C_VID), (43.5, 63, C_AUD), (30.5, 42, C_PHY)):
    ax.axhspan(y0, y1, xmin=0.005, xmax=0.72, fc=tint(c, 0.05), ec='none', zorder=0)

# ================= Video lane (cy=71) =================
# input: video frame groups
for k, (fx, fy) in enumerate(((3.0, 67.5), (4.6, 69.2), (6.2, 70.9))):
    rbox(fx, fy, 7.2, 5.6, tint(C_VID, 0.10+0.06*k), C_VID, lw=1.1, rs=0.6)
ax.text(8.2, 73.2, '▶', ha='center', va='center', fontsize=8, color=C_VID, zorder=5)
ax.text(8.2, 66.2, 'video segment', ha='center', fontsize=7.5, color=C_GRAY)
arrow(14.2, 71, 17.6, 71)
box(18, 67, 12, 8, 'Face Align', C_VID, sub='MediaPipe · 224×224', tfs=9, sfs=7.5)
arrow(30.4, 71, 33.6, 71)
encstack(34.5, 67, 12, 8, C_VID, 'VideoMAE-L', 'ViT-L · frozen')
dimlab(49, 72.8, '4×1024')
arrow(49.5, 71, 52.6, 71)
# 4 clip tensor bars
for i in range(4):
    tensor(53+i*2.1, 68.2, 1.6, 5.6, C_VID, n=3)
ax.text(56.6, 75.6, 'clip seq.', ha='center', fontsize=8, color=C_INK, fontweight='bold')
arrow(61.8, 71, 64.6, 71)
box(65, 67, 11, 8, 'Temporal\nTransformer', C_FUSE, tfs=8.5)
arrow(76.4, 71, 79.2, 71)

# ================= Audio lane (cy=56 / 46.5) =================
# input: waveform
bx, by, bw, bh = 3.5, 53, 9.5, 7
rbox(bx, by, bw, bh, tint(C_AUD, 0.10), C_AUD, lw=1.1, rs=0.6)
t = np.linspace(0, 4*np.pi, 120)
wave = np.sin(t)*np.exp(-0.12*t) + 0.35*np.sin(2.7*t)
ax.plot(bx+0.7+(bw-1.4)*t/t[-1], by+bh/2+wave*bh*0.30, color=C_AUD, lw=1.1, zorder=4)
ax.text(8.2, 51.6, 'speech 16 kHz', ha='center', fontsize=7.5, color=C_GRAY)
arrow(13.6, 56.5, 17.6, 56.5)
arrow(15.6, 56.5, 15.6, 46.5, lw=1.2); arrow(15.6, 46.5, 17.6, 46.5, lw=1.2)
encstack(18, 53, 12, 8, C_AUD, 'WavLM-L', 'frozen')
box(18, 43, 12, 7, 'eGeMAPS', C_AUD, sub='openSMILE · 88-d', tfs=9, sfs=7)
dimlab(34.5, 58.5, '1024'); arrow(33.5, 57, 36.4, 57)
tensor(36.8, 54.6, 5, 4.8, C_AUD, n=5)
dimlab(34.5, 48.3, '88'); arrow(30.4, 46.5, 36.4, 51.5)
tensor(36.8, 50.2, 5, 3.4, C_AUD, n=4)
# two streams merge into z_a
arrow(42.2, 57, 47.5, 57, lw=1.2); arrow(42.2, 51.8, 47.5, 55.5, lw=1.2)
tensor(48, 54.2, 5.5, 4.6, C_AUD, label='z$_a$', dim='1112')
arrow(54, 56.5, 72.5, 56.5, lw=1.4)

# ================= Physio lane (cy=37) =================
bx, by, bw, bh = 3.5, 33.5, 9.5, 7
rbox(bx, by, bw, bh, tint(C_PHY, 0.10), C_PHY, lw=1.1, rs=0.6)
px = np.linspace(0, 1, 200)
pulse = np.zeros_like(px)
for c0 in (0.2, 0.55, 0.9):
    pulse += np.exp(-((px-c0)**2)/0.0004)*1.0 - np.exp(-((px-c0+0.045)**2)/0.0012)*0.35
ax.plot(bx+0.7+(bw-1.4)*px, by+bh*0.35+pulse*bh*0.42, color=C_PHY, lw=1.2, zorder=4)
ax.text(8.2, 32.1, 'PPG · HR · SpO$_2$', ha='center', fontsize=7.5, color=C_GRAY)
arrow(13.6, 37, 17.6, 37)
box(18, 33, 12, 8, 'Segment Stats', C_PHY, sub='21-d · Δrest', tfs=9, sfs=7.5)
arrow(30.4, 37, 33.6, 37)
box(34, 33, 12, 8, 'Physio Encoder', C_PHY, sub='2-layer MLP', tfs=9, sfs=7.5)
arrow(46.4, 37, 55.5, 37, color=C_PHY, lw=1.8)
arrow(55.5, 37, 55.5, 47, color=C_PHY, lw=1.8)
arrow(55.5, 47, 66.5, 47, color=C_PHY, lw=1.8)
tensor(67, 44.8, 5.5, 4.4, C_PHY, label='z$_p$', dim='128')

# ================= FiLM fusion module =================
rbox(70, 43.5, 38, 35, tint(C_FUSE, 0.06), C_FUSE, lw=1.6, rs=1.8, ls=(0, (5, 3)))
ax.text(89, 76.3, 'Physiology-Anchored FiLM Fusion', ha='center', fontsize=10,
        color=C_FUSE, fontweight='bold')
# z_v tensor (from the Temporal Transformer)
tensor(79.5, 68.2, 5.5, 4.8, C_VID, label='z$_v$', dim='256')
# FiLM generator (bottom left)
box(74, 45.5, 16, 8.5, 'γ, β = g(z$_p$)', C_FUSE, sub='2-layer MLP', tfs=9.5, sfs=7.5)
arrow(72.9, 47, 73.8, 47.2, color=C_PHY, lw=1.8)
# operators ⊗ ⊕
op(88.5, 70.6, '⊗'); op(95, 70.6, '⊕')
arrow(85.4, 70.6, 86.3, 70.6); arrow(90.7, 70.6, 92.8, 70.6)
arrow(80, 54.3, 80, 66.8, color=C_PHY, lw=1.6); arrow(80, 66.8, 86.2, 69.6, color=C_PHY, lw=1.6)
ax.text(78.8, 60.5, 'γ', fontsize=10, color=C_PHY, fontweight='bold')
arrow(86, 54.3, 86, 64.5, color=C_PHY, lw=1.6); arrow(86, 64.5, 92.6, 69.2, color=C_PHY, lw=1.6)
ax.text(84.6, 58.5, 'β', fontsize=10, color=C_PHY, fontweight='bold')
dimlab(88.5, 74.0, '⊙(1+γ)'); dimlab(95, 74.0, '+β')
# modulated z_f, stacked with z_a into the concat braces
tensor(98, 68.2, 5.4, 4.8, C_FUSE, label='z$_f$')
# z_a enters (stacked aligned with z_f)
arrow(72.9, 63.7, 97.6, 63.7, lw=1.4)
tensor(98, 61.3, 5.4, 4.8, C_AUD, label='z$_a$')
# AU auxiliary head (multi-task): attached below z_f, off the main pathway
box(91.5, 53.5, 12.5, 6.5, 'AU Head (aux)', C_GRAY, sub='multi-label · λ=0.3', tfs=8, sfs=6.8, ls=(0, (3, 2)))
arrow(97.6, 68.0, 93.5, 60.4, color=C_GRAY, lw=1.1, ls=(0, (3, 2)))
# concat braces -> MLP head
ax.text(104.6, 67.2, '{', fontsize=34, color=C_GRAY, ha='center', va='center',
        rotation=180, family='serif')
arrow(106.2, 67.2, 110.6, 67.2)
box(111, 62, 11, 10, 'MLP\nHead', C_OUT, tfs=9.5)
arrow(122.4, 67, 125.6, 67)
# output: probability bars
rbox(126, 59, 11.5, 15, tint(C_OUT, 0.10), C_OUT, lw=1.4)
ax.text(131.75, 71.6, '3-way', ha='center', fontsize=9.5, color=C_INK, fontweight='bold')
probs = [('CS', 0.68), ('ZQ', 0.21), ('JQ', 0.11)]
for i, (lab, p) in enumerate(probs):
    yy = 67.5 - i*3.6
    ax.text(127.2, yy+0.55, lab, fontsize=7.5, color=C_INK, ha='left')
    rbox(127.2, yy-1.3, 9.0*p, 1.5, tint(C_OUT, 0.45), C_OUT, lw=0.8, rs=0.3)
    rbox(127.2, yy-1.3, 9.0, 1.5, 'none', C_OUT, lw=0.8, rs=0.3)

# ================= Path B sub-panels =================
rbox(2, 4, 135.5, 24, '#f7f8fa', '#b8c0c8', lw=1.2, rs=1.8)
ax.text(4.5, 25.2, '(b) Path B · Physiology-Grounded MLLM Reasoning',
        fontsize=10.5, color=C_INK, fontweight='bold', va='center')
ax.text(63, 25.2, 'zero-shot / LoRA-SFT', fontsize=8.5, color=C_GRAY, va='center')
# shared input (dashed line from Path A)
arrow(8.2, 64.3, 8.2, 21.5, ls=(0, (4, 3)), lw=1.2)
arrow(8.2, 50.8, 19.3, 21.5, ls=(0, (4, 3)), lw=1.2, cs='arc3,rad=0.12')
arrow(8.2, 31.6, 33, 22.8, color=C_PHY, ls=(0, (4, 3)), lw=1.4, cs='arc3,rad=0.10')
# mini input
for k, (fx, fy) in enumerate(((5, 13.5), (6.3, 15.0))):
    rbox(fx, fy, 6, 4.6, tint(C_VID, 0.12+0.06*k), C_VID, lw=1.0, rs=0.5)
ax.text(8, 12.3, 'frames', ha='center', fontsize=7, color=C_GRAY)
wbx = 15.5
rbox(wbx, 13.5, 7, 5.4, tint(C_AUD, 0.12), C_AUD, lw=1.0, rs=0.5)
t2 = np.linspace(0, 4*np.pi, 80)
ax.plot(wbx+0.5+6*t2/t2[-1], 16.2+(np.sin(t2)*np.exp(-0.12*t2))*1.5, color=C_AUD, lw=0.9, zorder=4)
ax.text(19, 12.3, 'audio', ha='center', fontsize=7, color=C_GRAY)
# physio prompt card
rbox(25, 9, 26, 14, tint(C_PHY, 0.13), C_PHY, lw=1.4)
ax.text(38, 20.2, 'Physio-Grounded Prompt', ha='center', fontsize=9, color=C_INK, fontweight='bold')
ax.text(38, 14.2, '“HR 78→92 bpm ↑, SpO$_2$ 97%,\nPPG variability low …”', ha='center',
        fontsize=8, color='#7a4a1f', style='italic', linespacing=1.5)
arrow(11.5, 16.2, 24.6, 16.2, lw=1.1)
arrow(22.9, 16.2, 24.6, 16.2, lw=1.1)
# Qwen backbone + LoRA adapters
arrow(51.4, 16, 55.6, 16)
rbox(56, 8.5, 44, 15, tint(C_FUSE, 0.16), C_FUSE, lw=1.6)
ax.text(78, 19.3, 'Qwen3-Omni-30B (Thinker)', ha='center', fontsize=11.5,
        color=C_INK, fontweight='bold')
ax.text(78, 13.2, 'multimodal backbone · frozen', ha='center', fontsize=8, color='#44505c')
rbox(86, 23.5, 20, 5.5, tint(C_OUT, 0.15), C_OUT, lw=1.3, rs=0.8)
ax.text(96, 26.2, 'LoRA adapter (SFT)', ha='center', va='center', fontsize=8,
        color=C_OUT, fontweight='bold', zorder=6)
ax.plot([92, 92], [23.5, 22.0], color=C_OUT, lw=1.1)
# output decision
arrow(100.4, 16, 105.6, 16)
rbox(106, 8.5, 29, 15, tint(C_OUT, 0.10), C_OUT, lw=1.4)
ax.text(120.5, 20.2, '3-way Verdict', ha='center', fontsize=10, color=C_INK, fontweight='bold')
for i, (lab, p) in enumerate(probs):
    xx = 110 + i*7.2
    ax.text(xx+2.2, 12.6, lab, fontsize=7.5, color=C_INK, ha='center')
    rbox(xx, 10.2, 4.4*p/0.68, 1.6, tint(C_OUT, 0.45), C_OUT, lw=0.8, rs=0.3)
    rbox(xx, 10.2, 4.4, 1.6, 'none', C_OUT, lw=0.8, rs=0.3)

# ---------------- Legend ----------------
lx = 4
tensor(lx, 0.6, 4, 2.6, C_GRAY, n=4); ax.text(lx+5, 1.9, 'embedding tensor', fontsize=8, color=C_GRAY, va='center')
op(lx+19, 1.9, '⊗', r=1.6); ax.text(lx+21, 1.9, 'element-wise op', fontsize=8, color=C_GRAY, va='center')
ax.plot([lx+34, lx+38], [1.9, 1.9], color=C_PHY, lw=1.8)
ax.text(lx+39, 1.9, 'physiology anchor', fontsize=8, color='#B87333', va='center')
ax.plot([lx+53, lx+57], [1.9, 1.9], color=C_GRAY, lw=1.2, ls=(0, (4, 3)))
ax.text(lx+58, 1.9, 'shared inputs (Path B)', fontsize=8, color=C_GRAY, va='center')

fig.savefig(OUT / 'fig1_framework_v3.png', dpi=300, bbox_inches='tight')
fig.savefig(OUT / 'fig1_framework_v3.pdf', bbox_inches='tight')
print('saved fig1_framework_v3')
