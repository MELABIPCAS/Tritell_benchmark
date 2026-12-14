#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v55：GenLie / PECL 显著配对声明的 10×5 重复 CV 复核分析
输入：
  data_checklist/repcv_oof/GenLie_{task}_repcv_r{R}f{K}_seed42.npz（200 个）
  data_checklist/repcv_oof/PECL_T2_repcv_r{R}f{K}_seed42.npz（50 个）
  data_checklist/repcv_baselines/{cfg}_{task}.npz（v54 输出，pred/prob (50,n)）
方法（与 v45/v46 口径一致）：
  每 (r,k) 划分在 A、B 共同测试样本上各算宏 F1 → Δ = F1_A − F1_B；
  50 个 Δ 汇总到重复级（每重复 5 折取均值 → 10 个值），Wilcoxon 符号秩检验；
  同时报告 50 折 Δ 的均值±sd、中位、Δ>0 比例。
口径声明：显著声明 = 论文中据 fixed/5fold 报告为显著的对偶比较；复核只看相应任务。
输出：data_checklist/v58_repcv_recheck_all.csv + 控制台结论
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent / 'data_checklist'
BASELINES = ['A2-visual4', 'B1-A3+声学', 'B2-A3+生理', 'B3-A3+声学+生理',
             'S0-maedfer_dfew', 'S1-hsem_emb']
# 待复核声明（v50 配对分析 sig_ci=True 且属六个主基线者；固定/5fold 均映射到同一任务复核）
CLAIMS = [
    # (B 方法, 任务, A 基线列表)
    ('GenLie', 'T1', BASELINES),
    ('GenLie', 'T2', ['B1-A3+声学', 'B3-A3+声学+生理', 'S0-maedfer_dfew']),
    ('GenLie', 'CSvsZQ', BASELINES),
    ('PECL', 'T2', ['B1-A3+声学', 'B3-A3+声学+生理', 'S0-maedfer_dfew']),
    ('AFFAKT', 'T1', BASELINES),
    ('AFFAKT', 'T2', ['S1-hsem_emb']),
    ('AFFAKT', 'CSvsZQ', ['A2-visual4', 'B1-A3+声学', 'B2-A3+生理', 'B3-A3+声学+生理', 'S0-maedfer_dfew']),
    ('AFFAKT', 'ZQvsJQ', BASELINES),
]
MIN_COMMON = 10

def load_B_oof(method, task):
    """返回 { (r,k): (names, y) } 及 prob；缺失返回 None"""
    out = {}
    for r in range(10):
        for k in range(5):
            p = ROOT / 'repcv_oof' / f'{method}_{task}_repcv_r{r}f{k}_seed42.npz'
            if not p.exists():
                return None
            z = np.load(p, allow_pickle=True)
            out[(r, k)] = (z['names'].astype(str), z['y'].astype(int),
                           z['prob'].astype(float))
    return out

def load_A(cfg, task):
    p = ROOT / 'repcv_baselines' / f'{cfg}_{task}.npz'
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return dict(names=z['names'].astype(str), y=z['y'].astype(int),
                pred=z['pred'])

rows = []
for method, task, baselines in CLAIMS:
    B = load_B_oof(method, task)
    if B is None:
        print(f'!! 缺 {method}/{task} OOF', flush=True)
        continue
    for cfg in baselines:
        A = load_A(cfg, task)
        if A is None:
            print(f'!! 缺基线 {cfg}/{task}', flush=True)
            continue
        aidx = {n: i for i, n in enumerate(A['names'])}
        deltas, f1as, f1bs, ncs = [], [], [], []
        for (r, k), (bn, by, bp) in B.items():
            bidx = {n: i for i, n in enumerate(bn)}
            common = [n for n in bn if n in aidx]
            # A 侧须为该划分的测试样本
            ai = [aidx[n] for n in common]
            bi = [bidx[n] for n in common]
            te_mask = A['pred'][r * 5 + k, ai] >= 0
            ai = [a for a, m in zip(ai, te_mask) if m]
            bi = [b for b, m in zip(bi, te_mask) if m]
            if len(ai) < MIN_COMMON:
                continue
            ya = A['y'][ai]
            yb = by[bi]
            assert (ya == yb).all(), f'标签不一致 {cfg} vs {method} {task} r{r}f{k}'
            pa = A['pred'][r * 5 + k, ai]
            pb = bp[bi].argmax(1)
            fa = f1_score(ya, pa, average='macro')
            fb = f1_score(yb, pb, average='macro')
            deltas.append(fa - fb); f1as.append(fa); f1bs.append(fb); ncs.append(len(ai))
        deltas = np.array(deltas)
        rep_means = np.array([deltas[r * 5:(r + 1) * 5].mean() for r in range(10)
                              if len(deltas) >= (r + 1) * 5])
        stat, p = (wilcoxon(rep_means) if len(rep_means) >= 6
                   and not np.allclose(rep_means, 0) else (np.nan, np.nan))
        rows.append(dict(B=method, task=task, A=cfg,
                         n_splits=len(deltas), n_common_med=int(np.median(ncs)),
                         f1_A=np.mean(f1as), f1_B=np.mean(f1bs),
                         d_mean=deltas.mean(), d_sd=deltas.std(),
                         d_med=np.median(deltas),
                         frac_pos=(deltas > 0).mean(),
                         rep_means=';'.join(f'{x:.4f}' for x in rep_means),
                         wilcoxon_p=p,
                         verdict=('复核通过(A>B)' if (p == p and p < 0.05 and deltas.mean() > 0)
                                  else ('复核通过(A<B)' if (p == p and p < 0.05)
                                        else '复核不支持显著差异'))))
        print(f'{method}/{task} vs {cfg}: Δ={deltas.mean():+.4f}±{deltas.std():.4f} '
              f'med={np.median(deltas):+.4f} pos={(deltas > 0).mean():.2f} '
              f'wilcoxon_p={p:.4f} ({rows[-1]["verdict"]})', flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / 'v58_repcv_recheck_all.csv', index=False, encoding='utf-8-sig')
print('\n保存 data_checklist/v58_repcv_recheck_all.csv', flush=True)
print(df[['B', 'task', 'A', 'd_mean', 'd_sd', 'frac_pos', 'wilcoxon_p', 'verdict']]
      .to_string(index=False), flush=True)
