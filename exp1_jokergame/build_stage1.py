#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验一 阶段一：数据整理与对齐
1) 扫描 experiment_40subjects_faces 三批目录 → exp1_seg_meta.csv（实验二 meta 同构 schema）
2) 解析 exp1_40subjects.xlsx → annotations_exp1.csv（窗口对齐用，不做统计）
3) 冻结 40 人被试级 fixed split + 5fold
输出目录: /home/lijt/exp1/
"""

import os
EXP1_DATA = os.environ.get("EXP1_DATA", "/mnt/disk3/experiment_40subjects_faces")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re, csv, random
import pandas as pd

ROOT = EXP1_DATA
OUT = EXP1_OUT
os.makedirs(OUT, exist_ok=True)

BATCH2CODE = {'honest': 'CS', 'lie_deception': 'JQ', 'truth_deception': 'ZQ'}
BATCH2COND = {'honest': 'C', 'lie_deception': 'J', 'truth_deception': 'Z'}
MOD2DIR = {'dyn_silent': 'D', 'static': 'J', 'dyn_speech': 'S'}
COND_CN = {'C': '诚实', 'J': '说假话欺骗', 'Z': '说真话欺骗'}
MOD_CN = {'静态图片': 'static', '动态不说话': 'dyn_silent', '动态说话': 'dyn_speech'}

# ---------- 1) 文件清单 → meta ----------
rows = []
for batch, code in BATCH2CODE.items():
    cond = BATCH2COND[batch]
    bdir = os.path.join(ROOT, batch)
    for mod, suffix in MOD2DIR.items():
        d = os.path.join(bdir, f'{cond}{suffix}')
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            m = re.match(rf'0{cond}{suffix}(\d+)_', f)
            if not m:
                continue
            sid = int(m.group(1))
            seg_id = f'{sid}-{code}-{mod}/seg0'
            rows.append(dict(seg_id=seg_id, subject_id=sid, strategy_code=code,
                             modality=mod, t_start=0.0, t_end=-1.0,  # 时长由提取脚本回填
                             au_list='', emotion='', valence='', expr_intensity='',
                             experiment='实验一40人', file_path=os.path.join(d, f)))
meta = pd.DataFrame(rows).sort_values(['subject_id', 'strategy_code', 'modality'])
meta.to_csv(f'{OUT}/exp1_seg_meta.csv', index=False, encoding='utf-8-sig')
print('meta rows:', len(meta), '| subjects:', meta.subject_id.nunique())
print(meta.groupby(['strategy_code', 'modality']).size().to_string())

# ---------- 2) 标注解析 ----------
xl = pd.ExcelFile(f'{ROOT}/exp1_40subjects.xlsx')
df = xl.parse('Sheet1')
ann = pd.DataFrame(dict(
    subject_id=df['被试序号'].astype(int),
    strategy_code=df['欺骗策略'].map({'诚实': 'CS', '说假话欺骗': 'JQ', '说真话欺骗': 'ZQ'}),
    modality=df['模态'].map(MOD_CN),
    expr_idx=df['表情序号'], expr_intensity=df['表情强度1-5'],
    au_list=df['表情AU'], au_intensity=df['表情AU强度（序号A-E）'],
    gaze_au=df['视线AU'], head_au=df['头转AU'],
    valence=df['情绪效价'], emotion=df['情绪类别'],
    t_start=df['开始帧'], t_end=df['结束帧'], note=df['备注']))
ann.to_csv(f'{OUT}/annotations_exp1.csv', index=False, encoding='utf-8-sig')
print('annotation rows:', len(ann), '| annotated subjects:', ann.subject_id.nunique())

# ---------- 3) 冻结划分（40 人: 6-45） ----------
sids = sorted(meta.subject_id.unique())
rng = random.Random(42)
sh = sids[:]; rng.shuffle(sh)
fixed = {}
fixed.update({s: 'train' for s in sh[:28]})
fixed.update({s: 'val' for s in sh[28:34]})
fixed.update({s: 'test' for s in sh[34:40]})
pd.DataFrame([dict(subject_id=s, split=fixed[s]) for s in sids]).to_csv(
    f'{OUT}/split_exp1_fixed.csv', index=False, encoding='utf-8-sig')
folds = {}
for i, s in enumerate(sh):
    folds[s] = i % 5
pd.DataFrame([dict(subject_id=s, fold=folds[s]) for s in sids]).to_csv(
    f'{OUT}/split_exp1_5fold.csv', index=False, encoding='utf-8-sig')
print('fixed:', {k: list(v).count(k) for k in ['train', 'val', 'test'] for v in [list(fixed.values())]})
print('fold sizes:', [sum(1 for f in folds.values() if f == k) for k in range(5)])
print('EXP1_STAGE1_DONE')
