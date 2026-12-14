#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从原训练脚本生成 v48 配对任务变体（仅 CSvsZQ / ZQvsJQ，跳过已完成的 T1/T2/情绪）"""
from pathlib import Path

PAIR_TAIL_TENSOR = '''
# ---- v48：配对任务（CSvsZQ / ZQvsJQ），复用上方 run_task 与数据装配 ----
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    X_all, samples_all = X, samples
    X, samples = X_all[idx], [samples_all[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    X, samples = X_all, samples_all

print('\\n{DONE}_PAIR_DONE', flush=True)
'''

PAIR_TAIL_DFERCLIP = '''
# ---- v48：配对任务（CSvsZQ / ZQvsJQ）----
# 文本提示复用既有描述：CSvsZQ=诚实 vs 误导意图（同 T1 两类）；
# ZQvsJQ=说真话误导（社会性微笑）vs 说假话误导（压抑紧绷）（T2 第 2/3 类）
TEXT['CSvsZQ'] = TEXT['T1二分类']
TEXT['ZQvsJQ'] = [TEXT['T2三分类'][1], TEXT['T2三分类'][2]]
for pair_name, (ca, cb) in [('CSvsZQ', ('CS', 'ZQ')), ('ZQvsJQ', ('ZQ', 'JQ'))]:
    idx = [i for i, s in enumerate(samples) if s['code'] in (ca, cb)]
    samples_bak = samples
    samples = [samples_bak[i] for i in idx]
    print(f'{pair_name} subset n={len(samples)}', flush=True)
    run_task(pair_name, [0 if s['code'] == ca else 1 for s in samples], 2)
    samples = samples_bak

print('\\nDFERCLIP_PAIR_DONE', flush=True)
'''

JOBS = [
    # (原脚本, 切割标记, 输出, DONE 名, 尾部模板)
    ('train_htnet_v19b.py', 'if DEBUG:', 'train_v48a_htnet_pair.py', 'HTNET', PAIR_TAIL_TENSOR),
    ('train_ststnet_v20a.py', "run_task('T1二分类'", 'train_v48b_ststnet_pair.py', 'STSTNET', PAIR_TAIL_TENSOR),
    ('train_bcdnn_v20b.py', "run_task('T1二分类'", 'train_v48c_bcdnn_pair.py', 'BCDNN', PAIR_TAIL_TENSOR),
    ('train_mmnet_v20c.py', "run_task('T1二分类'", 'train_v48d_mmnet_pair.py', 'MMNET', PAIR_TAIL_TENSOR),
    ('train_fgrl_v20d.py', "run_task('T1二分类'", 'train_v48e_fgrl_pair.py', 'FGRL', PAIR_TAIL_TENSOR),
    ('train_dferclip_v21.py', '# 任务过滤器', 'train_v48f_dferclip_pair.py', 'DFERCLIP', PAIR_TAIL_DFERCLIP),
]

for src, marker, out, done, tail in JOBS:
    text = Path(src).read_text(encoding='utf-8')
    pos = text.find(marker)
    assert pos > 0, f'{src}: marker not found: {marker}'
    head = text[:pos]
    new = head + tail.replace('{DONE}', done)
    Path(out).write_text(new, encoding='utf-8')
    print(f'{out}: {len(new)} bytes')
print('GEN_DONE')
