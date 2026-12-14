#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v52：GenLie 10×5 重复 CV 复核（两级门槛第二级）
对 v50b 的 5fold 显著落后声明做划分稳健性验证：10 个重复 × 5 折被试级随机划分，
划分由统一生成器产生（seed 9100+r，存 /home/lijt/repcv_partitions.json，
PECL/基线复核共用同一套）。每拟合 seed=42、300 epochs，协议同 v50b。
输出：/home/lijt/genlie/oof/GenLie_{task}_repcv:r{R}f{K}_seed42.npz；结尾 GENLIE_REPCV_DONE
用法: venv/bin/python train_genlie_repcv_v52.py --tasks T1 [--repeats 0-9]
"""
import os, sys, json, argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, '/home/lijt')
import importlib.util
_spec = importlib.util.spec_from_file_location('v50b', '/home/lijt/train_genlie_v50b.py')
v50b = importlib.util.module_from_spec(_spec)
_orig_argv = sys.argv                 # exec_module 期间屏蔽 argv，随后恢复
sys.argv = ['x']
_spec.loader.exec_module(v50b)
sys.argv = _orig_argv

PART_F = Path('/home/lijt/repcv_partitions.json')
ALL_SIDS = list(range(17, 79))       # 62 名被试

def get_partitions():
    if PART_F.exists():
        return {int(r): [set(c) for c in v]
                for r, v in json.load(open(PART_F)).items()}
    parts = {}
    for r in range(10):
        rng = np.random.default_rng(9100 + r)
        perm = rng.permutation(ALL_SIDS).tolist()
        parts[r] = [sorted(perm[i::5]) for i in range(5)]
    json.dump({str(r): parts[r] for r in parts}, open(PART_F, 'w'))
    return {int(r): [set(c) for c in parts[r]] for r in range(10)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=str, default='T1')
    ap.add_argument('--repeats', type=str, default='0-9')
    args = ap.parse_args()
    parts = get_partitions()
    r0, r1 = [int(x) for x in args.repeats.split('-')]
    NCLASS = {'T1': 2, 'T2': 3, 'CSvsZQ': 2, 'ZQvsJQ': 2}
    for task in args.tasks.split(','):
        pair = v50b.PAIRS.get(task)
        sub = [s for s in v50b.samples if pair is None or s['code'] in pair]
        for s in sub:
            if task == 'T1':
                s['y'] = v50b.LABEL2[s['code']]
            elif task == 'T2':
                s['y'] = v50b.LABEL3[s['code']]
            else:
                s['y'] = 0 if s['code'] == pair[0] else 1
        for r in range(r0, r1 + 1):
            for k in range(5):
                te_s = parts[r][k]
                tr_s = set(ALL_SIDS) - te_s
                tr_items = [s for s in sub if s['sid'] in tr_s]
                te_items = [s for s in sub if s['sid'] in te_s]
                v50b.run_split(task, f'repcv:r{r}f{k}', tr_items, te_items,
                               NCLASS[task], 42)
    print('GENLIE_REPCV_DONE', flush=True)

if __name__ == '__main__':
    main()
