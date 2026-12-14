#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v53：PECL T2 的 10×5 重复 CV 复核（两级门槛第二级）
仅复核 v49 唯一 CI 显著的 5fold 声明（T2 落后 S0-maedfer_dfew）。
划分与 v52 GenLie 复核共用 /home/lijt/repcv_partitions.json（seed 9100+r）。
复用 v49 的模型/数据集/训练（run_split），lr=1e-3、30 epochs、seed 42。
输出：/home/lijt/pecl/oof/PECL_T2_repcv:r{R}f{K}_seed42.npz；结尾 PECL_REPCV_DONE
用法: venv/bin/python train_pecl_repcv_v53.py --range 0-24
"""
import os, sys, csv, json, argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, '/home/lijt')
import importlib.util
_spec = importlib.util.spec_from_file_location('v49', '/home/lijt/train_pecl_v49.py')
v49 = importlib.util.module_from_spec(_spec)
_orig_argv = sys.argv
sys.argv = ['x']
_spec.loader.exec_module(v49)
sys.argv = _orig_argv

PART_F = Path('/home/lijt/repcv_partitions.json')
ALL_SIDS = list(range(17, 79))
TMP = Path('/home/lijt/pecl/repcv_csv')
TMP.mkdir(parents=True, exist_ok=True)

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
    ap.add_argument('--range', type=str, default='0-49',
                    help='拟合序号区间（r*5+k 的扁平索引），含端点')
    args = ap.parse_args()
    parts = get_partitions()
    # T2 全集 = 既有 5fold 协议 CSV 的测试集并集（278 段，含标签）
    universe = {}
    for k in range(5):
        for r_ in csv.DictReader(open(v49.PROTO / 'T2' / f'fold{k}__test.csv', encoding='utf-8')):
            universe[r_['file_name']] = r_['label']
    print('T2 universe:', len(universe), flush=True)
    by_sid = {}
    for name, lab in universe.items():
        sid = v49.segs_meta[name][4]
        by_sid.setdefault(sid, []).append((name, lab))

    i0, i1 = [int(x) for x in args.range.split('-')]
    jobs = [(r, k) for r in range(10) for k in range(5)][i0:i1 + 1]
    for r, k in jobs:
        te_s = parts[r][k]
        tr_p, te_p = TMP / f'r{r}f{k}_train.csv', TMP / f'r{r}f{k}_test.csv'
        for p, keep in ((tr_p, lambda s: s not in te_s), (te_p, lambda s: s in te_s)):
            with open(p, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['file_name', 'label'])
                for sid in sorted(by_sid):
                    if keep(sid):
                        for name, lab in by_sid[sid]:
                            w.writerow([name, lab])
        v49.run_split('T2', f'repcv:r{r}f{k}', str(tr_p), str(te_p),
                      3, 1e-3, 42, 30)
    print('PECL_REPCV_DONE', flush=True)

if __name__ == '__main__':
    main()
