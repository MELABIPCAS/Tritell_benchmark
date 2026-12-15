#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v57: AFFAKT (official FERV39k source version) 10x5 repeated-CV verification on four tasks (second stage of the two-stage gate)
verification targets: all CI-significant claims of AFFAKT against the six main baselines in the v56 pairwise analysis
(T1 lags A2/B1/B2/B3/S1+S0 (5fold), CSvsZQ lags A2/B1 (+fixed B2/B3/S0),
 ZQvsJQ 5fold lags the six baselines, T2 5fold leads S1).
splits shared with v52/v53: repcv_partitions.json (seed 9100+r).
reuse v51e's model/dataset/training (run_split), 20 epochs, seed 42.
output: /home/lijt/affakt/oof_official/AFFAKT_{task}_repcv:r{R}f{K}_seed42.npz
ends with AFFAKT_REPCV_DONE
usage: venv/bin/python train_affakt_repcv_v57.py --task T1
"""
import os, sys, csv, json, argparse
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1] / 'adapted_methods' / 'affakt'
import importlib.util
_spec = importlib.util.spec_from_file_location('v51e', MODEL_DIR / 'train_affakt_v51e.py')
v51e = importlib.util.module_from_spec(_spec)
_orig_argv = sys.argv
sys.argv = ['x']
_spec.loader.exec_module(v51e)
sys.argv = _orig_argv
# DataLoader spawn subprocesses cannot pickle DC in an importlib dynamic module -> use the same-named class in an importable module
sys.path.insert(0, str(MODEL_DIR))
import affakt_dc
v51e.DC = affakt_dc.DC

PART_F = Path(__file__).resolve().with_name('repcv_partitions.json')
ALL_SIDS = list(range(17, 79))
TMP = Path('/home/lijt/affakt/repcv_csv')
TMP.mkdir(parents=True, exist_ok=True)
NCLASS = {'T1': 2, 'T2': 3, 'CSvsZQ': 2, 'ZQvsJQ': 2}

def get_partitions():
    parts = json.loads(PART_F.read_text(encoding='utf-8'))
    return {int(r): [set(ids) for ids in folds] for r, folds in parts.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=str, required=True)
    args = ap.parse_args()
    task = args.task
    parts = get_partitions()
    # task full set = union of test sets in the existing 5fold protocol CSVs (with labels)
    universe = {}
    for k in range(5):
        for r_ in csv.DictReader(open(v51e.PROTO / task / f'fold{k}__test.csv', encoding='utf-8')):
            universe[r_['file_name']] = r_['label']
    print(f'{task} universe: {len(universe)}', flush=True)
    by_sid = {}
    for name, lab in universe.items():
        sid = v51e.segs_meta[name][4]
        by_sid.setdefault(sid, []).append((name, lab))
    for r in range(10):
        for k in range(5):
            outp = v51e.OOF / f'AFFAKT_{task}_repcv:r{r}f{k}_seed42.npz'
            if outp.exists():
                continue
            te_s = parts[r][k]
            tr_p, te_p = TMP / f'{task}_r{r}f{k}_train.csv', TMP / f'{task}_r{r}f{k}_test.csv'
            for p, keep in ((tr_p, lambda s: s not in te_s), (te_p, lambda s: s in te_s)):
                with open(p, 'w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f); w.writerow(['file_name', 'label'])
                    for sid in sorted(by_sid):
                        if keep(sid):
                            for name, lab in by_sid[sid]:
                                w.writerow([name, lab])
            v51e.run_split(task, f'repcv:r{r}f{k}', str(tr_p), str(te_p),
                           NCLASS[task], 42, 20)
        print(f'{task} rep{r} done', flush=True)
    print('AFFAKT_REPCV_DONE', flush=True)

if __name__ == '__main__':
    main()
