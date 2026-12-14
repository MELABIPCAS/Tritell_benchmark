#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v49 data preparation: PECL protocol CSV generation (adapted to this dataset)
- segment universe: segments with modality=='all' in videomae_seg_meta.csv (same-session speaking videos, audio-visual synchronized)
- file naming: {trial}__{seg} (corresponds to face_crops_224/{trial}/{seg}/; audio sliced online)
- tasks: T1 (truth=CS / deception=ZQ|JQ), T2 (CS/ZQ/JQ 3-class, adaptation extension),
        CSvsZQ（truth=CS / deception=ZQ）、ZQvsJQ（truth=ZQ / deception=JQ）
- splits: split_fixed (train/test), split_5fold (fold1..5), subject-level frozen
output: pecl_protocols/{task}/{proto}__{train|test|fold{k}tr|fold{k}te}.csv
"""
import csv
from pathlib import Path

ROOT = Path('.')
OUT = ROOT / 'pecl_protocols'
OUT.mkdir(exist_ok=True)

segs = list(csv.DictReader(open(ROOT / 'videomae_seg_meta.csv', encoding='utf-8-sig')))
split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(ROOT / 'split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(ROOT / 'split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

# all-condition only (same speaking video)
rows = []
for r in segs:
    if r['modality'] != 'all':
        continue
    sid = int(r['subject_id'])
    trial = f"{sid}-{r['strategy_code']}-{r['modality']}"
    name = f"{trial}__{r['seg_id'].split('/')[-1]}"
    rows.append(dict(sid=sid, code=r['strategy_code'], name=name))
print('all-condition segments:', len(rows))

TASKS = {
    'T1': lambda c: ('truth' if c == 'CS' else 'deception', 2),
    'T2': lambda c: (c, None),                       # 3-class; labels are CS/ZQ/JQ directly
    'CSvsZQ': lambda c: ('truth' if c == 'CS' else 'deception', ('CS', 'ZQ')),
    'ZQvsJQ': lambda c: ('truth' if c == 'ZQ' else 'deception', ('ZQ', 'JQ')),
}

def write_csv(path, items, task):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['file_name', 'label'])
        for it in items:
            label, _ = TASKS[task](it['code'])
            w.writerow([it['name'], label])

for task, fn in TASKS.items():
    tdir = OUT / task
    tdir.mkdir(exist_ok=True)
    sub = rows
    pair = fn('CS')[1] if task in ('CSvsZQ', 'ZQvsJQ') else None
    if pair:
        sub = [r for r in rows if r['code'] in pair]
    # fixed
    tr = [r for r in sub if split_fixed.get(r['sid']) == 'train']
    te = [r for r in sub if r['sid'] in split_fixed and split_fixed[r['sid']] == 'test']
    write_csv(tdir / 'fixed__train.csv', tr, task)
    write_csv(tdir / 'fixed__test.csv', te, task)
    # 5fold
    for k in K5:
        trk = [r for r in sub if folds_5.get(r['sid'], -1) != k]
        tek = [r for r in sub if folds_5.get(r['sid'], -1) == k]
        write_csv(tdir / f'fold{k}__train.csv', trk, task)
        write_csv(tdir / f'fold{k}__test.csv', tek, task)
    print(f'{task}: n={len(sub)} fixed tr/te={len(tr)}/{len(te)}')

print('GEN_PROTOCOLS_DONE')
