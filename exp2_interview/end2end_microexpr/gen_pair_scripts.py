#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate v48 pairwise-task variants from the original training scripts (CSvsZQ / ZQvsJQ only; skip finished T1/T2/emotion)"""
from pathlib import Path

PAIR_TAIL_TENSOR = '''
# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ), reusing run_task and data assembly above ----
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
# ---- v48: pairwise tasks (CSvsZQ / ZQvsJQ) ----
# text prompts reuse existing descriptions: CSvsZQ = HTT vs misleading intent (same as the two T1 classes);
# ZQvsJQ = truthful misleading (social smile) vs lying misleading (suppressed tension) (T2 classes 2/3)
TEXT['CSvsZQ'] = TEXT['T1 binary']
TEXT['ZQvsJQ'] = [TEXT['T2 3-class'][1], TEXT['T2 3-class'][2]]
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
    # (original script, cut marker, output, DONE name, tail template)
    ('train_htnet_v19b.py', 'if DEBUG:', 'train_v48a_htnet_pair.py', 'HTNET', PAIR_TAIL_TENSOR),
    ('train_ststnet_v20a.py', "run_task('T1 binary'", 'train_v48b_ststnet_pair.py', 'STSTNET', PAIR_TAIL_TENSOR),
    ('train_bcdnn_v20b.py', "run_task('T1 binary'", 'train_v48c_bcdnn_pair.py', 'BCDNN', PAIR_TAIL_TENSOR),
    ('train_mmnet_v20c.py', "run_task('T1 binary'", 'train_v48d_mmnet_pair.py', 'MMNET', PAIR_TAIL_TENSOR),
    ('train_fgrl_v20d.py', "run_task('T1 binary'", 'train_v48e_fgrl_pair.py', 'FGRL', PAIR_TAIL_TENSOR),
    ('train_dferclip_v21.py', '# task filter', 'train_v48f_dferclip_pair.py', 'DFERCLIP', PAIR_TAIL_DFERCLIP),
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
