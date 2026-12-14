#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Annotator agreement analysis: compare emotion-category agreement and AU-set Jaccard over the doubly-annotated id range."""
import csv, re
from collections import defaultdict

rows = list(csv.DictReader(open('annotations_unified.csv', encoding='utf-8-sig')))

# use only single-annotator sheets (exclude "merged" and joint names produced by deduplication)
annotators = ['6-25 Liu', '6-25 Mei', '26-40 Meng', '36-45 Cao', '26-35,41-45 Cai']
rows = [r for r in rows if r['source_file'] == 'exp1_40subjects' and r['annotator_sheet'] in annotators]

def au_set(s):
    return set(re.findall(r'\d+', s or ''))

groups = defaultdict(dict)
for r in rows:
    if int(r['subject_id']) < 6:  # exclude the example row of subject 1
        continue
    key = (r['subject_id'], r['strategy'], r['modality'])
    groups[key].setdefault(r['annotator_sheet'], []).append(r)

pairs = [('6-25 Liu', '6-25 Mei'), ('26-40 Meng', '26-35,41-45 Cai'),
         ('26-40 Meng', '36-45 Cao'), ('36-45 Cao', '26-35,41-45 Cai')]

print(f"{'annotator pair':<26}{'shared groups':>7}{'seg-count match':>9}{'emotion agree':>12}{'AU Jaccard':>12}")
for a, b in pairs:
    n_groups = n_match = n_emo = n_emo_hit = 0
    jacs = []
    for key, per in groups.items():
        if a in per and b in per:
            la, lb = per[a], per[b]
            n_groups += 1
            if len(la) == len(lb):
                n_match += 1
                for ra, rb in zip(la, lb):
                    if ra['emotion'] and rb['emotion']:
                        n_emo += 1
                        n_emo_hit += (ra['emotion'] == rb['emotion'])
                    sa, sb = au_set(ra['au_list']), au_set(rb['au_list'])
                    if sa or sb:
                        jacs.append(len(sa & sb) / len(sa | sb))
    emo_rate = f'{n_emo_hit}/{n_emo} ({n_emo_hit/n_emo:.0%})' if n_emo else 'N/A'
    jac = f'{sum(jacs)/len(jacs):.3f} (n={len(jacs)})' if jacs else 'N/A'
    print(f'{a} vs {b:<18}{n_groups:>6}{n_match:>9}{emo_rate:>16}{jac:>18}')
