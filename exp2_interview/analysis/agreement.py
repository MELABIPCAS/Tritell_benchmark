#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标注者一致性分析：双人标注的编号区间上比较情绪类别一致率与 AU 集合 Jaccard。"""
import csv, re
from collections import defaultdict

rows = list(csv.DictReader(open('annotations_unified.csv', encoding='utf-8-sig')))

# 只用单人标注者 sheet（排除"合并"及去重产生的联合名）
annotators = ['6-25刘', '6-25美', '26-40梦', '36-45曹', '26-35、41-45蔡']
rows = [r for r in rows if r['source_file'] == '实验一40人' and r['annotator_sheet'] in annotators]

def au_set(s):
    return set(re.findall(r'\d+', s or ''))

groups = defaultdict(dict)
for r in rows:
    if int(r['subject_id']) < 6:  # 排除被试1的示例行
        continue
    key = (r['subject_id'], r['strategy'], r['modality'])
    groups[key].setdefault(r['annotator_sheet'], []).append(r)

pairs = [('6-25刘', '6-25美'), ('26-40梦', '26-35、41-45蔡'),
         ('26-40梦', '36-45曹'), ('36-45曹', '26-35、41-45蔡')]

print(f"{'标注者对':<26}{'共同组数':>7}{'片段数一致':>9}{'情绪一致率':>12}{'AU Jaccard':>12}")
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
