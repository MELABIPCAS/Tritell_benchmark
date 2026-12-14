#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse the three v48 training logs -> data_checklist/v48_pair_e2e.csv"""
import re
import pandas as pd

rows = []
pat = re.compile(r'\[(\S+)/(CSvsZQ|ZQvsJQ)/(fixed|5fold)\] n=(\d+) acc=([\d.]+)±([\d.]+) F1=([\d.]+)±([\d.]+)')
for f in ['data_checklist/v48a_htnet_pair.log', 'data_checklist/v48_queue_a.log',
          'data_checklist/v48_queue_b.log']:
    for line in open(f, encoding='utf-8', errors='ignore'):
        m = pat.search(line)
        if m:
            rows.append(dict(method=m.group(1), task=m.group(2), proto=m.group(3),
                             n=int(m.group(4)), acc=float(m.group(5)), acc_sd=float(m.group(6)),
                             f1=float(m.group(7)), f1_sd=float(m.group(8))))
df = pd.DataFrame(rows).drop_duplicates()
df.to_csv('data_checklist/v48_pair_e2e.csv', index=False, encoding='utf-8-sig')
print(df.to_string(index=False))
print('rows:', len(df))
