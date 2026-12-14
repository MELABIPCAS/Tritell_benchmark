#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将两份标注 Excel 清洗为统一 CSV：修时间格式、记录标注者、去重。"""
import zipfile, re, warnings, csv
import xml.etree.ElementTree as ET
import openpyxl

warnings.filterwarnings('ignore')
NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
RNS = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'

def read_sheet_xml(path):
    z = zipfile.ZipFile(path)
    ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        root = ET.fromstring(z.read('xl/sharedStrings.xml'))
        for si in root.findall(NS + 'si'):
            ss.append(''.join(t.text or '' for t in si.iter(NS + 't')))
    wbroot = ET.fromstring(z.read('xl/workbook.xml'))
    rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    rmap = {r.get('Id'): r.get('Target') for r in rels}
    out = {}
    for sh in wbroot.find(NS + 'sheets'):
        name = sh.get('name')
        target = 'xl/' + rmap[sh.get(RNS + 'id')].lstrip('/')
        ws = ET.fromstring(z.read(target))
        rows = []
        for row in ws.find(NS + 'sheetData').findall(NS + 'row'):
            vals = []
            for c in row.findall(NS + 'c'):
                v = c.find(NS + 'v'); t = c.get('t')
                if v is None: vals.append('')
                elif t == 's': vals.append(ss[int(v.text)])
                else: vals.append(v.text or '')
            rows.append(vals)
        out[name] = rows
    return out

def clean_time(x):
    """'‘03.06667' / '’06.83334' / '？' / 0.63333 -> 秒(float) 或 None"""
    if x is None: return None
    s = str(x).strip()
    if s in ('', '？', '?'): return None
    s = re.sub(r"^[^0-9.\-]+", '', s)   # 去掉前导引号等
    s = s.rstrip('’‘\'"')
    try: return round(float(s), 5)
    except ValueError: return None

def norm_subject(x):
    try: return int(float(str(x).strip()))
    except (ValueError, TypeError): return None

FIELDS = ['source_file','annotator_sheet','subject_id','strategy','modality',
          'expr_idx','expr_intensity','au_list','au_intensity','gaze_au','gaze_intensity',
          'head_au','head_intensity','valence','emotion','t_start','t_end','note']

records = []

# ---- 实验一（openpyxl 可读）----
wb = openpyxl.load_workbook('周星辰-实验一40人.xlsx', data_only=True)
for sn in wb.sheetnames:
    ws = wb[sn]
    rows = list(ws.iter_rows(values_only=True))
    for r in rows[1:]:
        if not r or r[0] is None: continue
        sid = norm_subject(r[0])
        if sid is None: continue
        records.append({
            'source_file': '实验一40人', 'annotator_sheet': sn,
            'subject_id': sid, 'strategy': str(r[1] or '').strip(), 'modality': str(r[2] or '').strip(),
            'expr_idx': str(r[3] or '').strip(), 'expr_intensity': str(r[4] or '').strip(),
            'au_list': str(r[5] or '').strip(), 'au_intensity': str(r[6] or '').strip(),
            'gaze_au': str(r[7] or '').strip(), 'gaze_intensity': str(r[8] or '').strip(),
            'head_au': str(r[9] or '').strip(), 'head_intensity': str(r[10] or '').strip(),
            'valence': str(r[11] or '').strip(), 'emotion': str(r[12] or '').strip(),
            't_start': clean_time(r[13] if len(r) > 13 else None),
            't_end': clean_time(r[14] if len(r) > 14 else None),
            'note': str(r[15] or '').strip() if len(r) > 15 else ''})

# ---- 实验二（XML 解析）----
d2 = read_sheet_xml('周星辰实验二76人.xlsx')
for sn, rows in d2.items():
    for r in rows[1:]:
        if not r or not r[0]: continue
        sid = norm_subject(r[0])
        if sid is None: continue
        r = list(r) + [''] * (16 - len(r))
        records.append({
            'source_file': '实验二76人', 'annotator_sheet': sn,
            'subject_id': sid, 'strategy': str(r[1]).strip(), 'modality': str(r[2]).strip(),
            'expr_idx': str(r[3]).strip(), 'expr_intensity': str(r[4]).strip(),
            'au_list': str(r[5]).strip(), 'au_intensity': str(r[6]).strip(),
            'gaze_au': str(r[7]).strip(), 'gaze_intensity': str(r[8]).strip(),
            'head_au': str(r[9]).strip(), 'head_intensity': str(r[10]).strip(),
            'valence': str(r[11]).strip(), 'emotion': str(r[12]).strip(),
            't_start': clean_time(r[13]), 't_end': clean_time(r[14]), 'note': str(r[15]).strip()})

print(f'原始记录数: {len(records)}')

# ---- 去重：除 annotator_sheet 外完全相同的记录 ----
seen = {}
dups = 0
for rec in records:
    key = tuple(str(rec[k]) for k in FIELDS if k != 'annotator_sheet')
    if key in seen:
        dups += 1
        seen[key]['annotator_sheet'] += '|' + rec['annotator_sheet']
    else:
        seen[key] = dict(rec)
clean = list(seen.values())
print(f'完全重复去除: {dups} 条 -> 剩余 {len(clean)} 条')

with open('annotations_unified.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for rec in sorted(clean, key=lambda x: (x['subject_id'], x['source_file'], x['strategy'])):
        w.writerow(rec)
print('已写出 annotations_unified.csv')

# ---- 快速统计 ----
from collections import Counter
print('\n按 sheet 覆盖的被试范围:')
cov = {}
for rec in clean:
    key = (rec['source_file'], rec['annotator_sheet'])
    cov.setdefault(key, set()).add(rec['subject_id'])
for k, v in sorted(cov.items()):
    print(f'  {k[0]} / {k[1]}: {len(v)} 人, 编号 {min(v)}-{max(v)}')
print('\n字段缺失统计:')
for fld in ['au_list', 't_start', 't_end', 'valence', 'emotion']:
    miss = sum(1 for r in clean if not str(r[fld]).strip() or str(r[fld]).strip() in ('？', '?', 'None'))
    print(f'  {fld}: 缺失 {miss}/{len(clean)}')
