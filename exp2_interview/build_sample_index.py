#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成训练用样本索引：视频 × 被试 × 策略 × 模态 × 标注区间。"""
import csv, re, json
from collections import defaultdict

STRAT = {'诚实': 'CS', '说假话欺骗': 'JQ', '说真话欺骗': 'ZQ', '静息': 'JX'}
STRAT_R = {v: k for k, v in STRAT.items()}
MOD = {'动态不说话': 'expression', '动态说话': 'all', '静态图片': 'static'}

# ---------- 1. 解析视频路径 ----------
videos = []
unparsed = []
for r in csv.DictReader(open('video_manifest.csv', encoding='utf-8-sig')):
    p = r['path']
    m = re.match(r'^17-78/(\d+)/(\d+)-(CS|JQ|ZQ|JX)-(all|expression|voice)/', p)
    if m:
        videos.append({'path': p, 'sid': int(m.group(1)), 'code': m.group(3),
                       'suffix': m.group(4), 'layout': '17-78',
                       'duration': float(r['duration_s']), 'size': int(r['size_bytes']),
                       'frames': int(r['frames'])})
        continue
    m = re.match(r'^1-16/(\d{3})/(\d+)-(CS|JQ|ZQ|JX)-(all|expression)\.avi$', p)
    if m:
        videos.append({'path': p, 'sid': int(m.group(2)), 'code': m.group(3),
                       'suffix': m.group(4), 'layout': '1-16',
                       'duration': float(r['duration_s']), 'size': int(r['size_bytes']),
                       'frames': int(r['frames'])})
        continue
    unparsed.append(p)

print(f'视频解析: {len(videos)} 个成功, {len(unparsed)} 个未识别')
for p in unparsed: print('  未识别:', p)

# ---------- 2. 加载标注 ----------
ann = list(csv.DictReader(open('annotations_unified.csv', encoding='utf-8-sig')))
ann_by_key = defaultdict(list)
skipped = 0
for r in ann:
    code = STRAT.get(r['strategy'])
    sfx = MOD.get(r['modality'])
    if not code or not sfx:
        skipped += 1
        continue
    ann_by_key[(int(r['subject_id']), code, sfx)].append({
        't_start': r['t_start'], 't_end': r['t_end'],
        'au': r['au_list'], 'au_intensity': r['au_intensity'],
        'gaze_au': r['gaze_au'], 'head_au': r['head_au'],
        'valence': r['valence'], 'emotion': r['emotion'],
        'expr_intensity': r['expr_intensity'],
        'experiment': r['source_file'], 'annotator': r['annotator_sheet']})
print(f'标注: {len(ann)} 条, 跳过(无法映射) {skipped} 条')

# ---------- 3. join ----------
n_with_ann = 0
out_rows = []
for v in sorted(videos, key=lambda x: (x['sid'], x['code'], x['suffix'])):
    anns = ann_by_key.get((v['sid'], v['code'], v['suffix']), [])
    # 主标注 = 与布局对应实验的标注；若该实验没有（如被试2-5无实验一标注），回退到另一实验
    if v['layout'] == '17-78':
        primary = [a for a in anns if a['experiment'] == '实验二76人'] or \
                  [a for a in anns if a['experiment'] == '实验一40人']
    else:
        primary = [a for a in anns if a['experiment'] == '实验一40人'] or \
                  [a for a in anns if a['experiment'] == '实验二76人']
    extra = [a for a in anns if a not in primary]
    if primary: n_with_ann += 1
    intervals = [[a['t_start'], a['t_end']] for a in primary if a['t_start'] not in ('', 'None') and a['t_end'] not in ('', 'None')]
    out_rows.append({
        'video_path': v['path'], 'subject_id': v['sid'],
        'strategy': STRAT_R[v['code']], 'strategy_code': v['code'],
        'modality': v['suffix'], 'layout': v['layout'],
        'duration_s': v['duration'], 'frames': v['frames'], 'size_bytes': v['size'],
        'n_ann_segments': len(primary), 'n_ann_segments_other_exp': len(extra),
        'ann_intervals_s': json.dumps(intervals, ensure_ascii=False),
        'has_physio': '1' if v['layout'] == '17-78' else '0'})

with open('sample_index.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)
print(f'\n已写出 sample_index.csv: {len(out_rows)} 个视频样本')
print(f'其中有主标注的: {n_with_ann} 个; 无标注的: {len(out_rows)-n_with_ann} 个')

# ---------- 4. 覆盖度统计 ----------
print('\n=== 按布局 × 策略 × 模态的样本数 ===')
cnt = defaultdict(int)
for r in out_rows:
    cnt[(r['layout'], r['strategy_code'], r['modality'])] += 1
for k in sorted(cnt): print(f'  {k}: {cnt[k]}')

print('\n=== 无主标注的视频（前15个）===')
n = 0
for r in out_rows:
    if r['n_ann_segments'] == 0:
        print(f"  {r['video_path']}"); n += 1
        if n >= 15: break
print(f'  ... 共 {sum(1 for r in out_rows if r["n_ann_segments"]==0)} 个')

# ---------- 5. 标注区间越界复核（全量，正确映射） ----------
n_over = 0
for r in out_rows:
    for iv in json.loads(r['ann_intervals_s']):
        try:
            if float(iv[1]) > r['duration_s'] + 0.5:
                n_over += 1
                print(f"越界: {r['video_path']} 标注至 {iv[1]}s, 视频 {r['duration_s']}s")
        except (TypeError, ValueError):
            pass
print(f'\n标注区间越界总数: {n_over}')

# ---------- 6. 每被试视频完整度 ----------
print('\n=== 视频数不足7个的受试者（17-78布局）===')
per_sub = defaultdict(int)
for r in out_rows:
    if r['layout'] == '17-78': per_sub[r['subject_id']] += 1
for sid in sorted(per_sub):
    if per_sub[sid] != 7: print(f'  被试 {sid}: {per_sub[sid]} 个')
