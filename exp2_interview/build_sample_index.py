#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the sample index for training: video x subject x strategy x modality x annotated interval."""
import csv, re, json
from collections import defaultdict

STRAT = {'honest truth-telling': 'CS', 'falsehood-based deception': 'JQ', 'deceptive truth-telling': 'ZQ', 'rest': 'JX'}
STRAT_R = {v: k for k, v in STRAT.items()}
MOD = {'dynamic silent': 'expression', 'dynamic speaking': 'all', 'static image': 'static'}

# ---------- 1. resolve video paths ----------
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

print(f'video parsing: {len(videos)} succeeded, {len(unparsed)} unrecognized')
for p in unparsed: print('  unrecognized:', p)

# ---------- 2. load annotations ----------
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
print(f'annotations: {len(ann)} rows, skipped (unmappable) {skipped}')

# ---------- 3. join ----------
n_with_ann = 0
out_rows = []
for v in sorted(videos, key=lambda x: (x['sid'], x['code'], x['suffix'])):
    anns = ann_by_key.get((v['sid'], v['code'], v['suffix']), [])
    # primary annotation = the annotation of the experiment matching the layout; if missing (e.g. subjects 2-5 have no Exp1 annotation), fall back to the other experiment
    if v['layout'] == '17-78':
        primary = [a for a in anns if a['experiment'] == 'exp2_76subjects'] or \
                  [a for a in anns if a['experiment'] == 'exp1_40subjects']
    else:
        primary = [a for a in anns if a['experiment'] == 'exp1_40subjects'] or \
                  [a for a in anns if a['experiment'] == 'exp2_76subjects']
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
print(f'\nsample_index.csv written: {len(out_rows)} video samples')
print(f'with primary annotation: {n_with_ann}; without annotation: {len(out_rows)-n_with_ann}')

# ---------- 4. coverage statistics ----------
print('\n=== sample counts by layout x strategy x modality ===')
cnt = defaultdict(int)
for r in out_rows:
    cnt[(r['layout'], r['strategy_code'], r['modality'])] += 1
for k in sorted(cnt): print(f'  {k}: {cnt[k]}')

print('\n=== videos without primary annotation (first 15) ===')
n = 0
for r in out_rows:
    if r['n_ann_segments'] == 0:
        print(f"  {r['video_path']}"); n += 1
        if n >= 15: break
print(f'  ... {sum(1 for r in out_rows if r["n_ann_segments"]==0)} in total')

# ---------- 5. out-of-range re-check of annotation intervals (full set, correct mapping) ----------
n_over = 0
for r in out_rows:
    for iv in json.loads(r['ann_intervals_s']):
        try:
            if float(iv[1]) > r['duration_s'] + 0.5:
                n_over += 1
                print(f"out of range: {r['video_path']} annotated to {iv[1]}s, video {r['duration_s']}s")
        except (TypeError, ValueError):
            pass
print(f'\ntotal out-of-range annotation intervals: {n_over}')

# ---------- 6. per-subject video completeness ----------
print('\n=== subjects with fewer than 7 videos (17-78 layout) ===')
per_sub = defaultdict(int)
for r in out_rows:
    if r['layout'] == '17-78': per_sub[r['subject_id']] += 1
for sid in sorted(per_sub):
    if per_sub[sid] != 7: print(f'  subject {sid}: {per_sub[sid]} items')
