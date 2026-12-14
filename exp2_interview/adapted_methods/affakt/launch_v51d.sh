#!/bin/bash
cd /home/lijt
pgrep -f 'extract_ferv39k_source_v51[d]' | while read p; do kill -9 "$p" 2>/dev/null; done
sleep 2
for w in 0 1 2 3 4 5 6 7; do
  nohup env CUDA_VISIBLE_DEVICES=$w ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python extract_ferv39k_source_v51d.py 0 $w 8 > /home/lijt/v51d_extract_w$w.log 2>&1 &
done
sleep 12
grep -h 'clips=' /home/lijt/v51d_extract_w*.log | head -16
