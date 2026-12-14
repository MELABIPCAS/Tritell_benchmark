#!/bin/bash
cd /home/lijt
i=0
for t in T1 T2 CSvsZQ ZQvsJQ; do
  g=$((i+4))
  nohup env CUDA_VISIBLE_DEVICES=$g ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python train_affakt_v51e.py --tasks $t > /home/lijt/v51e_affakt_$t.log 2>&1 &
  i=$((i+1))
done
sleep 5
pgrep -af 'train_affakt_v51[e]' | wc -l
