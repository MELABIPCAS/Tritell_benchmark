#!/bin/bash
cd /home/lijt
CUDA_VISIBLE_DEVICES=2 nohup ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python -u train_genlie_v50b.py --tasks T1 > /home/lijt/v50_genlie_train_T1.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 nohup ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python -u train_genlie_v50b.py --tasks T2 > /home/lijt/v50_genlie_train_T2.log 2>&1 &
CUDA_VISIBLE_DEVICES=4 nohup ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python -u train_genlie_v50b.py --tasks CSvsZQ > /home/lijt/v50_genlie_train_CSvsZQ.log 2>&1 &
CUDA_VISIBLE_DEVICES=5 nohup ${DECEPTION_HOME:-/home/lijt/deception_work}/venv/bin/python -u train_genlie_v50b.py --tasks ZQvsJQ > /home/lijt/v50_genlie_train_ZQvsJQ.log 2>&1 &
sleep 2
pgrep -cf train_genlie_v50b
