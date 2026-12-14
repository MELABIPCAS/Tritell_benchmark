# adapted_methods —— 域适配 / 伪标签方法（GenLie / PECL / AFFAKT）

结论速览（repcv 10×5 终版，`results/exp2_interview/repcv_final_10x5.csv`）：
GenLie 坍缩（balAcc≈0.5）、PECL 仅 T1 持平、AFFAKT 全任务落后；
三者均不优于冻结特征 + 浅探针基线。

- `genlie/`：`extract_genlie_v50a.py`（源域特征）→ `train_genlie_v50b.py`，
  `run_genlie_parallel.sh`（多卡并行四任务）。
- `pecl/`：`gen_pecl_protocols_v49.py`（协议生成）→ `train_pecl_v49.py`。
- `affakt/`：`extract_ferv39k_source_v51d.py`（FERV39K 源域）→
  `merge_ferv39k_hdf5_v51e.py` → `train_affakt_v51b.py` / `train_affakt_v51e.py`；
  `launch_v51d.sh` / `launch_v51e_train.sh` / `launch_v57.sh` 为启动脚本。
