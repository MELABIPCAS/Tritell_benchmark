# adapted_methods — domain-adaptation / pseudo-label methods (GenLie / PECL / AFFAKT)

In [10 × 5-fold cross-validation](../../results/exp2_interview/repcv_final_10x5.csv), PECL achieved the highest mean macro-F1 on T1 (0.540). B3 led T2 (0.386), T3 (0.618) and T4 (0.601). These are descriptive comparisons. See the [reproduction notes](../README.md) for script coverage.

- `genlie/`: `extract_genlie_v50a.py` (source features) -> `train_genlie_v50b.py`;
  `run_genlie_parallel.sh` (multi-GPU, four tasks).
- `pecl/`: `gen_pecl_protocols_v49.py` (protocol generation) -> `train_pecl_v49.py`.
- `affakt/`: `extract_ferv39k_source_v51d.py` (FERV39K source domain) ->
  `merge_ferv39k_hdf5_v51e.py` -> `train_affakt_v51b.py` / `train_affakt_v51e.py`;
  `launch_v51d.sh` / `launch_v51e_train.sh` / `launch_v57.sh` are launch scripts.
