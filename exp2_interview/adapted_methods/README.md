# adapted_methods — domain-adaptation / pseudo-label methods (GenLie / PECL / AFFAKT)

Bottom line (repcv 10x5 final, `results/exp2_interview/repcv_final_10x5.csv`):
GenLie collapses (balAcc ~0.5), PECL only ties on T1, AFFAKT lags on all tasks;
none beats the frozen-feature + shallow-probe baselines.

- `genlie/`: `extract_genlie_v50a.py` (source features) -> `train_genlie_v50b.py`;
  `run_genlie_parallel.sh` (multi-GPU, four tasks).
- `pecl/`: `gen_pecl_protocols_v49.py` (protocol generation) -> `train_pecl_v49.py`.
- `affakt/`: `extract_ferv39k_source_v51d.py` (FERV39K source domain) ->
  `merge_ferv39k_hdf5_v51e.py` -> `train_affakt_v51b.py` / `train_affakt_v51e.py`;
  `launch_v51d.sh` / `launch_v51e_train.sh` / `launch_v57.sh` are launch scripts.
