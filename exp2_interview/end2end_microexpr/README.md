# end2end_microexpr —— 端到端微表情六方法（v48 pair 协议）

方法：HTNet、STSTNet、BDCNN、MMNet、FGRL、DFER-CLIP。
结论：六方法均不优于冻结特征 + 浅探针；最优为 HTNet ZQvsJQ fixed **.569**
（旧值 .577 / .687 已作废，见 `docs/protocol.md` §6）。

流程：

1. `build_flow_cache.py`：光流缓存；`build_fgrl_patches.py`：FGRL 面部 patch（需 mediapipe face_landmarker）。
2. `gen_pair_scripts.py`：生成各方法 × 各配对任务的训练配置。
3. `train_<method>_pair.py`：六方法训练入口（`train_htnet_pair.py` 等）。
4. `parse_v48_logs.py`：日志汇总 → 结果表。
5. `reference_impls/`：各方法官方参考实现（`ref_*.py`），**未改动**，仅供对照出处与许可证。

注意：所有 fixed 数值以 v48 重训终版为准；更早版本（train_htnet_v19b 等单机脚本）已废弃，未收入。
