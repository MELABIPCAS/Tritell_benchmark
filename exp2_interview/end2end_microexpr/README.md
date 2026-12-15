# end2end_microexpr — six end-to-end micro-expression methods (v48 pairwise protocol)

Methods: HTNet, STSTNet, BDCNN, MMNet, FGRL, DFER-CLIP.
HTNet achieved a macro-F1 of 0.569 on T4 (ZQvsJQ) under the fixed split. Compare results within the same split protocol. See the [protocol history](../../docs/protocol.md) for superseded values.

Pipeline:

1. `build_flow_cache.py`: optical-flow cache; `build_fgrl_patches.py`: FGRL face patches
   (needs mediapipe face_landmarker).
2. `gen_pair_scripts.py`: generate training configs for each method x pairwise task.
3. `train_<method>_pair.py`: training entry points (`train_htnet_pair.py`, etc.).
4. `parse_v48_logs.py`: log aggregation -> result tables.
5. `reference_impls/`: the methods' official reference implementations (`ref_*.py`),
   **unmodified**, kept for provenance and licenses.

Note: all fixed-protocol numbers refer to the v48 retrained final versions; earlier single-script
variants (train_htnet_v19b etc.) are deprecated and not included.
