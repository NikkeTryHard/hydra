# Hydra3 TPU legacy one-off scripts (frozen)

Completed one-off TPU diagnostics and training drivers moved out of
`hydra3_tpu/scripts/` because active production CLIs do not import or invoke
them. They are retained unchanged for reproducibility of historical runs and
for focused CPU regression tests. Active code must never import anything under
`hydra3_tpu/legacy/`; legacy scripts and tests may depend on the shared active
core (`hydra3_tpu`, `hydra3_v8`, `mahcu`).

## Scripts (`scripts/`)

- `attrib_chron_1b_tpu.py`: completed Report #6.1 chronological 1-boundary
  category attribution diagnostic (frozen one-off).
- `bench_grad_snr_tpu.py`: completed split-batch TPU gradient SNR and paired
  zero-bias t-test certification harness (frozen one-off).
- `diag_nested_probes_and_critic.py`: completed nested legal-info probes, SP3O
  critic flattening, and SCO macro audit diagnostic (frozen one-off).
- `diag_paired_pg_tpu.py`: completed distinct-action paired placement PG
  kill-gate diagnostic (frozen one-off).
- `diag_readout_boundary_tpu.py`: completed Report #7 readout boundary, cover
  null, and mistake-floor diagnostic (frozen one-off).
- `diag_readout_geom_tpu.py`: completed Report #6.1 Phase B1 frozen readout
  geometry diagnostic (frozen one-off).
- `eval_east_south_switch_tpu.py`: completed Report #7 East/South policy-switch
  causal attribution diagnostic (frozen one-off).
- `eval_mixed_f1f2_tpu.py`: completed Report #6.1 Phase C1 mixed-table F1/F2
  own-seat diagnostic (frozen one-off).
- `fit_matched_league_weights.py`: completed placement-matched historical league
  weighting and convex-hull feasibility diagnostic (frozen one-off).
- `sweep_readout_17pt_tpu.py`: completed Report #6.1 Phase B2 17-point BF16
  readout sweep diagnostic (frozen one-off).
- `train_bnet_tpu.py`: completed B-Net v7.3 pure-XLA trainer (frozen one-off).
- `train_h3grp2_v72.py`: completed H3GRP2 V_GRP v7.2 Markov trainer (frozen
  one-off).
- `train_infonce_rescorer_tpu.py`: completed Path C1 InfoNCE world-plausibility
  rescorer trainer (frozen one-off).
- `train_privq_search_calib.py`: completed PrivQ-Search calibration fine-tuner
  (frozen one-off).
- `train_vpub_tpu.py`: completed Path C4 frozen-backbone `V_pub` trainer (frozen
  one-off).

## Tests (`tests/`)

- `test_infonce_rescorer_fixes.py`: CPU regression tests for the moved
  `train_infonce_rescorer_tpu.py` collector and rescorer hook glue.
- `test_privq_search_calib.py`: CPU unit and smoke tests for the moved
  `train_privq_search_calib.py` calibration loss/optimizer helpers.
- `test_vpub_and_infonce.py`: CPU unit tests for the moved `train_vpub_tpu.py`
  and `train_infonce_rescorer_tpu.py` CLIs and helpers.

Active `hydra3_tpu/scripts/` retains only production entrypoints:
`train_tpu_v72.py`, `eval_search_tpu.py`, `train_bc_tpu_v72.py`,
`eval_ext_tpu.py`, and `merge_wsm_ckpts.py`.
