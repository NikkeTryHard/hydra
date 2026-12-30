# Legacy operational scripts (frozen)

This tree contains frozen Hydra3 v7.0/v7.1 and TAMU ACES 4x H100 operational
scripts. They are kept for reproducibility of historical runs and regression
coverage of the autonomous pipeline, not for active v7.2/v8 training or
evaluation. Active code must never import or include anything under `legacy/`.

## Contents

- `scripts/`: frozen v7.1 training/evaluation helpers (`train_grp_and_eb_v71.py`,
  `make_soup_v71.py`, `eval_mortal_v4.py`, `eval_mortal_aivat.py`) plus the
  stale `verify_ext_parity.py` script that imported `eval_mortal_v4`.
- `monitoring/`: v7.1 ClearML logger and audit engine (`audit_v71.py`,
  `_audit_v71/`, `hydra3_clearml.py`, `_clearml/`, `remote_clearml_bridge.py`).
  The active v7.2 ClearML logger lives in `scripts/v72_clearml_eval_log.py`.
- `cluster/`: H100 in-cluster driver, pipeline stages, Slurm jobs, stage shell
  wrappers, and the v7.1 Phase 5b exploiter helper. Its unit test
  `test_autonomous_pipeline.py` still runs in the scripts/lint gates.
