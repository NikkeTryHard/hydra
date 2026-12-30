# Hydra3 v8 legacy forensic probes

Frozen Report #4-#9 forensic/calibration probe scripts moved out of the active
`hydra3_v8/` package because no active runtime module imports them. Their unit
tests live in `tests/` and continue to run in the v8 pytest gate.

## Contents

- `rl_report4_diagnostics.py`: Deep Report #4 diagnostics.
- `run_report8_offline_bank_audit.py`: Report #8 offline bank margin audit CLI.
- `heb_flow_safetilt.py`: HE-B flow safety-tilt calibration probe.
- `s7_envelope_ceiling_probe.py`: Stage 7 envelope ceiling probe.
- `s7_ron_calib.py`: Stage 7 ron recalibration utilities and JSON runtime.
- `wol_pf_reweight.py`: Wave-118F Track C Wol-PF reweighting probe.

Probes that still have active runtime/test importers (`blind_fork_eval.py`,
`diag_s7_replica_and_dr.py`, `probe_joint_dfa_lpl.py`, `r9_wave_a_selector_decomp.py`,
`rl_report5_single_interv.py`) deliberately remain active until their consumers are
decoupled.
