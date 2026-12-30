"""Unit tests for P1-1 entropy collapse calibration and BC nonfinite alert parity."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

from hydra3_tpu.cli.train_rl.alerts import _check_alerts

REPO_ROOT = Path(__file__).resolve().parents[2]
TAILER_PATH = REPO_ROOT / "v7" / "v7.2" / "infra" / "clearml_v72_tailer.py"


def _load_tailer_module() -> Any | None:
    if not TAILER_PATH.is_file():
        return None
    mod_name = "_test_clearml_v72_tailer"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, TAILER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _alert_pairs(m: dict[str, float]) -> set[tuple[str, str]]:
    return {(str(a["level"]), str(a["rule"])) for a in _check_alerts(m)}


def test_inline_alerts_entropy_thresholds_and_combat_gate() -> None:
    """Healthy sharp 10k-36k RL emits YELLOW<0.18 only; combat collapse or <0.10 trips RED."""
    healthy_sharp = {
        "gen": 15000.0,
        "from_scratch": 0.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.14,
        "hero_call_rate": 0.33,
        "hero_riichi_rate": 0.18,
        "win_take_ratio": 0.99,
    }
    pairs_sharp = _alert_pairs(healthy_sharp)
    assert not any(lvl == "RED" for lvl, _ in pairs_sharp), pairs_sharp
    assert ("YELLOW", "entropy_low") in pairs_sharp

    healthy_mid = {**healthy_sharp, "gen": 100.0, "actor/entropy": 0.215}
    assert _alert_pairs(healthy_mid) == set()

    early_scratch = {
        "gen": 500.0,
        "from_scratch": 1.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.25,
        "hero_call_rate": 0.33,
        "hero_riichi_rate": 0.18,
        "win_take_ratio": 0.99,
    }
    pairs_scratch = _alert_pairs(early_scratch)
    assert not any(lvl == "RED" for lvl, _ in pairs_scratch), pairs_scratch
    assert ("YELLOW", "entropy_low") in pairs_scratch

    combat_collapsed = {
        "gen": 5000.0,
        "from_scratch": 0.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.19,
        "hero_call_rate": 0.62,
    }
    assert ("RED", "entropy_collapse") in _alert_pairs(combat_collapsed)

    riichi_collapsed = {
        "gen": 5000.0,
        "from_scratch": 0.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.21,
        "hero_riichi_rate": 0.05,
    }
    assert ("RED", "entropy_collapse") in _alert_pairs(riichi_collapsed)

    win_pass_collapsed = {
        "gen": 5000.0,
        "from_scratch": 0.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.21,
        "win_take_ratio": 0.85,
    }
    assert ("RED", "entropy_collapse") in _alert_pairs(win_pass_collapsed)

    hard_frozen = {**healthy_sharp, "actor/entropy": 0.09}
    assert ("RED", "entropy_collapse") in _alert_pairs(hard_frozen)


def test_inline_alerts_kl_rollback_repeat_halt() -> None:
    """Consecutive KL rollback repeat-halt emits RED kl_rollback_repeat_halt."""
    alerts = _check_alerts(
        {"gen": 10.0, "kl_rollback_repeat_halt": 1.0, "kl_rollback_consecutive": 2.0}
    )
    assert any(
        a["level"] == "RED" and a["rule"] == "kl_rollback_repeat_halt" and a["val"] == 2.0
        for a in alerts
    ), alerts
    assert not any(
        a["rule"] == "kl_rollback_repeat_halt"
        for a in _check_alerts(
            {"gen": 10.0, "kl_rollback_repeat_halt": 0.0, "kl_rollback_consecutive": 1.0}
        )
    )


def test_tailer_alert_state_entropy_and_bc_nonfinite_parity() -> None:
    """AlertState matches inline entropy thresholds and catches BC actor/critic nonfinite."""
    tailer = _load_tailer_module()
    if tailer is None:
        return

    st_sharp = tailer.AlertState(run_id="v8_test_sharp", stage="zero_rl_s2")
    rec_sharp = {
        "from_scratch": False,
        "entropy": 0.14,
        "hero_call_rate": 0.33,
        "hero_riichi_rate": 0.18,
        "hero_dama_win_share": 0.12,
        "win_take_ratio": 0.99,
    }
    for i in range(5):
        red, yel, _ = st_sharp.evaluate_train_record(rec_sharp, 15000 + i)
        assert not [k for k, v in red.items() if v], red
        assert yel["entropy_low"] == 1
        if i == 4:
            assert yel["entropy_collapse_warn"] == 1

    st_mid = tailer.AlertState(run_id="v8_test_043", stage="zero_rl_s2")
    rec_mid = {**rec_sharp, "entropy": 0.215}
    for i in range(5):
        red, yel, _ = st_mid.evaluate_train_record(rec_mid, 100 + i)
        assert not [k for k, v in red.items() if v], red
        assert yel["entropy_low"] == 0
        assert yel["entropy_collapse_warn"] == 0

    st_bad = tailer.AlertState(run_id="v8_test_bad", stage="zero_rl_s2")
    red_bad, _, _ = st_bad.evaluate_train_record(
        {"from_scratch": False, "entropy": 0.19, "hero_call_rate": 0.62}, 5000
    )
    assert red_bad["entropy_collapse"] == 1

    st_frozen = tailer.AlertState(run_id="v8_test_frozen", stage="zero_rl_s2")
    rec_frozen = {**rec_sharp, "entropy": 0.09}
    for i in range(5):
        red_f, _, _ = st_frozen.evaluate_train_record(rec_frozen, 15000 + i)
        assert red_f["entropy_collapse"] == 1
        if i == 4:
            assert red_f["entropy_collapse_severe"] == 1

    st_exp = tailer.AlertState(run_id="v8_test_exp", stage="exploiter")
    red_exp_ok, _, _ = st_exp.evaluate_train_record(
        {"from_scratch": False, "entropy": 0.09, "hero_call_rate": 0.70}, 5000
    )
    assert red_exp_ok["entropy_collapse"] == 0
    red_exp_bad, _, _ = st_exp.evaluate_train_record(
        {"from_scratch": False, "entropy": 0.07, "hero_call_rate": 0.70}, 5001
    )
    assert red_exp_bad["entropy_collapse"] == 1

    st_bc = tailer.AlertState(run_id="v8_test_bc", stage="bc")
    red_bc_a, _, msgs_a = st_bc.evaluate_train_record({"actor_nonfinite": 1.0}, 10)
    assert red_bc_a["nonfinite_grad"] == 1
    assert any("actor_nonfinite" in m for m in msgs_a)

    red_bc_c, _, msgs_c = st_bc.evaluate_train_record(
        {"nonfinite_steps": 0.0, "critic_nonfinite": 2.0}, 11
    )
    assert red_bc_c["nonfinite_grad"] == 1
    assert any("critic_nonfinite" in m for m in msgs_c)


if __name__ == "__main__":
    test_inline_alerts_entropy_thresholds_and_combat_gate()
    test_inline_alerts_kl_rollback_repeat_halt()
    test_tailer_alert_state_entropy_and_bc_nonfinite_parity()
    print("OK: test_entropy_collapse_and_bc_nonfinite_alerts")
