from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class TelemetryState:
    """Generation metrics assembly and final telemetry state."""

    active_cat: Any = None
    active_exp_mask: Any = None
    active_k: int | None = None
    adv_mean_f: float | None = None
    adv_std_f: float | None = None
    agn_f: float | None = None
    agna_f: float | None = None
    agnb_f: float | None = None
    anf_b: bool | None = None
    c_eb: np.ndarray | None = None
    cal_cxy_h: Any = None
    cal_n_h: float | None = None
    cal_slope_h: Any = None
    cal_sx_h: float | None = None
    cal_sxx_h: float | None = None
    cal_sxy_h: float | None = None
    cal_sy_h: float | None = None
    cal_vx_h: Any = None
    cgn_f: float | None = None
    cgna_f: float | None = None
    cgnb_f: float | None = None
    cnf_b: bool | None = None
    crn_d: float | None = None
    crn_n: float | None = None
    cstar_pool_f: float | None = None
    d0: Any = None
    decs: Any = None
    den4: np.ndarray | None = None
    dst_k: Any = None
    gen_ms_f: Any = None
    has_valid: Any = None
    hs: dict[str, Any] | None = None
    imag_m_idx: int | None = None
    k_c: Any = None
    k_cat: Any = None
    k_ent: str | None = None
    k_ob: Any = None
    k_ob_def: Any = None
    key_s: Any = None
    l_idx: Any = None
    metrics: dict[str, Any] | None = None
    mstats: Any = None
    num4: np.ndarray | None = None
    oc_cov: float | None = None
    oc_var: float | None = None
    opp_cnt_all: np.ndarray | None = None
    raw_actor_aux_steps: list[Any] | None = None
    step_s: Any = None
    sub_k: Any = None
    t_critic_s: Any = None
    t_gen_s: Any = None
    tot_den: float | None = None
    tot_num: float | None = None
    v: Any = None
    v_ob: Any = None
    v_pos: int | None = None
    val_f: float | None = None
