"""Stage-0 batch preparation mixin for the Design-C search coordinator."""

from __future__ import annotations

from typing import Any

import numpy as np

from hydra3_v8.eval_search.constants import _TOK_MATCH_COL_LIVE_WALL
from hydra3_v8.eval_search.numerics import _tok_to_f32_np
from hydra3_v8.eval_search.stage0 import (
    _extract_opp_riichi_np,
    _stage0_flags_and_hard_mask_np,
)


class _CoordinatorPrepareMixin:
    def _prepare_select_batch(
        self,
        tok_pub_128: np.ndarray,
        events_u32: np.ndarray,
        event_lens: np.ndarray,
        desc_bk: np.ndarray,
        legal_counts: np.ndarray,
        game_indices: np.ndarray | None,
        tok_ext_u16: np.ndarray | None,
        cand_feat_u16: np.ndarray | None,
    ) -> tuple[Any, ...]:
        import jax
        from hydra3_tpu.search_opd_tpu import (
            TOK_MATCH_COL_IS_HAITEI,
            TOK_MATCH_COL_LIVE_WALL_LT4,
            TOK_MATCH_ROW,
        )

        bsz = int(tok_pub_128.shape[0])
        g_idx = (
            np.arange(bsz, dtype=np.int32)
            if game_indices is None
            else np.asarray(game_indices, dtype=np.int32)
        )
        has_v73_in = (tok_ext_u16 is not None) and (cand_feat_u16 is not None)
        if int(self.cfg.wire_version) >= 7 and not has_v73_in:
            raise ValueError(
                f"DesignCSearchCoordinator.select_actions requires tok_ext_u16 and cand_feat_u16 "
                f"when wire_version={int(self.cfg.wire_version)} >= 7 "
                f"(got tok_ext_u16={'present' if tok_ext_u16 is not None else 'None'}, "
                f"cand_feat_u16={'present' if cand_feat_u16 is not None else 'None'})"
            )
        if has_v73_in:
            a_out = self.actor_forward_fn(
                tok_pub_128,
                events_u32,
                event_lens,
                desc_bk,
                legal_counts,
                tok_ext_u16,
                cand_feat_u16,
            )
        else:
            a_out = self.actor_forward_fn(
                tok_pub_128, events_u32, event_lens, desc_bk, legal_counts
            )
        enc_all = a_out.get("encoded")
        b2w_logits_all = a_out.get("b2_wait_logits")
        b1_all = a_out.get("b1_probs")
        b2w_probs_all = a_out.get("b2_wait_probs")
        b2d_all = a_out.get("b2_danger_logits")
        d_kl_all = a_out.get("d_kl_root")
        enc_on_dev = isinstance(enc_all, jax.Array)
        b2w_l_on_dev = enc_on_dev and isinstance(b2w_logits_all, jax.Array)

        # H3: Bundle Hero_0ply action_logits + all host-needed belief heads into 1 device_get.
        hero_fetch_keys: list[str] = []
        hero_fetch_vals: list[Any] = []
        for k_name, v_obj in (
            ("action_logits", a_out["action_logits"]),
            ("b1_probs", b1_all),
            ("b2_wait_logits", None if b2w_l_on_dev else b2w_logits_all),
            ("b2_wait_probs", b2w_probs_all),
            ("b2_danger_logits", b2d_all),
            ("d_kl_root", d_kl_all),
        ):
            if isinstance(v_obj, jax.Array):
                hero_fetch_keys.append(k_name)
                hero_fetch_vals.append(v_obj)
        fetched_host: dict[str, np.ndarray] = {}
        if hero_fetch_vals:
            got_host = jax.device_get(tuple(hero_fetch_vals))
            for k_name, arr_h in zip(hero_fetch_keys, got_host):
                fetched_host[k_name] = np.asarray(arr_h)

        def _host_opt(k_name: str, raw_v: Any) -> np.ndarray | None:
            if k_name in fetched_host:
                return fetched_host[k_name]
            return None if raw_v is None else np.asarray(raw_v)

        lg_np = np.asarray(
            fetched_host.get("action_logits", a_out["action_logits"]), dtype=np.float32
        )
        b1_np = _host_opt("b1_probs", b1_all)
        b2w_l_np = None if b2w_l_on_dev else _host_opt("b2_wait_logits", b2w_logits_all)
        b2w_p_np = _host_opt("b2_wait_probs", b2w_probs_all)
        b2d_np = _host_opt("b2_danger_logits", b2d_all)
        d_kl_root_np = _host_opt("d_kl_root", d_kl_all)

        lc_np = np.asarray(legal_counts, dtype=np.int32)
        desc_np = np.asarray(desc_bk, dtype=np.int8)

        eff_loop_kl_thr = 0.0 if bool(self.cfg.tactical_only) else float(self.cfg.loop_kl_exit_thr)
        hard_np, cb_np, ct_np, rii_np, oo_np, valid_np = _stage0_flags_and_hard_mask_np(
            lg_np,
            lc_np,
            desc_np,
            tok_pub_128,
            margin_thr=float(self.cfg.margin_thr),
            tactical_only=bool(self.cfg.tactical_only),
            tactical_contest_gate=bool(self.cfg.tactical_contest_gate),
            d_kl_root=d_kl_root_np,
            loop_kl_exit_thr=eff_loop_kl_thr,
        )
        if d_kl_root_np is not None:
            skipped_ee = 0
            if eff_loop_kl_thr > 0.0 and not bool(self.cfg.tactical_only):
                hard_no_ee, *_ = _stage0_flags_and_hard_mask_np(
                    lg_np,
                    lc_np,
                    desc_np,
                    tok_pub_128,
                    margin_thr=float(self.cfg.margin_thr),
                    tactical_only=False,
                    tactical_contest_gate=bool(self.cfg.tactical_contest_gate),
                )
                skipped_ee = int(np.sum(hard_no_ee & (~hard_np)))
            self.telemetry.record_loop_kl(d_kl_root_np[lc_np >= 2], early_exit_skipped=skipped_ee)
        opp_rii_np = _extract_opp_riichi_np(tok_pub_128)
        tok_arr_0 = np.asarray(tok_pub_128)
        lw_lt4_np = (lc_np >= 2) & (
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4]) > 0.5
        )
        is_haitei_np = (lc_np >= 2) & (
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI]) > 0.5
        )
        lw_est_np = np.rint(
            _tok_to_f32_np(tok_arr_0[:, TOK_MATCH_ROW, _TOK_MATCH_COL_LIVE_WALL]) * np.float32(70.0)
        ).astype(np.int32)
        is_lw0_np = is_haitei_np | (lw_lt4_np & (lw_est_np == 0))
        tact_high_np = (oo_np | opp_rii_np | rii_np | is_lw0_np).astype(np.bool_)
        lw_exact_max = int(self.cfg.lw_exact_max)
        if self.cfg.enable_live_wall_le3_solver and lw_exact_max >= 0:
            lw_exact_np = lw_lt4_np & (lw_est_np <= lw_exact_max)
            hard_np = hard_np | lw_exact_np
        else:
            lw_exact_np = np.zeros((bsz,), dtype=np.bool_)

        raw_prior = np.argmax(np.where(valid_np, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        safe_ok = np.where(
            np.any(valid_np & (~cb_np), axis=-1, keepdims=True), valid_np & (~cb_np), valid_np
        )
        safe_prior = np.argmax(np.where(safe_ok, lg_np, np.float32(-1.0e30)), axis=-1).astype(
            np.int32
        )
        has_ct = np.any(ct_np, axis=-1)
        ct_act = np.argmax(ct_np.astype(np.int32), axis=-1).astype(np.int32)
        chosen = np.where(has_ct, ct_act, safe_prior).astype(np.int32)

        return (
            bsz,
            g_idx,
            has_v73_in,
            enc_all,
            enc_on_dev,
            b2w_logits_all,
            b2w_l_on_dev,
            lg_np,
            b1_np,
            b2w_l_np,
            b2w_p_np,
            b2d_np,
            lc_np,
            desc_np,
            cb_np,
            ct_np,
            rii_np,
            oo_np,
            valid_np,
            lw_exact_np,
            lw_est_np,
            lw_exact_max,
            tact_high_np,
            hard_np,
            raw_prior,
            safe_prior,
            has_ct,
            chosen,
        )
