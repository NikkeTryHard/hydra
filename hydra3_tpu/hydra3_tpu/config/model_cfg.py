from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any

from .constants import (
    GRAPH_EDGE_TYPES,
    GRAPH_EDGE_TYPES_DIRECTED,
    HEAD_DIM,
    MAX_ATTNRES_SOURCES,
    READOUT_MODE_EDIT,
    READOUT_MODE_PER_TILE,
)
from .wire_layout import (
    CAND_FEAT_COLS_V73,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V8,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
)


@dataclass(frozen=True)
class V72ModelConfig:
    """Exact Hydra3 v7.2 model configuration matching V72ModelConfig in C++."""

    preset: str = "14m"
    width: int = 384
    depth: int = 6
    heads: int = 6
    ff_dim: int = 1024
    is_priv_qcritic: bool = False
    enable_event_gru: bool = True
    enable_attn_res: bool = True
    enable_graph_bias: bool = True
    enable_dist_q_rank4: bool = True
    enable_qboost_4seat: bool = False
    rec_core_start: int = 0
    rec_core_len: int = 0
    rec_loops: int = 1
    untie_loop_norms: bool = False
    attnres_max_sources: int = MAX_ATTNRES_SOURCES
    pin_prelude_attnres: bool = False
    logit_softcap: float = 18.0
    rms_eps: float = 1.0e-6
    wire_version: int = 6
    enable_s3_equiv: bool = False
    directed_graph_bias: bool = False
    enable_boardmix: bool = False
    enable_cand_direct: bool = False
    enable_actor_q_pub_rank4: bool = False  # ABC-1b: Actor [4, W] on-policy Q_pub rank4 aux head
    enable_draw_cv37_head: bool = False  # VR-3 A6c: PrivQ detached 37-tile next-draw CV head
    critic_perm24: bool = False  # Opt-in PrivQ standalone 24-perm Birkhoff doubly-stochastic V head
    critic_assign4x4: bool = (
        False  # Opt-in PrivQ 4x4 assignment-family permanent critic (Lean 4 Thm 90)
    )
    retro_event_pool: bool = (
        False  # Breakthrough #4: Retrospective Event Pooling on tile tokens 0..33
    )
    retro_event_residual: bool = (
        False  # Report #5 §7.1-7.2: Residual retro_alpha + right-censoring C_f * w_censor
    )
    readout_mode: str = READOUT_MODE_EDIT  # "edit_scorer" or "per_tile" (Mikiri shared readout)
    readout_tile_slots: int = 20  # Supported values: 16 or 20
    enable_scorer_pre_rmsnorm: bool = False  # Parameter-free RMSNorm on EditScorer pre-L1 `a_c`
    scorer_fp32_head: bool = False  # FP32 L2 SiLU + FP32 w_out/b_out + valid-logit centering

    def __post_init__(self) -> None:
        if int(self.wire_version) not in (WIRE_VERSION_V72, WIRE_VERSION_V73, WIRE_VERSION_V8):
            raise ValueError(
                f"Unsupported wire_version={self.wire_version!r}; "
                "expected 6 (v7.2), 7 (v7.3), or 8 (v6_ext16)"
            )
        if self.retro_event_residual and (not self.enable_event_gru):
            raise ValueError("retro_event_residual=True requires enable_event_gru=True")
        if self.critic_perm24 and self.critic_assign4x4:
            raise ValueError("critic_perm24=True and critic_assign4x4=True are mutually exclusive")
        if int(self.attnres_max_sources) < 2:
            raise ValueError(f"attnres_max_sources must be >= 2, got {self.attnres_max_sources!r}")
        rm = str(self.readout_mode).strip().lower()
        if rm not in (READOUT_MODE_EDIT, READOUT_MODE_PER_TILE):
            raise ValueError(
                f"Unsupported readout_mode={self.readout_mode!r}; "
                f"expected {READOUT_MODE_EDIT!r} or {READOUT_MODE_PER_TILE!r}"
            )
        if rm != self.readout_mode:
            object.__setattr__(self, "readout_mode", rm)
        if int(self.readout_tile_slots) not in (16, 20):
            raise ValueError(
                f"Unsupported readout_tile_slots={self.readout_tile_slots!r}; expected 16 or 20"
            )
        if self.is_priv_qcritic and self.scorer_fp32_head:
            raise ValueError(
                "scorer_fp32_head=True is forbidden when is_priv_qcritic=True "
                "(valid-logit centering destroys PrivQ value scale)"
            )
        if self.uses_per_tile_readout and (self.enable_scorer_pre_rmsnorm or self.scorer_fp32_head):
            raise ValueError(
                "enable_scorer_pre_rmsnorm and scorer_fp32_head require EditScorer "
                "(readout_mode='edit_scorer'); not supported with readout_mode='per_tile'"
            )

    @property
    def uses_per_tile_readout(self) -> bool:
        return (not self.is_priv_qcritic) and (self.readout_mode == READOUT_MODE_PER_TILE)

    @property
    def uses_critic_perm24(self) -> bool:
        return bool(self.is_priv_qcritic and self.critic_perm24)

    @property
    def uses_critic_assign4x4(self) -> bool:
        return bool(self.is_priv_qcritic and self.critic_assign4x4)

    @property
    def graph_edge_types(self) -> int:
        return GRAPH_EDGE_TYPES_DIRECTED if self.directed_graph_bias else GRAPH_EDGE_TYPES

    @property
    def wire_width(self) -> int:
        return PRIV_WIRE_WIDTH if self.is_priv_qcritic else PUBLIC_WIRE_WIDTH

    @property
    def has_tok_ext(self) -> bool:
        return self.wire_version in (WIRE_VERSION_V73, WIRE_VERSION_V8)

    @property
    def has_cand_feat(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

    @property
    def uses_v73_scorer(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

    @property
    def default_max_events(self) -> int:
        return MAX_EVENTS_V73 if self.wire_version == WIRE_VERSION_V73 else MAX_EVENTS_V72

    @property
    def max_events(self) -> int:
        return self.default_max_events

    @property
    def tok_ext_cols(self) -> int:
        return TOK_EXT_COLS_V8 if self.has_tok_ext else 0

    @property
    def cand_feat_cols(self) -> int:
        return CAND_FEAT_COLS_V73 if self.has_cand_feat else 0

    @property
    def is_v73_wire(self) -> bool:
        return self.wire_version == WIRE_VERSION_V73

    @property
    def head_dim(self) -> int:
        assert self.width == self.heads * HEAD_DIM
        return HEAD_DIM

    @property
    def eff_depth(self) -> int:
        if self.rec_core_len > 0 and self.rec_loops > 1:
            return self.depth + (self.rec_loops - 1) * self.rec_core_len
        return self.depth

    @property
    def num_attnres_queries(self) -> int:
        return 2 * self.eff_depth + 1

    def phys_layer_for_exec(self, exec_l: int) -> int:
        if self.rec_core_len <= 0 or self.rec_loops <= 1:
            return exec_l
        if exec_l < self.rec_core_start:
            return exec_l
        rec_end = self.rec_core_start + self.rec_loops * self.rec_core_len
        if exec_l < rec_end:
            return self.rec_core_start + ((exec_l - self.rec_core_start) % self.rec_core_len)
        return self.rec_core_start + self.rec_core_len + (exec_l - rec_end)

    def loop_pass_for_exec(self, exec_l: int) -> int:
        if self.rec_core_len <= 0 or self.rec_loops <= 1:
            return 0
        rec_end = self.rec_core_start + self.rec_loops * self.rec_core_len
        if self.rec_core_start <= exec_l < rec_end:
            return (exec_l - self.rec_core_start) // self.rec_core_len
        return 0

    def is_loop_pass_entry(self, exec_l: int) -> bool:
        lp = self.loop_pass_for_exec(exec_l)
        return lp >= 1 and ((exec_l - self.rec_core_start) % self.rec_core_len) == 0

    def norm_key_for_exec(self, exec_l: int, field: str) -> str:
        """Return RMSNorm/QK-Norm parameter key for execution layer `exec_l` (2-regime stationary)."""
        if self.untie_loop_norms and self.loop_pass_for_exec(exec_l) >= 1:
            local_l = (exec_l - self.rec_core_start) % self.rec_core_len
            return f"rec.exec.1.{local_l}.{field}"
        return f"layers.{self.phys_layer_for_exec(exec_l)}.{field}"

    def loop_emb_key_for_exec(
        self,
        exec_l: int,
        available_keys: Collection[str] | None = None,
    ) -> str | None:
        """Return loop-entry embedding key for `exec_l` (clamping to highest trained `k >= 1` for K_test > K_train)."""
        if not self.is_loop_pass_entry(exec_l):
            return None
        lp = self.loop_pass_for_exec(exec_l)
        key = f"rec.loop_emb.{lp}"
        if available_keys is None or key in available_keys:
            return key
        best_le = 0
        best_any = 0
        for k_name in available_keys:
            if k_name.startswith("rec.loop_emb."):
                suf = k_name[len("rec.loop_emb.") :]
                if suf.isdigit():
                    ki = int(suf)
                    if ki >= 1:
                        if ki <= lp and ki > best_le:
                            best_le = ki
                        best_any = max(best_any, ki)
        chosen = best_le if best_le >= 1 else best_any
        return f"rec.loop_emb.{chosen}" if chosen >= 1 else None

    def attnres_q_key_for_exec(
        self,
        sub: int,
        available_keys: Collection[str] | None = None,
    ) -> str:
        """Return AttnRes query key for sublayer `sub` (semantically clamped when K_test != K_train)."""
        if available_keys is None:
            return f"attnres.q.{sub}"
        eff_d = self.eff_depth
        max_q_sub = -1
        for k_name in available_keys:
            if k_name.startswith("attnres.q."):
                suf = k_name[len("attnres.q.") :]
                if suf.isdigit():
                    max_q_sub = max(max_q_sub, int(suf))
        if max_q_sub < 0 or max_q_sub == 2 * eff_d:
            return f"attnres.q.{sub}"
        if sub == 2 * eff_d:
            return f"attnres.q.{max_q_sub}"
        if self.rec_core_len <= 0:
            return f"attnres.q.{min(sub, max_q_sub)}"
        eff_train = max_q_sub // 2
        k_train = max(1, 1 + (eff_train - self.depth) // self.rec_core_len)
        k_test = max(1, self.rec_loops)
        exec_l = sub // 2
        sub_off = sub % 2
        rec_start = self.rec_core_start
        rec_len = self.rec_core_len
        test_rec_end = rec_start + k_test * rec_len
        if exec_l < rec_start:
            mapped_exec = exec_l
        elif exec_l < test_rec_end:
            lp = (exec_l - rec_start) // rec_len
            local_l = (exec_l - rec_start) % rec_len
            mapped_exec = rec_start + min(lp, k_train - 1) * rec_len + local_l
        else:
            coda_idx = exec_l - test_rec_end
            mapped_exec = rec_start + k_train * rec_len + coda_idx
        mapped_sub = min(2 * mapped_exec + sub_off, max_q_sub)
        return f"attnres.q.{mapped_sub}"

    def with_rec_loops(self, k_loops: int) -> V72ModelConfig:
        """Return config with `rec_loops=k_loops` when recurrent, else `self` unchanged."""
        k = int(k_loops)
        if k <= 0 or self.rec_core_len <= 0 or k == self.rec_loops:
            return self
        return replace(self, rec_loops=k)

    def loop_boundary_stage(self, loop_pass: int = 0) -> int | None:
        """Return 2-layer stage index finishing `loop_pass` (`0 <= loop_pass < rec_loops - 1`) if stage-aligned."""
        if (
            self.rec_core_len > 0
            and self.rec_loops > 1
            and (self.rec_core_start % 2) == 0
            and (self.rec_core_len % 2) == 0
            and 0 <= loop_pass < (self.rec_loops - 1)
        ):
            return (self.rec_core_start + (loop_pass + 1) * self.rec_core_len) // 2 - 1
        return None

    @classmethod
    def from_preset(
        cls,
        name: str,
        *,
        is_priv_qcritic: bool = False,
        enable_qboost_4seat: bool = False,
        enable_graph_bias: bool = True,
        wire_version: int | None = None,
        enable_s3_equiv: bool | None = None,
        directed_graph_bias: bool | None = None,
        enable_boardmix: bool = False,
        enable_cand_direct: bool | None = None,
        enable_actor_q_pub_rank4: bool = False,
        enable_draw_cv37_head: bool = False,
        critic_perm24: bool = False,
        critic_assign4x4: bool = False,
        retro_event_pool: bool | None = None,
        retro_event_residual: bool | None = None,
        untie_loop_norms: bool | None = None,
        attnres_max_sources: int | None = None,
        pin_prelude_attnres: bool | None = None,
        readout_mode: str | None = None,
        readout_tile_slots: int | None = None,
        enable_scorer_pre_rmsnorm: bool | None = None,
        scorer_fp32_head: bool | None = None,
    ) -> V72ModelConfig:
        if name not in PRESETS:
            raise ValueError(f"Unknown v7.2 preset {name!r}; valid={sorted(PRESETS)}")
        spec: dict[str, Any] = dict(PRESETS[name])
        if wire_version is not None:
            spec["wire_version"] = int(wire_version)
        else:
            spec.setdefault("wire_version", WIRE_VERSION_V72)
        if enable_s3_equiv is not None:
            spec["enable_s3_equiv"] = bool(enable_s3_equiv)
        if directed_graph_bias is not None:
            spec["directed_graph_bias"] = bool(directed_graph_bias)
        if readout_mode is not None:
            spec["readout_mode"] = str(readout_mode)
        if readout_tile_slots is not None:
            spec["readout_tile_slots"] = int(readout_tile_slots)
        eff_per_tile = (not is_priv_qcritic) and (
            str(spec.get("readout_mode", READOUT_MODE_EDIT)).strip().lower()
            == READOUT_MODE_PER_TILE
        )
        if enable_cand_direct is not None:
            spec["enable_cand_direct"] = bool(enable_cand_direct)
        elif is_priv_qcritic or eff_per_tile:
            spec["enable_cand_direct"] = False
        if enable_scorer_pre_rmsnorm is not None:
            spec["enable_scorer_pre_rmsnorm"] = bool(enable_scorer_pre_rmsnorm)
        elif eff_per_tile:
            spec["enable_scorer_pre_rmsnorm"] = False
        if scorer_fp32_head is not None:
            spec["scorer_fp32_head"] = bool(scorer_fp32_head)
        elif is_priv_qcritic or eff_per_tile:
            spec["scorer_fp32_head"] = False
        if untie_loop_norms is not None:
            spec["untie_loop_norms"] = bool(untie_loop_norms)
        if attnres_max_sources is not None:
            spec["attnres_max_sources"] = int(attnres_max_sources)
        if pin_prelude_attnres is not None:
            spec["pin_prelude_attnres"] = bool(pin_prelude_attnres)
        if retro_event_pool is not None:
            spec["retro_event_pool"] = bool(retro_event_pool)
        if retro_event_residual is not None:
            spec["retro_event_residual"] = bool(retro_event_residual)
        return cls(
            preset=name,
            is_priv_qcritic=is_priv_qcritic,
            enable_qboost_4seat=enable_qboost_4seat,
            enable_graph_bias=enable_graph_bias,
            enable_boardmix=bool(enable_boardmix),
            enable_actor_q_pub_rank4=bool(enable_actor_q_pub_rank4),
            enable_draw_cv37_head=bool(enable_draw_cv37_head),
            critic_perm24=bool(critic_perm24),
            critic_assign4x4=bool(critic_assign4x4),
            **spec,
        )


PRESETS: dict[str, dict[str, Any]] = {
    "14m": {"width": 384, "depth": 6, "heads": 6, "ff_dim": 1024},
    "mvp": {"width": 384, "depth": 6, "heads": 6, "ff_dim": 1024},
    "14m_rec": {
        "width": 384,
        "depth": 6,
        "heads": 6,
        "ff_dim": 1024,
        "rec_core_start": 2,
        "rec_core_len": 3,
        "rec_loops": 2,
    },
    "18m": {"width": 384, "depth": 8, "heads": 6, "ff_dim": 1024},
    "21m": {"width": 512, "depth": 6, "heads": 8, "ff_dim": 1024},
    "27m": {"width": 512, "depth": 8, "heads": 8, "ff_dim": 1024},
    "54m": {"width": 640, "depth": 10, "heads": 10, "ff_dim": 1280},
    "fast12m": {
        "width": 384,
        "depth": 6,
        "heads": 6,
        "ff_dim": 1024,
        "enable_attn_res": False,
    },
    "5m": {
        "width": 256,
        "depth": 6,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
    },
    "5m_rec": {
        "width": 256,
        "depth": 4,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "rec_core_start": 1,
        "rec_core_len": 2,
        "rec_loops": 2,
    },
    "5m_loop222": {
        "width": 256,
        "depth": 6,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 2,
        "rec_core_len": 2,
        "rec_loops": 2,
        "untie_loop_norms": True,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
    },
    "w384_loop220": {
        "width": 384,
        "depth": 4,
        "heads": 6,
        "ff_dim": 768,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 2,
        "rec_core_len": 2,
        "rec_loops": 2,
        "untie_loop_norms": True,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
    },
    "5m_d8": {
        "width": 256,
        "depth": 8,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": True,
        "enable_event_gru": True,
        "wire_version": WIRE_VERSION_V73,
        "directed_graph_bias": True,
        "enable_s3_equiv": True,
        "enable_cand_direct": True,
        "rec_core_start": 0,
        "rec_core_len": 0,
        "rec_loops": 1,
        "untie_loop_norms": False,
        "attnres_max_sources": 4,
        "pin_prelude_attnres": True,
    },
    "5m_clean": {
        "width": 256,
        "depth": 6,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": False,
    },
    "6m": {
        "width": 256,
        "depth": 6,
        "heads": 4,
        "ff_dim": 768,
        "enable_attn_res": False,
    },
    "4m": {
        "width": 256,
        "depth": 4,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": False,
    },
    "4m_nogru": {
        "width": 256,
        "depth": 4,
        "heads": 4,
        "ff_dim": 512,
        "enable_attn_res": False,
        "enable_event_gru": False,
    },
}


def make_v72_model_config(name: str, **kwargs: Any) -> V72ModelConfig:
    """Convenience factory delegating to `V72ModelConfig.from_preset(name, **kwargs)`."""
    return V72ModelConfig.from_preset(name, **kwargs)


def supports_vertical_vmem_backbone(cfg: V72ModelConfig) -> bool:
    """Return True iff `cfg` matches the vertical VMEM Pallas backbone kernel contract."""
    shape_ok = (
        cfg.width % 128 == 0
        and cfg.ff_dim % 128 == 0
        and cfg.heads % 2 == 0
        and cfg.width == cfg.heads * 64
        and cfg.ff_dim >= cfg.width
    )
    if not shape_ok:
        return False
    if cfg.enable_attn_res:
        eff_d = cfg.eff_depth
        return bool(
            eff_d in (4, 6) or (eff_d >= 8 and eff_d % 2 == 0 and cfg.attnres_max_sources <= 4)
        )
    return bool(cfg.depth in (4, 6) and cfg.rec_loops <= 1)
