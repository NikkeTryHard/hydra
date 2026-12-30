from __future__ import annotations

import jax
import jax.numpy as jnp
from _mahjax_tokens_helpers import (
    _ACTION_CHI_L,
    _ACTION_CHI_R_RED,
    _ACTION_HISTORY_CAP,
    _ACTION_OPEN_KAN,
    _ACTION_PON,
    _ACTION_PON_RED,
    _ACTION_RIICHI,
    _ACTION_SELF_KAN_FIRST,
    _ACTION_SELF_KAN_LAST,
    _ACTION_TSUMO,
    _ACTION_TSUMOGIRI,
    _BIT_GRAY,
    _BIT_RIICHI,
    _BIT_TSUMOGIRI,
    _DISCARD_CANDIDATES,
    _EMPTY_MELD,
    _EMPTY_RIVER,
    _MAX_DORA,
    _MAX_MELD_TILES,
    _MAX_MELDS,
    _MAX_RIVER,
    _MELD_CANDIDATES,
    _MT_SHIFT,
    _NUM_TILE_TYPES_WITH_RED,
    _OWN_COPIES,
    _POSITION_SCALE,
    _RED_FIVE_FACES,
    _SORT_POSITION_BASE,
    _TILE_MASK,
    WIRE_ID,
    _event_positions,
    _rank_of,
    _relative,
    _select_public_min4_and_counts,
    _to_red_tile,
    _to_tile_type,
)
from model_schema import (
    COPY_RECORD_COUNT,
    TILE_FACES,
    TOKEN_WIDTH,
)


def actor_tokens(state) -> jax.Array:
    """Return the acting seat's MahJax token wire as float32 ``[39, 48]``.

    ``state`` is a MahJax 0.3.3 ``State``.  The acting seat is
    ``state.current_player``.  The function is pure JAX and is intended to be
    called directly or under ``jax.vmap``; it performs no host-side branching
    on state values.
    """

    capacity = state.round_state.action_history.shape[1]
    if capacity != _ACTION_HISTORY_CAP:
        raise ValueError(
            f"{WIRE_ID} expects a {_ACTION_HISTORY_CAP}-step MahJax action history, got {capacity}"
        )

    actor = jnp.asarray(state.current_player, dtype=jnp.int32)
    players = state.players
    round_state = state.round_state
    scores = round_state.score.astype(jnp.int32)
    terminated = state.terminated | state.truncated
    active = ~terminated
    legal = state.legal_action_mask

    # Own hand, red flags, and the guarded own draw.
    hand = players.hand[actor].astype(jnp.int32)
    red_counts = players.hand_with_red[actor, TILE_FACES : TILE_FACES + 3].astype(jnp.int32)
    own_red = (
        jnp.zeros((TILE_FACES,), dtype=jnp.bool_)
        .at[jnp.asarray(_RED_FIVE_FACES, dtype=jnp.int32)]
        .set(red_counts > 0)
    )

    last_draw = round_state.last_draw.astype(jnp.int32)
    is_discard_node = active & (legal[:_NUM_TILE_TYPES_WITH_RED].any() | legal[_ACTION_TSUMOGIRI])
    holds_draw = active & (is_discard_node | legal[_ACTION_TSUMO])
    drawn_present = holds_draw & (last_draw >= 0) & (last_draw < _NUM_TILE_TYPES_WITH_RED)
    drawn_type = _to_tile_type(last_draw)
    drawn_face = jnp.where(drawn_present, drawn_type, -1)
    drawn_red = drawn_present & (last_draw >= TILE_FACES)

    tiles = jnp.arange(TILE_FACES, dtype=jnp.int32)
    h_clamped = jnp.minimum(hand, _OWN_COPIES)
    slot_ids = jnp.arange(_OWN_COPIES, dtype=jnp.int32)[None, :]
    own_present_4 = slot_ids < h_clamped[:, None]
    is_drawn_face = drawn_present & (tiles == drawn_face)
    # Every own copy has (exposure=0, call=0, origin in {1, 2}) < every public copy
    # (origin >= 3), so own copies always fill the leading slots in sorted order:
    # concealed black, concealed red (if any), then drawn copy (if any).
    own_drawn_4 = own_present_4 & is_drawn_face[:, None] & (slot_ids == (h_clamped[:, None] - 1))
    own_origin_4 = jnp.where(own_drawn_4, 2, 1)
    has_concealed_red = own_red & jnp.where(
        is_drawn_face, (~drawn_red) & (h_clamped >= 2), h_clamped >= 1
    )
    concealed_red_slot = jnp.where(is_drawn_face, h_clamped - 2, h_clamped - 1)
    own_red_4 = own_present_4 & (
        (own_drawn_4 & own_red[:, None] & drawn_red)
        | (has_concealed_red[:, None] & (slot_ids == concealed_red_slot[:, None]))
    )

    # Public rivers.
    river = players.river.astype(jnp.int32)
    river_empty = river == _EMPTY_RIVER
    river_tile = jnp.where(river_empty, -1, river & _TILE_MASK)
    river_gray = (~river_empty) & ((river & _BIT_GRAY) != 0)
    river_tsumogiri = (~river_empty) & ((river & _BIT_TSUMOGIRI) != 0)
    river_riichi = (~river_empty) & ((river & _BIT_RIICHI) != 0)
    river_meld_type = jnp.where(river_empty, 0, (river >> _MT_SHIFT) & 0x7)
    river_face = _to_tile_type(river_tile)
    river_red = (~river_empty) & (river_tile >= TILE_FACES)
    river_open = (~river_empty) & ~river_gray
    riichi_tile_present = (
        (river_riichi & (river_face >= 0) & (river_face < TILE_FACES))[..., None]
        & (river_face[..., None] == tiles)
    ).any(axis=(0, 1))
    riichi_called = (river_riichi & river_gray).any(axis=1)

    # Public action history.
    history = round_state.action_history.astype(jnp.int32)
    hist_player = history[0]
    hist_action = history[1]
    hist_valid = hist_player >= 0
    hist_is_discard = hist_valid & (hist_action >= 0) & (hist_action < _NUM_TILE_TYPES_WITH_RED)
    hist_is_chi = hist_valid & (hist_action >= _ACTION_CHI_L) & (hist_action <= _ACTION_CHI_R_RED)
    hist_is_pon = hist_valid & ((hist_action == _ACTION_PON) | (hist_action == _ACTION_PON_RED))
    hist_is_open_kan = hist_valid & (hist_action == _ACTION_OPEN_KAN)
    hist_is_self_kan = hist_valid & (
        (hist_action >= _ACTION_SELF_KAN_FIRST) & (hist_action < _ACTION_SELF_KAN_LAST)
    )
    hist_is_riichi = hist_valid & (hist_action == _ACTION_RIICHI)

    history_index = jnp.arange(_ACTION_HISTORY_CAP, dtype=jnp.int32)
    history_one = history_index + 1
    player_ids = jnp.arange(4, dtype=jnp.int32)
    discard_position = _event_positions(hist_player, hist_is_discard, _MAX_RIVER)

    # Public melds.
    melds = players.melds.astype(jnp.int32)
    meld_empty = melds == _EMPTY_MELD
    meld_action = jnp.where(meld_empty, -1, melds & 0x7F)
    meld_target = jnp.where(meld_empty, -1, (melds >> 7) & 0x3F)
    meld_src = jnp.where(meld_empty, -1, (melds >> 13) & 0x3)
    meld_target_red = (~meld_empty) & (((melds >> 15) & 0x1) != 0)

    meld_chi = (meld_action >= _ACTION_CHI_L) & (meld_action <= _ACTION_CHI_R_RED)
    meld_pon = (meld_action == _ACTION_PON) | (meld_action == _ACTION_PON_RED)
    meld_open_kan = meld_action == _ACTION_OPEN_KAN
    meld_self_kan = (meld_action >= _ACTION_SELF_KAN_FIRST) & (meld_action < _ACTION_SELF_KAN_LAST)
    meld_ankan = meld_self_kan & (meld_src == 0)
    meld_kakan = meld_self_kan & (meld_src != 0)
    meld_kan = meld_open_kan | meld_self_kan
    meld_chi_index = jnp.where(
        (meld_action == _ACTION_CHI_L) | (meld_action == 79),
        0,
        jnp.where(
            (meld_action == 80) | (meld_action == 81),
            1,
            jnp.where((meld_action == 82) | (meld_action == _ACTION_CHI_R_RED), 2, -1),
        ),
    )
    meld_low = meld_target - meld_chi_index
    meld_kind = jnp.where(
        meld_chi,
        4,
        jnp.where(
            meld_pon,
            5,
            jnp.where(
                meld_open_kan,
                6,
                jnp.where(meld_ankan, 7, jnp.where(meld_kakan, 8, 0)),
            ),
        ),
    )
    meld_count = jnp.where(meld_chi | meld_pon, 3, jnp.where(meld_kan, 4, 0))
    meld_tile_slot = jnp.arange(_MAX_MELD_TILES, dtype=jnp.int32)
    meld_face = jnp.where(
        meld_chi[..., None],
        meld_low[..., None] + meld_tile_slot,
        meld_target[..., None],
    )
    meld_present = (
        (~meld_empty)[..., None]
        & (meld_tile_slot < meld_count[..., None])
        & (meld_face >= 0)
        & (meld_face < TILE_FACES)
    )
    meld_called = meld_present & jnp.where(
        meld_chi[..., None],
        meld_tile_slot == meld_chi_index[..., None],
        jnp.where(
            meld_pon[..., None] | meld_open_kan[..., None] | meld_kakan[..., None],
            meld_tile_slot == 0,
            False,
        ),
    )
    meld_target_tile = jnp.where(meld_target_red, _to_red_tile(meld_target), meld_target)

    meld_p = jnp.repeat(jnp.arange(4, dtype=jnp.int32), _MAX_MELDS)
    meld_action_flat = meld_action.reshape(-1)
    meld_present_flat = (~meld_empty).reshape(-1)
    meld_kakan_flat = meld_kakan.reshape(-1)
    meld_target_tile_flat = meld_target_tile.reshape(-1)
    meld_src_flat = meld_src.reshape(-1)

    # A call position is the public history entry that created (or, for a
    # kakan, last reclassified) this meld.  Kakan entries are excluded from
    # the creation sequence because they reuse an existing meld slot.
    kakan_match = (
        meld_kakan_flat[:, None]
        & hist_valid[None, :]
        & (meld_p[:, None] == hist_player[None, :])
        & (meld_action_flat[:, None] == hist_action[None, :])
    )
    kakan_occurrence = kakan_match.any(axis=0)
    creation_event = hist_valid & (
        hist_is_chi | hist_is_pon | hist_is_open_kan | (hist_is_self_kan & ~kakan_occurrence)
    )
    creation_position = _event_positions(hist_player, creation_event, _MAX_MELDS)

    kakan_position = jnp.max(jnp.where(kakan_match, history_one[None, :], 0), axis=1)
    creation_position_flat = creation_position.reshape(-1)
    call_raw_flat = jnp.where(
        meld_kakan_flat & (kakan_position > 0),
        kakan_position,
        creation_position_flat,
    )

    # Called-copy exposure: find the source's gray river discard that the meld
    # consumed.  The river stores the called tile and the meld family but not
    # the caller, so an exact duplicate consumed discard is resolved to the
    # latest matching source-local discard before the call history position.
    called_flat = meld_called.reshape(_MELD_CANDIDATES // _MAX_MELD_TILES, _MAX_MELD_TILES)
    source_abs_flat = jnp.where(
        meld_present_flat,
        jnp.mod(meld_p + meld_src_flat, 4),
        0,
    )
    meld_chi_index_flat = meld_chi_index.reshape(-1)
    expected_meld_type = jnp.where(
        meld_chi.reshape(-1),
        3 + meld_chi_index_flat,
        jnp.where(
            meld_pon.reshape(-1) | meld_kakan_flat,
            1,
            jnp.where(meld_open_kan.reshape(-1), 2, 0),
        ),
    )
    # Only one tile of a meld can come from the source river. Resolve that
    # discard once per meld; uncalled copies retain their own call timestamp.
    source_position = discard_position[source_abs_flat]
    called_match = (
        river_gray[source_abs_flat]
        & (river_tile[source_abs_flat] == meld_target_tile_flat[:, None])
        & (river_meld_type[source_abs_flat] == expected_meld_type[:, None])
        & (source_position > 0)
        & ((call_raw_flat[:, None] <= 0) | (source_position < call_raw_flat[:, None]))
    )
    called_select = jnp.argmax(jnp.where(called_match, source_position, -1), axis=1)
    called_has_match = called_match.any(axis=1)
    selected_position = source_position[jnp.arange(meld_p.size), called_select]
    called_exposure = jnp.where(called_has_match, selected_position, 0)[:, None]
    called_drawn = (called_has_match & river_tsumogiri[source_abs_flat, called_select])[:, None]

    meld_exposure = jnp.where(called_flat, called_exposure, call_raw_flat[:, None])
    meld_drawn = jnp.where(called_flat, called_drawn, False)
    meld_source = jnp.where(
        called_flat,
        jnp.where(source_abs_flat[:, None] < 4, source_abs_flat[:, None], 4),
        4,
    )

    is_five = (meld_target == 4) | (meld_target == 13) | (meld_target == 22)
    red_chi = (meld_action == 79) | (meld_action == 81) | (meld_action == _ACTION_CHI_R_RED)
    meld_contains_red = (
        meld_target_red | (meld_action == _ACTION_PON_RED) | red_chi | (meld_kan & is_five)
    )
    red_slot = jnp.where(
        meld_chi[..., None],
        (meld_face == 4) | (meld_face == 13) | (meld_face == 22),
        jnp.where(
            meld_ankan[..., None],
            meld_tile_slot == 0,
            jnp.where(
                meld_target_red[..., None],
                meld_tile_slot == 0,
                meld_tile_slot == 1,
            ),
        ),
    )
    meld_red = meld_present & meld_contains_red[..., None] & red_slot

    # Revealed indicators.
    dora = round_state.dora_indicators.astype(jnp.int32)
    indicator_present = dora >= 0
    indicator_face = _to_tile_type(dora)
    indicator_red = indicator_present & (dora >= TILE_FACES)
    indicator_exposure = jnp.arange(1, _MAX_DORA + 1, dtype=jnp.int32)

    indicator_columns = (
        indicator_present[None, :] & (tiles[:, None] == indicator_face[None, :])
    ).astype(jnp.float32)

    # Public candidate copy records.
    discard_face = river_face.reshape(-1)
    discard_present = river_open.reshape(-1)
    discard_owner = jnp.repeat(jnp.arange(4, dtype=jnp.int32), _MAX_RIVER)
    discard_exposure = discard_position.reshape(-1)
    discard_call = jnp.zeros((_DISCARD_CANDIDATES,), dtype=jnp.int32)
    discard_red = river_red.reshape(-1)
    discard_drawn = river_tsumogiri.reshape(-1)
    discard_kind = jnp.where(river_riichi, 3, jnp.where(river_tsumogiri, 2, 1)).reshape(-1)

    meld_face_flat = meld_face.reshape(-1)
    meld_present_flat_full = meld_present.reshape(-1)
    meld_owner = jnp.repeat(meld_p, _MAX_MELD_TILES)
    meld_exposure_flat = meld_exposure.reshape(-1)
    meld_call_flat = jnp.repeat(call_raw_flat, _MAX_MELD_TILES)
    meld_red_flat = meld_red.reshape(-1)
    meld_drawn_flat = meld_drawn.reshape(-1)
    meld_kind_flat = jnp.repeat(meld_kind.reshape(-1), _MAX_MELD_TILES)
    meld_source_flat = meld_source.reshape(-1)

    pub_faces = jnp.concatenate((discard_face, meld_face_flat, indicator_face))
    pub_present = jnp.concatenate((discard_present, meld_present_flat_full, indicator_present))
    pub_origin = jnp.concatenate(
        (
            jnp.full((_DISCARD_CANDIDATES,), 3, dtype=jnp.int32),
            jnp.full((_MELD_CANDIDATES,), 4, dtype=jnp.int32),
            jnp.full((_MAX_DORA,), 5, dtype=jnp.int32),
        )
    )
    pub_owner_abs = jnp.concatenate(
        (
            discard_owner,
            meld_owner,
            jnp.full((_MAX_DORA,), 4, dtype=jnp.int32),
        )
    )
    pub_source_abs = jnp.concatenate(
        (
            jnp.full((_DISCARD_CANDIDATES,), 4, dtype=jnp.int32),
            meld_source_flat,
            jnp.full((_MAX_DORA,), 4, dtype=jnp.int32),
        )
    )
    pub_exposure_raw = jnp.concatenate((discard_exposure, meld_exposure_flat, indicator_exposure))
    pub_call_raw = jnp.concatenate(
        (
            discard_call,
            meld_call_flat,
            jnp.zeros((_MAX_DORA,), dtype=jnp.int32),
        )
    )
    pub_red = jnp.concatenate((discard_red, meld_red_flat, indicator_red))
    pub_drawn = jnp.concatenate(
        (
            discard_drawn,
            meld_drawn_flat,
            jnp.zeros((_MAX_DORA,), dtype=jnp.bool_),
        )
    )
    pub_kind = jnp.concatenate(
        (
            discard_kind,
            meld_kind_flat,
            jnp.full((_MAX_DORA,), 13, dtype=jnp.int32),
        )
    )

    pub_sort_key = pub_exposure_raw.astype(jnp.int32)
    pub_sort_key = pub_sort_key * _SORT_POSITION_BASE + pub_call_raw
    pub_sort_key = pub_sort_key * 6 + pub_origin
    pub_sort_key = pub_sort_key * 5 + pub_owner_abs
    pub_sort_key = pub_sort_key * 5 + pub_source_abs
    pub_sort_key = pub_sort_key * 14 + pub_kind
    pub_sort_key = pub_sort_key * 2 + pub_drawn.astype(jnp.int32)
    pub_sort_key = pub_sort_key * 2 + pub_red.astype(jnp.int32)

    pub_top, pub_valid, public_count, public_red = _select_public_min4_and_counts(
        pub_faces, pub_present, pub_red, pub_sort_key
    )

    pub_slot = jnp.clip(slot_ids - h_clamped[:, None], 0, COPY_RECORD_COUNT - 1)
    pub_idx = jnp.take_along_axis(pub_top, pub_slot, axis=1)
    pub_sel = (~own_present_4) & jnp.take_along_axis(pub_valid, pub_slot, axis=1)
    selected = own_present_4 | pub_sel

    pub_owner_val = pub_owner_abs[pub_idx]
    pub_owner_rel = jnp.where(pub_owner_val < 4, _relative(pub_owner_val, actor), 4)
    pub_source_val = pub_source_abs[pub_idx]
    pub_source_rel = jnp.where(pub_source_val < 4, _relative(pub_source_val, actor), 4)
    pub_exp = jnp.where(pub_sel, pub_exposure_raw[pub_idx], 0).astype(jnp.float32)
    pub_call = jnp.where(pub_sel, pub_call_raw[pub_idx], 0).astype(jnp.float32)

    record_fields = jnp.stack(
        (
            selected.astype(jnp.float32),
            jnp.where(
                own_present_4, own_origin_4, jnp.where(pub_sel, pub_origin[pub_idx], 0)
            ).astype(jnp.float32),
            jnp.where(own_present_4, 0, jnp.where(pub_sel, pub_owner_rel, 0)).astype(jnp.float32),
            jnp.where(own_present_4, 4, jnp.where(pub_sel, pub_source_rel, 0)).astype(jnp.float32),
            jnp.where(pub_exp > 0.0, pub_exp / _POSITION_SCALE, 0.0),
            jnp.where(pub_call > 0.0, pub_call / _POSITION_SCALE, 0.0),
            jnp.where(own_present_4, own_red_4, jnp.where(pub_sel, pub_red[pub_idx], False)).astype(
                jnp.float32
            ),
            jnp.where(
                own_present_4, own_drawn_4, jnp.where(pub_sel, pub_drawn[pub_idx], False)
            ).astype(jnp.float32),
            jnp.where(own_present_4, 0, jnp.where(pub_sel, pub_kind[pub_idx], 0)).astype(
                jnp.float32
            ),
        ),
        axis=-1,
    )

    # Tile rows.
    tile_head = jnp.stack(
        (
            hand.astype(jnp.float32),
            own_red.astype(jnp.float32),
            jnp.where(drawn_present, tiles == drawn_face, False).astype(jnp.float32),
            (drawn_red & (tiles == drawn_face)).astype(jnp.float32),
            public_count.astype(jnp.float32),
            public_red.astype(jnp.float32),
        ),
        axis=1,
    )
    tile_rows = jnp.concatenate(
        (
            tile_head,
            indicator_columns,
            record_fields.reshape(TILE_FACES, -1),
            riichi_tile_present[:, None].astype(jnp.float32),
        ),
        axis=1,
    )

    # Seat rows.
    relative_seats = jnp.arange(4, dtype=jnp.int32)
    absolute_seats = jnp.mod(actor + relative_seats, 4)
    seat_wind = round_state.seat_wind.astype(jnp.int32)
    init_wind = round_state.init_wind.astype(jnp.int32)
    dealer = round_state.dealer.astype(jnp.int32)
    round_index = round_state.round.astype(jnp.int32)
    round_wind = round_index // 4
    rank = _rank_of(scores, init_wind)

    is_call_history = hist_is_chi | hist_is_pon | hist_is_open_kan | hist_is_self_kan
    player_match = hist_player[:, None] == player_ids[None, :]
    event_flags = jnp.stack((hist_valid, hist_is_discard, is_call_history, hist_is_riichi), axis=0)
    last_events = jnp.max(
        jnp.where(
            event_flags[:, :, None] & player_match[None, :, :],
            history_one[None, :, None],
            0,
        ),
        axis=1,
    )
    last_public_raw, last_discard_raw, last_call_raw, riichi_declared_raw = (
        last_events[0],
        last_events[1],
        last_events[2],
        last_events[3],
    )

    def position(raw: jax.Array) -> jax.Array:
        values = raw[absolute_seats].astype(jnp.float32)
        return jnp.where(values > 0.0, values / _POSITION_SCALE, 0.0)

    riichi_state = players.riichi[absolute_seats]
    riichi_declared_state = players.riichi_declared[absolute_seats]
    furiten = players.furiten_by_discard[actor] | players.furiten_by_pass[actor]
    furiten_ordinal = jnp.where(furiten, jnp.where(players.riichi[actor], 2, 1), 0)
    is_self_seat = relative_seats == 0
    seat_cols = jnp.stack(
        (
            jnp.ones((4,), dtype=jnp.float32),
            relative_seats.astype(jnp.float32) / 3.0,
            seat_wind[absolute_seats].astype(jnp.float32) / 3.0,
            (dealer == absolute_seats).astype(jnp.float32),
            scores[absolute_seats].astype(jnp.float32) * 100.0 / 100_000.0,
            (rank[absolute_seats] - 1).astype(jnp.float32) / 3.0,
            jnp.where(riichi_state, 2.0, jnp.where(riichi_declared_state, 1.0, 0.0)) / 2.0,
            players.ippatsu[absolute_seats].astype(jnp.float32),
            players.meld_counts[absolute_seats].astype(jnp.float32) / 4.0,
            position(last_public_raw),
            position(last_discard_raw),
            position(last_call_raw),
            position(riichi_declared_raw),
            init_wind[absolute_seats].astype(jnp.float32) / 3.0,
            (state.current_player == absolute_seats).astype(jnp.float32),
            jnp.where(is_self_seat, furiten_ordinal.astype(jnp.float32) / 3.0, 0.0),
            jnp.where(is_self_seat, active & legal[_ACTION_TSUMO], False).astype(jnp.float32),
            jnp.where(is_self_seat, active & legal[_ACTION_RIICHI], False).astype(jnp.float32),
            jnp.mod(dealer - absolute_seats, 4).astype(jnp.float32) / 3.0,
            jnp.mod(seat_wind[absolute_seats] - round_wind, 4).astype(jnp.float32) / 3.0,
            riichi_called[absolute_seats].astype(jnp.float32),
        ),
        axis=1,
    )
    seat_block = jnp.concatenate(
        (seat_cols, jnp.zeros((4, TOKEN_WIDTH - 21), dtype=jnp.float32)), axis=1
    )

    # Match row.
    phase = jnp.where(
        active,
        jnp.where(
            is_discard_node | legal[_ACTION_TSUMO],
            1,
            jnp.where(round_state.kan_declared, 3, 2),
        ),
        0,
    )
    live_wall = jnp.maximum(
        round_state.next_deck_ix.astype(jnp.int32) - round_state.last_deck_ix.astype(jnp.int32) + 1,
        0,
    )
    kan_count = players.n_kan.astype(jnp.int32).sum()
    match_head = jnp.stack(
        (
            jnp.float32(1.0),
            round_wind.astype(jnp.float32) / 3.0,
            ((round_index % 4) + 1).astype(jnp.float32) / 16.0,
            round_state.honba.astype(jnp.float32) / 8.0,
            round_state.kyotaku.astype(jnp.float32) / 4.0,
            jnp.mod(dealer - actor, 4).astype(jnp.float32) / 3.0,
            live_wall.astype(jnp.float32) / 70.0,
            kan_count.astype(jnp.float32) / 4.0,
            phase.astype(jnp.float32) / 5.0,
            (dealer == actor).astype(jnp.float32),
            seat_wind[actor].astype(jnp.float32) / 3.0,
            round_index.astype(jnp.float32) / 16.0,
            (scores.max() - scores.min()).astype(jnp.float32) * 100.0 / 100_000.0,
            scores[actor].astype(jnp.float32) * 100.0 / 100_000.0,
            (rank[actor] - 1).astype(jnp.float32) / 3.0,
            jnp.mod(state.current_player - actor, 4).astype(jnp.float32) / 3.0,
        )
    )
    match_row = jnp.concatenate((match_head, jnp.zeros((TOKEN_WIDTH - 16,), dtype=jnp.float32)))

    return jnp.concatenate((tile_rows, seat_block, match_row[None, :]), axis=0)
