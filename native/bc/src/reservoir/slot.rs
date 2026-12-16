//! Cache-line-aligned AoS reservoir slot layout, huge-page hinting, and uninitialized slice helpers.

use std::mem::MaybeUninit;
use std::ptr;

use crate::mahjax_wire::{ACTION_WIDTH, TILE_FACES};
use crate::mahjax_wire_v71::TOKEN_ELEMS_V71;

/// Number of action rows stored inline inside each [`ReservoirSlot`].
/// Covers ~99.5% of Riichi decisions (mean ~8.5 legal actions) with zero per-slot heap allocations.
pub(crate) const INLINE_ACT_ROWS: usize = 16;
const INLINE_ACT_BYTES: usize = INLINE_ACT_ROWS * ACTION_WIDTH;

/// Minimum allocation size (`16 MiB`) before issuing a Linux `MADV_HUGEPAGE` hint.
#[cfg(target_os = "linux")]
const HUGEPAGE_MIN_BYTES: usize = 16 * 1024 * 1024;

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: core::ffi::c_int = 14;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn madvise(
        addr: *mut core::ffi::c_void,
        length: usize,
        advice: core::ffi::c_int,
    ) -> core::ffi::c_int;
}

/// Best-effort transparent huge-page hint for large contiguous backing slabs (`>= 16 MiB`).
///
/// # Safety
/// When `ptr_val` is non-null, `[ptr_val, ptr_val + cap_elems)` must lie within a single live
/// heap allocation owned or borrowed for the duration of this call.
#[inline]
pub(crate) unsafe fn advise_hugepage_slice<T>(ptr_val: *mut T, cap_elems: usize) {
    #[cfg(target_os = "linux")]
    {
        // 64 KiB is an integer multiple of every Linux base page size (4 KiB, 16 KiB, 64 KiB).
        const PAGE_ALIGN: usize = 64 * 1024;
        let bytes = cap_elems.saturating_mul(size_of::<T>());
        if ptr_val.is_null() || bytes < HUGEPAGE_MIN_BYTES {
            return;
        }
        let base = ptr_val as usize;
        let Some(end) = base.checked_add(bytes) else {
            return;
        };
        let aligned_start = (base.saturating_add(PAGE_ALIGN - 1)) & !(PAGE_ALIGN - 1);
        if aligned_start >= end {
            return;
        }
        let aligned_len = end - aligned_start;
        // SAFETY: Caller guarantees `[base, end)` is a live allocation; `[aligned_start, end)` is
        // a page-aligned subrange strictly inside it. `madvise` is a non-destructive kernel VM
        // hint whose non-zero error return is safely ignored.
        unsafe {
            let _ = madvise(
                ptr_val.with_addr(aligned_start).cast::<core::ffi::c_void>(),
                aligned_len,
                MADV_HUGEPAGE,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr_val, cap_elems);
    }
}

#[inline]
pub(super) fn write_uninit_slice<T: Copy>(dst: &mut [MaybeUninit<T>], src: &[T]) {
    assert_eq!(dst.len(), src.len(), "write_uninit_slice length mismatch");
    // SAFETY: `dst` and `src` are valid non-overlapping slices of verified identical length,
    // `T: Copy`, and `MaybeUninit<T>` has identical size and alignment to `T`.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<T>(), src.len());
    }
}

#[inline]
pub(super) fn prepare_vec_uninit<T>(v: &mut Vec<T>, needed: usize) {
    v.clear();
    if v.capacity() < needed {
        v.reserve_exact(needed);
        // SAFETY: `v.as_mut_ptr()` points to a live allocation of `v.capacity()` elements.
        unsafe {
            advise_hugepage_slice(v.as_mut_ptr(), v.capacity());
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ReservoirDecisionMeta {
    pub legal_u8: u8,
    pub chosen_u8: u8,
    pub soft_target4: [f32; 4],
    pub final_rank_u8: u8,
    pub actor_weight_f32: f32,
    pub forced_u8: u8,
    pub b1_owner_u8: [u8; TILE_FACES],
    pub b2a_tenpai_u8: [u8; 3],
    pub b2b_waits_u64: [u64; 3],
    pub b3_delta_f32: f32,
    pub b3_outcome_u8: u8,
    #[cfg(test)]
    pub game_id: usize,
}

/// Decoded and target-annotated v7.1 game ready for bulk insertion into
/// [`super::ReservoirV71`] or sequential chunk emission.
pub(crate) struct PreparedGameV71 {
    pub tokens_bf16: Vec<u16>,
    pub actions_i8: Vec<i8>,
    pub offsets_u32: Vec<u32>,
    pub meta: Vec<ReservoirDecisionMeta>,
}

/// Borrowed slice of a [`PreparedGameV71`] starting at `dec_start` (supports mid-game resume).
#[derive(Clone, Copy)]
pub(crate) struct PushGameSlice<'a> {
    pub game: &'a PreparedGameV71,
    pub dec_start: usize,
}

/// Cache-line-aligned AoS reservoir slot collapsing tokens, inline actions (`<= 16` rows), and
/// metadata into one contiguous `5,376 B` (`84` cache lines) DRAM row access.
#[repr(C, align(64))]
pub(crate) struct ReservoirSlot {
    pub tokens_bf16: [u16; TOKEN_ELEMS_V71],
    pub actions_inline: [i8; INLINE_ACT_BYTES],
    pub meta: ReservoirDecisionMeta,
}

const _: () = {
    assert!(align_of::<ReservoirSlot>() == 64);
    assert!(size_of::<ReservoirSlot>() == 5376);
    assert!(!std::mem::needs_drop::<ReservoirSlot>());
};

/// Writes all fields of a [`ReservoirSlot`] directly through `dst` without materializing a
/// `5.3 KiB` stack temporary.
///
/// # Safety
/// `dst` must be 64-byte aligned and point to valid writable (initialized or uninitialized)
/// memory exclusively accessed by this call.
#[inline]
pub(super) unsafe fn write_slot_fields(
    dst: *mut ReservoirSlot,
    tokens: &[u16],
    actions: &[i8],
    meta: ReservoirDecisionMeta,
) {
    debug_assert_eq!(
        tokens.len(),
        TOKEN_ELEMS_V71,
        "token slice must be 2496 u16s"
    );
    debug_assert_eq!(
        actions.len(),
        usize::from(meta.legal_u8) * ACTION_WIDTH,
        "actions length must match legal_u8 * 16"
    );
    // SAFETY: Caller guarantees `dst` is valid, properly aligned, and exclusively writable.
    // All three fields are written completely so the slot contains zero uninitialized field data.
    unsafe {
        let tok_ptr = ptr::addr_of_mut!((*dst).tokens_bf16).cast::<u16>();
        ptr::copy_nonoverlapping(tokens.as_ptr(), tok_ptr, TOKEN_ELEMS_V71);

        let act_ptr = ptr::addr_of_mut!((*dst).actions_inline).cast::<i8>();
        if actions.len() <= INLINE_ACT_BYTES {
            ptr::copy_nonoverlapping(actions.as_ptr(), act_ptr, actions.len());
            if actions.len() < INLINE_ACT_BYTES {
                ptr::write_bytes(
                    act_ptr.add(actions.len()),
                    0,
                    INLINE_ACT_BYTES - actions.len(),
                );
            }
        } else {
            // Overflow actions live in `ReservoirV71::overflow_acts`; keep inline bytes initialized.
            ptr::write_bytes(act_ptr, 0, INLINE_ACT_BYTES);
        }

        ptr::addr_of_mut!((*dst).meta).write(meta);
    }
}

#[derive(Clone, Copy)]
pub(super) struct PushItem {
    pub game_idx: u32,
    pub dec_idx: u32,
    pub slot_u32: u32,
}

#[derive(Clone, Copy)]
pub(super) struct SyncSlotsPtr(pub *mut ReservoirSlot);

// SAFETY: Used strictly within `ReservoirV71::push_batch` Phase 2, where Phase 1 assigns a
// strictly unique `slot_u32 < new_slots_len <= slots.capacity()` to every `PushItem`, guaranteeing
// disjoint per-thread writes with no active `&self.slots` references.
unsafe impl Send for SyncSlotsPtr {}
// SAFETY: See `Send` invariant above.
unsafe impl Sync for SyncSlotsPtr {}
