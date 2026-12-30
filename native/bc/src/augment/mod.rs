//! Exact 2x `m <-> p` (Man <-> Pin) suit-swap symmetry augmentation for Hydra3 v7.1 decisions.
//!
//! Swapping Man (`0..9`, red `34`) and Pin (`9..18`, red `35`) while leaving Sou (`18..27`, red
//! `36`) and Honors (`27..34`) fixed is 100% rule-invariant in Riichi Mahjong (including
//! Ryuuiisou, which only involves Sou and Green Dragon, and dora indicator wraparound within
//! each suit).

mod action_map;
mod suit_perm;
mod tile_map;

#[cfg(test)]
mod tests_mp;
#[cfg(test)]
mod tests_s3;
#[cfg(test)]
mod tests_s3_guard;
#[cfg(test)]
mod tests_s3_replay;

pub(crate) use action_map::{augment_decision_mp_swap, should_swap_seeded};
pub use suit_perm::{
    S3_SUIT_INV, S3_SUIT_PERMS, S3AugmentAux, S3GuardMode, augment_decision_s3_v72,
    permute_action_id_s3, permute_face_s3, permute_waits_mask_s3, pick_s3_perm_seeded,
};
pub use tile_map::{
    permute_raw_decision_s3_inplace, permute_tile37_s3, raw_decision_s3_guard_mode,
};
