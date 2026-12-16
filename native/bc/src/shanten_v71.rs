//! Shared `mahcu/assets/shanten_cache.bin` 2-bit packed table and exact v7.1
//! shanten, 1-step live ukeire, `riichi_tenpai`, and opponent wait evaluator.
//! Matches `mahcu/src/tables.cpp:82-127`, `mahcu/include/mahcu/shanten.hpp`, and
//! `v71_wire_abi.txt` §3 bit-for-bit.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use super::mahjax_wire::{TILE_FACES, is_five_face};

pub(crate) const SUIT_CODE_COUNT: usize = 1_953_125; // 5^9
pub(crate) const HONOR_CODE_COUNT: usize = 78_125; // 5^7
pub(crate) const SHANTEN_ROW_COUNT: usize = SUIT_CODE_COUNT + HONOR_CODE_COUNT;
pub(crate) const SHANTEN_NOT_IN_HAND: i8 = 14;
pub(crate) const POW5: [usize; 9] = [390_625, 78_125, 15_625, 3_125, 625, 125, 25, 5, 1];
const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

#[inline]
const fn is_orphan(f: usize) -> bool {
    f >= 27 || f.is_multiple_of(9) || f % 9 == 8
}
#[inline]
const fn face_group(f: usize) -> usize {
    if f < 27 { f / 9 } else { 3 }
}
#[inline]
const fn face_pow5(f: usize) -> usize {
    if f < 27 {
        POW5[f % 9]
    } else {
        POW5[(f - 27) + 2]
    }
}

static SHANTEN_TABLE: OnceLock<ShantenTable> = OnceLock::new();
static FALLBACK_SHANTEN: ShantenTable = ShantenTable::FallbackDp;

pub(crate) enum ShantenTable {
    Packed(Box<[u32]>),
    FallbackDp,
}

fn pack_shanten_bytes(bytes: &[u8]) -> Result<Box<[u32]>, String> {
    let expected = SHANTEN_ROW_COUNT * 9 * 4;
    if bytes.len() != expected {
        return Err(format!(
            "shanten_cache.bin size {}, expected {expected}",
            bytes.len()
        ));
    }
    let (chunks, rem) = bytes.as_chunks::<36>();
    if !rem.is_empty() || chunks.len() != SHANTEN_ROW_COUNT {
        return Err("shanten_cache.bin alignment error".to_owned());
    }
    let mut packed = vec![0u32; SHANTEN_ROW_COUNT].into_boxed_slice();
    for (row, chunk) in chunks.iter().enumerate() {
        let mut word = 0u32;
        for col in 0..9usize {
            let o = col * 4;
            let val = u32::from_le_bytes([chunk[o], chunk[o + 1], chunk[o + 2], chunk[o + 3]]);
            if val > 3 {
                return Err(format!("shanten_cache.bin val {val} > 3 at {row}:{col}"));
            }
            word |= val << (col * 2);
        }
        packed[row] = word;
    }
    Ok(packed)
}

fn resolve_shanten_path(assets_dir: Option<&Path>) -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::with_capacity(10);
    let push_path = |p: &Path, out: &mut Vec<PathBuf>| {
        out.push(if p.is_file() {
            p.to_path_buf()
        } else {
            p.join("shanten_cache.bin")
        });
    };
    if let Some(dir) = assets_dir {
        push_path(dir, &mut cands);
    }
    if let Some(env_dir) = env::var_os("HYDRA3_MAHCU_ASSETS") {
        push_path(Path::new(&env_dir), &mut cands);
    }
    cands.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mahcu/assets/shanten_cache.bin"));
    if let Ok(cwd) = env::current_dir() {
        for anc in cwd.ancestors().take(4) {
            cands.push(anc.join("mahcu/assets/shanten_cache.bin"));
        }
    }
    if let Ok(exe) = env::current_exe() {
        for anc in exe.ancestors().take(5) {
            cands.push(anc.join("mahcu/assets/shanten_cache.bin"));
        }
    }
    cands.into_iter().find(|p| p.is_file())
}

fn load_or_fallback_into<'a>(
    slot: &'a OnceLock<ShantenTable>,
    fallback: &'a ShantenTable,
    resolved_path: Option<PathBuf>,
) -> Result<&'a ShantenTable, String> {
    if let Some(t) = slot.get() {
        return Ok(t);
    }
    if let Some(path) = resolved_path {
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let packed = ShantenTable::Packed(pack_shanten_bytes(&bytes)?);
        Ok(slot.get_or_init(|| packed))
    } else {
        Ok(fallback)
    }
}

/// Loads (once per process) `mahcu/assets/shanten_cache.bin` into a 7.75 MiB 2-bit packed table.
///
/// When `shanten_cache.bin` is absent, returns a static `FallbackDp` reference without latching
/// `SHANTEN_TABLE` so a subsequent call supplying a valid `assets_dir` can still load the packed
/// table.
pub(crate) fn shanten_table(assets_dir: Option<&Path>) -> Result<&'static ShantenTable, String> {
    load_or_fallback_into(
        &SHANTEN_TABLE,
        &FALLBACK_SHANTEN,
        resolve_shanten_path(assets_dir),
    )
}

#[inline]
fn decode_word(word: u32) -> ([u8; 5], [u8; 5]) {
    let (mut wo, mut wp) = ([0u8; 5], [0u8; 5]);
    wp[0] = ((word >> 8) & 3) as u8;
    for s in 1..=4 {
        wo[s] = wo[s - 1] + ((word >> ((s - 1) * 2)) & 3) as u8;
        wp[s] = wp[s - 1] + ((word >> ((4 + s) * 2)) & 3) as u8;
    }
    (wo, wp)
}

struct FallbackDpCtx {
    c: [i8; 9],
    cap: [i8; 9],
    n: usize,
    is_h: bool,
    best: [[u8; 2]; 5],
}

impl FallbackDpCtx {
    fn dfs(&mut self, idx: usize, m: usize, p: usize, cost: u8) {
        if (m..=4).all(|mm| (p..=1).all(|pp| cost >= self.best[mm][pp])) {
            return;
        }
        let mut i = idx;
        while i < self.n && self.c[i] == 0 {
            i += 1;
        }
        if i >= self.n {
            for (mm, row) in self.best.iter_mut().enumerate().skip(m) {
                for (pp, slot) in row.iter_mut().enumerate().skip(p) {
                    *slot = (*slot).min(cost.saturating_add(((mm - m) * 3 + (pp - p) * 2) as u8));
                }
            }
            return;
        }
        if p == 0 && self.cap[i] >= 2 {
            let tk = self.c[i].min(2);
            self.c[i] -= tk;
            self.cap[i] -= 2;
            self.dfs(i, m, 1, cost + (2 - tk) as u8);
            self.cap[i] += 2;
            self.c[i] += tk;
        }
        if m < 4 {
            if self.cap[i] >= 3 {
                let tk = self.c[i].min(3);
                self.c[i] -= tk;
                self.cap[i] -= 3;
                self.dfs(i, m + 1, p, cost + (3 - tk) as u8);
                self.cap[i] += 3;
                self.c[i] += tk;
            }
            if !self.is_h {
                for st in i.saturating_sub(2)..=i.min(6) {
                    if (st < i && self.c[st] > 0) || (st + 1 < i && self.c[st + 1] > 0) {
                        continue;
                    }
                    if self.cap[st] < 1 || self.cap[st + 1] < 1 || self.cap[st + 2] < 1 {
                        continue;
                    }
                    let (t0, t1, t2) = (
                        self.c[st].min(1),
                        self.c[st + 1].min(1),
                        self.c[st + 2].min(1),
                    );
                    self.c[st] -= t0;
                    self.c[st + 1] -= t1;
                    self.c[st + 2] -= t2;
                    self.cap[st] -= 1;
                    self.cap[st + 1] -= 1;
                    self.cap[st + 2] -= 1;
                    self.dfs(i, m + 1, p, cost + (3 - t0 - t1 - t2) as u8);
                    self.cap[st] += 1;
                    self.cap[st + 1] += 1;
                    self.cap[st + 2] += 1;
                    self.c[st] += t0;
                    self.c[st + 1] += t1;
                    self.c[st + 2] += t2;
                }
            }
        }
        let saved = self.c[i];
        self.c[i] = 0;
        self.dfs(i + 1, m, p, cost);
        self.c[i] = saved;
    }
}

fn fallback_group_costs(code: usize) -> ([u8; 5], [u8; 5]) {
    let is_h = code >= SUIT_CODE_COUNT;
    let mut rem = if is_h { code - SUIT_CODE_COUNT } else { code };
    let n = if is_h { 7 } else { 9 };
    let mut c = [0i8; 9];
    for i in (0..n).rev() {
        c[i] = (rem % 5) as i8;
        rem /= 5;
    }
    let mut ctx = FallbackDpCtx {
        c,
        cap: [4; 9],
        n,
        is_h,
        best: [[31u8; 2]; 5],
    };
    ctx.dfs(0, 0, 0, 0);
    (
        std::array::from_fn(|s| ctx.best[s][0]),
        std::array::from_fn(|s| ctx.best[s][1]),
    )
}

impl ShantenTable {
    #[inline]
    pub(crate) fn group_costs(&self, code: usize) -> ([u8; 5], [u8; 5]) {
        match self {
            Self::Packed(buf) => decode_word(buf[code.min(SHANTEN_ROW_COUNT - 1)]),
            Self::FallbackDp => fallback_group_costs(code),
        }
    }

    pub(crate) fn base_codes(hand34: &[u8; TILE_FACES]) -> [usize; 4] {
        let mut codes = [0usize; 4];
        for (g, slot) in codes[..3].iter_mut().enumerate() {
            let mut code = 0usize;
            for (r, &pw) in POW5.iter().enumerate() {
                code += usize::from(hand34[g * 9 + r]) * pw;
            }
            *slot = code;
        }
        let mut hcode = SUIT_CODE_COUNT;
        for h in 0..7 {
            hcode += usize::from(hand34[27 + h]) * POW5[h + 2];
        }
        codes[3] = hcode;
        codes
    }
}

type GroupRow = ([u8; 5], [u8; 5]);

#[inline]
fn merge_two(a: GroupRow, b: GroupRow, t: usize) -> GroupRow {
    let (mut n0, mut n1) = ([63u8; 5], [63u8; 5]);
    for i in 0..=t {
        for j in 0..=(t - i) {
            let s = i + j;
            n0[s] = n0[s].min(a.0[i] + b.0[j]);
            n1[s] = n1[s].min((a.1[i] + b.0[j]).min(a.0[i] + b.1[j]));
        }
    }
    (n0, n1)
}

#[inline]
fn combine_final(a: GroupRow, b: GroupRow, t: usize) -> i8 {
    let mut best = 63u8;
    for i in 0..=t {
        let j = t - i;
        best = best.min((a.1[i] + b.0[j]).min(a.0[i] + b.1[j]));
    }
    (best as i8) - 1
}

#[inline]
fn special_base(hand34: &[u8; TILE_FACES]) -> (i8, i8, i8, i8) {
    let (mut p, mut k, mut op, mut ok) = (0i8, 0i8, 0i8, 0i8);
    for &c in hand34 {
        p += i8::from(c >= 2);
        k += i8::from(c > 0);
    }
    for &o in &ORPHANS {
        op += i8::from(hand34[o] >= 2);
        ok += i8::from(hand34[o] > 0);
    }
    (p, k, op, ok)
}
#[inline]
fn chiitoi_sh(p: i8, k: i8) -> i8 {
    7 - p + (7 - k).max(0) - 1
}
#[inline]
fn kokushi_sh(op: i8, ok: i8) -> i8 {
    13 - ok - i8::from(op > 0)
}

struct GroupDpSetup {
    base_codes: [usize; 4],
    pairs: [GroupRow; 6], // 01, 23, 02, 13, 03, 12
    other: [GroupRow; 4],
    special: (i8, i8, i8, i8),
    full_shanten: i8,
}

impl GroupDpSetup {
    fn build(table: &ShantenTable, hand34: &[u8; TILE_FACES], meld_count: u8) -> Self {
        let t = usize::from(4u8.saturating_sub(meld_count));
        let base_codes = ShantenTable::base_codes(hand34);
        let b: [GroupRow; 4] = std::array::from_fn(|g| table.group_costs(base_codes[g]));
        let (p01, p23) = (merge_two(b[0], b[1], t), merge_two(b[2], b[3], t));
        let (p02, p13) = (merge_two(b[0], b[2], t), merge_two(b[1], b[3], t));
        let (p03, p12) = (merge_two(b[0], b[3], t), merge_two(b[1], b[2], t));
        let other = [
            merge_two(b[1], p23, t),
            merge_two(b[0], p23, t),
            merge_two(p01, b[3], t),
            merge_two(p01, b[2], t),
        ];
        let special = special_base(hand34);
        let full_norm = combine_final(p01, p23, t);
        let full_shanten = if meld_count == 0 {
            full_norm
                .min(chiitoi_sh(special.0, special.1))
                .min(kokushi_sh(special.2, special.3))
        } else {
            full_norm
        };
        Self {
            base_codes,
            pairs: [p01, p23, p02, p13, p03, p12],
            other,
            special,
            full_shanten,
        }
    }
    #[inline]
    fn rem_pair(&self, g1: usize, g2: usize) -> GroupRow {
        match 15u8 ^ (1u8 << g1) ^ (1u8 << g2) {
            0b0011 => self.pairs[0],
            0b1100 => self.pairs[1],
            0b0101 => self.pairs[2],
            0b1010 => self.pairs[3],
            0b1001 => self.pairs[4],
            _ => self.pairs[5],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodePhase {
    Discard,
    Response,
}

pub(crate) struct ShantenInput<'a> {
    pub hand34: &'a [u8; TILE_FACES],
    pub meld_count: u8,
    pub phase: NodePhase,
    pub tiles_seen: &'a [u8; TILE_FACES],
    pub dora_mult: &'a [u8; TILE_FACES],
    pub own_red: &'a [bool; TILE_FACES],
    pub pub_red: &'a [bool; TILE_FACES],
    pub own_discarded_river: &'a [bool; TILE_FACES],
}

pub(crate) struct ShantenV71Out {
    pub full_shanten: i8,
    pub min_d_sh: i8,
    pub d_norm: [i8; TILE_FACES],
    pub d_pairs: [i8; TILE_FACES],
    pub d_orph: [i8; TILE_FACES],
    pub d_min: [i8; TILE_FACES],
    pub ukeire_live: [u16; TILE_FACES],
    pub ukeire_kinds: [u8; TILE_FACES],
    pub ukeire_dora: [u16; TILE_FACES],
    pub riichi_tenpai: [bool; TILE_FACES],
    pub disc_tenpai_furiten: [bool; TILE_FACES],
    pub max_best_ukeire: u16,
    pub max_tenpai_wait_live: u16,
    pub is_own_wait: [bool; TILE_FACES],
    pub is_effective_tile: [bool; TILE_FACES],
    pub full_ukeire_live: u16,
    pub live_wait_cnt: u16,
}

pub(crate) fn compute_shanten_v71(table: &ShantenTable, inp: &ShantenInput<'_>) -> ShantenV71Out {
    let (hand34, t, closed) = (
        inp.hand34,
        usize::from(4u8.saturating_sub(inp.meld_count)),
        inp.meld_count == 0,
    );
    let setup = GroupDpSetup::build(table, hand34, inp.meld_count);
    let (bp, bk, bop, bok) = setup.special;
    let mut add_rows = [([0u8; 5], [0u8; 5]); TILE_FACES];
    for (a, &ca) in hand34.iter().enumerate() {
        if ca < 4 {
            add_rows[a] = table.group_costs(setup.base_codes[face_group(a)] + face_pow5(a));
        }
    }
    let mut out = ShantenV71Out {
        full_shanten: setup.full_shanten,
        min_d_sh: SHANTEN_NOT_IN_HAND,
        d_norm: [SHANTEN_NOT_IN_HAND; TILE_FACES],
        d_pairs: [SHANTEN_NOT_IN_HAND; TILE_FACES],
        d_orph: [SHANTEN_NOT_IN_HAND; TILE_FACES],
        d_min: [SHANTEN_NOT_IN_HAND; TILE_FACES],
        ukeire_live: [0; TILE_FACES],
        ukeire_kinds: [0; TILE_FACES],
        ukeire_dora: [0; TILE_FACES],
        riichi_tenpai: [false; TILE_FACES],
        disc_tenpai_furiten: [false; TILE_FACES],
        max_best_ukeire: 0,
        max_tenpai_wait_live: 0,
        is_own_wait: [false; TILE_FACES],
        is_effective_tile: [false; TILE_FACES],
        full_ukeire_live: 0,
        live_wait_cnt: 0,
    };
    if inp.phase == NodePhase::Response {
        for (a, &ca) in hand34.iter().enumerate() {
            if ca >= 4 {
                continue;
            }
            let n_sh = combine_final(add_rows[a], setup.other[face_group(a)], t);
            let new_sh = if closed {
                let (opa, oka) = if is_orphan(a) {
                    (bop + i8::from(ca == 1), bok + i8::from(ca == 0))
                } else {
                    (bop, bok)
                };
                n_sh.min(chiitoi_sh(bp + i8::from(ca == 1), bk + i8::from(ca == 0)))
                    .min(kokushi_sh(opa, oka))
            } else {
                n_sh
            };
            let live = u16::from(4u8.saturating_sub(inp.tiles_seen[a]));
            if new_sh == -1 {
                out.is_own_wait[a] = true;
                out.live_wait_cnt += live;
            }
            if new_sh < setup.full_shanten {
                out.is_effective_tile[a] = true;
                out.full_ukeire_live += live;
            }
        }
        return out;
    }
    let mut sub_rows = [([0u8; 5], [0u8; 5]); TILE_FACES];
    for (d, &cd) in hand34.iter().enumerate() {
        if cd == 0 {
            continue;
        }
        let gd = face_group(d);
        sub_rows[d] = table.group_costs(setup.base_codes[gd] - face_pow5(d));
        let dn = combine_final(sub_rows[d], setup.other[gd], t);
        out.d_norm[d] = dn;
        if closed {
            let (opd, okd) = if is_orphan(d) {
                (bop - i8::from(cd == 2), bok - i8::from(cd == 1))
            } else {
                (bop, bok)
            };
            let (dp, do_) = (
                chiitoi_sh(bp - i8::from(cd == 2), bk - i8::from(cd == 1)),
                kokushi_sh(opd, okd),
            );
            out.d_pairs[d] = dp;
            out.d_orph[d] = do_;
            out.d_min[d] = dn.min(dp).min(do_);
        } else {
            out.d_min[d] = dn;
        }
        out.min_d_sh = out.min_d_sh.min(out.d_min[d]);
    }
    for (d, &cd) in hand34.iter().enumerate() {
        if cd == 0 {
            continue;
        }
        let (gd, d_sh, is_best) = (face_group(d), out.d_min[d], out.d_min[d] == out.min_d_sh);
        let sub_code = setup.base_codes[gd] - face_pow5(d);
        let (pd, kd) = (bp - i8::from(cd == 2), bk - i8::from(cd == 1));
        let (opd, okd) = if is_orphan(d) {
            (bop - i8::from(cd == 2), bok - i8::from(cd == 1))
        } else {
            (bop, bok)
        };
        for (a, &ca) in hand34.iter().enumerate() {
            let ha = ca - u8::from(a == d);
            if ha >= 4 {
                continue;
            }
            let new_sh = if a == d {
                setup.full_shanten
            } else {
                let ga = face_group(a);
                let n_sh = if ga == gd {
                    combine_final(
                        table.group_costs(sub_code + face_pow5(a)),
                        setup.other[gd],
                        t,
                    )
                } else {
                    combine_final(
                        merge_two(sub_rows[d], add_rows[a], t),
                        setup.rem_pair(gd, ga),
                        t,
                    )
                };
                if closed {
                    let (opa, oka) = if is_orphan(a) {
                        (opd + i8::from(ha == 1), okd + i8::from(ha == 0))
                    } else {
                        (opd, okd)
                    };
                    n_sh.min(chiitoi_sh(pd + i8::from(ha == 1), kd + i8::from(ha == 0)))
                        .min(kokushi_sh(opa, oka))
                } else {
                    n_sh
                }
            };
            if new_sh < d_sh {
                let live = u16::from(4u8.saturating_sub(inp.tiles_seen[a]));
                out.ukeire_live[d] += live;
                if live > 0 {
                    out.ukeire_kinds[d] += 1;
                    let aka =
                        u16::from(is_five_face(a as u8) && !inp.own_red[a] && !inp.pub_red[a]);
                    out.ukeire_dora[d] += u16::from(inp.dora_mult[a]) * live + aka;
                }
                if is_best {
                    out.is_effective_tile[a] = true;
                }
            }
            if d_sh == 0 && new_sh == -1 {
                out.riichi_tenpai[d] = true;
                if inp.own_discarded_river[a] || a == d {
                    out.disc_tenpai_furiten[d] = true;
                }
            }
        }
        if is_best {
            out.max_best_ukeire = out.max_best_ukeire.max(out.ukeire_live[d]);
        }
        if out.riichi_tenpai[d] {
            out.max_tenpai_wait_live = out.max_tenpai_wait_live.max(out.ukeire_live[d]);
        }
    }
    out
}

pub(crate) fn opponent_tenpai_and_waits(
    table: &ShantenTable,
    hand34: &[u8; TILE_FACES],
    meld_count: u8,
) -> (bool, u64) {
    let setup = GroupDpSetup::build(table, hand34, meld_count);
    if setup.full_shanten != 0 {
        return (false, 0);
    }
    let (t, closed, (bp, bk, bop, bok)) = (
        usize::from(4u8.saturating_sub(meld_count)),
        meld_count == 0,
        setup.special,
    );
    let mut mask = 0u64;
    for (a, &ca) in hand34.iter().enumerate() {
        if ca >= 4 {
            continue;
        }
        let ga = face_group(a);
        let n_sh = combine_final(
            table.group_costs(setup.base_codes[ga] + face_pow5(a)),
            setup.other[ga],
            t,
        );
        let new_sh = if closed {
            let (opa, oka) = if is_orphan(a) {
                (bop + i8::from(ca == 1), bok + i8::from(ca == 0))
            } else {
                (bop, bok)
            };
            n_sh.min(chiitoi_sh(bp + i8::from(ca == 1), bk + i8::from(ca == 0)))
                .min(kokushi_sh(opa, oka))
        } else {
            n_sh
        };
        if new_sh == -1 {
            mask |= 1u64 << a;
        }
    }
    (mask != 0, mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mahjax_wire::is_five_face;
    use crate::replay::hand34_waits_mask;

    #[test]
    fn shanten_table_fallback_does_not_latch_once_lock() {
        let slot: OnceLock<ShantenTable> = OnceLock::new();
        let fallback_ref = load_or_fallback_into(&slot, &FALLBACK_SHANTEN, None)
            .expect("missing cache path must return FallbackDp");
        assert!(
            matches!(fallback_ref, ShantenTable::FallbackDp),
            "missing cache path must yield FallbackDp"
        );
        assert!(
            slot.get().is_none(),
            "FallbackDp must NOT latch OnceLock so a later valid assets_dir can load Packed"
        );

        let valid_path = resolve_shanten_path(None).expect("expected shanten_cache.bin in repo");
        let packed_ref = load_or_fallback_into(&slot, &FALLBACK_SHANTEN, Some(valid_path))
            .expect("subsequent valid path must load Packed");
        assert!(
            matches!(packed_ref, ShantenTable::Packed(_)),
            "subsequent valid path must populate Packed table"
        );
        assert!(slot.get().is_some(), "OnceLock must now hold Packed table");

        // Subsequent call with None now hits the populated Packed cache.
        let cached_ref = load_or_fallback_into(&slot, &FALLBACK_SHANTEN, None).unwrap();
        assert!(matches!(cached_ref, ShantenTable::Packed(_)));
    }

    #[test]
    fn shanten_v71_packed_fallback_edge_cases_and_bruteforce_parity() {
        let table = shanten_table(None).expect("load shanten_cache.bin");
        let packed_slice = match table {
            ShantenTable::Packed(b) => b,
            ShantenTable::FallbackDp => panic!("expected Packed shanten_cache.bin in repo"),
        };
        assert_eq!(packed_slice.len(), SUIT_CODE_COUNT + HONOR_CODE_COUNT);

        // 1. Packed vs FallbackDp exact agreement across suit + honor codes (incl. 8m9m penchan & 1123455m).
        let edge_codes = [
            0usize,
            POW5[7] + POW5[8], // 8m 9m penchan
            POW5[6] + POW5[8], // 7m 9m kanchan
            2 * POW5[0] + POW5[1] + POW5[2] + POW5[3] + 2 * POW5[4], // 1123455m
            4 * POW5[0] + POW5[1] + POW5[2], // 111123m
            SUIT_CODE_COUNT + 3 * POW5[2] + 2 * POW5[8], // EEE CCC
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let eval_direct_hand =
            |t: &ShantenTable, h: &[u8; TILE_FACES], mc: u8| -> (i8, i8, i8, i8) {
                let inp = ShantenInput {
                    hand34: h,
                    meld_count: mc,
                    phase: NodePhase::Response,
                    tiles_seen: h,
                    dora_mult: &[0; TILE_FACES],
                    own_red: &[false; TILE_FACES],
                    pub_red: &[false; TILE_FACES],
                    own_discarded_river: &[false; TILE_FACES],
                };
                let full = compute_shanten_v71(t, &inp).full_shanten;
                // Also extract exact chiitoi & kokushi for closed hands.
                let (mut pairs, mut kinds, mut op, mut ok) = (0i8, 0i8, 0i8, 0i8);
                for (f, &c) in h.iter().enumerate() {
                    if c >= 2 {
                        pairs += 1;
                    }
                    if c >= 1 {
                        kinds += 1;
                    }
                    if f >= 27 || f.is_multiple_of(9) || f % 9 == 8 {
                        if c >= 2 {
                            op += 1;
                        }
                        if c >= 1 {
                            ok += 1;
                        }
                    }
                }
                let dp = if mc == 0 {
                    (6 - pairs) + (7 - kinds).max(0)
                } else {
                    14
                };
                let do_ = if mc == 0 {
                    13 - ok - i8::from(op > 0)
                } else {
                    14
                };
                (full, dp, do_, full)
            };
        // Check Packed vs FallbackDp on edge suit/honor codes by embedding each into a hand.
        for &code in edge_codes.iter().chain(
            &(0..120)
                .map(|i| {
                    if i % 4 == 0 {
                        SUIT_CODE_COUNT + (next_u64() as usize % HONOR_CODE_COUNT)
                    } else {
                        next_u64() as usize % SUIT_CODE_COUNT
                    }
                })
                .collect::<Vec<_>>(),
        ) {
            let mut h = [0u8; TILE_FACES];
            if code < SUIT_CODE_COUNT {
                let mut rem = code;
                for i in (0..9).rev() {
                    h[i] = (rem % 5) as u8;
                    rem /= 5;
                }
            } else {
                let mut rem = code - SUIT_CODE_COUNT;
                for i in (0..7).rev() {
                    h[27 + i] = (rem % 5) as u8;
                    rem /= 5;
                }
            }
            let sum: u8 = h.iter().sum();
            if sum > 14 {
                continue;
            }
            for mc in 0..=3u8 {
                let (fp, _, _, _) = eval_direct_hand(table, &h, mc);
                let (ff, _, _, _) = eval_direct_hand(&ShantenTable::FallbackDp, &h, mc);
                assert_eq!(
                    fp, ff,
                    "Packed vs FallbackDp mismatch for code {code} mc {mc}"
                );
            }
        }

        // 2. Open-meld chiitoi/kokushi gate: 1 open meld + 10 distinct orphans + 2m (11 tiles).
        let mut h_open_orph = [0u8; TILE_FACES];
        for &f in &[0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 1] {
            h_open_orph[f] = 1;
        }
        let out_open = compute_shanten_v71(
            table,
            &ShantenInput {
                hand34: &h_open_orph,
                meld_count: 1,
                phase: NodePhase::Discard,
                tiles_seen: &h_open_orph,
                dora_mult: &[0; TILE_FACES],
                own_red: &[false; TILE_FACES],
                pub_red: &[false; TILE_FACES],
                own_discarded_river: &[false; TILE_FACES],
            },
        );
        assert_eq!(
            out_open.d_pairs, [14; TILE_FACES],
            "open meld must gate chiitoi"
        );
        assert_eq!(
            out_open.d_orph, [14; TILE_FACES],
            "open meld must gate kokushi"
        );
        assert!(
            out_open.full_shanten >= 4,
            "open orphan hand must not get kokushi shanten"
        );

        // 3. 4-of-a-kind karaten / base-5 carry guard: 1111m 234p 567p 789s + 9p.
        let mut h_kara = [0u8; TILE_FACES];
        h_kara[0] = 4;
        for &f in &[10usize, 11, 12, 13, 14, 15, 24, 25, 26, 17] {
            h_kara[f] = 1;
        }
        let out_kara = compute_shanten_v71(
            table,
            &ShantenInput {
                hand34: &h_kara,
                meld_count: 0,
                phase: NodePhase::Discard,
                tiles_seen: &h_kara,
                dora_mult: &[0; TILE_FACES],
                own_red: &[false; TILE_FACES],
                pub_red: &[false; TILE_FACES],
                own_discarded_river: &[false; TILE_FACES],
            },
        );
        assert_eq!(
            out_kara.d_min[17], 1,
            "1111m 234p 567p 789s is 1-shanten (5th 1m illegal)"
        );
        assert!(
            !out_kara.riichi_tenpai[17],
            "5th-tile 1m karaten must NOT be riichi_tenpai"
        );
        assert_eq!(
            out_kara.ukeire_live[17], 122,
            "all 33 other live faces reduce 1-shanten -> 0"
        );
        assert_eq!(
            out_kara.d_min[0], 0,
            "discarding 1m leaves 0-shanten 9p tanki"
        );
        assert!(
            out_kara.riichi_tenpai[0],
            "discarding 1m leaves valid 9p tanki tenpai"
        );
        assert_eq!(
            out_kara.ukeire_live[0], 3,
            "9p tanki has 3 live 9p remaining"
        );
        assert!(!out_kara.disc_tenpai_furiten[0], "9p tanki is not furiten");

        // 4. Backstep a == d on complete hand: 123m 456m 789m 123p 55s.
        let mut h_comp = [0u8; TILE_FACES];
        for &f in &[0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
            h_comp[f] = 1;
        }
        h_comp[22] = 2;
        let out_comp = compute_shanten_v71(
            table,
            &ShantenInput {
                hand34: &h_comp,
                meld_count: 0,
                phase: NodePhase::Discard,
                tiles_seen: &h_comp,
                dora_mult: &[0; TILE_FACES],
                own_red: &[false; TILE_FACES],
                pub_red: &[false; TILE_FACES],
                own_discarded_river: &[false; TILE_FACES],
            },
        );
        assert_eq!(out_comp.full_shanten, -1);
        assert_eq!(out_comp.d_min[0], 0);
        assert!(
            out_comp.riichi_tenpai[0],
            "discarding 1m waits on 1m (a==d backstep) & 4m"
        );
        assert!(
            out_comp.disc_tenpai_furiten[0],
            "a==d backstep wait must mark furiten"
        );
        assert!(
            out_comp.ukeire_live[0] >= 3,
            "a==d backstep must count remaining 1m tiles"
        );

        // 5. Brute-force reference parity across 200 random hands (same-group + cross-group + opponent waits).
        for case in 0..200usize {
            let mc = (case % 4) as u8;
            let is_disc = (case & 1) == 0;
            let target_tiles = 3 * usize::from(4 - mc) + if is_disc { 2 } else { 1 };
            let mut h = [0u8; TILE_FACES];
            let mut n = 0usize;
            while n < target_tiles {
                let f = (next_u64() as usize) % TILE_FACES;
                if h[f] < 4 {
                    h[f] += 1;
                    n += 1;
                }
            }
            let tiles_seen: [u8; TILE_FACES] =
                std::array::from_fn(|f| (h[f] + (next_u64() as u8 % 2)).min(4));
            let dora_mult: [u8; TILE_FACES] =
                std::array::from_fn(|_| u8::from(next_u64().is_multiple_of(11)));
            let own_red: [bool; TILE_FACES] = std::array::from_fn(|f| {
                is_five_face(f as u8) && h[f] > 0 && next_u64().is_multiple_of(2)
            });
            let pub_red: [bool; TILE_FACES] = std::array::from_fn(|f| {
                is_five_face(f as u8)
                    && !own_red[f]
                    && tiles_seen[f] > h[f]
                    && next_u64().is_multiple_of(2)
            });
            let own_disc: [bool; TILE_FACES] =
                std::array::from_fn(|_| next_u64().is_multiple_of(7));

            let got = compute_shanten_v71(
                table,
                &ShantenInput {
                    hand34: &h,
                    meld_count: mc,
                    phase: if is_disc {
                        NodePhase::Discard
                    } else {
                        NodePhase::Response
                    },
                    tiles_seen: &tiles_seen,
                    dora_mult: &dora_mult,
                    own_red: &own_red,
                    pub_red: &pub_red,
                    own_discarded_river: &own_disc,
                },
            );
            if !is_disc {
                let (tp, wmask) = opponent_tenpai_and_waits(table, &h, mc);
                let ref_mask = hand34_waits_mask(&h);
                assert_eq!(wmask, ref_mask, "opponent waits mismatch on case {case}");
                assert_eq!(tp, ref_mask != 0);
            } else {
                for d in 0..TILE_FACES {
                    if h[d] == 0 {
                        continue;
                    }
                    let mut hd = h;
                    hd[d] -= 1;
                    let (dm, dp, do_, _) = eval_direct_hand(table, &hd, mc);
                    assert_eq!(got.d_min[d], dm, "d_min mismatch case {case} d {d}");
                    assert_eq!(got.d_pairs[d], dp, "d_pairs mismatch case {case} d {d}");
                    assert_eq!(got.d_orph[d], do_, "d_orph mismatch case {case} d {d}");
                    let (mut ul, mut uk, mut ud, mut rtp, mut fur) =
                        (0u16, 0u8, 0u16, false, false);
                    for a in 0..TILE_FACES {
                        if hd[a] >= 4 {
                            continue;
                        }
                        let mut hda = hd;
                        hda[a] += 1;
                        let (nsh, _, _, _) = eval_direct_hand(table, &hda, mc);
                        if nsh < dm {
                            let live = u16::from(4u8.saturating_sub(tiles_seen[a]));
                            ul += live;
                            if live > 0 {
                                uk += 1;
                                let aka =
                                    u16::from(is_five_face(a as u8) && !own_red[a] && !pub_red[a]);
                                ud += u16::from(dora_mult[a]) * live + aka;
                            }
                        }
                        if dm == 0 && nsh == -1 {
                            rtp = true;
                            if own_disc[a] || a == d {
                                fur = true;
                            }
                        }
                    }
                    assert_eq!(
                        got.ukeire_live[d], ul,
                        "ukeire_live mismatch case {case} d {d}"
                    );
                    assert_eq!(
                        got.ukeire_kinds[d], uk,
                        "ukeire_kinds mismatch case {case} d {d}"
                    );
                    assert_eq!(
                        got.ukeire_dora[d], ud,
                        "ukeire_dora mismatch case {case} d {d}"
                    );
                    assert_eq!(
                        got.riichi_tenpai[d], rtp,
                        "riichi_tenpai mismatch case {case} d {d}"
                    );
                    assert_eq!(
                        got.disc_tenpai_furiten[d], fur,
                        "furiten mismatch case {case} d {d}"
                    );
                }
            }
        }
    }
}
