//! Mortal-style 2-layer GRU Global Reward Prediction (GRP) inference and
//! Empirical-Bayes (EB) long-run player-skill weighting for Hydra3 v7.1 Stage 1 BC.

use std::fs;
use std::path::Path;

use rustc_hash::FxHashMap;

pub(crate) const GRP_MAGIC: &[u8; 8] = b"H3GRP1\0\0";
pub(crate) const GRP_INPUT_DIM: usize = 7;
pub(crate) const GRP_OUT_DIM: usize = 24;

/// Lexicographic `itertools.permutations(range(4))`, where `PERMS_24[p][rank0] = seat_abs`.
pub(crate) const PERMS_24: [[u8; 4]; GRP_OUT_DIM] = [
    [0, 1, 2, 3],
    [0, 1, 3, 2],
    [0, 2, 1, 3],
    [0, 2, 3, 1],
    [0, 3, 1, 2],
    [0, 3, 2, 1],
    [1, 0, 2, 3],
    [1, 0, 3, 2],
    [1, 2, 0, 3],
    [1, 2, 3, 0],
    [1, 3, 0, 2],
    [1, 3, 2, 0],
    [2, 0, 1, 3],
    [2, 0, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 3, 0],
    [2, 3, 0, 1],
    [2, 3, 1, 0],
    [3, 0, 1, 2],
    [3, 0, 2, 1],
    [3, 1, 0, 2],
    [3, 1, 2, 0],
    [3, 2, 0, 1],
    [3, 2, 1, 0],
];

/// Table state at the start of a kyoku (`start_kyoku` event).
///
/// For any non-final kyoku `k < K - 1`, `kyokus[k + 1]` is the exact state immediately
/// after kyoku `k` finishes (start of kyoku `k + 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KyokuStartState {
    pub grand_kyoku: u8, // round_wind * 4 + (kyoku - 1), in 0..16
    pub honba: u8,
    pub kyotaku: u8,
    pub scores: [i32; 4], // absolute seat order 0..4
}

#[inline]
pub(crate) fn kyoku_features(k: &KyokuStartState) -> [f64; GRP_INPUT_DIM] {
    [
        f64::from(k.grand_kyoku) / 12.0,
        f64::from(k.honba) / 8.0,
        f64::from(k.kyotaku) / 4.0,
        f64::from(k.scores[0] - 25_000) / 10_000.0,
        f64::from(k.scores[1] - 25_000) / 10_000.0,
        f64::from(k.scores[2] - 25_000) / 10_000.0,
        f64::from(k.scores[3] - 25_000) / 10_000.0,
    ]
}

struct GruLayer {
    in_dim: usize,
    w_ih: Vec<f64>, // [3 * hidden, in_dim]
    w_hh: Vec<f64>, // [3 * hidden, hidden]
    b_ih: Vec<f64>, // [3 * hidden]
    b_hh: Vec<f64>, // [3 * hidden]
}

/// Multi-layer PyTorch-compatible GRU + Linear(H -> 24) placement predictor (`H3GRP1\0\0`).
pub(crate) struct GrpModel {
    hidden: usize,
    layers: Vec<GruLayer>,
    head_w: Vec<f64>, // [24, hidden]
    head_b: Vec<f64>, // [24]
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn read_u32_le(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    let slice = bytes
        .get(*off..*off + 4)
        .ok_or_else(|| "truncated GRP header".to_owned())?;
    let arr: [u8; 4] = slice
        .try_into()
        .map_err(|_| "truncated GRP header".to_owned())?;
    *off += 4;
    Ok(u32::from_le_bytes(arr))
}

fn read_f32_vec_as_f64(bytes: &[u8], off: &mut usize, count: usize) -> Result<Vec<f64>, String> {
    let nbytes = count
        .checked_mul(4)
        .ok_or_else(|| "GRP tensor size overflow".to_owned())?;
    let end = off
        .checked_add(nbytes)
        .ok_or_else(|| "GRP offset overflow".to_owned())?;
    if end > bytes.len() {
        return Err(format!(
            "truncated GRP weights: need {end} bytes, file has {}",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    let (chunks, rem) = bytes[*off..end].as_chunks::<4>();
    debug_assert!(rem.is_empty(), "nbytes is a multiple of 4");
    for &arr in chunks {
        let v = f32::from_le_bytes(arr);
        if !v.is_finite() {
            return Err("non-finite weight in GRP binary".to_owned());
        }
        out.push(f64::from(v));
    }
    *off = end;
    Ok(out)
}

impl GrpModel {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 {
            return Err(format!("GRP file too small ({} bytes)", bytes.len()));
        }
        if &bytes[..8] != GRP_MAGIC {
            return Err("invalid GRP magic (expected H3GRP1\\0\\0)".to_owned());
        }
        let mut off = 8usize;
        let input_dim = read_u32_le(bytes, &mut off)? as usize;
        let hidden = read_u32_le(bytes, &mut off)? as usize;
        let num_layers = read_u32_le(bytes, &mut off)? as usize;
        let out_dim = read_u32_le(bytes, &mut off)? as usize;

        if input_dim != GRP_INPUT_DIM {
            return Err(format!(
                "unsupported GRP input_dim={input_dim} (expected {GRP_INPUT_DIM})"
            ));
        }
        if out_dim != GRP_OUT_DIM {
            return Err(format!(
                "unsupported GRP out_dim={out_dim} (expected {GRP_OUT_DIM})"
            ));
        }
        if !(1..=8).contains(&num_layers) || !(1..=512).contains(&hidden) {
            return Err(format!(
                "invalid GRP shape: hidden={hidden}, layers={num_layers}"
            ));
        }

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let in_dim = if l == 0 { input_dim } else { hidden };
            let gates = 3 * hidden;
            let w_ih = read_f32_vec_as_f64(bytes, &mut off, gates * in_dim)?;
            let w_hh = read_f32_vec_as_f64(bytes, &mut off, gates * hidden)?;
            let b_ih = read_f32_vec_as_f64(bytes, &mut off, gates)?;
            let b_hh = read_f32_vec_as_f64(bytes, &mut off, gates)?;
            layers.push(GruLayer {
                in_dim,
                w_ih,
                w_hh,
                b_ih,
                b_hh,
            });
        }
        let head_w = read_f32_vec_as_f64(bytes, &mut off, out_dim * hidden)?;
        let head_b = read_f32_vec_as_f64(bytes, &mut off, out_dim)?;
        if off != bytes.len() {
            return Err(format!(
                "GRP file size mismatch: consumed {off} bytes, file has {} bytes",
                bytes.len()
            ));
        }
        Ok(Self {
            hidden,
            layers,
            head_w,
            head_b,
        })
    }

    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read GRP model {}: {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Runs the 2-layer PyTorch-order GRU over `kyokus` and returns per-step 24-perm logits.
    pub(crate) fn forward_logits(&self, kyokus: &[KyokuStartState]) -> Vec<[f64; GRP_OUT_DIM]> {
        let h_dim = self.hidden;
        let gates = 3 * h_dim;
        let mut h_states: Vec<Vec<f64>> = self.layers.iter().map(|_| vec![0.0f64; h_dim]).collect();
        let mut gi = vec![0.0f64; gates];
        let mut gh = vec![0.0f64; gates];
        let mut next_h = vec![0.0f64; h_dim];
        let mut layer_in = vec![0.0f64; h_dim.max(GRP_INPUT_DIM)];
        let mut out_logits = Vec::with_capacity(kyokus.len());

        for k in kyokus {
            let feats = kyoku_features(k);
            layer_in[..GRP_INPUT_DIM].copy_from_slice(&feats);

            for (l_idx, layer) in self.layers.iter().enumerate() {
                let x = &layer_in[..layer.in_dim];
                let h = &mut h_states[l_idx];
                for g in 0..gates {
                    let wi_row = &layer.w_ih[g * layer.in_dim..(g + 1) * layer.in_dim];
                    let mut sum_i = layer.b_ih[g];
                    for (&w, &xv) in wi_row.iter().zip(x.iter()) {
                        sum_i += w * xv;
                    }
                    gi[g] = sum_i;

                    let wh_row = &layer.w_hh[g * h_dim..(g + 1) * h_dim];
                    let mut sum_h = layer.b_hh[g];
                    for (&w, &hv) in wh_row.iter().zip(h.iter()) {
                        sum_h += w * hv;
                    }
                    gh[g] = sum_h;
                }
                for i in 0..h_dim {
                    let r = sigmoid_f64(gi[i] + gh[i]);
                    let z = sigmoid_f64(gi[h_dim + i] + gh[h_dim + i]);
                    let n = (gi[2 * h_dim + i] + r * gh[2 * h_dim + i]).tanh();
                    next_h[i] = (1.0 - z) * n + z * h[i];
                }
                h.copy_from_slice(&next_h);
                layer_in[..h_dim].copy_from_slice(&next_h);
            }

            let h_top = &layer_in[..h_dim];
            let mut logits = [0.0f64; GRP_OUT_DIM];
            for (p, slot) in logits.iter_mut().enumerate() {
                let w_row = &self.head_w[p * h_dim..(p + 1) * h_dim];
                let mut acc = self.head_b[p];
                for (&w, &hv) in w_row.iter().zip(h_top.iter()) {
                    acc += w * hv;
                }
                *slot = acc;
            }
            out_logits.push(logits);
        }
        out_logits
    }

    /// Computes marginalized `4x4` doubly stochastic placement probabilities `p_grp[k][seat_abs][rank0]`.
    pub(crate) fn predict_sequence(&self, kyokus: &[KyokuStartState]) -> Vec<[[f32; 4]; 4]> {
        let logits_seq = self.forward_logits(kyokus);
        let mut probs_seq = Vec::with_capacity(logits_seq.len());
        for logits in logits_seq {
            let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut exps = [0.0f64; GRP_OUT_DIM];
            let mut sum = 0.0f64;
            for (dst, &l) in exps.iter_mut().zip(logits.iter()) {
                let e = (l - max_l).exp();
                *dst = e;
                sum += e;
            }
            let inv_sum = if sum > 0.0 { 1.0 / sum } else { 1.0 / 24.0 };
            let mut marg = [[0.0f64; 4]; 4];
            for (p_idx, perm) in PERMS_24.iter().enumerate() {
                let pr = exps[p_idx] * inv_sum;
                for (rank0, &seat) in perm.iter().enumerate() {
                    marg[usize::from(seat)][rank0] += pr;
                }
            }
            let mut out = [[0.0f32; 4]; 4];
            for s in 0..4usize {
                for r in 0..4usize {
                    out[s][r] = marg[s][r] as f32;
                }
            }
            probs_seq.push(out);
        }
        probs_seq
    }
}

/// Computes per-decision Rao-Blackwellized 4-class soft placement targets `soft_target4`.
///
/// - On the final kyoku of a game (`k + 1 >= kyokus.len()`) or when `grp` is `None`:
///   exact `one_hot(final_rank0[actor])`.
/// - On earlier kyokus (`k + 1 < kyokus.len()`):
///   `(1 - grp_lambda_mc) * p_grp[k + 1][actor] + grp_lambda_mc * one_hot(final_rank0[actor])`.
pub(crate) fn compute_game_soft_targets(
    grp: Option<&GrpModel>,
    kyokus: &[KyokuStartState],
    kyoku_idx: &[u16],
    seats_u8: &[u8],
    ranks_1based: [u8; 4],
    grp_lambda_mc: f32,
) -> Vec<[f32; 4]> {
    debug_assert_eq!(kyoku_idx.len(), seats_u8.len());
    let lam = grp_lambda_mc.clamp(0.0, 1.0);
    let w_grp = 1.0 - lam;
    let p_seq = if kyokus.len() > 1 && w_grp > 0.0 {
        grp.map(|m| m.predict_sequence(kyokus))
    } else {
        None
    };

    let mut out = Vec::with_capacity(seats_u8.len());
    for (&k_u16, &seat_u8) in kyoku_idx.iter().zip(seats_u8.iter()) {
        let seat = usize::from(seat_u8).min(3);
        let fr0 = usize::from(ranks_1based[seat].saturating_sub(1).min(3));
        let mut target = [0.0f32; 4];
        target[fr0] = 1.0;

        let k = usize::from(k_u16);
        if let Some(seq) = &p_seq
            && k + 1 < seq.len()
        {
            let p_next = seq[k + 1][seat];
            let mut sum = 0.0f32;
            for c in 0..4usize {
                let v = w_grp * p_next[c] + lam * target[c];
                target[c] = v;
                sum += v;
            }
            if sum > 0.0 {
                let inv = 1.0 / sum;
                for v in &mut target {
                    *v *= inv;
                }
            }
        }
        out.push(target);
    }
    out
}

/// Empirical-Bayes player-skill weight lookup table loaded from `player_weights_v71.tsv`.
pub(crate) struct PlayerWeights {
    weights: FxHashMap<String, f32>,
}

impl PlayerWeights {
    pub(crate) fn from_tsv(content: &str) -> Result<Self, String> {
        let mut weights = FxHashMap::default();
        for (line_no, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim_end_matches(['\r', '\n']);
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.split('\t');
            let Some(name) = cols.next() else {
                continue;
            };
            let Some(w_str) = cols.next() else {
                return Err(format!(
                    "player weights TSV line {}: missing weight column",
                    line_no + 1
                ));
            };
            if name == "player_name" && w_str == "weight" {
                continue;
            }
            let w: f32 = w_str.trim().parse().map_err(|e| {
                format!(
                    "player weights TSV line {}: invalid weight {w_str:?}: {e}",
                    line_no + 1
                )
            })?;
            if !w.is_finite() || w <= 0.0 {
                return Err(format!(
                    "player weights TSV line {}: weight must be finite and positive, got {w}",
                    line_no + 1
                ));
            }
            weights.insert(name.to_owned(), w);
        }
        Ok(Self { weights })
    }

    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read player weights {}: {e}", path.display()))?;
        Self::from_tsv(&content)
    }

    #[inline]
    pub(crate) fn weight_for(&self, name: &str, min_w: f32, max_w: f32) -> f32 {
        let raw = if name.is_empty() {
            1.0
        } else {
            self.weights.get(name).copied().unwrap_or(1.0)
        };
        clamp_actor_weight(raw, min_w, max_w)
    }
}

#[inline]
pub(crate) fn clamp_actor_weight(w: f32, min_w: f32, max_w: f32) -> f32 {
    if max_w > 0.0 && max_w >= min_w {
        w.clamp(min_w.max(0.0), max_w)
    } else {
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_synthetic_grp_bytes(hidden: usize, layers: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(GRP_MAGIC);
        buf.extend_from_slice(&(GRP_INPUT_DIM as u32).to_le_bytes());
        buf.extend_from_slice(&(hidden as u32).to_le_bytes());
        buf.extend_from_slice(&(layers as u32).to_le_bytes());
        buf.extend_from_slice(&(GRP_OUT_DIM as u32).to_le_bytes());

        let mut rng = crate::rng::SplitMix64::from_raw_state(0x1234_5678_9ABC_DEF0);
        let mut next_f32 = || -> f32 {
            let z = rng.next_u64();
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        for l in 0..layers {
            let in_dim = if l == 0 { GRP_INPUT_DIM } else { hidden };
            let count = 3 * hidden * in_dim + 3 * hidden * hidden + 6 * hidden;
            for _ in 0..count {
                buf.extend_from_slice(&next_f32().to_le_bytes());
            }
        }
        for _ in 0..(GRP_OUT_DIM * hidden + GRP_OUT_DIM) {
            buf.extend_from_slice(&next_f32().to_le_bytes());
        }
        buf
    }

    #[test]
    fn grp_binary_validation_and_doubly_stochastic_marginals() {
        let bytes = build_synthetic_grp_bytes(64, 2);
        let model = GrpModel::from_bytes(&bytes).expect("valid H3GRP1 binary must load");

        // Reject corrupt magic, truncated buffer, and trailing bytes.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(GrpModel::from_bytes(&bad_magic).is_err());
        assert!(GrpModel::from_bytes(&bytes[..bytes.len() - 4]).is_err());
        let mut extra = bytes.clone();
        extra.extend_from_slice(&0u32.to_le_bytes());
        assert!(GrpModel::from_bytes(&extra).is_err());

        let kyokus = vec![
            KyokuStartState {
                grand_kyoku: 0,
                honba: 0,
                kyotaku: 0,
                scores: [25000, 25000, 25000, 25000],
            },
            KyokuStartState {
                grand_kyoku: 1,
                honba: 0,
                kyotaku: 1,
                scores: [37000, 21000, 17000, 24000],
            },
            KyokuStartState {
                grand_kyoku: 7,
                honba: 2,
                kyotaku: 0,
                scores: [45000, 28000, 15000, 12000],
            },
        ];
        let seq = model.predict_sequence(&kyokus);
        assert_eq!(seq.len(), 3);
        for (k, mat) in seq.iter().enumerate() {
            for (s, row) in mat.iter().enumerate() {
                let row_sum: f32 = row.iter().sum();
                assert!(
                    (row_sum - 1.0).abs() < 1e-5,
                    "step {k} seat {s} row_sum={row_sum}"
                );
                for &v in row {
                    assert!((0.0..=1.0).contains(&v), "prob out of [0,1]: {v}");
                }
            }
            for r in 0..4usize {
                let col_sum: f32 = mat.iter().map(|row| row[r]).sum();
                assert!(
                    (col_sum - 1.0).abs() < 1e-5,
                    "step {k} rank {r} col_sum={col_sum}"
                );
            }
        }

        // Verify Rao-Blackwellized blending on earlier kyokus and exact 1-hot on final kyoku.
        let ranks = [1u8, 2, 3, 4];
        let k_idx = [0u16, 1, 2, 2];
        let seats = [0u8, 1, 2, 3];
        let targets = compute_game_soft_targets(Some(&model), &kyokus, &k_idx, &seats, ranks, 0.20);
        // k=0 uses p_seq[1][seat=0] blended with one_hot(0)
        for c in 0..4usize {
            let exp = 0.80 * seq[1][0][c] + if c == 0 { 0.20 } else { 0.0 };
            assert!((targets[0][c] - exp).abs() < 1e-5);
        }
        // k=1 uses p_seq[2][seat=1] blended with one_hot(1)
        for c in 0..4usize {
            let exp = 0.80 * seq[2][1][c] + if c == 1 { 0.20 } else { 0.0 };
            assert!((targets[1][c] - exp).abs() < 1e-5);
        }
        // k=2 (final kyoku) is exact one-hot
        assert_eq!(targets[2], [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(targets[3], [0.0, 0.0, 0.0, 1.0]);

        // Without GRP model, all kyokus fall back to exact one-hot.
        let fallback = compute_game_soft_targets(None, &kyokus, &k_idx, &seats, ranks, 0.20);
        assert_eq!(fallback[0], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(fallback[1], [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn gru_2layer_exact_manual_reference_parity() {
        // Tiny 2-layer GRU (hidden=2, layers=2) with hand-verified PyTorch nn.GRU equations.
        let hidden = 2usize;
        let layers = 2usize;
        let bytes = build_synthetic_grp_bytes(hidden, layers);
        let model = GrpModel::from_bytes(&bytes).unwrap();
        let k0 = KyokuStartState {
            grand_kyoku: 3,
            honba: 1,
            kyotaku: 2,
            scores: [31000, 26000, 22000, 19000],
        };
        let k1 = KyokuStartState {
            grand_kyoku: 4,
            honba: 0,
            kyotaku: 0,
            scores: [35000, 26000, 20000, 19000],
        };
        let got = model.forward_logits(&[k0, k1]);

        // Independent step-by-step PyTorch formula check.
        let mut h0 = [0.0f64; 2];
        let mut h1 = [0.0f64; 2];
        for (step, k) in [k0, k1].iter().enumerate() {
            let x0 = kyoku_features(k);
            let l0 = &model.layers[0];
            let mut next0 = [0.0f64; 2];
            for i in 0..2 {
                let gi_r = l0.b_ih[i] + (0..7).map(|j| l0.w_ih[i * 7 + j] * x0[j]).sum::<f64>();
                let gh_r = l0.b_hh[i] + (0..2).map(|j| l0.w_hh[i * 2 + j] * h0[j]).sum::<f64>();
                let r = 1.0 / (1.0 + (-(gi_r + gh_r)).exp());

                let gi_z = l0.b_ih[2 + i]
                    + (0..7)
                        .map(|j| l0.w_ih[(2 + i) * 7 + j] * x0[j])
                        .sum::<f64>();
                let gh_z = l0.b_hh[2 + i]
                    + (0..2)
                        .map(|j| l0.w_hh[(2 + i) * 2 + j] * h0[j])
                        .sum::<f64>();
                let z = 1.0 / (1.0 + (-(gi_z + gh_z)).exp());

                let gi_n = l0.b_ih[4 + i]
                    + (0..7)
                        .map(|j| l0.w_ih[(4 + i) * 7 + j] * x0[j])
                        .sum::<f64>();
                let gh_n = l0.b_hh[4 + i]
                    + (0..2)
                        .map(|j| l0.w_hh[(4 + i) * 2 + j] * h0[j])
                        .sum::<f64>();
                let n = (gi_n + r * gh_n).tanh();
                next0[i] = (1.0 - z) * n + z * h0[i];
            }
            h0 = next0;

            let l1 = &model.layers[1];
            let mut next1 = [0.0f64; 2];
            for i in 0..2 {
                let gi_r = l1.b_ih[i] + (0..2).map(|j| l1.w_ih[i * 2 + j] * h0[j]).sum::<f64>();
                let gh_r = l1.b_hh[i] + (0..2).map(|j| l1.w_hh[i * 2 + j] * h1[j]).sum::<f64>();
                let r = 1.0 / (1.0 + (-(gi_r + gh_r)).exp());

                let gi_z = l1.b_ih[2 + i]
                    + (0..2)
                        .map(|j| l1.w_ih[(2 + i) * 2 + j] * h0[j])
                        .sum::<f64>();
                let gh_z = l1.b_hh[2 + i]
                    + (0..2)
                        .map(|j| l1.w_hh[(2 + i) * 2 + j] * h1[j])
                        .sum::<f64>();
                let z = 1.0 / (1.0 + (-(gi_z + gh_z)).exp());

                let gi_n = l1.b_ih[4 + i]
                    + (0..2)
                        .map(|j| l1.w_ih[(4 + i) * 2 + j] * h0[j])
                        .sum::<f64>();
                let gh_n = l1.b_hh[4 + i]
                    + (0..2)
                        .map(|j| l1.w_hh[(4 + i) * 2 + j] * h1[j])
                        .sum::<f64>();
                let n = (gi_n + r * gh_n).tanh();
                next1[i] = (1.0 - z) * n + z * h1[i];
            }
            h1 = next1;

            for p in 0..GRP_OUT_DIM {
                let exp =
                    model.head_b[p] + model.head_w[p * 2] * h1[0] + model.head_w[p * 2 + 1] * h1[1];
                assert!((got[step][p] - exp).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn gru_2layer_exact_pytorch_golden_parity() {
        // Exact weights generated by PyTorch `nn.GRU(7, 4, num_layers=2) + nn.Linear(4, 24)`
        // with deterministic parameter fill `sin(idx * 0.37) * 0.35` (1-based `idx`).
        let hidden = 4usize;
        let layers = 2usize;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(GRP_MAGIC);
        bytes.extend_from_slice(&(GRP_INPUT_DIM as u32).to_le_bytes());
        bytes.extend_from_slice(&(hidden as u32).to_le_bytes());
        bytes.extend_from_slice(&(layers as u32).to_le_bytes());
        bytes.extend_from_slice(&(GRP_OUT_DIM as u32).to_le_bytes());

        let total_floats = (3 * hidden * GRP_INPUT_DIM + 3 * hidden * hidden + 6 * hidden)
            + (3 * hidden * hidden + 3 * hidden * hidden + 6 * hidden)
            + (GRP_OUT_DIM * hidden + GRP_OUT_DIM);
        for idx in 1..=total_floats {
            let v = (((idx as f64) * 0.37f64) as f32).sin() * 0.35f32;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let model = GrpModel::from_bytes(&bytes).expect("golden H3GRP1 binary");
        let kyokus = [
            KyokuStartState {
                grand_kyoku: 0,
                honba: 0,
                kyotaku: 0,
                scores: [25_000, 25_000, 25_000, 25_000],
            },
            KyokuStartState {
                grand_kyoku: 1,
                honba: 1,
                kyotaku: 2,
                scores: [37_000, 21_000, 20_000, 22_000],
            },
            KyokuStartState {
                grand_kyoku: 7,
                honba: 2,
                kyotaku: 1,
                scores: [46_000, 28_000, 14_000, 12_000],
            },
        ];
        let got = model.forward_logits(&kyokus);
        let exp_t0_prefix = [
            0.0291356, 0.0043572, 0.0596504, 0.2991630, 0.4523918, 0.3437929,
        ];
        let exp_t1_prefix = [
            0.0955303, 0.0014062, -0.0072793, 0.2899770, 0.5176557, 0.3648141,
        ];
        let exp_t2_full = [
            0.1403698, 0.0096504, -0.0506239, 0.2738727, 0.5580798, 0.3882491, 0.1004568,
            0.1657059, 0.3404331, 0.1263643, -0.2988654, -0.3761098, -0.1526285, -0.1707191,
            -0.4630758, -0.4844593, -0.1051261, 0.1409161, 0.0059816, -0.0478675, 0.2815179,
            0.5592225, 0.3820283, 0.0979328,
        ];
        for (i, &exp) in exp_t0_prefix.iter().enumerate() {
            assert!(
                (got[0][i] - exp).abs() < 1e-6,
                "t=0[{i}] got={} exp={exp}",
                got[0][i]
            );
        }
        for (i, &exp) in exp_t1_prefix.iter().enumerate() {
            assert!(
                (got[1][i] - exp).abs() < 1e-6,
                "t=1[{i}] got={} exp={exp}",
                got[1][i]
            );
        }
        for (i, &exp) in exp_t2_full.iter().enumerate() {
            assert!(
                (got[2][i] - exp).abs() < 1e-6,
                "t=2[{i}] got={} exp={exp}",
                got[2][i]
            );
        }
    }

    #[test]
    fn player_weights_tsv_parsing_utf8_and_clamping() {
        let tsv = concat!(
            "# hydra3_v71_player_weights_eb\n",
            "player_name\tweight\tgames\tavg_rank\n",
            "青山学院４年\t2.80\t1200\t2.31\n",
            "weak_player\t0.20\t500\t2.71\n",
            "mid_player\t1.15\t300\t2.48\n",
        );
        let pw = PlayerWeights::from_tsv(tsv).expect("valid tsv");
        assert_eq!(pw.weight_for("青山学院４年", 0.5, 2.0), 2.0);
        assert_eq!(pw.weight_for("weak_player", 0.5, 2.0), 0.5);
        assert!((pw.weight_for("mid_player", 0.5, 2.0) - 1.15).abs() < 1e-6);
        assert_eq!(pw.weight_for("unseen_player", 0.5, 2.0), 1.0);
        assert_eq!(pw.weight_for("", 0.5, 2.0), 1.0);
        // Wider cooldown bounds pass through accurately.
        assert!((pw.weight_for("青山学院４年", 0.35, 2.5) - 2.5).abs() < 1e-6);
        assert!((pw.weight_for("weak_player", 0.35, 2.5) - 0.35).abs() < 1e-6);
    }
}
