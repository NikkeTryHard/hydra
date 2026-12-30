use crate::rng::splitmix64_finalize;

fn fnv1a64_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn normalize_dir_list(dirs: Option<&[String]>) -> Vec<String> {
    let Some(items) = dirs else {
        return Vec::new();
    };
    let mut out: Vec<String> = items
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Deterministic, order-independent filter signature for manifest v2 cache validation.
pub(crate) fn compute_filter_sig(
    allow_dirs: Option<&[String]>,
    val_dirs: Option<&[String]>,
    tenhou_00a9_only: bool,
    seed: u64,
    val_games: usize,
) -> String {
    let allow = normalize_dir_list(allow_dirs);
    let val = normalize_dir_list(val_dirs);
    let evd = if val.is_empty() { "evd0" } else { "evd1" };

    let mut payload = Vec::with_capacity(128);
    payload.extend_from_slice(b"h3m2\0");
    payload.extend_from_slice(&(allow.len() as u64).to_le_bytes());
    for s in &allow {
        payload.extend_from_slice(&(s.len() as u64).to_le_bytes());
        payload.extend_from_slice(s.as_bytes());
    }
    payload.push(0xFF);
    payload.extend_from_slice(&(val.len() as u64).to_le_bytes());
    for s in &val {
        payload.extend_from_slice(&(s.len() as u64).to_le_bytes());
        payload.extend_from_slice(s.as_bytes());
    }
    payload.push(u8::from(tenhou_00a9_only));
    payload.extend_from_slice(&seed.to_le_bytes());
    payload.extend_from_slice(&(val_games as u64).to_le_bytes());

    let h1 = splitmix64_finalize(fnv1a64_mix(0xCBF2_9CE4_8422_2325, &payload));
    let h2 = splitmix64_finalize(fnv1a64_mix(0xAF63_DC4C_8601_EC8C, &payload));
    format!("{evd}-{h1:016x}{h2:016x}")
}
