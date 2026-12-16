//! Fast multi-core MJAI corpus indexing, cross-directory deduplication, and seeded game split.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::rng::{SplitMix64, splitmix64_finalize};

const MANIFEST_HEADER_V1: &str = "#hydra3.mjai.manifest.v1";
const MANIFEST_HEADER_V2: &str = "#hydra3.mjai.manifest.v2";
const FILTER_SIG_PREFIX: &str = "# filter_sig=";

static MANIFEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

pub(crate) struct CorpusManifest {
    pub train_paths: Vec<String>,
    pub val_paths: Vec<String>,
    pub total_files: usize,
    pub skipped_non_mjai: usize,
    pub dupes_dropped: usize,
    pub explicit_val_dirs: bool,
    pub filter_sig: Option<String>,
}

impl CorpusManifest {
    /// Losslessly re-split the seed-shuffled pool (`val_paths ++ train_paths`) at `val_games`.
    ///
    /// Never merges an explicit `val_dirs` holdout (or an existing non-empty val split when
    /// `val_games == 0`) back into `train_paths`.
    pub(crate) fn resplit(&mut self, val_games: usize) {
        if self.explicit_val_dirs {
            if val_games > 0 && self.val_paths.len() > val_games {
                self.val_paths.truncate(val_games);
            }
            return;
        }
        if val_games == 0 && !self.val_paths.is_empty() {
            return;
        }
        let total = self.val_paths.len() + self.train_paths.len();
        if total == 0 {
            return;
        }
        let target_val = val_games.min(total.saturating_sub(1));
        if self.val_paths.len() == target_val {
            return;
        }
        let mut pool = Vec::with_capacity(total);
        pool.append(&mut self.val_paths);
        pool.append(&mut self.train_paths);
        self.train_paths = pool.split_off(target_val);
        self.val_paths = pool;
    }
}

fn is_supported_mjai_name(name: &str) -> bool {
    name.ends_with(".mjai.json.zst")
        || name.ends_with(".mjai.json.gz")
        || name.ends_with(".mjai.json")
        || name.ends_with(".jsonl.zst")
        || name.ends_with(".jsonl.gz")
        || name.ends_with(".jsonl")
}

/// Canonical deduplication key for a game file name.
///
/// Tenhou names (`YYYYMMDDHHgm-00a9-0000-<hash>`) keep their full stem so
/// duplicate directories (such as `majsoul-throne-2025` mirroring
/// `tenhou-houou-2024`) collapse cleanly. Majsoul names (`YYMMDD_<uuid>`)
/// normalize on `<uuid>` so the same match stored under two date prefixes
/// never appears twice.
fn canonical_game_key(filename: &str) -> String {
    let stem = filename
        .strip_suffix(".mjai.json.zst")
        .or_else(|| filename.strip_suffix(".mjai.json.gz"))
        .or_else(|| filename.strip_suffix(".mjai.json"))
        .or_else(|| filename.strip_suffix(".jsonl.zst"))
        .or_else(|| filename.strip_suffix(".jsonl.gz"))
        .or_else(|| filename.strip_suffix(".jsonl"))
        .unwrap_or(filename);
    if let Some((prefix, rest)) = stem.split_once('_')
        && prefix.len() == 6
        && prefix.bytes().all(|b| b.is_ascii_digit())
        && rest.len() >= 16
    {
        return rest.to_owned();
    }
    stem.to_owned()
}

fn dir_priority(dir_name: &str) -> (u8, &str) {
    if dir_name.starts_with("tenhou-houou") {
        (0, dir_name)
    } else if dir_name.starts_with("majsoul-throne") {
        (1, dir_name)
    } else if dir_name.starts_with("majsoul-jade") {
        (2, dir_name)
    } else {
        (3, dir_name)
    }
}

pub(crate) fn shuffle_strings(items: &mut [String], seed: u64) {
    let mut rng = SplitMix64::new(seed);
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(i + 1);
        items.swap(i, j);
    }
}

fn collect_leaf_dirs(root: &Path, depth: usize, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if depth >= 16 {
        return Ok(());
    }
    let entries =
        fs::read_dir(root).map_err(|e| format!("read_dir {} failed: {e}", root.display()))?;
    let mut has_files = false;
    let mut subdirs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str == "tenhou-original-xml" || name_str.starts_with('.') {
            continue;
        }
        let ft = entry
            .file_type()
            .map_err(|e| format!("file_type error: {e}"))?;
        if ft.is_dir() || (ft.is_symlink() && entry.path().is_dir()) {
            subdirs.push(entry.path());
        } else if ft.is_file() || (ft.is_symlink() && entry.path().is_file()) {
            has_files = true;
        }
    }
    if has_files {
        out.push(root.to_path_buf());
    }
    subdirs.sort_by(|a, b| {
        let an = a
            .file_name()
            .map(|s| s.to_string_lossy())
            .unwrap_or_default();
        let bn = b
            .file_name()
            .map(|s| s.to_string_lossy())
            .unwrap_or_default();
        dir_priority(&an).cmp(&dir_priority(&bn))
    });
    for sub in subdirs {
        collect_leaf_dirs(&sub, depth + 1, out)?;
    }
    Ok(())
}

fn dir_matches_patterns(root: &Path, dir: &Path, patterns: &[String]) -> bool {
    let rel = dir.strip_prefix(root).ok().map(|p| p.to_string_lossy());
    let name = dir.file_name().map(|s| s.to_string_lossy());
    let matches_pat = |cand: &str, pat: &str| -> bool {
        if let Some(prefix) = pat.strip_suffix('*') {
            cand.starts_with(prefix)
        } else {
            cand == pat
        }
    };
    patterns.iter().any(|pat| {
        let p = pat.trim();
        if p.is_empty() {
            return false;
        }
        if let Some(ref r) = rel
            && !r.is_empty()
            && matches_pat(r, p)
        {
            return true;
        }
        name.as_deref().is_some_and(|n| matches_pat(n, p))
    })
}

fn scan_dirs_unique(
    dirs: &[PathBuf],
    tenhou_00a9_only: bool,
    seen: &mut FxHashSet<String>,
) -> Result<(Vec<String>, usize, usize, usize), String> {
    if dirs.is_empty() {
        return Ok((Vec::new(), 0, 0, 0));
    }
    type DirScanResult = Result<(Vec<(String, String)>, usize, usize), String>;
    let scanned: Vec<DirScanResult> = dirs
        .par_iter()
        .map(|dir| {
            let mut accepted = Vec::new();
            let mut total = 0usize;
            let mut skipped = 0usize;
            let entries =
                fs::read_dir(dir).map_err(|e| format!("read_dir {} failed: {e}", dir.display()))?;
            for entry in entries {
                let entry = entry.map_err(|e| format!("entry error in {}: {e}", dir.display()))?;
                let fname = entry.file_name();
                let Some(name_str) = fname.to_str() else {
                    total += 1;
                    skipped += 1;
                    continue;
                };
                total += 1;
                if !is_supported_mjai_name(name_str)
                    || (tenhou_00a9_only
                        && name_str.contains("gm-")
                        && !name_str.contains("gm-00a9-"))
                {
                    skipped += 1;
                    continue;
                }
                let key = canonical_game_key(name_str);
                let full_path = entry.path().to_string_lossy().into_owned();
                accepted.push((key, full_path));
            }
            accepted.sort_unstable_by(|a, b| a.1.cmp(&b.1));
            Ok((accepted, total, skipped))
        })
        .collect();

    let mut total_files = 0usize;
    let mut skipped_non_mjai = 0usize;
    let mut dupes_dropped = 0usize;
    let mut unique_paths: Vec<String> = Vec::new();

    for res in scanned {
        let (entries, total, skipped) = res?;
        total_files += total;
        skipped_non_mjai += skipped;
        seen.reserve(entries.len());
        unique_paths.reserve(entries.len());
        for (key, path) in entries {
            if seen.insert(key) {
                unique_paths.push(path);
            } else {
                dupes_dropped += 1;
            }
        }
    }
    Ok((unique_paths, total_files, skipped_non_mjai, dupes_dropped))
}

/// Scan `root_dir` in parallel across subdirectories, drop `.bak`/non-MJAI files,
/// apply optional directory allowlist / `00a9` / temporal val-dir filters, deduplicate
/// games across years/directories, shuffle, and split into disjoint val and train sets.
pub(crate) fn build_manifest_filtered(
    root_dir: &Path,
    seed: u64,
    val_games: usize,
    allow_dirs: Option<&[String]>,
    val_dirs: Option<&[String]>,
    tenhou_00a9_only: bool,
) -> Result<CorpusManifest, String> {
    if !root_dir.is_dir() {
        return Err(format!(
            "corpus root is not a directory: {}",
            root_dir.display()
        ));
    }
    let mut dirs = Vec::new();
    collect_leaf_dirs(root_dir, 0, &mut dirs)?;
    if dirs.is_empty() {
        return Err(format!(
            "no directories with files found under {}",
            root_dir.display()
        ));
    }

    let has_val_dirs = val_dirs.is_some_and(|v| !v.is_empty());
    let has_allow_dirs = allow_dirs.is_some_and(|v| !v.is_empty());
    let filter_sig = compute_filter_sig(allow_dirs, val_dirs, tenhou_00a9_only, seed, val_games);

    let mut seen: FxHashSet<String> = FxHashSet::default();
    if has_val_dirs {
        let v_pats = val_dirs.unwrap_or(&[]);
        let val_leaf_dirs: Vec<PathBuf> = dirs
            .iter()
            .filter(|d| dir_matches_patterns(root_dir, d, v_pats))
            .cloned()
            .collect();
        let train_leaf_dirs: Vec<PathBuf> = dirs
            .iter()
            .filter(|d| {
                !dir_matches_patterns(root_dir, d, v_pats)
                    && (!has_allow_dirs
                        || allow_dirs.is_some_and(|a| dir_matches_patterns(root_dir, d, a)))
            })
            .cloned()
            .collect();
        if train_leaf_dirs.is_empty() {
            return Err(format!(
                "no training directories matched filters under {}",
                root_dir.display()
            ));
        }
        // Scan temporal validation first so zero holdout games can ever leak into train.
        let (mut val_paths, vt, vs, vd) =
            scan_dirs_unique(&val_leaf_dirs, tenhou_00a9_only, &mut seen)?;
        let (mut train_paths, tt, ts, td) =
            scan_dirs_unique(&train_leaf_dirs, tenhou_00a9_only, &mut seen)?;
        if train_paths.is_empty() {
            return Err(format!(
                "no supported MJAI training files found under {}",
                root_dir.display()
            ));
        }
        shuffle_strings(&mut val_paths, seed ^ 0x517C_C1B7_2722_0A95);
        if val_games > 0 && val_paths.len() > val_games {
            val_paths.truncate(val_games);
        }
        shuffle_strings(&mut train_paths, seed);
        return Ok(CorpusManifest {
            train_paths,
            val_paths,
            total_files: vt + tt,
            skipped_non_mjai: vs + ts,
            dupes_dropped: vd + td,
            explicit_val_dirs: true,
            filter_sig: Some(filter_sig),
        });
    }

    let selected_dirs: Vec<PathBuf> = if has_allow_dirs {
        let a_pats = allow_dirs.unwrap_or(&[]);
        dirs.into_iter()
            .filter(|d| dir_matches_patterns(root_dir, d, a_pats))
            .collect()
    } else {
        dirs
    };
    if selected_dirs.is_empty() {
        return Err(format!(
            "no directories matched allowlist under {}",
            root_dir.display()
        ));
    }

    let (mut unique_paths, total_files, skipped_non_mjai, dupes_dropped) =
        scan_dirs_unique(&selected_dirs, tenhou_00a9_only, &mut seen)?;
    if unique_paths.is_empty() {
        return Err(format!(
            "no supported MJAI files found under {}",
            root_dir.display()
        ));
    }

    shuffle_strings(&mut unique_paths, seed);
    let val_n = val_games.min(unique_paths.len().saturating_sub(1));
    let train_paths = unique_paths.split_off(val_n);
    let val_paths = unique_paths;

    Ok(CorpusManifest {
        train_paths,
        val_paths,
        total_files,
        skipped_non_mjai,
        dupes_dropped,
        explicit_val_dirs: false,
        filter_sig: Some(filter_sig),
    })
}

pub(crate) fn save_manifest(path: &Path, manifest: &CorpusManifest) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {} failed: {e}", parent.display()))?;
    }
    let pid = std::process::id();
    let seq = MANIFEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("manifest.{pid}.{seq}.tmp"));
    let write_res = (|| -> Result<(), String> {
        let file =
            File::create(&tmp).map_err(|e| format!("create {} failed: {e}", tmp.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        writeln!(
            w,
            "{MANIFEST_HEADER_V2} {} {} {} {} {}",
            manifest.total_files,
            manifest.skipped_non_mjai,
            manifest.dupes_dropped,
            manifest.val_paths.len(),
            manifest.train_paths.len()
        )
        .map_err(|e| format!("write header failed: {e}"))?;
        let sig = manifest
            .filter_sig
            .as_deref()
            .unwrap_or(if manifest.explicit_val_dirs {
                "evd1-legacy"
            } else {
                "evd0-legacy"
            });
        writeln!(w, "{FILTER_SIG_PREFIX}{sig}")
            .map_err(|e| format!("write filter_sig header failed: {e}"))?;
        for p in &manifest.val_paths {
            writeln!(w, "{p}").map_err(|e| format!("write val path failed: {e}"))?;
        }
        for p in &manifest.train_paths {
            writeln!(w, "{p}").map_err(|e| format!("write train path failed: {e}"))?;
        }
        w.flush()
            .map_err(|e| format!("flush manifest failed: {e}"))?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("rename manifest failed: {e}"));
    }
    Ok(())
}

pub(crate) fn load_manifest_checked(
    path: &Path,
    expected_filter_sig: Option<&str>,
) -> Result<CorpusManifest, String> {
    let file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut header = String::new();
    reader
        .read_line(&mut header)
        .map_err(|e| format!("read header failed: {e}"))?;
    let parts: Vec<&str> = header.split_whitespace().collect();
    if parts.len() != 6 || (parts[0] != MANIFEST_HEADER_V1 && parts[0] != MANIFEST_HEADER_V2) {
        return Err(format!("invalid manifest header in {}", path.display()));
    }
    let is_v2 = parts[0] == MANIFEST_HEADER_V2;
    let parse_usize = |s: &str| -> Result<usize, String> {
        s.parse::<usize>()
            .map_err(|e| format!("invalid manifest count {s:?}: {e}"))
    };
    let total_files = parse_usize(parts[1])?;
    let skipped_non_mjai = parse_usize(parts[2])?;
    let dupes_dropped = parse_usize(parts[3])?;
    let val_len = parse_usize(parts[4])?;
    let train_len = parse_usize(parts[5])?;

    let mut filter_sig: Option<String> = None;
    let mut first_path_line: Option<String> = None;
    if is_v2 {
        loop {
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read v2 metadata line failed: {e}"))?;
            if n == 0 {
                break;
            }
            while line.ends_with('\n') || line.ends_with('\r') {
                line.pop();
            }
            if let Some(rest) = line.strip_prefix(FILTER_SIG_PREFIX) {
                filter_sig = Some(rest.trim().to_owned());
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            first_path_line = Some(line);
            break;
        }
        if let Some(expected) = expected_filter_sig {
            match filter_sig.as_deref() {
                Some(actual) if actual == expected => {}
                Some(actual) => {
                    return Err(format!(
                        "manifest filter_sig mismatch in {}: manifest has '{actual}', requested '{expected}'",
                        path.display()
                    ));
                }
                None => {
                    return Err(format!(
                        "manifest v2 {} is missing required '# filter_sig=' metadata header",
                        path.display()
                    ));
                }
            }
        }
    }

    let explicit_val_dirs = filter_sig
        .as_deref()
        .is_some_and(|s| s.starts_with("evd1-"));
    let mut val_paths = Vec::with_capacity(val_len);
    let mut train_paths = Vec::with_capacity(train_len);
    for idx in 0..(val_len + train_len) {
        let line = if let Some(cached) = first_path_line.take() {
            cached
        } else {
            let mut buf = String::new();
            let n = reader
                .read_line(&mut buf)
                .map_err(|e| format!("read manifest line {idx} failed: {e}"))?;
            if n == 0 {
                return Err(format!("truncated manifest at entry {idx}"));
            }
            while buf.ends_with('\n') || buf.ends_with('\r') {
                buf.pop();
            }
            buf
        };
        if idx < val_len {
            val_paths.push(line);
        } else {
            train_paths.push(line);
        }
    }
    Ok(CorpusManifest {
        train_paths,
        val_paths,
        total_files,
        skipped_non_mjai,
        dupes_dropped,
        explicit_val_dirs,
        filter_sig,
    })
}

#[cfg(test)]
pub(crate) fn load_manifest(path: &Path) -> Result<CorpusManifest, String> {
    load_manifest_checked(path, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_manifest_enforces_allowlist_00a9_and_temporal_split() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_index_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("tenhou-houou-2024")).unwrap();
        fs::create_dir_all(base.join("tenhou-houou-2025")).unwrap();
        fs::create_dir_all(base.join("majsoul-jade-2024")).unwrap();
        File::create(base.join("tenhou-houou-2024/2024010100gm-00a9-0000-aaaaaaaa.mjai.json.zst"))
            .unwrap();
        File::create(base.join("tenhou-houou-2024/2024010100gm-00e9-0000-bbbbbbbb.mjai.json.zst"))
            .unwrap();
        File::create(base.join("tenhou-houou-2025/2025010100gm-00a9-0000-cccccccc.mjai.json.zst"))
            .unwrap();
        File::create(
            base.join(
                "majsoul-jade-2024/240101_00000000-0000-0000-0000-000000000001.mjai.json.zst",
            ),
        )
        .unwrap();

        let allow = vec!["tenhou-houou-2024".to_owned()];
        let val = vec!["tenhou-houou-2025".to_owned()];
        let m = build_manifest_filtered(&base, 7, 0, Some(&allow), Some(&val), true).unwrap();
        assert_eq!(m.train_paths.len(), 1);
        assert!(m.train_paths[0].contains("gm-00a9-0000-aaaaaaaa"));
        assert_eq!(m.val_paths.len(), 1);
        assert!(m.val_paths[0].contains("gm-00a9-0000-cccccccc"));
        assert_eq!(m.skipped_non_mjai, 1);

        let all_unfiltered = build_manifest_filtered(&base, 7, 1, None, None, false).unwrap();
        assert_eq!(
            all_unfiltered.train_paths.len() + all_unfiltered.val_paths.len(),
            4
        );

        #[cfg(unix)]
        {
            let sym_src = base.with_extension("sym_src");
            let _ = fs::remove_dir_all(&sym_src);
            fs::create_dir_all(&sym_src).unwrap();
            let target = sym_src.join("2023010100gm-00a9-0000-dddddddd.mjai.json.zst");
            File::create(&target).unwrap();
            fs::create_dir_all(base.join("tenhou-houou-2023")).unwrap();
            let link = base.join("tenhou-houou-2023/2023010100gm-00a9-0000-dddddddd.mjai.json.zst");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let sym_allow = vec!["tenhou-houou-2023".to_owned()];
            let sym_m = build_manifest_filtered(&base, 7, 0, Some(&sym_allow), None, true).unwrap();
            assert_eq!(sym_m.train_paths.len(), 1);
            assert!(sym_m.train_paths[0].contains("gm-00a9-0000-dddddddd"));
            let _ = fs::remove_dir_all(&sym_src);
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn manifest_v2_roundtrip_filter_mismatch_and_zero_val_leak() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_manifest_v2_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("tenhou-houou-2024")).unwrap();
        fs::create_dir_all(base.join("tenhou-houou-2026")).unwrap();
        File::create(base.join("tenhou-houou-2024/2024010100gm-00a9-0000-11111111.mjai.json.zst"))
            .unwrap();
        File::create(base.join("tenhou-houou-2026/2026010100gm-00a9-0000-22222222.mjai.json.zst"))
            .unwrap();

        let allow = vec!["tenhou-houou-2024".to_owned()];
        let val = vec!["tenhou-houou-2026".to_owned()];
        let m = build_manifest_filtered(&base, 42, 0, Some(&allow), Some(&val), true).unwrap();
        assert!(m.explicit_val_dirs);
        let sig = m.filter_sig.clone().expect("v2 filter_sig present");
        assert!(sig.starts_with("evd1-"));

        let man_path = base.join("corpus.manifest");
        save_manifest(&man_path, &m).unwrap();
        let raw = fs::read_to_string(&man_path).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert!(lines[0].starts_with("#hydra3.mjai.manifest.v2 "));
        assert_eq!(lines[1], format!("# filter_sig={sig}"));

        // Matching signature loads cleanly and resplit(0) never leaks 2026 into train.
        let mut loaded = load_manifest_checked(&man_path, Some(&sig)).unwrap();
        assert!(loaded.explicit_val_dirs);
        loaded.resplit(0);
        assert_eq!(loaded.val_paths.len(), 1);
        assert_eq!(loaded.train_paths.len(), 1);
        assert!(
            loaded
                .train_paths
                .iter()
                .all(|p| !p.contains("tenhou-houou-2026"))
        );
        assert!(
            loaded
                .val_paths
                .iter()
                .all(|p| p.contains("tenhou-houou-2026"))
        );

        // Mismatched filter args MUST fail explicitly.
        let wrong_seed_sig = compute_filter_sig(Some(&allow), Some(&val), true, 99, 0);
        let err = load_manifest_checked(&man_path, Some(&wrong_seed_sig))
            .err()
            .expect("wrong seed must be rejected");
        assert!(err.contains("filter_sig mismatch"));

        let wrong_val_sig = compute_filter_sig(Some(&allow), None, true, 42, 0);
        assert!(load_manifest_checked(&man_path, Some(&wrong_val_sig)).is_err());

        let wrong_00a9_sig = compute_filter_sig(Some(&allow), Some(&val), false, 42, 0);
        assert!(load_manifest_checked(&man_path, Some(&wrong_00a9_sig)).is_err());

        // Legacy v1 manifest stays readable and resplit(0) never merges its val into train.
        let v1_path = base.join("legacy_v1.manifest");
        fs::write(
            &v1_path,
            "#hydra3.mjai.manifest.v1 2 0 0 1 1\n/data/tenhou-houou-2026/a.mjai.json\n/data/tenhou-houou-2024/b.mjai.json\n",
        )
        .unwrap();
        let mut v1 = load_manifest(&v1_path).unwrap();
        v1.resplit(0);
        assert_eq!(v1.val_paths.len(), 1);
        assert_eq!(v1.train_paths.len(), 1);
        assert!(v1.train_paths.iter().all(|p| !p.contains("2026")));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn save_manifest_concurrent_writers_use_unique_tmp_paths() {
        let base = std::env::var_os("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("tmp")
            .join("hydra3_bc_manifest_concurrent_unit");
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let man_path = base.join("shared.manifest");
        let sig = compute_filter_sig(None, None, false, 7, 1);

        std::thread::scope(|scope| {
            for t in 0..8usize {
                let mp = man_path.clone();
                let s = sig.clone();
                scope.spawn(move || {
                    let m = CorpusManifest {
                        train_paths: vec![format!("/data/train_{t}.mjai.json")],
                        val_paths: vec![format!("/data/val_{t}.mjai.json")],
                        total_files: 2,
                        skipped_non_mjai: 0,
                        dupes_dropped: 0,
                        explicit_val_dirs: false,
                        filter_sig: Some(s),
                    };
                    for _ in 0..16 {
                        save_manifest(&mp, &m).expect("concurrent save_manifest must succeed");
                    }
                });
            }
        });

        let loaded = load_manifest_checked(&man_path, Some(&sig)).unwrap();
        assert_eq!(loaded.train_paths.len(), 1);
        assert_eq!(loaded.val_paths.len(), 1);
        let leftovers: Vec<_> = fs::read_dir(&base)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
        let _ = fs::remove_dir_all(&base);
    }
}
