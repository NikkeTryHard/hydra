//! Fast multi-core MJAI corpus indexing, cross-directory deduplication, and seeded game split.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use rustc_hash::FxHashSet;

const MANIFEST_HEADER: &str = "#hydra3.mjai.manifest.v1";

pub(crate) struct CorpusManifest {
    pub train_paths: Vec<String>,
    pub val_paths: Vec<String>,
    pub total_files: usize,
    pub skipped_non_mjai: usize,
    pub dupes_dropped: usize,
}

impl CorpusManifest {
    /// Losslessly re-split the seed-shuffled pool (`val_paths ++ train_paths`) at `val_games`.
    ///
    /// Because `build_manifest` splits `val_paths` from the head of the shuffled unique pool
    /// without altering the permutation, concatenating `val_paths` and `train_paths` recovers
    /// the exact pool and guarantees zero orphaned games when a cached manifest is reused with
    /// a different `val_games` value.
    pub(crate) fn resplit(&mut self, val_games: usize) {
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

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % u) as usize;
            }
        }
    }
}

pub(crate) fn shuffle_strings(items: &mut [String], seed: u64) {
    let mut rng = SplitMix64(seed ^ 0xA076_1D64_78BD_642F);
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(i + 1);
        items.swap(i, j);
    }
}

fn collect_leaf_dirs(root: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(root)
        .map_err(|e| format!("read_dir {} failed: {e}", root.display()))?;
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
        if ft.is_dir() {
            subdirs.push(entry.path());
        } else if ft.is_file() {
            has_files = true;
        }
    }
    if has_files {
        out.push(root.to_path_buf());
    }
    subdirs.sort_by(|a, b| {
        let an = a.file_name().map(|s| s.to_string_lossy()).unwrap_or_default();
        let bn = b.file_name().map(|s| s.to_string_lossy()).unwrap_or_default();
        dir_priority(&an).cmp(&dir_priority(&bn))
    });
    for sub in subdirs {
        collect_leaf_dirs(&sub, out)?;
    }
    Ok(())
}

/// Scan `root_dir` in parallel across subdirectories, drop `.bak`/non-MJAI files,
/// deduplicate games across years/directories, shuffle globally, and split into
/// disjoint validation and training sets.
pub(crate) fn build_manifest(
    root_dir: &Path,
    seed: u64,
    val_games: usize,
) -> Result<CorpusManifest, String> {
    if !root_dir.is_dir() {
        return Err(format!("corpus root is not a directory: {}", root_dir.display()));
    }
    let mut dirs = Vec::new();
    collect_leaf_dirs(root_dir, &mut dirs)?;
    if dirs.is_empty() {
        return Err(format!("no directories with files found under {}", root_dir.display()));
    }

    type DirScanResult = Result<(Vec<(String, String)>, usize, usize), String>;

    // Parallel read_dir per subdirectory; preserve deterministic priority order afterward.
    let scanned: Vec<DirScanResult> = dirs
        .par_iter()
        .map(|dir| {
            let mut accepted = Vec::new();
            let mut total = 0usize;
            let mut skipped = 0usize;
            let entries = fs::read_dir(dir)
                .map_err(|e| format!("read_dir {} failed: {e}", dir.display()))?;
            for entry in entries {
                let entry = entry.map_err(|e| format!("entry error in {}: {e}", dir.display()))?;
                let fname = entry.file_name();
                let Some(name_str) = fname.to_str() else {
                    total += 1;
                    skipped += 1;
                    continue;
                };
                total += 1;
                if !is_supported_mjai_name(name_str) {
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
    let mut seen: FxHashSet<String> = FxHashSet::default();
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

    if unique_paths.is_empty() {
        return Err(format!("no supported MJAI files found under {}", root_dir.display()));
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
    })
}

pub(crate) fn save_manifest(path: &Path, manifest: &CorpusManifest) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {} failed: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("manifest.tmp");
    {
        let file = File::create(&tmp)
            .map_err(|e| format!("create {} failed: {e}", tmp.display()))?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        writeln!(
            w,
            "{MANIFEST_HEADER} {} {} {} {} {}",
            manifest.total_files,
            manifest.skipped_non_mjai,
            manifest.dupes_dropped,
            manifest.val_paths.len(),
            manifest.train_paths.len()
        )
        .map_err(|e| format!("write header failed: {e}"))?;
        for p in &manifest.val_paths {
            writeln!(w, "{p}").map_err(|e| format!("write val path failed: {e}"))?;
        }
        for p in &manifest.train_paths {
            writeln!(w, "{p}").map_err(|e| format!("write train path failed: {e}"))?;
        }
        w.flush().map_err(|e| format!("flush manifest failed: {e}"))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename manifest failed: {e}"))?;
    Ok(())
}

pub(crate) fn load_manifest(path: &Path) -> Result<CorpusManifest, String> {
    let file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut header = String::new();
    reader
        .read_line(&mut header)
        .map_err(|e| format!("read header failed: {e}"))?;
    let parts: Vec<&str> = header.split_whitespace().collect();
    if parts.len() != 6 || parts[0] != MANIFEST_HEADER {
        return Err(format!("invalid manifest header in {}", path.display()));
    }
    let parse_usize = |s: &str| -> Result<usize, String> {
        s.parse::<usize>()
            .map_err(|e| format!("invalid manifest count {s:?}: {e}"))
    };
    let total_files = parse_usize(parts[1])?;
    let skipped_non_mjai = parse_usize(parts[2])?;
    let dupes_dropped = parse_usize(parts[3])?;
    let val_len = parse_usize(parts[4])?;
    let train_len = parse_usize(parts[5])?;

    let mut val_paths = Vec::with_capacity(val_len);
    let mut train_paths = Vec::with_capacity(train_len);
    for idx in 0..(val_len + train_len) {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read manifest line {idx} failed: {e}"))?;
        if n == 0 {
            return Err(format!("truncated manifest at entry {idx}"));
        }
        while line.ends_with('\n') || line.ends_with('\r') {
            line.pop();
        }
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
    })
}
