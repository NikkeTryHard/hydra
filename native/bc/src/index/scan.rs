use std::fs;
use std::path::{Path, PathBuf};

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use rustc_hash::FxHashSet;

use super::filter::compute_filter_sig;
use super::manifest::CorpusManifest;
use crate::rng::SplitMix64;

pub(crate) fn shuffle_strings(items: &mut [String], seed: u64) {
    let mut rng = SplitMix64::new(seed);
    for i in (1..items.len()).rev() {
        let j = rng.gen_range(i + 1);
        items.swap(i, j);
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
