use std::fs;
use std::path::{Path, PathBuf};

use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use rustc_hash::FxHashSet;

use super::filter::compute_filter_sig;
use super::h3zpack::{
    H3ZPACK_EXT, format_pack_member_path, is_h3zpack_name, is_h3zpack_path, pack_stem,
    read_pack_index,
};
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

fn should_accept_mjai_name(name: &str, tenhou_00a9_only: bool) -> bool {
    is_supported_mjai_name(name)
        && !(tenhou_00a9_only && name.contains("gm-") && !name.contains("gm-00a9-"))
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

#[derive(Clone)]
enum ScanSource {
    Dir(PathBuf),
    Pack(PathBuf),
}

enum DirChild {
    Dir(PathBuf, String),
    Pack(PathBuf, String),
}

impl DirChild {
    fn priority_key(&self) -> ((u8, &str), u8) {
        match self {
            Self::Dir(_, name) => (dir_priority(name), 0),
            Self::Pack(_, stem) => (dir_priority(stem), 1),
        }
    }
}

fn collect_scan_sources(
    root: &Path,
    depth: usize,
    out: &mut Vec<ScanSource>,
) -> Result<(), String> {
    if depth >= 16 {
        return Ok(());
    }
    let entries =
        fs::read_dir(root).map_err(|e| format!("read_dir {} failed: {e}", root.display()))?;
    let mut has_loose_files = false;
    let mut children: Vec<DirChild> = Vec::new();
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
            children.push(DirChild::Dir(entry.path(), name_str.into_owned()));
        } else if ft.is_file() || (ft.is_symlink() && entry.path().is_file()) {
            if let Some(stem) = name_str.strip_suffix(H3ZPACK_EXT) {
                children.push(DirChild::Pack(entry.path(), stem.to_owned()));
            } else {
                has_loose_files = true;
            }
        }
    }
    if has_loose_files {
        out.push(ScanSource::Dir(root.to_path_buf()));
    }
    children.sort_by(|a, b| a.priority_key().cmp(&b.priority_key()));
    for child in children {
        match child {
            DirChild::Dir(sub, _) => collect_scan_sources(&sub, depth + 1, out)?,
            DirChild::Pack(pack, _) => out.push(ScanSource::Pack(pack)),
        }
    }
    Ok(())
}

fn matches_pat(cand: &str, pat: &str) -> bool {
    if let Some(prefix) = pat.strip_suffix('*') {
        cand.starts_with(prefix)
    } else {
        cand == pat
    }
}

fn dir_matches_patterns(root: &Path, dir: &Path, patterns: &[String]) -> bool {
    let rel = dir.strip_prefix(root).ok().map(|p| p.to_string_lossy());
    let name = dir.file_name().map(|s| s.to_string_lossy());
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

fn source_matches_patterns(root: &Path, source: &ScanSource, patterns: &[String]) -> bool {
    match source {
        ScanSource::Dir(dir) => dir_matches_patterns(root, dir, patterns),
        ScanSource::Pack(pack_path) => {
            if dir_matches_patterns(root, pack_path, patterns) {
                return true;
            }
            let stem = pack_stem(pack_path);
            let rel_no_ext = pack_path
                .strip_prefix(root)
                .ok()
                .and_then(Path::to_str)
                .and_then(|s| s.strip_suffix(H3ZPACK_EXT));
            let matched_self = patterns.iter().any(|pat| {
                let p = pat.trim();
                if p.is_empty() {
                    return false;
                }
                if let Some(r) = rel_no_ext
                    && !r.is_empty()
                    && matches_pat(r, p)
                {
                    return true;
                }
                stem.is_some_and(|s| matches_pat(s, p))
            });
            if matched_self {
                return true;
            }
            pack_path.parent().is_some_and(|parent| {
                parent != root && dir_matches_patterns(root, parent, patterns)
            })
        }
    }
}

fn scan_sources_unique(
    sources: &[ScanSource],
    tenhou_00a9_only: bool,
    seen: &mut FxHashSet<String>,
) -> Result<(Vec<String>, usize, usize, usize), String> {
    if sources.is_empty() {
        return Ok((Vec::new(), 0, 0, 0));
    }
    type SourceScanResult = Result<(Vec<(String, String, String)>, usize, usize), String>;
    let scanned: Vec<SourceScanResult> = sources
        .par_iter()
        .map(|source| {
            let mut accepted = Vec::new();
            let mut total = 0usize;
            let mut skipped = 0usize;
            match source {
                ScanSource::Dir(dir) => {
                    let entries = fs::read_dir(dir)
                        .map_err(|e| format!("read_dir {} failed: {e}", dir.display()))?;
                    for entry in entries {
                        let entry =
                            entry.map_err(|e| format!("entry error in {}: {e}", dir.display()))?;
                        let fname = entry.file_name();
                        let Some(name_str) = fname.to_str() else {
                            total += 1;
                            skipped += 1;
                            continue;
                        };
                        if is_h3zpack_name(name_str) && !name_str.starts_with('.') {
                            continue;
                        }
                        total += 1;
                        if !should_accept_mjai_name(name_str, tenhou_00a9_only) {
                            skipped += 1;
                            continue;
                        }
                        let key = canonical_game_key(name_str);
                        let full_path = entry.path().to_string_lossy().into_owned();
                        accepted.push((name_str.to_owned(), key, full_path));
                    }
                }
                ScanSource::Pack(pack_path) => {
                    let entries = read_pack_index(pack_path)?;
                    for entry in entries {
                        total += 1;
                        if !should_accept_mjai_name(&entry.name, tenhou_00a9_only) {
                            skipped += 1;
                            continue;
                        }
                        let key = canonical_game_key(&entry.name);
                        let vpath = format_pack_member_path(pack_path, &entry);
                        accepted.push((entry.name, key, vpath));
                    }
                }
            }
            accepted.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.cmp(&b.2)));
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
        for (_, key, path) in entries {
            if seen.insert(key) {
                unique_paths.push(path);
            } else {
                dupes_dropped += 1;
            }
        }
    }
    Ok((unique_paths, total_files, skipped_non_mjai, dupes_dropped))
}

/// Scan `root_dir` in parallel across subdirectories and `.h3zpack` archives, drop
/// `.bak`/non-MJAI files, apply optional directory allowlist / `00a9` / temporal val-dir
/// filters, deduplicate games across years/directories, shuffle, and split into disjoint
/// val and train sets.
pub(crate) fn build_manifest_filtered(
    root_dir: &Path,
    seed: u64,
    val_games: usize,
    allow_dirs: Option<&[String]>,
    val_dirs: Option<&[String]>,
    tenhou_00a9_only: bool,
) -> Result<CorpusManifest, String> {
    let mut sources = Vec::new();
    if root_dir.is_file() && is_h3zpack_path(root_dir) {
        sources.push(ScanSource::Pack(root_dir.to_path_buf()));
    } else if !root_dir.is_dir() {
        return Err(format!(
            "corpus root is not a directory: {}",
            root_dir.display()
        ));
    } else {
        collect_scan_sources(root_dir, 0, &mut sources)?;
    }
    if sources.is_empty() {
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
        let val_sources: Vec<ScanSource> = sources
            .iter()
            .filter(|s| source_matches_patterns(root_dir, s, v_pats))
            .cloned()
            .collect();
        let train_sources: Vec<ScanSource> = sources
            .iter()
            .filter(|s| {
                !source_matches_patterns(root_dir, s, v_pats)
                    && (!has_allow_dirs
                        || allow_dirs.is_some_and(|a| source_matches_patterns(root_dir, s, a)))
            })
            .cloned()
            .collect();
        if train_sources.is_empty() {
            return Err(format!(
                "no training directories matched filters under {}",
                root_dir.display()
            ));
        }
        // Scan temporal validation first so zero holdout games can ever leak into train.
        let (mut val_paths, vt, vs, vd) =
            scan_sources_unique(&val_sources, tenhou_00a9_only, &mut seen)?;
        let (mut train_paths, tt, ts, td) =
            scan_sources_unique(&train_sources, tenhou_00a9_only, &mut seen)?;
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

    let selected_sources: Vec<ScanSource> = if has_allow_dirs {
        let a_pats = allow_dirs.unwrap_or(&[]);
        sources
            .into_iter()
            .filter(|s| source_matches_patterns(root_dir, s, a_pats))
            .collect()
    } else {
        sources
    };
    if selected_sources.is_empty() {
        return Err(format!(
            "no directories matched allowlist under {}",
            root_dir.display()
        ));
    }

    let (mut unique_paths, total_files, skipped_non_mjai, dupes_dropped) =
        scan_sources_unique(&selected_sources, tenhou_00a9_only, &mut seen)?;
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
