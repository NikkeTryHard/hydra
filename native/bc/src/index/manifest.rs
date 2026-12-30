use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const MANIFEST_HEADER_V1: &str = "#hydra3.mjai.manifest.v1";
const MANIFEST_HEADER_V2: &str = "#hydra3.mjai.manifest.v2";
const FILTER_SIG_PREFIX: &str = "# filter_sig=";

static MANIFEST_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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
