//! C ABI corpus indexing and manifest lifecycle exports.

use std::ffi::{c_char, c_int};
use std::path::Path;
use std::ptr;

use super::error::{clear_last_error, cstr_to_str, parse_csv_opt, parse_opt_path, set_last_error};
use crate::index::{
    CorpusManifest, build_manifest_filtered, compute_filter_sig, load_manifest_checked,
    save_manifest,
};

#[repr(C)]
pub struct H3BcManifestSummary {
    pub train_count: usize,
    pub val_count: usize,
    pub total_files: usize,
    pub skipped_non_mjai: usize,
    pub dupes_dropped: usize,
}

pub struct H3BcManifest {
    pub(super) inner: CorpusManifest,
}

/// Indexes an MJAI corpus directory with optional directory allowlists, temporal
/// validation split directories, and Tenhou `00a9` filtering.
///
/// # Safety
/// Pointer arguments that are non-null must point to valid NUL-terminated UTF-8 strings;
/// `summary_out`, when non-null, must be valid writable memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_index_corpus_filtered(
    root_dir: *const c_char,
    seed: u64,
    val_games: usize,
    manifest_path_or_null: *const c_char,
    allow_dirs_csv_or_null: *const c_char,
    val_dirs_csv_or_null: *const c_char,
    tenhou_00a9_only: c_int,
    summary_out: *mut H3BcManifestSummary,
) -> *mut H3BcManifest {
    clear_last_error();
    // SAFETY: Caller passes a NUL-terminated UTF-8 path (or null, checked inside cstr_to_str).
    let root = match unsafe { cstr_to_str(root_dir, "root_dir") } {
        Ok(s) => s,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 manifest path.
    let manifest_path = match unsafe { parse_opt_path(manifest_path_or_null, "manifest_path") } {
        Ok(p) => p,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 CSV string.
    let allow_dirs = match unsafe { parse_csv_opt(allow_dirs_csv_or_null, "allow_dirs") } {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 CSV string.
    let val_dirs = match unsafe { parse_csv_opt(val_dirs_csv_or_null, "val_dirs") } {
        Ok(v) => v,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };

    let expected_sig = compute_filter_sig(
        allow_dirs.as_deref(),
        val_dirs.as_deref(),
        tenhou_00a9_only != 0,
        seed,
        val_games,
    );
    let manifest_res = (|| -> Result<CorpusManifest, String> {
        if let Some(p) = manifest_path.as_deref()
            && p.is_file()
        {
            let mut loaded = load_manifest_checked(p, Some(&expected_sig))?;
            if loaded.explicit_val_dirs || val_dirs.is_some() {
                if val_games > 0 && loaded.val_paths.len() > val_games {
                    loaded.val_paths.truncate(val_games);
                }
            } else if val_games > 0 {
                loaded.resplit(val_games);
            }
            return Ok(loaded);
        }
        let built = build_manifest_filtered(
            Path::new(root),
            seed,
            val_games,
            allow_dirs.as_deref(),
            val_dirs.as_deref(),
            tenhou_00a9_only != 0,
        )?;
        if let Some(p) = manifest_path.as_deref() {
            save_manifest(p, &built)?;
        }
        Ok(built)
    })();

    let inner = match manifest_res {
        Ok(m) => m,
        Err(e) => {
            set_last_error(e);
            return ptr::null_mut();
        }
    };

    if !summary_out.is_null() {
        // SAFETY: Caller passed a valid writable pointer to `H3BcManifestSummary`.
        unsafe {
            *summary_out = H3BcManifestSummary {
                train_count: inner.train_paths.len(),
                val_count: inner.val_paths.len(),
                total_files: inner.total_files,
                skipped_non_mjai: inner.skipped_non_mjai,
                dupes_dropped: inner.dupes_dropped,
            };
        }
    }
    Box::into_raw(Box::new(H3BcManifest { inner }))
}

/// Indexes an MJAI corpus directory and returns an owned manifest handle.
///
/// # Safety
/// `root_dir` must be a valid NUL-terminated UTF-8 string. `manifest_path_or_null`, when non-null,
/// must be a valid NUL-terminated UTF-8 string. `summary_out`, when non-null, must point to valid
/// writable memory for `H3BcManifestSummary`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_index_corpus(
    root_dir: *const c_char,
    seed: u64,
    val_games: usize,
    manifest_path_or_null: *const c_char,
    summary_out: *mut H3BcManifestSummary,
) -> *mut H3BcManifest {
    // SAFETY: Caller invariants are identical to `h3_bc_index_corpus_filtered`.
    unsafe {
        h3_bc_index_corpus_filtered(
            root_dir,
            seed,
            val_games,
            manifest_path_or_null,
            ptr::null(),
            ptr::null(),
            0,
            summary_out,
        )
    }
}

/// Frees a manifest handle previously returned by [`h3_bc_index_corpus`].
///
/// # Safety
/// `manifest` must be null or a live pointer returned by `h3_bc_index_corpus` that has not yet
/// been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn h3_bc_manifest_free(manifest: *mut H3BcManifest) {
    if !manifest.is_null() {
        // SAFETY: `manifest` was allocated by `h3_bc_index_corpus`.
        unsafe {
            let _ = Box::from_raw(manifest);
        }
    }
}
