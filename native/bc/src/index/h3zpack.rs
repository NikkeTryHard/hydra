//! Indexed flat-blob `.h3zpack` container reader with lock-free `pread` and cached file handles.
//!
//! Binary layout (`H3ZPACK1`, little-endian):
//! - Header (`16` bytes): `magic[8] = b"H3ZPACK1"`, `u64 index_offset`.
//! - Payload (`[16 .. index_offset)`): verbatim concatenated game files (e.g. `.mjai.json.zst`).
//! - Footer/Index (`[index_offset .. eof)`): `u64 count`, followed by `count` records of
//!   `[u16 name_len][name_utf8][u64 offset][u32 byte_len][u32 reserved_0]`.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use rustc_hash::FxHashMap;

pub(crate) const H3ZPACK_MAGIC: &[u8; 8] = b"H3ZPACK1";
pub(crate) const H3ZPACK_EXT: &str = ".h3zpack";
pub(crate) const H3ZPACK_HEADER_LEN: u64 = 16;
const MIN_RECORD_BYTES: usize = 2 + 8 + 4 + 4;
const MAX_CACHED_PACK_FILES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct H3ZPackEntry {
    pub name: String,
    pub offset: u64,
    pub byte_len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PackMemberRef<'a> {
    pub pack_path: &'a str,
    pub offset: u64,
    pub byte_len: u32,
    pub inner_name: &'a str,
}

#[derive(Clone)]
struct CachedPackFile {
    file: Arc<File>,
    index_offset: u64,
}

static PACK_FILE_CACHE: OnceLock<RwLock<FxHashMap<String, CachedPackFile>>> = OnceLock::new();

fn pack_cache() -> &'static RwLock<FxHashMap<String, CachedPackFile>> {
    PACK_FILE_CACHE.get_or_init(|| RwLock::new(FxHashMap::default()))
}

#[cfg(unix)]
fn file_read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(unix))]
fn file_read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut dup = file.try_clone()?;
    dup.seek(SeekFrom::Start(offset))?;
    dup.read_exact(buf)
}

fn read_u16_le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn read_u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn read_u64_le(b: &[u8]) -> u64 {
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub(crate) fn is_h3zpack_name(name: &str) -> bool {
    name.ends_with(H3ZPACK_EXT)
}

pub(crate) fn is_h3zpack_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(is_h3zpack_name)
}

pub(crate) fn pack_stem(path: &Path) -> Option<&str> {
    path.file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_suffix(H3ZPACK_EXT))
}

pub(crate) fn format_pack_member_path(pack_path: &Path, entry: &H3ZPackEntry) -> String {
    format!(
        "{}::{}:{}:{}",
        pack_path.display(),
        entry.offset,
        entry.byte_len,
        entry.name
    )
}

pub(crate) fn parse_pack_member_path(raw: &str) -> Option<PackMemberRef<'_>> {
    let (pack_path, spec) = raw.rsplit_once("::")?;
    if !pack_path.ends_with(H3ZPACK_EXT) {
        return None;
    }
    let (off_s, rest) = spec.split_once(':')?;
    let (len_s, inner_name) = rest.split_once(':')?;
    if inner_name.is_empty() {
        return None;
    }
    Some(PackMemberRef {
        pack_path,
        offset: off_s.parse::<u64>().ok()?,
        byte_len: len_s.parse::<u32>().ok()?,
        inner_name,
    })
}

fn read_pack_header(file: &File, pack_path: &Path) -> Result<(u64, u64), String> {
    let disp = pack_path.display();
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {disp} failed: {e}"))?
        .len();
    if file_len < H3ZPACK_HEADER_LEN + 8 {
        return Err(format!("truncated h3zpack {disp} ({file_len} bytes)"));
    }
    let mut hdr = [0u8; 16];
    file_read_exact_at(file, &mut hdr, 0)
        .map_err(|e| format!("read header of {disp} failed: {e}"))?;
    if &hdr[..8] != H3ZPACK_MAGIC {
        return Err(format!("invalid h3zpack magic in {disp}"));
    }
    let index_offset = read_u64_le(&hdr[8..16]);
    if index_offset < H3ZPACK_HEADER_LEN || index_offset > file_len - 8 {
        return Err(format!(
            "invalid h3zpack index_offset {index_offset} (file_len={file_len}) in {disp}"
        ));
    }
    Ok((index_offset, file_len))
}

fn cache_pack_file(pack_path: &str, cached: CachedPackFile) {
    let mut guard = pack_cache()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard.len() >= MAX_CACHED_PACK_FILES && !guard.contains_key(pack_path) {
        guard.clear();
    }
    guard.insert(pack_path.to_owned(), cached);
}

fn get_or_open_pack(pack_path: &str, force_reopen: bool) -> Result<CachedPackFile, String> {
    if !force_reopen {
        let guard = pack_cache()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(found) = guard.get(pack_path) {
            return Ok(found.clone());
        }
    }
    let path = Path::new(pack_path);
    let file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let (index_offset, _) = read_pack_header(&file, path)?;
    let cached = CachedPackFile {
        file: Arc::new(file),
        index_offset,
    };
    cache_pack_file(pack_path, cached.clone());
    Ok(cached)
}

/// Reads and validates the footer index of a `.h3zpack` archive in a single sequential read,
/// refreshing the process-wide cached `Arc<File>` handle for subsequent `pread` calls.
pub(crate) fn read_pack_index(pack_path: &Path) -> Result<Vec<H3ZPackEntry>, String> {
    let disp = pack_path.display();
    let file = File::open(pack_path).map_err(|e| format!("open {disp} failed: {e}"))?;
    let (index_offset, file_len) = read_pack_header(&file, pack_path)?;
    let index_len = usize::try_from(file_len - index_offset)
        .map_err(|_| format!("h3zpack index too large in {disp}"))?;

    let mut buf = vec![0u8; index_len];
    file_read_exact_at(&file, &mut buf, index_offset)
        .map_err(|e| format!("read index of {disp} failed: {e}"))?;

    let count = read_u64_le(&buf[0..8]);
    let max_possible = ((index_len - 8) / MIN_RECORD_BYTES) as u64;
    if count > max_possible {
        return Err(format!(
            "corrupt h3zpack entry count {count} (max {max_possible}) in {disp}"
        ));
    }

    let mut entries = Vec::with_capacity(count as usize);
    let mut pos = 8usize;
    for idx in 0..count {
        if pos + 2 > index_len {
            return Err(format!("truncated h3zpack entry {idx} in {disp}"));
        }
        let name_len = usize::from(read_u16_le(&buf[pos..pos + 2]));
        pos += 2;
        if name_len == 0 || pos + name_len + 16 > index_len {
            return Err(format!(
                "invalid h3zpack entry {idx} name_len={name_len} in {disp}"
            ));
        }
        let name = std::str::from_utf8(&buf[pos..pos + name_len])
            .map_err(|e| format!("invalid UTF-8 at entry {idx} in {disp}: {e}"))?;
        if name.contains('\0') || name.contains('\n') || name.contains('\r') || name.contains("::")
        {
            return Err(format!(
                "illegal character in h3zpack entry {idx} in {disp}"
            ));
        }
        pos += name_len;
        let offset = read_u64_le(&buf[pos..pos + 8]);
        let byte_len = read_u32_le(&buf[pos + 8..pos + 12]);
        let reserved = read_u32_le(&buf[pos + 12..pos + 16]);
        pos += 16;
        if reserved != 0 {
            return Err(format!(
                "non-zero reserved {reserved} at entry {idx} in {disp}"
            ));
        }
        let end = offset
            .checked_add(u64::from(byte_len))
            .ok_or_else(|| format!("h3zpack entry {idx} overflow in {disp}"))?;
        if offset < H3ZPACK_HEADER_LEN || end > index_offset {
            return Err(format!(
                "h3zpack entry {idx} ({name}) [{offset}..{end}) out of bounds in {disp}"
            ));
        }
        entries.push(H3ZPackEntry {
            name: name.to_owned(),
            offset,
            byte_len,
        });
    }
    if pos != index_len {
        return Err(format!(
            "trailing {} bytes in h3zpack index of {disp}",
            index_len - pos
        ));
    }
    cache_pack_file(
        &pack_path.to_string_lossy(),
        CachedPackFile {
            file: Arc::new(file),
            index_offset,
        },
    );
    Ok(entries)
}

/// Reads exact member payload bytes from a `.h3zpack` archive via thread-safe `pread`.
pub(crate) fn read_pack_member(member: &PackMemberRef<'_>) -> Result<Vec<u8>, String> {
    if member.offset < H3ZPACK_HEADER_LEN {
        return Err(format!(
            "invalid h3zpack offset {} (< {H3ZPACK_HEADER_LEN}) in {}",
            member.offset, member.pack_path
        ));
    }
    let end = member
        .offset
        .checked_add(u64::from(member.byte_len))
        .ok_or_else(|| format!("h3zpack range overflow in {}", member.pack_path))?;

    let mut cached = get_or_open_pack(member.pack_path, false)?;
    if end > cached.index_offset {
        cached = get_or_open_pack(member.pack_path, true)?;
        if end > cached.index_offset {
            return Err(format!(
                "h3zpack member {} [{}..{end}) exceeds index_offset {} in {}",
                member.inner_name, member.offset, cached.index_offset, member.pack_path
            ));
        }
    }

    let mut raw = vec![0u8; member.byte_len as usize];
    file_read_exact_at(&cached.file, &mut raw, member.offset).map_err(|e| {
        format!(
            "pread {} [{}..{end}) failed: {e}",
            member.pack_path, member.offset
        )
    })?;
    Ok(raw)
}

#[cfg(test)]
mod tests {
    use std::ffi::{CStr, CString, c_int};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::ptr;

    use super::*;
    use crate::decompress::read_mjai_file;
    use crate::{
        H3BcChunkMeta, H3BcManifest, H3BcManifestSummary, H3BcV72ChunkDst, H3BcV72RawDecision,
        H3BcV72StreamOpts, h3_bc_index_corpus_filtered, h3_bc_last_error, h3_bc_manifest_free,
        h3_bc_v72_stream_close, h3_bc_v72_stream_next, h3_bc_v72_stream_open,
    };

    const KYOKU1_BODY: &str = concat!(
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":0,\"kyoutaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"N\",\"tehais\":[[\"2m\",\"3m\",\"4m\",\"5mr\",\"6m\",\"7m\",\"2p\",\"3p\",\"4p\",\"5s\",\"6s\",\"7s\",\"E\"],[\"1m\",\"1m\",\"P\",\"P\",\"P\",\"P\",\"1s\",\"2s\",\"3s\",\"7s\",\"8s\",\"9s\",\"S\"],[\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"8p\",\"9p\",\"W\",\"F\"],[\"2m\",\"3m\",\"4m\",\"7m\",\"8m\",\"9m\",\"1s\",\"2s\",\"3s\",\"7p\",\"8p\",\"9p\",\"C\"]]}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"1m\"}\n{\"type\":\"reach\",\"actor\":0}\n",
        "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"1m\",\"tsumogiri\":true}\n{\"type\":\"reach_accepted\",\"actor\":0}\n",
        "{\"type\":\"pon\",\"actor\":1,\"target\":0,\"pai\":\"1m\",\"consumed\":[\"1m\",\"1m\"]}\n",
        "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"S\",\"tsumogiri\":false}\n",
        "{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"W\"}\n{\"type\":\"dahai\",\"actor\":2,\"pai\":\"W\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"C\"}\n{\"type\":\"dahai\",\"actor\":3,\"pai\":\"C\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9p\"}\n{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9p\",\"tsumogiri\":true}\n",
        "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"E\"}\n{\"type\":\"dahai\",\"actor\":1,\"pai\":\"E\",\"tsumogiri\":true}\n",
        "{\"type\":\"hora\",\"actor\":0,\"target\":1,\"pai\":\"E\",\"deltas\":[8000,-8000,0,0]}\n{\"type\":\"end_kyoku\"}\n",
    );

    fn test_base(name: &str) -> PathBuf {
        let base = std::env::var_os("HOME")
            .map_or_else(|| PathBuf::from("."), PathBuf::from)
            .join("tmp")
            .join(name);
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        base
    }

    fn fixture_zst(s0: i32, tag: &str) -> Vec<u8> {
        let s = [s0, 100_000 - s0 - 45_000, 23_000, 22_000];
        let mjai = format!(
            "{{\"type\":\"start_game\",\"names\":[\"{tag}\",\"Bob\",\"Carol\",\"Dave\"]}}\n{KYOKU1_BODY}\
             {{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":2,\"honba\":0,\"kyoutaku\":0,\"oya\":1,\"scores\":[{},{},{},{}],\"dora_marker\":\"2p\",\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"1s\",\"2s\",\"3s\",\"7s\",\"8s\",\"9s\",\"E\"],[\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"2s\",\"3s\",\"4s\",\"7m\",\"8m\",\"9m\",\"S\"],[\"1m\",\"2m\",\"3m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\",\"7p\",\"8p\",\"9p\",\"W\"],[\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"4s\",\"5s\",\"6s\",\"7s\",\"8s\",\"9s\",\"N\"]]}}\n\
             {{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"9p\"}}\n{{\"type\":\"dahai\",\"actor\":1,\"pai\":\"S\",\"tsumogiri\":false}}\n\
             {{\"type\":\"tsumo\",\"actor\":2,\"pai\":\"W\"}}\n{{\"type\":\"dahai\",\"actor\":2,\"pai\":\"W\",\"tsumogiri\":true}}\n\
             {{\"type\":\"ryukyoku\",\"reason\":\"fanpai\",\"scores\":[{},{},{},{}]}}\n{{\"type\":\"end_kyoku\"}}\n{{\"type\":\"end_game\"}}\n",
            s[0], s[1], s[2], s[3], s[0], s[1], s[2], s[3],
        );
        zstd::stream::encode_all(mjai.as_bytes(), 1).unwrap()
    }

    fn write_h3zpack(pack_path: &Path, items: &[(&str, &[u8])]) {
        let mut out = Vec::from(H3ZPACK_MAGIC.as_slice());
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut records = Vec::with_capacity(items.len());
        for &(name, data) in items {
            let nb = name.as_bytes();
            records.push((nb, out.len() as u64, u32::try_from(data.len()).unwrap()));
            out.extend_from_slice(data);
        }
        let idx_off = out.len() as u64;
        out[8..16].copy_from_slice(&idx_off.to_le_bytes());
        out.extend_from_slice(&(records.len() as u64).to_le_bytes());
        for (nb, off, len) in records {
            out.extend_from_slice(&u16::try_from(nb.len()).unwrap().to_le_bytes());
            out.extend_from_slice(nb);
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        fs::write(pack_path, &out).unwrap();
    }

    fn last_err() -> String {
        // SAFETY: `h3_bc_last_error` returns a valid NUL-terminated thread-local C string.
        unsafe {
            CStr::from_ptr(h3_bc_last_error())
                .to_string_lossy()
                .into_owned()
        }
    }

    fn drain_v72(
        manifest: *const H3BcManifest,
        use_val: c_int,
        reservoir_decisions: usize,
        augment_mode: c_int,
    ) -> Vec<H3BcV72RawDecision> {
        let opts = H3BcV72StreamOpts {
            use_val,
            chunk_decisions: 16,
            num_workers: 4,
            start_game: 0,
            start_decision: 0,
            has_shuffle_seed: 1,
            shuffle_seed: 2026,
            reservoir_decisions,
            player_weights_path_or_null: ptr::null(),
            actor_weight_min: 1.0,
            actor_weight_max: 1.0,
            critic_subsample_kyoku: c_int::from(use_val == 0),
            augment_mode,
        };
        // SAFETY: `manifest` and `opts` are valid pointers for this FFI call.
        let st = unsafe { h3_bc_v72_stream_open(manifest, &opts) };
        assert!(!st.is_null(), "stream open failed: {}", last_err());
        // SAFETY: `H3BcV72RawDecision` and `H3BcChunkMeta` are `#[repr(C)]` plain data structs.
        let mut buf: Vec<H3BcV72RawDecision> = vec![unsafe { std::mem::zeroed() }; 32];
        // SAFETY: `H3BcChunkMeta` is a `#[repr(C)]` struct of `usize` counters.
        let mut meta: H3BcChunkMeta = unsafe { std::mem::zeroed() };
        let dst = H3BcV72ChunkDst {
            decisions: buf.as_mut_ptr(),
            decisions_cap: buf.len(),
        };
        let mut out = Vec::new();
        loop {
            // SAFETY: `st`, `dst`, and `meta` are valid pointers.
            let rc = unsafe { h3_bc_v72_stream_next(st, &dst, &mut meta) };
            if rc == 0 {
                break;
            }
            assert_eq!(rc, 1, "stream next failed: {}", last_err());
            out.extend_from_slice(&buf[..meta.decisions]);
        }
        // SAFETY: `st` is a live handle.
        unsafe { h3_bc_v72_stream_close(st) };
        out
    }

    fn assert_decisions_bit_exact(a: &[H3BcV72RawDecision], b: &[H3BcV72RawDecision]) {
        assert_eq!(a.len(), b.len(), "decision count mismatch");
        assert!(!a.is_empty(), "expected non-empty decisions");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.actor_weight.to_bits(),
                y.actor_weight.to_bits(),
                "dec {i} actor_weight"
            );
            assert_eq!(format!("{x:?}"), format!("{y:?}"), "dec {i} field mismatch");
        }
    }

    fn index_filtered(
        root: &Path,
        man: Option<&Path>,
        allow: Option<&str>,
        val: Option<&str>,
        only_00a9: c_int,
    ) -> (*mut H3BcManifest, H3BcManifestSummary) {
        let rc = CString::new(root.to_str().unwrap()).unwrap();
        let mc = man.map(|p| CString::new(p.to_str().unwrap()).unwrap());
        let ac = allow.map(|s| CString::new(s).unwrap());
        let vc = val.map(|s| CString::new(s).unwrap());
        // SAFETY: `H3BcManifestSummary` is a `#[repr(C)]` struct of `usize` counters.
        let mut sum: H3BcManifestSummary = unsafe { std::mem::zeroed() };
        // SAFETY: Valid CStrings / null pointers and writable `sum`.
        let m = unsafe {
            h3_bc_index_corpus_filtered(
                rc.as_ptr(),
                42,
                0,
                mc.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                ac.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                vc.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                only_00a9,
                &mut sum,
            )
        };
        assert!(!m.is_null(), "index failed: {}", last_err());
        (m, sum)
    }

    #[test]
    fn h3zpack_index_filter_00a9_and_v72_stream_bit_exact_vs_dir() {
        let base = test_base("hydra3_h3zpack_bit_exact_unit");
        let (dir_root, flat_root, nested_root) =
            (base.join("dir"), base.join("flat"), base.join("nested"));
        fs::create_dir_all(&flat_root).unwrap();
        for d in [
            "tenhou-houou-2024",
            "tenhou-houou-2025",
            "majsoul-throne-2025",
        ] {
            fs::create_dir_all(dir_root.join(d)).unwrap();
            fs::create_dir_all(nested_root.join(d)).unwrap();
        }

        let mk = |specs: &[(&str, i32, &str)]| -> Vec<(String, Vec<u8>)> {
            specs
                .iter()
                .map(|&(id, s, t)| (format!("{id}.mjai.json.zst"), fixture_zst(s, t)))
                .collect()
        };
        let g24 = mk(&[
            ("2024010100gm-00a9-0000-aaaaaaaa", 31_000, "A24"),
            ("2024010101gm-00a9-0000-bbbbbbbb", 32_000, "B24"),
            ("2024010102gm-00a9-0000-cccccccc", 33_000, "C24"),
            ("2024010103gm-00e9-0000-dddddddd", 34_000, "E24"),
        ]);
        let g25 = mk(&[
            ("2025010100gm-00a9-0000-eeeeeeee", 35_000, "A25"),
            ("2025010101gm-00e9-0000-ffffffff", 36_000, "E25"),
        ]);
        let mut gms = mk(&[("250101_00000000-0000-0000-0000-000000000099", 37_000, "M25")]);
        gms.insert(0, g24[0].clone());
        for (sub, list, rev) in [
            ("tenhou-houou-2024", &g24[..], true),
            ("tenhou-houou-2025", &g25[..], false),
            ("majsoul-throne-2025", &gms[..], false),
        ] {
            for (name, bytes) in list {
                fs::write(dir_root.join(sub).join(name), bytes).unwrap();
            }
            // Pack 2024 reversed to verify canonical filename sort matches dir scan.
            let mut refs: Vec<(&str, &[u8])> = list
                .iter()
                .map(|(n, b)| (n.as_str(), b.as_slice()))
                .collect();
            if rev {
                refs.reverse();
            }
            write_h3zpack(&flat_root.join(format!("{sub}.h3zpack")), &refs);
            write_h3zpack(&nested_root.join(sub).join(format!("{sub}.h3zpack")), &refs);
        }

        let man_cache = base.join("flat_filtered.manifest");
        let (a, v) = (Some("tenhou-houou-2024"), Some("tenhou-houou-2025"));
        let (m_dir, s_dir) = index_filtered(&dir_root, None, a, v, 1);
        let (m_flat, s_flat) = index_filtered(&flat_root, Some(&man_cache), a, v, 1);
        let (m_nested, s_nested) = index_filtered(&nested_root, None, a, v, 1);
        let (m_cached, s_cached) = index_filtered(&flat_root, Some(&man_cache), a, v, 1);
        let sk = |s: &H3BcManifestSummary| {
            (
                s.train_count,
                s.val_count,
                s.total_files,
                s.skipped_non_mjai,
                s.dupes_dropped,
            )
        };
        for (lbl, s) in [
            ("dir", &s_dir),
            ("flat", &s_flat),
            ("nested", &s_nested),
            ("cached", &s_cached),
        ] {
            assert_eq!(sk(s), (3, 1, 6, 2, 0), "{lbl}: summary mismatch");
        }
        let dir_tr = drain_v72(m_dir, 0, 32, 2);
        for m in [m_flat, m_nested, m_cached] {
            assert_decisions_bit_exact(&dir_tr, &drain_v72(m, 0, 32, 2));
        }
        let dir_vl = drain_v72(m_dir, 1, 0, 0);
        for m in [m_flat, m_nested] {
            assert_decisions_bit_exact(&dir_vl, &drain_v72(m, 1, 0, 0));
        }

        // Unfiltered pass confirms gm-00e9 inclusion and cross-pack canonical_game_key dedup.
        let (m_da, s_da) = index_filtered(&dir_root, None, None, None, 0);
        let (m_fa, s_fa) = index_filtered(&flat_root, None, None, None, 0);
        assert_eq!(sk(&s_da), (7, 0, 8, 0, 1));
        assert_eq!(sk(&s_fa), (7, 0, 8, 0, 1));
        assert_decisions_bit_exact(&drain_v72(m_da, 0, 0, 0), &drain_v72(m_fa, 0, 0, 0));

        for m in [m_dir, m_flat, m_nested, m_cached, m_da, m_fa] {
            // SAFETY: Every handle was allocated by `h3_bc_index_corpus_filtered`.
            unsafe { h3_bc_manifest_free(m) };
        }
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn h3zpack_parse_member_path_corrupt_rejection_and_cache_refresh() {
        assert!(parse_pack_member_path("/data/game.mjai.json.zst").is_none());
        assert!(parse_pack_member_path("/data/foo::16:10:bar.mjai.json").is_none());
        let p = parse_pack_member_path("/data/2024.h3zpack::16:512:g:01.mjai.json.zst").unwrap();
        assert_eq!(
            (p.pack_path, p.offset, p.byte_len, p.inner_name),
            ("/data/2024.h3zpack", 16, 512, "g:01.mjai.json.zst")
        );

        let base = test_base("hydra3_h3zpack_corrupt_unit");
        for (name, bytes) in [
            (
                "bad_magic.h3zpack",
                &b"NOTPACK1\x10\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"[..],
            ),
            ("truncated.h3zpack", &b"H3ZPACK1\x10\0\0\0"[..]),
            (
                "bad_off.h3zpack",
                &b"H3ZPACK1\x04\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"[..],
            ),
        ] {
            let fp = base.join(name);
            fs::write(&fp, bytes).unwrap();
            assert!(read_pack_index(&fp).is_err(), "{name} must fail");
        }

        let pack = base.join("refresh.h3zpack");
        for expected in [
            &b"{\"type\":\"end_game\"}\n"[..],
            &b"{\"type\":\"none\"}\n"[..],
        ] {
            let z = zstd::stream::encode_all(expected, 1).unwrap();
            write_h3zpack(&pack, &[("g1.mjai.json.zst", &z)]);
            let vp = format_pack_member_path(&pack, &read_pack_index(&pack).unwrap()[0]);
            assert_eq!(read_mjai_file(Path::new(&vp)).unwrap(), expected);
        }
        let _ = fs::remove_dir_all(&base);
    }
}
