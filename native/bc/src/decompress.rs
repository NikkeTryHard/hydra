//! Auto-detecting decompression for MJAI logs (zstd, gzip, nested zstd+gzip, or raw UTF-8).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];

pub(crate) fn decompress_mjai_bytes(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut cur: Vec<u8> = Vec::new();
    let mut slice: &[u8] = raw;

    // Some re-archived files (e.g. majsoul-throne-2025) wrap gzip inside zstd.
    for _ in 0..2 {
        if slice.len() >= 4 && slice[..4] == ZSTD_MAGIC {
            let mut decoder = zstd::stream::read::Decoder::new(slice)
                .map_err(|e| format!("zstd init failed: {e}"))?;
            let mut out = Vec::with_capacity(slice.len().saturating_mul(6).max(32_768));
            decoder
                .read_to_end(&mut out)
                .map_err(|e| format!("zstd decode failed: {e}"))?;
            cur = out;
            slice = &cur;
        } else if slice.len() >= 2 && slice[..2] == GZIP_MAGIC {
            let mut decoder = GzDecoder::new(slice);
            let mut out = Vec::with_capacity(slice.len().saturating_mul(5).max(32_768));
            decoder
                .read_to_end(&mut out)
                .map_err(|e| format!("gzip decode failed: {e}"))?;
            cur = out;
            slice = &cur;
        } else {
            break;
        }
    }

    if cur.is_empty() {
        Ok(raw.to_vec())
    } else {
        Ok(cur)
    }
}

pub(crate) fn read_mjai_file(path: &Path) -> Result<Vec<u8>, String> {
    let mut file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let meta_len = file.metadata().map(|m| m.len() as usize).unwrap_or(8192);
    let mut raw = Vec::with_capacity(meta_len);
    file.read_to_end(&mut raw)
        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
    decompress_mjai_bytes(&raw)
}
