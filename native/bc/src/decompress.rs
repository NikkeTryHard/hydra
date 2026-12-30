//! Auto-detecting decompression for MJAI logs (zstd, gzip, nested zstd+gzip, or raw UTF-8).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use flate2::read::GzDecoder;

use crate::index::h3zpack::{parse_pack_member_path, read_pack_member};

const ZSTD_MAGIC: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
const GZIP_MAGIC: [u8; 2] = [0x1F, 0x8B];

pub(crate) fn decompress_mjai_bytes(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut cur: Vec<u8> = Vec::new();
    let mut slice: &[u8] = raw;
    let mut decompressed = false;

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
            decompressed = true;
        } else if slice.len() >= 2 && slice[..2] == GZIP_MAGIC {
            let mut decoder = GzDecoder::new(slice);
            let mut out = Vec::with_capacity(slice.len().saturating_mul(5).max(32_768));
            decoder
                .read_to_end(&mut out)
                .map_err(|e| format!("gzip decode failed: {e}"))?;
            cur = out;
            slice = &cur;
            decompressed = true;
        } else {
            break;
        }
    }

    if decompressed {
        Ok(cur)
    } else {
        Ok(raw.to_vec())
    }
}

pub(crate) fn read_mjai_file(path: &Path) -> Result<Vec<u8>, String> {
    if let Some(path_str) = path.to_str()
        && let Some(member) = parse_pack_member_path(path_str)
    {
        let raw = read_pack_member(&member)?;
        return decompress_mjai_bytes(&raw);
    }
    let mut file = File::open(path).map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let meta_len = file.metadata().map(|m| m.len() as usize).unwrap_or(8192);
    let mut raw = Vec::with_capacity(meta_len);
    file.read_to_end(&mut raw)
        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
    decompress_mjai_bytes(&raw)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::Compression;
    use flate2::write::GzEncoder;

    use super::*;

    fn gzip_encode(data: &[u8]) -> Vec<u8> {
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(data).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn decompress_zero_byte_compressed_payloads_returns_empty_not_magic() {
        // Valid 0-byte zstd frame must return empty Vec, never raw zstd magic bytes.
        let zst_empty = zstd::stream::encode_all(&[][..], 0).unwrap();
        assert!(zst_empty.len() >= 4 && zst_empty[..4] == ZSTD_MAGIC);
        assert_eq!(decompress_mjai_bytes(&zst_empty).unwrap(), Vec::<u8>::new());

        // Valid 0-byte gzip frame must return empty Vec, never raw gzip magic bytes.
        let gz_empty = gzip_encode(&[]);
        assert!(gz_empty.len() >= 2 && gz_empty[..2] == GZIP_MAGIC);
        assert_eq!(decompress_mjai_bytes(&gz_empty).unwrap(), Vec::<u8>::new());

        // Nested zstd(gzip(empty)) must also return empty Vec.
        let nested_empty = zstd::stream::encode_all(gz_empty.as_slice(), 0).unwrap();
        assert_eq!(
            decompress_mjai_bytes(&nested_empty).unwrap(),
            Vec::<u8>::new()
        );

        // Non-empty nested zstd(gzip(payload)) and raw passthrough remain intact.
        let payload = br#"{"type":"end_game"}"#;
        let nested = zstd::stream::encode_all(gzip_encode(payload).as_slice(), 0).unwrap();
        assert_eq!(decompress_mjai_bytes(&nested).unwrap(), payload);
        assert_eq!(decompress_mjai_bytes(payload).unwrap(), payload);
        assert_eq!(decompress_mjai_bytes(&[]).unwrap(), Vec::<u8>::new());
    }
}
