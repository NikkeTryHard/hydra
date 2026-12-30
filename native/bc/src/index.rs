//! Fast multi-core MJAI corpus indexing, cross-directory deduplication, and seeded game split.

mod filter;
pub(crate) mod h3zpack;
mod manifest;
mod scan;
#[cfg(test)]
mod tests;

pub(crate) use filter::compute_filter_sig;
pub(crate) use manifest::{CorpusManifest, load_manifest_checked, save_manifest};
pub(crate) use scan::{build_manifest_filtered, shuffle_strings};
