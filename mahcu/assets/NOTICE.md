# MahJax cache assets

The three `.npz` files in this directory are copied verbatim from the pinned
MahJax engine that Hydra v3 trains against:

- Upstream: https://github.com/nissymori/mahjax
- Revision: `d4ca79a49676232f48d275d746d7b26dc50a534d`
- Source paths: `mahjax/_src/cache/hand_cache.npz`,
  `mahjax/_src/cache/shanten_cache.npz`, `mahjax/_src/cache/yaku_cache.npz`
- License: Apache License 2.0

`tools/prepare_tables.py` converts them into flat little-endian binaries
(`hand_cache.bin`, `shanten_cache.bin`, `yaku_cache.bin`) that both the host
engine and the CUDA kernels can read without an archive parser. The simulator
deliberately consumes the upstream tables instead of recomputing hand shapes,
so a rule port cannot drift from the pinned engine on a cache boundary. The
one-byte `suit_flags` table is derived from `hand_cache.bin` at load time by
`src/tables.cpp`.

Do not regenerate or edit these files unless the upstream pin changes; a
behavioural change in the pin requires re-recording the parity traces first.
