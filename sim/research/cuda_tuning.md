# CUDA tuning plan — RTX 5070 (GB205, sm_120)

Target: h3sim engine on this box. Driver 620.73.04 / CUDA 13.5. Evidence tags:
**[M]** measured here, **[D]** NVIDIA doc, **[C]** repo code fact, **[E]** estimate/speculation — verify before relying on it.
Measured quantities come from `cudaDeviceGetAttribute` (ids 38/39/81/82/97/106/108/109/111/120) and `cudaGetDeviceProperties`.

## Machine facts (all [M] unless tagged)

| item | value | consequence |
|---|---|---|
| SM count / cc | 48 / 12.0 | — |
| threads, warps, blocks per SM | 1536, 48, 24 | 1-warp blocks cap at 768 threads → use ≥4 warps/block |
| regs per SM / block / thread | 65536 / 65536 / 255 | 1536 threads ⇒ ≤40 regs; 1024 ⇒ ≤64 |
| smem per SM / block opt-in / reserved | 100 KB / 99 KB / 1 KB per block | 99 KB dynamic only via opt-in; 1 KB/block overhead |
| L1+smem unified | 128 KB, configs 0/8/16/32/64/100 KB [D](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#compute-capabilities-table-shared-memory-capacity-per-compute-capability) | big smem carveout steals L1 |
| L2 / persisting max / policy window | 48 MiB / 30 MiB / 128 MiB | yaku (22.35 MiB) fits the set-aside |
| DRAM | 14.001 GHz × 192 bit × 2/8 = **672 GB/s** | roofline denominator |
| clocks | 2.512 GHz max SM | cycle→ns = /2.512 |
| features | clusterLaunch=1, stream priorities=1, global/local L1 cache=1, 2 async engines | clusters legal but useless here |
| local memory per thread | 512 KB [D table 34] | 2.7 KB state is fine |

Blackwell tuning guide covers **cc 10.0 only** (not sm_120) — do not import its 228 KB smem / 2×FP32 advice [D](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).

## Prioritized checklist (P0 first; each item names its check)

- [ ] **P0-1 Kill the O(34²) replay in observation.** `observe()` calls `hand_can_ron` for all 34 waits of every held face — ≈476 calls/decision, each rebuilding suit codes and probing `hand_bits` (`sim/include/h3sim/observation.hpp:91-108`, `hand.hpp:256-276`). The same predicate is already computed incrementally by `hand_can_win_all` (`hand.hpp:140`): one call per held face (≤14) gives all 34 waits. Table probes drop ≈1428→≈520/decision and ALU ≈5× [E]. Parity test is the oracle; this is semantics-preserving [C].
- [ ] **P0-2 Pack the shanten table.** All 18,281,250 entries are in `{0,1,2,3}` (verified over `assets/shanten_cache.bin`). 9 values × 2 bit = 18 bit ⇒ **one u32 per row, 8,125,000 B (7.75 MiB)** instead of 73,125,000 B. `Tables` gains `shanten_packed`; `shanten_entry` becomes `(row >> (2*col)) & 3`. Working set: yaku 22.35 + shanten 7.75 + suit_flags 1.86 + hand 0.23 = **32.2 MiB < 48 MiB L2**. Keep the raw file for host debugging if desired; `prepare_tables.py` is the generator.
- [ ] **P0-3 Stop copying the whole state per step.** `State before = state;` is unconditional (`engine.hpp:62`) and only used on the illegal-action path (`:94`); it adds a second 2720 B local buffer + copy every decision. `WallSlot slot;` (432 B, zero-initialised `PreparedRound`) exists in every `step*` entry (`engine.hpp:114/125/134`) even though walls are only prepared on a round transition. Put rollback behind a compile-time flag/template used only by the reference build (device selects from the legal mask; assert on illegal) and make wall generation a cold, out-of-line path. Expected ptxas stack frame drops ≈3.4 KB.
- [ ] **P0-4 Build with the diagnostic flag set** (below), record `regs / stack frame / spill bytes / smem`, and keep the numbers in CI.
- [ ] **P0-5 Choose the mapping by B, not by taste.** At the requested B, thread-per-game cannot fill the machine (table below). Run the 2×4 matrix (thread-per-game, warp-per-game) × B∈{1024,4096,8192,16384} and keep the winner. Default for B≤16k: **warp-per-game, state in `__shared__`, lane 0 executes** (no rule-code change, 32 games/SM, no local state traffic).
- [ ] **P1-1 Persistent kernel, one launch per self-play run**, dynamic game queue (`atomicAdd` on a global counter), so variable hanchan lengths don't leave SMs idle and state stays on-chip/local across decisions.
- [ ] **P1-2 L2 persistence for the yaku table** (22.35 MiB window, 24 MiB set-aside). Profile with/without; expect the biggest memory win [E].
- [ ] **P1-3 Read tables through `__ldg`** (or `const __restrict__` pointers, which nvcc lowers to `ld.global.nc` [D](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#low-level-load-store-functions)).
- [ ] **P1-4 Profile with NCU sections/metrics below**, not with wall clock alone; confirm which roofline you are on before changing anything else.
- [ ] **P2-1 Shrink State to ≤1877 B** (pon `i32[4][34]`→`i8` saves 408 B, `hand_ids`→`i8` 56 B, legal mask→bitset 304 B; move `action_history` 600 B to a global per-game buffer) → 12 blocks × 4 warps = **48 games/SM** in smem instead of 32.
- [ ] **P2-2 Warp-parallel observation** (lane per wait/type, ~10× obs speedup [E]) so the rules step, not obs, is the remaining cost.

## 1. Registers / local memory for 2.7 KB per thread

Measured layout (`clang -fdump-record-layouts`): **`State` 2720 B** (`PlayerState` 1768, `RoundState` 820), `Observation` 2096, `PreparedRound` 430, `WallSlot` 432, `Tables` 32. (The 2.3 KB estimate is low; 2720 includes deck 136, action_history 600, pon 544, masks 348.)

Arithmetic: 2720 × 1536 = **4.18 MB/SM** vs 256 KB regfile and 100 KB smem ⇒ the state can only live in **local memory** (thread-per-game) or **shared memory** (≈37 games raw, 32–36 after block overhead; §2). Registers hold only scalars ptxas can prove.

Critical correction to the naive model: local memory is **interleaved across lanes** — "consecutive 32-bit words are accessed by consecutive thread IDs" [D](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#local-memory). So a warp-uniform field access (`s.players.hand[p][t]`, same offsets in all lanes) is **coalesced 128 B = 4 sectors**, not 32. Divergence (`current_player`, per-lane `round_step`, per-game branch) scatters it. Measure, don't assume 32× amplification.

What to inspect, in order:

```bash
nvcc -std=c++20 -O3 -DNDEBUG -lineinfo -gencode arch=compute_120,code=sm_120 \
  -Xptxas=-v -Xptxas=-warn-lmem-usage -Xptxas=-warn-spills \
  --resource-usage -c sim/cuda/kernel.cu -o /tmp/h3sim_kernel.o
cuobjdump --dump-resource-usage /tmp/h3sim_kernel.o
cuobjdump --dump-sass /tmp/h3sim_kernel.o > /tmp/h3sim_kernel.sass
grep -cE '\b(LDL|STL)\b' /tmp/h3sim_kernel.sass   # local traffic
grep -cE '\b(LDS|STS)\b' /tmp/h3sim_kernel.sass   # shared traffic (warp-per-game)
```

Interpretation:
- `bytes stack frame` should be ≈ 2720 (state) + ≤700 (arrays). If it is 5–7 KB, P0-3 is missing (`before` 2720 + slot 432 + `legal4p` 348 + `counts[34]`/`can_win[34]`/`tenpai[34]`).
- `spill stores/loads` > few hundred B means launch bounds are too tight; a big stack frame is *by design* here — don't chase it with `maxrregcount`.
- Runtime cross-check: `cudaFuncGetAttributes` (`numRegs`, `localSizeBytes`, `sharedSizeBytes`) and `cudaOccupancyMaxActiveBlocksPerMultiprocessor` [D](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html). Expected returns: 12 blocks for 128-thread thread-per-game (regs ≤40), 8 for 4-warp warp-per-game (smem), 12 for block-per-game.
- NCU: `l1tex__average_t_sectors_per_request_pipe_lsu_mem_local_op_ld` (base metric verified on gb205) — **4 is ideal** for 4 B/lane uniform, 8+ means divergence, 32 means fully scattered. Plus `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`, `..._st.sum`, `l1tex__t_sector_hit_rate.pct`, `smsp__inst_executed_op_local_ld.sum`.

Occupancy expectations (no smem, launch bound honoured): 128 thr/block, 12 blocks/SM = 1536 thr = 100%. Local memory does **not** limit occupancy. But *achieved* occupancy = B / 73728: 1.4 % at B=1024, 22 % at 16384. That is the real limit, not registers.

Switch to shared-memory staging when: NCU shows local loads/stores >2× the state size per decision, or sectors/request >8, or the thread-per-game grid can't fill the box (B < ~32k) and long-scoreboard stalls dominate. Warp-per-game smem budget: 4×2720 + 1024 reserved = 11,904 B/block ⇒ **8 blocks/SM = 32 warps (67 %)**; shrink State to ≤1877 B for 12 blocks/48 warps. Block-per-game (128 threads, one game, 2.7 KB smem) ⇒ 12 games/SM, 100 % thread occupancy, and lets you parallelise observation phases.

## 2. Launch configuration, persistent vs per-step

Warps/SM shown for thread-per-game is `B/32/48`; warp-per-game capacity is 32 games/SM (1536 games GPU-wide); block-per-game capacity is 12 games/SM (576).

| B | t/g warps per SM | t/g blocks (128 thr) | w/g waves | b/g waves |
|---|---|---|---|---|
| 1024 | 0.7 (1.4 %) | 8 | 0.67 (21 warps/SM) | 1.8 |
| 4096 | 2.7 (5.6 %) | 32 | 2.7 | 7.1 |
| 8192 | 5.3 (11 %) | 64 | 5.3 | 14.2 |
| 16384 | 10.7 (22 %) | 128 | 10.7 | 28.4 |

Grids: thread-per-game = `B/128` blocks (8/32/64/128); warp-per-game = `B/4` blocks (256/1024/2048/4096, cap a persistent grid at 384 = 8 blocks/SM); block-per-game = `B` blocks. A persistent grid-stride or dynamic queue reuses those blocks across the whole batch, so only the first launch matters.

Recommendation:
- **Default for the training shape (B=1024–8192): warp-per-game**, 128-thread blocks (4 games/block), `__shared__ State s[4]`, `if (lane == 0) step(...)`, persistent grid-stride/dynamic queue, `__launch_bounds__(128, 8)`. It needs no rule-code changes, keeps every game's state on-chip, and gives 21 warps/SM at B=1024 where thread-per-game has 0.7. The 31 idle lanes are not wasted issue slots: each warp is one scalar thread, and the SM still has 32 independent warps feeding 4 schedulers (only SIMT width is unused; per-game table bytes are the same 32 B/probe as a 32-lane gather).
- **Thread-per-game** for B ≥ 73,728 (fills 48 warps/SM; 65,536 gives ~43), or when you need the last 32× of SIMD efficiency and NCU proves you are issue-bound. At B≤16k it is a latency/occupancy experiment, not a default.
- **Block-per-game** (128 threads/game, 12 games/SM) only after the observation phase is warp-parallel. It trades 2.7× fewer concurrent games for up to 4× lower per-decision latency [E]; switch only when NCU shows the serial rules phases dominate *and* at least four phases can be spread over the block.
- **Persistent kernel** wins on all counts: one launch, no per-step state round-trip, no lockstep waste from early terminations, no graph complexity. Per-step launching is a debug/parity mode. If a host policy forces per-step: launch cost ≈2–5 µs per step [E] is amortised over B decisions (≈15 % of a 20 µs step at B=1024, <2 % at B=16384); capture the step+obs pair in a CUDA graph and update pointers with `cudaGraphExecKernelNodeSetParams` [D](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html). Conditional WHILE nodes can loop on device, but a persistent kernel is simpler.
- **PDL** (cc ≥9.0, so sm_120 qualifies) can overlap the obs prologue with the step epilogue across two kernel nodes (`cudaGraphDependencyTypeProgrammatic`) [D](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html); only worth it for per-step graphs.
- **Streams**: one non-blocking stream, default priority. Priorities only matter when sharing the GPU with the learner; a full persistent grid starves it. Prefer leaving headroom or a green context (12.x min partition 8 SMs, [D](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)) over priority games; L2 set-aside cannot be changed under MPS [D](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html).

## 3. Memory: tables, L2 policy, observation split

Table facts [C]: hand bits 244,144 B; `suit_flags` 1,953,125 B (derived at load, `tables.cpp:37-57`); yaku 23,437,500 B (3 packed u32 per suit code); shanten 73,125,000 B (9 u32 per row). Per decision, yaku lookahead does 8 judgements × 3 suit rows = 24 × 12 B [C](`evaluate.hpp:54`, `yaku.hpp:383-389`); shanten costs 35 × 4 rows × 36 B = 5.0 KB uncompressed [C](`shanten.hpp:111-133`), 560 B packed. The current observation's wait matrix dwarfs both (≈45 KB of sectors [E] from 476 `hand_can_ron` calls).

- **Do not tile yaku/shanten into shared memory.** Access is a random gather by hand-shape code (1.95 M rows); a 100 KB slice gives ≤5 % hit [E] and replicates per block. L2 is the only useful cache. cp.async/TMA don't help random gathers; the only sequential data (deck/wall, 136 B) is trivial.
- **L2 persistence for yaku** (fits the 30 MiB set-aside; window ≤128 MiB):

```cpp
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 24u << 20);
cudaStreamAttrValue a{};
a.accessPolicyWindow.base_ptr  = yaku_dev;
a.accessPolicyWindow.num_bytes = 23'437'500;
a.accessPolicyWindow.hitRatio  = 1.0f;                    // fits; no need to under-subscribe
a.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
a.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &a);
// reset when done: cudaCtxResetPersistingL2Cache()
```
  For per-step graphs use the same struct as a **kernel-node** attribute (`cudaGraphKernelNodeSetAttribute`, `cudaKernelNodeAttributeAccessPolicyWindow`) so the step kernel can mark the state buffer `cudaAccessPropertyStreaming` while the obs kernel keeps yaku persisting [D](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html). Set-aside is disabled on MIG and fixed at MPS startup.
- **`__ldg` / `const __restrict__` on the table pointers**: read-only path, avoids L1 pollution by stores, and `-Xptxas=-dlcm=cg` (bypass L1) would hurt — leave the default `ca`.
- **Separate observation kernel?** Yes if you keep per-step launches (different launch shape, and you can skip obs for engine-only benchmarks). **No separate shanten kernel**: after P0-2 shanten is 140 B/decision — not worth a launch. The win is the wait-matrix rewrite (P0-1), not moving shanten.
- **Per-step state layout**: never use global `State states[B]` (lane stride 2720 B = 85 sectors ⇒ 32 sectors per 4 B, 8× bytes). If per-step is required, store SoA (`field[B]`) or do a coalesced 16 B-vector transpose to/from a local `State` (2× amplification). Persistent kernel avoids the question.
- **Don't send `Observation` (2096 B/game) to the host per step.** At 16k games that is 34 MB/step; at 25 GB/s that is ~1.4 ms [E]. Feed it to the device policy in place; host copies only for parity/debug.

## 4. Correctness / robustness

- `__launch_bounds__(128, 12)` caps registers at 40 (65536/1536, allocation granularity), `(128, 8)` at 64. Start with 8 (fewer spills), move to 12 only if ptxas stays ≤40. `__launch_bounds__` and `__maxnreg__` cannot be combined; a callee exceeding the bound is a link error [D](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#launch-bounds).
- **Fast math: leave it off.** `--use_fast_math` = `--ftz=true --prec-div=false --prec-sqrt=false --fmad=true` [D](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html#use-fast-math-use-fast-math). This is integer code; the only floats are `rewards` (exact small integers), so fast math buys nothing and can only break bit-identical host/device results. Do not add `-Ofast`.
- **int8**: all wrapping is through explicit `static_cast<i8>` (`state.hpp` kyotaku/n_kan/dora); C++20 signed conversion is modulo 2^N, and arithmetic promotes to `int`, so no UB. Add `static_assert(sizeof(i8)==1 && std::is_signed_v<i8>)`; keep storage types in the struct, compute in `int`; add host-only bounds asserts. No ptxas flag changes signed-char semantics.
- **Identical rule code**: the headers are already dual-compiled via `H3SIM_HD` (`common.hpp:11-16`). Keep it that way: same `-std=c++20 -DNDEBUG`, no `#ifdef` inside rules, no `long`/`size_t`/bitfields/packing in `State`, `static_assert(sizeof(State)==2720)` + `offsetof` checks compiled in **both** the host and CUDA TUs, and pass `Tables` by value (32 B, device pointers) so the layout cannot drift. Add a device-vs-host `memcmp` test over identical injected walls/actions — cheaper and stronger than more MahJax parity.

## 5. Measurement

Timing harness (cudaEvent, whole batch, not per launch): warm up 5–10 iterations, record around N=50–100 iterations, `cudaEventSynchronize`, `cudaEventElapsedTime`, median of 5 runs; count **actual decisions** (games terminate at different steps), not `B × steps` [D](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html). Report ns/decision and decisions/s, separate rules-only and rules+obs.

Per-phase counters: `clock64()` at phase boundaries (reset, draw/apply, yaku lookahead, mask, observe), accumulate in registers, one `atomicAdd` per thread at game end into `phase_cycles[8]`; normalise by the observed SM clock (max 2.512 GHz, record it with nvidia-smi). `clock64` is per-SM — never use it across SMs; use `%globaltimer` (ns) for that. Keep ≤8 phases and guard with `H3SIM_PROFILE`.

Nsight Compute (first pass — sections, in this order):

```bash
ncu --target-processes all --kernel-name regex:'(step|observe)' \
    --launch-skip 10 --launch-count 1 --clock-control none \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section SchedulerStats --section WarpStateStats \
    --section LaunchStats --section Occupancy \
    -o /tmp/h3sim_profile ./build/h3sim_bench --games 4096 --decisions 32
```

Then targeted counters (verify names locally with `ncu --query-metrics --chip gb205`, which works without perf-counter permission):

```bash
ncu --metrics \
l1tex__average_t_sectors_per_request_pipe_lsu_mem_local_op_ld,\
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,\
l1tex__t_sector_hit_rate.pct,\
smsp__inst_executed_op_local_ld.sum,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,\
lts__t_sector_hit_rate.pct,lts__t_sector_op_read_hit_rate.pct,\
dram__bytes.sum,dram__bytes_op_read.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,launch__occupancy_limit_registers,\
launch__occupancy_limit_shared_mem,launch__occupancy_limit_blocks,\
launch__waves_per_multiprocessor \
    ./build/h3sim_bench --games 4096 --decisions 32
```

**Permission**: plain `ncu` on this box fails with `ERR_NVGPUCTRPERM` (observed). Run `sudo ncu ...`, or set `NVreg_RestrictProfilingToAdminUsers=0` for the nvidia module and reboot; see [ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM). Also record clocks during runs: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv`. NCU replays kernels; profile B=4096/few steps, not the persistent full run.

CPU baseline / comparison: measure MahJax with the vendored tree first on `sys.path`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, pinned cores (`taskset -c 0-7`), `jax.block_until_ready` around 2,000 steps at 1,024 lanes, 5 runs, median. Historical same-machine numbers: **90,163 decisions/s sustained collection**, engine+packet **3.15 ms per 1,024-decision turn ≈ 325k decisions/s engine ceiling** (`sim/research/ParityBenchHarness.md:286-313`). Our acceptance metric: engine-only µs/decision at B=1024 (training shape) and B=16384 (throughput), plus rules-only vs rules+obs. To beat MahJax's recorded engine ceiling, stay **<3.08 µs/decision** at 1,024 lanes (325k decisions/s); to beat its recorded collection loop, stay **<11.09 µs/decision**. Use `nsys profile -t cuda,nvtx` + `nsys stats --report cuda_gpu_kern_sum` to expose launch gaps and kernel tail.

Expected bottleneck signatures:
- thread-per-game, B≤16k → `sm__warps_active` 1–22 %, long-scoreboard high, SM/L2 throughput low: **latency/occupancy signature** — check `lts__t_sector_throughput`/SpeedOfLight before concluding bandwidth is fine (32-sector gathers can keep L2 busy even at low warp count [E]).
- thread-per-game, large B → local sectors/request >4, `l1tex__t_sector_hit_rate` low, `dram__bytes` high: **local-state + divergence**.
- warp-per-game → smem-limited 32 warps; if SASS shows `LDG/STG` instead of `LDS/STS` for `state`, the smem reference was not devirtualised.
- any → `lts__t_sector_op_read_hit_rate` <80 % on yaku, or DRAM read high: **table thrash**, apply P0-2/P1-2.

## 6. SM120 gotchas that matter

- **24 blocks/SM** (not 32): one-warp blocks cap at 768 threads. Always ≥4 warps/block.
- **100 KB smem, 99 KB opt-in, 1 KB reserved/block**, carveout quantised (12.0: 50 % → 64 KB, not 50 KB) [D](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html#advanced-kernel-l1-shared-config). Each 2.7 KB game in smem costs 2.7 KB of L1; with 32 games/SM only 28 KB L1 remains. Set the carveout explicitly and measure L1-sensitive phases.
- **64K regs/SM, 64K/block, 255/thread**: a 1024-thread block is limited to 64 regs; prefer 128-thread blocks.
- **L2 48 MiB, 30 MiB persisting max** (measured): persisting yaku (22.35 MiB) is legal and leaves 24 MiB for compressed shanten + small tables; don't try to persist both uncompressed.
- **Clusters**: `cudaDevAttrClusterLaunch=1`; supported but pointless (no inter-game communication) and it constrains scheduling. Skip. `cp.async` is supported (`memcpy_async` on cc ≥8.x) and could stage a game's 2.7 KB state into smem at assignment, but that is a one-off 2.7 KB copy per hanchan — irrelevant next to the gathers.
- **`__ldg` / `ld.global.nc`**: global L1 caching is enabled on this device; use the read-only path for tables, default `-dlcm=ca`.
- **Consumer Blackwell ≠ cc 10.0**: no 228 KB smem, no TMEM/tcgen05; ignore the datacenter tuning guide and `sm_100` occupancy tables.
- **GeForce clocks** boost/thermally throttle; NCU default may lock clocks. Compare at fixed recorded clocks or run `--clock-control none` consistently.

## References

- Compute capabilities (12.x limits): https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
- Local memory / coalescing: https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html#local-memory
- L2 cache control: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
- CUDA graphs / conditional nodes: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html
- Programmatic dependent launch: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html
- `__launch_bounds__`, `__ldg`: https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html
- L1/shared carveout: https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html
- nvcc `--use_fast_math`, `--resource-usage`: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
- Occupancy / events API: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__OCCUPANCY.html , https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
