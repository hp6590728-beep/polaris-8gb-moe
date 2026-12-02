# Why deeper memory tiering does not help here

A fair question after seeing 24.87 tok/s: the machine has 64 GB of RAM sitting mostly idle, the model is 11–19 GB. Why not keep *all* experts in RAM and page them in more aggressively? Why not a three-tier split — hot experts in VRAM, warm in RAM, cold on disk?

The answer is that this is already what the software does, and every attempt to push it further failed for measurable reasons. This page records them.

## What is already implemented

`-cmoe` (`--cpu-moe`) puts every expert tensor in system RAM and keeps a fixed-size VRAM pool (`--moe-cache-mib`) holding the experts most likely to be needed. `-ncmoe N` is the partial form: it offloads only the experts of the first N layers.

The cache in `src/llama-moe-cache.cpp` is not a plain LRU. It is a class-LRU with CRF decay:

- each expert slot carries a recency-frequency score that halves every `crf_half_life` accesses
- scores are bucketed into `n_class` logarithmically spaced classes
- eviction takes the stalest slot from the lowest class

That is a frequency-aware replacement policy, comparable to what production serving systems use. It is not the naive "evict least recently used" that most write-ups assume.

So the architecture is:

```
disk ──mmap──► page cache ──PCIe──► VRAM expert pool ──► compute
              (all experts)         (3.84 GB; ~2,200 slots at Q4, ~4,500 at MIX2)
```

Three tiers, frequency-aware promotion, hardware-accelerated transfer. Adding a fourth tier or a smarter policy has nowhere to go.

## Why the obvious extensions fail

All measured on this machine, same prompt, same engine.

### Bigger cache

| Cache | Result |
|---|---|
| 3840 MB | 24.87 tok/s (MIX2) |
| 4352 MB | 24.66 tok/s |
| 4608 MB | `unable to allocate Vulkan0 buffer` at load |
| 5120 MB | same |

The pool is preallocated at load. Past ~3900 MB there is no VRAM left after attention (1.7 GB), output head (0.33 GB), KV cache (0.4 GB), scratch (1.0 GB) and the MTP draft model (0.76 GB). Overshooting is not a runtime slowdown — the server refuses to start.

### Sharing cache with system RAM

`--moe-cache-cpu-share` is designed for exactly this: keep part of the expert pool in host memory. On Vulkan it drops the connection hard at 0.6, a hard disconnect rather than a graceful fallback — consistent with the feature being written for the CUDA/ROCm backends. Treat it as unavailable on Vulkan.

### KV cache in RAM

`--no-kv-offload` frees about 0.4 GB of VRAM, which could go to experts.

Result: **9.34 tok/s** (from 21.94). Every token reads all 40 layers of KV over PCIe. The traffic saved on experts is dwarfed by the traffic added on KV.

### All experts on CPU

`-ncmoe 99` on the stock Q4_K_M build plus a 4608 MB cache: **15.70 tok/s**, acceptance falling to 0.551. (On a 40-layer model 99 exceeds the layer count, so this is the fully-offloaded case; the comparison is against the 19 GB build, not MIX2.) When every expert is remote, the cache becomes a pure staging buffer with no locality to exploit — and CPU-side matmul for the un-cached path is far slower than GPU.

### Freeing VRAM by pushing layers to CPU

`-ncmoe 8` moves 8 of 40 layers' experts to CPU, theoretically freeing ~1.7 GB for the cache. Both 4608 and 5120 MB still failed to allocate, meaning the freed memory did not materialize as usable headroom in the loader's accounting. Even if it had, the arithmetic does not work out: +1.7 GB of cache buys roughly +10 percentage points of hit rate, while 8 layers of CPU-side expert compute add several milliseconds per token.

## The arithmetic

For MIX2 (experts at 2.625 bit):

| Quantity | Value |
|---|---|
| Expert weights, total | 8.7 GB |
| Expert size | 0.85 MB |
| VRAM pool | 3.84 GB |
| Pool slots, MIX2 | ~4,500 of 10,240 possible |
| Capacity hit ceiling | ~44% |
| Experts touched per token | 320 (40 layers × top-8) |
| Bytes pulled per token | ~152 MB |
| PCIe 3.0 x16 transfer time | ~9.7 ms |

At 40.2 ms/token total, the transfer is roughly a quarter of the budget. Even a perfect cache — zero misses — would only save that 9.7 ms, landing around 32 ms/token ≈ 31 tok/s. And a perfect cache requires 8.7 GB of VRAM, which is the whole card.

This is the wall. It is not a software limitation; it is 8 GB of VRAM against 8.7 GB of expert weights.

## When tiering does win

The same technique scales with cache capacity, and the arithmetic above predicts the size of the gain: a 16 GB card has roughly 2.5x our pool, which moves the hit rate from 44% toward 75% — worth about 5 ms per token, a 12–15% improvement rather than a doubling.

No third-party figure is quoted here. Public reports mix prompts, engines, model variants, and quantization levels, and none of them isolates cache size cleanly enough to compare against the measurements in this repository. The mechanism transfers; the numbers do not.

One qualitative point does hold across every report: a card that fits the entire model still beats any cache configuration, even an optimized one. Tiering is a recovery strategy for insufficient VRAM, not a substitute for having enough.

## What this means for other Polaris owners

If you have 4 GB instead of 8 GB, the pool shrinks to ~1.5 GB and hit rate collapses; expect well under 15 tok/s even with MIX2. If you have a 16 GB card of any generation, skip the aggressive expert quantization entirely — Q4_K with a large cache will beat MIX2 with a small one.

The method is worth copying. The specific numbers are not.

## Summary

| Idea | Status |
|---|---|
| Expert-level offload with frequency-aware cache | implemented, this is the design |
| Larger cache | hardware-limited at ~3900 MB |
| Cache spillover to host RAM (`--moe-cache-cpu-share`) | crashes on Vulkan |
| KV in host RAM to free VRAM | 2.3× slower |
| All experts on CPU | 1.4× slower |
| CPU-offload some layers to enlarge cache | no usable VRAM gain, added latency |
| Smarter eviction policy (recompiled) | within noise |
