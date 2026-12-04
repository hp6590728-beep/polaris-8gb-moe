# Qwen4-35B-A3B on 8 GB Polaris: baseline, vision, and the engine patch

This is the Qwen4 companion to `docs/RESULTS.md` (which covers Qwen3.6). All numbers
below were measured on the same machine, with the same prompt and the same server
build, and are reported as the server's own `timings` values.

Hardware: RX 590 GME 8 GB (Polaris 20, GCN4, gfx803). No shaderFloat16, no integer dot
product, PCIe 3.0 x16. Host: 64 GB DDR4, 3 threads used for the model.

## TL;DR

| what | before | after |
|---|---|---|
| text decode, 4k ctx | 10.38 tok/s | **15.5-16.0 tok/s** (cache 4992, ub 128, t3; 15.49-15.60 in the first sweep, 15.75-16.03 after the `-lm none` re-measure) |
| text decode, 32k ctx | 11.27 tok/s (cache 4864, ub 512, t8) | **15.4-15.5 tok/s** (15.40 at cache 4768, ub 128; 15.54 at cache 4096, ub 1024) |
| prefill, 900-token prompt | 72.66 tok/s | **159.2 tok/s** (32k ctx, ub 1024, cache 4096); 158.7 at 4k |
| vision decode (image in context) | 11.72 tok/s | **14.64 tok/s** (vision tower on CPU) |
| vision prefill (image tower on GPU) | 39-41 tok/s | **47.1 tok/s** |
| perplexity, 8x512 tokens | 4.4897 ± 0.2090 | **4.4897 ± 0.2090** (identical) |

The draft head works too. At 32k there is only room for one of the two: 4096 MiB of
expert cache without a draft (15.54 tok/s) or 3072 MiB with the MTP head (21.13 tok/s,
acceptance 0.956). The head needs 991,898,624 B of VRAM and does not fit next to a
4096 MiB cache. Details and the like-for-like comparison with Qwen3.6:
`docs/Q36-VS-Q4.md`.

The gain comes from one engine change: the Vulkan lightning indexer used to require
`shaderFloat16` and therefore ran on the CPU for Qwen4's 10 QSA layers. A second
shader variant that accumulates in fp32 moves those 10 ops back onto the GPU
(`patches/0002-vulkan-fp32-lightning-indexer.patch`).

## Model files

| file | size | note |
|---|---|---|
| `Qwen4-35B-A3B-Q4_K_M.gguf` | 33.53 GB | arch `qwen4exp`, 40 layers, 882 tensors |
| `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` | 1.20 GB | MTP head, only useful as a draft model |
| `mmproj-Qwen4-35B-A3B-BF16.gguf` | 902,822,368 B | vision tower, `clip` + `qwen3vl_merger` |

Placement at the operating point: 2028 MiB of dense weights + 4864 MiB of expert
cache on the GPU, 18.6 GB of experts in `Vulkan_Host` (host RAM), 14.1 GB of PLE
(`per_layer_token_embd`, Q5_0) pinned on the CPU, KV only 22.5 MiB at 4k (q4_0).

## Text decode matrix

200 generated tokens, fixed Chinese prompt, `temp 0`, `seed 42`, `-fa on`, KV q4_0,
`-cmoe`, PLE pinned to CPU. Only the rows with the same cache/ub/threads are
comparable.

| cache MiB | threads | ub | decode tok/s | ms/tok |
|---|---|---|---|---|
| 2048 | 8 | 512 | 10.38 | 96.4 |
| 3072 | 8 | 512 | 11.11 | 90.0 |
| 4096 | 8 | 512 | 11.54 | 86.6 |
| 4608 | 8 | 512 | 11.51 | 86.9 |
| 4864 | 8 | 512 | 11.70 | 85.4 |
| 4864 | 8 | 512 (repeat) | 12.08 | 82.8 |
| 4864 | 6 | 512 | 12.37 | 80.9 |
| 4864 | 4 | 512 | 13.38 | 74.7 |
| 4864 | 3 | 512 | 13.50 | 74.0 |
| 4864 | 3 | 256 | 13.63 | 73.4 |
| 4864 | 2 | 512 | 13.29 | 75.2 |
| 4864 | 3 | 256, KV q8_0 | 13.31 | 75.2 |
| 4864 | 3 | 256, `--moe-cache-cpu-share 0.1` | 12.48 | 80.1 |
| no cache, `--n-cpu-moe 40` | 3 | 256 | 8.14 | 122.9 |

After the indexer patch:

| cache MiB | ctx | threads | ub | decode tok/s |
|---|---|---|---|---|
| 4864 | 4096 | 3 | 256 | 15.38 |
| 4992 | 4096 | 4 | 128 | 15.43 |
| **4992** | **4096** | **3** | **128** | **15.49-15.60** |
| 4992 | 4096 | 2 | 128 | 15.46 |
| 4992 | 4096 | 3 | 192 | 15.38 |
| 4928 | 8192 | 3 | 128 | 15.43 |
| 4864 | 16384 | 3 | 128 | 15.27 |
| 4768 | 32768 | 3 | 128 | 15.40 |
| 4704 | 32768 | 3 | 128 | 15.54 |
| 4608 | 32768 | 3 | 128 | 15.27 |

The bold row is a single run from the first sweep. A clean re-measure with `-lm none` lands at 15.75-16.03 for cache 4992 / ub 128 (TL;DR); treat the whole table as ~2% low.

The draft head is a different table: 3584 / ub 512 / t3 + MTP n=2 gives 21.71 tok/s
at acceptance 0.956. It does not sit in the table above because the head is
991,898,624 B of VRAM taken away from the cache, so no row is held equal.

Things that do not work (measured, do not retry):

- Threads stop mattering once the indexer is on the GPU: 2/3/4 threads all land
  within 1% of each other (15.46 / 15.49-15.60 / 15.43). Before the patch, 8
  threads cost 12% because the CPU-side indexer competed with the copy thread.
- cache 5056 at 4k, 4992 at 8k, 4992 at 16k, 4864 at 32k: the server still starts,
  but decode collapses to ~10.2-10.9 tok/s. The expert cache overflows and every
  layer starts thrashing. This is a cliff, not a slope: pick a cache size one step
  below it.
- MTP: the head pays when there is VRAM for it. At 32k it does not fit next to a
  4096 MiB cache (Vulkan OOM on a 991,898,624 B allocation); with the cache reduced
  to 3072 MiB the same 32k run goes from 14.67 to 21.13 tok/s at acceptance 0.956.
  At 8k, cache 3584 / ub 512 / t3 gives 21.71 tok/s. An earlier 13.49 tok/s entry
  at acceptance 48.8% was measured under different conditions and is withdrawn.
- KV q8_0 is slightly slower than q4_0; attention is not the bottleneck.
- `--moe-cache-cpu-share` in any tested value is slower than keeping the cache on
  the GPU.

## VRAM envelope

The cache ceiling is set by everything else that lives on the card (dense weights,
KV, compute buffers, and - for vision - the 903 MB projector):

| context | max cache without the cliff | decode tok/s |
|---|---|---|
| 4096 | 4992 | 15.60 |
| 8192 | 4928 | 15.43 |
| 16384 | 4864 | 15.27 |
| 32768 | 4768 | 15.40 |

Roughly 64 MiB of cache is lost per doubling of context (KV q4_0), which matches
the measured 32 MiB-per-8k KV growth plus a little compute-buffer growth.

## The engine patch

`GGML_OP_LIGHTNING_INDEXER` is called once per QSA layer (layers 0-9 of 40). In
`ggml-vulkan.cpp` the op is rejected unless `device->fp16` is true, because
`lightning_indexer.comp` stages its K/Q tiles as `f16vec4` and dots them in f16.
Polaris reports `shaderFloat16 = false`, so all 10 indexers were executed on the
CPU, adding 10 graph splits per token, each with a queue drain and a round trip of
q and the score vector.

The patch adds `lightning_indexer_fp32.comp`: identical math and memory layout,
but the shared tiles and the dot product are fp32, and the f16 mask is read as
`uint16_t` and converted with `unpackHalf2x16` (16-bit storage is supported on
GCN4 even though 16-bit arithmetic is not). Devices with `shaderFloat16` keep
using the original pipeline.

Effect, cache 4864 / ub 256 / t3:

- tg graph splits: 62 -> 42
- decode: 13.63 -> 15.38 tok/s
- 900-token prefill at ub 512: 72.66 -> 130.9 tok/s

Accuracy: `llama-perplexity` over the same 8x512-token corpus (`benchmarks/corpus/ppl_qwen4.txt`,
README + RESULTS + CHANGELOG) gives **4.4897 +/- 0.20896** both with the patch and with
a build of the same source where the op still falls back to the CPU. The patched shader
computes the same fp32 values in a different summation order; the estimate is unchanged to the four decimals the tool prints. Both runs are committed:
`benchmarks/perplexity/qwen4-q4km-patched.log` and `qwen4-q4km-base.log`.
At the recommended 32k / cache 4096 / ub 1024 setting the same corpus gives
4.4853 +/- 0.20806 - a 0.1% difference that comes from the larger prefill batch,
not from the patch.

## Vision

The projector is 903 MB, so it either takes VRAM away from the expert cache or
runs on the CPU. Both work; which one is better depends on how long the answer is.

| configuration | image prefill | decode | note |
|---|---|---|---|
| tower on GPU, cache 1024 | 314 tok / 6.67 s = 47.1 tok/s | 10.72 tok/s | fastest first token |
| tower on CPU, cache 4864, t8 | 314 tok / 16.1 s = 19.5 tok/s | 14.62 tok/s | +9.4 s per image |
| tower on CPU, cache 4864, t3 | 314 tok / 20.8 s = 15.1 tok/s | 14.64 tok/s | best decode |
| tower on CPU, cache 4864, t6 | 314 tok / 16.1 s = 19.4 tok/s | 14.13 tok/s | between the two |

Break-even: the CPU tower costs ~9.4 s per image and buys ~4 tok/s of decode, so
it pays off once the answer is longer than roughly 2400 tokens. Short image Q&A is
faster with the tower on the GPU; long image-grounded answers are faster with the
tower on the CPU.

Correctness was checked with a 512x512 white image containing the black digits
"7391": the model answers `7391`. Thinking must be disabled explicitly
(`chat_template_kwargs: {"enable_thinking": false}`), otherwise the whole token
budget is spent in `reasoning_content`.

## Prefill and the ub trade-off

Prefill is where a long document is actually paid for, and ubatch is the only knob
that matters. 900-token prompt, 32k context:

| ub | cache | prefill tok/s | decode tok/s (200 tok) |
|---|---|---|---|
| 128 | 4768 | 79.5 | 15.40 |
| 256 | 4608 | 106.0 | 15.19 |
| 512 | 4352 | 131.0 | 15.22 |
| 1024 | 4096 | 159.2 | 15.00 (re-measured: 15.54) |

Prefill improves 2x from ub 128 to 1024 while decode moves by ~3%, which is barely
outside the run-to-run spread. The same 1024-token ubatch at 4k context (cache
4608) gives 158.7 tok/s prefill and 15.39 tok/s decode, so ub 1024 is the right
default in both cases.

This sweep predates the `-lm none` fix in the load-mode section below, which is worth
about 5% on decode and a lot more on prefill. The ub 1024 row was re-measured after
that fix at **15.54 tok/s decode and 156 tok/s prefill**; read the other three rows as
~3% low on decode rather than as a separate finding.

## Where the remaining time goes

At 15.8 tok/s a token takes 63 ms. Per token, 8 of 256 experts are active in each
of 40 layers, about 581 MB of expert weights. The engine's own counters, read from
`llama_moe_cache:` at the end of a 200-token run (8k, cache 4608, ub 2048, t3),
give **95.3% hit rate and 27.2 MiB uploaded per token**. A 4.7% miss rate over 581 MB
predicts 26 MiB of expert data; the counter reads 27.2 MiB, the difference being the
per-expert quantization scales. The cache absorbs nearly all of the read.

The same run on Qwen3.6, same binary and settings, hits 77.8% and uploads 120 MiB
per token, and decodes at 16.22 tok/s. Qwen4 moves 4.4x fewer bytes over PCIe and
is 2.5% slower. **The copies are not what sets the token time at this operating
point**; what is left is the 320 expert matvecs and the dispatch around them.
`docs/Q36-VS-Q4.md` has the full comparison.

Two experiments bound the copy path:

- Removing the full pipeline barrier that precedes every copy (960 copies per
  token) changes decode from 15.60 to 15.78 tok/s (+1.2%). Barrier overhead is not
  the problem, and the barrier is required for correctness, so it stays.
- Forcing the non-pinned path makes every copy fall back to staging plus a full
  `ggml_vk_synchronize`, which is much worse.

### Load mode is worth 2.4x on prefill

`-lm none` is not a convenience flag on this model, it is required. The expert
weights are 18 GB of host memory that the cache reads from in 1.8 MB runs; with
`mmap` those runs are file-backed pages and most of them are not resident, so
prefill streams them back off the SSD. One variable changed, same binary, same
prompt:

| load mode | prefill (900 tok, ub 128) | decode |
|---|---|---|
| `-lm none` | 78.1 - 78.8 tok/s | 15.8 - 16.0 tok/s |
| `-lm auto` (mmap) | 33.0 tok/s | 15.04 tok/s |

Decode barely notices because a token only reads 27 MiB out of the cache and the OS
keeps the 18 GB of experts resident; prefill touches nearly every expert and pays
full disk bandwidth.
Both `bench-qwen4.ps1` and `serve-qwen4.ps1` pass `-lm none`. A run that omits it
is not comparable to the table above - this is exactly where an earlier round of
hand-run numbers (10-11 tok/s decode, 33 tok/s prefill) came from.

Thermal throttling is ruled out as a factor by LiteMonitor's 1-minute history for
the day: GPU temperature never exceeded 68 C, GPU clock reached 1420 MHz during the
runs, CPU peaked at 83 C with the clock pinned at 4291 MHz. The card is not hot,
it is waiting on memory.

So the decode ceiling on this card, at Q4_K_M precision and 8 GB of VRAM, is
around 15.5-16 tok/s, and the counters say the bytes are not the reason: 27 MiB
per token is a small fraction of a 63 ms token. What is left is the 320 small
expert matvecs per token and the dispatch around them. A cross-layer prefetch
would not help even in principle - layer i+1's expert selection is
computed from layer i's output, so there is nothing to prefetch ahead of the
router. The only overlap left is speculative (reuse the previous token's expert
set for the next one into a second slot bank), which halves the usable cache and
is not implemented here.

The draft head is the one lever that does pay, because it batches three tokens
into one pass over the same experts: 32k goes from 14.67 to 21.13 tok/s at
cache 3072. See `docs/Q36-VS-Q4.md`.

### Why the overlap idea is not a patch

The router blocks the simple version: `build_lookup` is handed the current layer's
`selected_experts`, which come from that layer's own hidden state, so at the time
layer i is computing there is no valid selection for layer i+1. Making it work
means speculating the next token's expert set (token-to-token overlap is high but
not free), adding a scratch VRAM buffer plus a VRAM-to-VRAM promotion step, and
paying for the wrong guesses. That trades part of the expert cache for latency
hiding, so it is a research project, not a flag - and with 27 MiB per token of
actual traffic, there is little left for it to hide.

## Reproduction

Recommended operating points:

| use | command |
|---|---|
| everyday chat, 32k context | `serve-qwen4.ps1` (32k, cache 4096, ub 1024, t3): 15.54 decode / 156 prefill |
| 32k with the draft head | `serve-qwen4.ps1 -Cache 3072 -MTP 2`: 21.13 decode, acceptance 0.956 |
| decode above all, 4k context | `-Context 4096 -Cache 4992 -UBatch 128`: 15.75-16.03 decode / 78.5 prefill |
| vision | add `-Mmproj mmproj-*.gguf -MmprojOnCpu`: 14.5-14.6 decode, 19.5 image prefill |

```powershell
# text, 4k context
scripts/bench-qwen4.ps1 -Model Qwen4-35B-A3B-Q4_K_M.gguf -Cache 4992 -UBatch 128 -Threads 3 -Predict 200 -Tag q4

# text, 32k context
scripts/bench-qwen4.ps1 -Model Qwen4-35B-A3B-Q4_K_M.gguf -Context 32768 -Cache 4768 -UBatch 128 -Threads 3 -Tag q4-32k

# vision, tower on CPU
scripts/bench-qwen4.ps1 -Model Qwen4-35B-A3B-Q4_K_M.gguf -Mmproj mmproj-Qwen4-35B-A3B-BF16.gguf -Image test.png -Cache 4864 -Threads 3 -MmprojOnCpu -Tag q4-vis
```

`GGML_VK_ALLOW_GRAPHICS_QUEUE=1` is set by the script; it was worth a few percent
on this driver and is harmless elsewhere.
