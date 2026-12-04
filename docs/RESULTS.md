# Results

All decode numbers are server-native timings from llama.cpp's `/completion` endpoint, `temp 0`, `seed 42`, prompt cache disabled, fixed `n_predict 96`. Acceptance rate and mean accepted length come from the speculative decoder's own counters.

Unless stated otherwise: prompt is 5,283 Chinese tokens, context 8192, KV cache q4_0/q4_0, `-fa on`, 4 threads, MTP draft `n=2`.

The draft head is part of every number below: without it the same build and cache
gives 16.22 tok/s on the 900-token prompt used in `docs/Q36-VS-Q4.md`.

## Final round — same engine, same prompt, directly comparable

Engine: self-compiled Vulkan backend at llama.cpp `bf062c6`.

### Stock Q4_K_M (19.13 GB)

| Cache (MB) | Extra flags | Decode | Notes |
|---|---|---|---|
| 2048 | — | 18.63 | starting point |
| 3584 | — | 21.56 | previous best |
| 3840 | `-ot token_embd\.weight=CPU` | **21.94** | acceptance 0.843, 45.6 ms/tok |
| 4096 | `-ot token_embd\.weight=CPU` | fail | `Compute error` |
| 4352 | `-ot`, ctx 4096 | fail | `ErrorOutOfDeviceMemory` |

### MIX3 — experts at q3_K, 14.25 GB, 3.53 BPW

| Cache (MB) | Decode | Acceptance | Mean len |
|---|---|---|---|
| 3840 | 22.72 | 0.817 | 2.61 |
| 3840 (repeat) | **22.94** | 0.817 | 2.61 |
| 4096 | 21.91 | 0.817 | 2.61 |

### MIX2 — experts at q2_K, 11.21 GB, 2.78 BPW

| Cache (MB) | Decode | Prefill | Acceptance | Mean len |
|---|---|---|---|---|
| **3840** | **24.87** | 80.5 | 0.737 | 2.47 |
| 4352 | 24.66 | 80.5 | 0.737 | 2.47 |
| 4608 | fail | — | — | — (unable to allocate Vulkan0 buffer) |

### Engine modification — MoE cache eviction

The cache in `llama-moe-cache.cpp` is a class-LRU with CRF decay, not a plain LRU. Two constants were changed and the backend recompiled:

```diff
- static constexpr int   n_class       = 8;
- static constexpr float crf_half_life = 128.0f;
+ static constexpr int   n_class       = 12;
+ static constexpr float crf_half_life = 2048.0f;
```

| Build | Decode |
|---|---|
| unmodified | 21.94 |
| `crf_half_life = 2048`, `n_class = 12` | 21.73 |

Inside the 1–2% noise band. **Reverted.** A 96-token decode window is too short for the frequency dimension to matter, and with only ~2,200 cache slots on the 19 GB build, there is little to reorder.

## Prefill batching, `--spec-draft-p-min`, and thread count

Three levers were still unswept: the ubatch size, the speculative probability floor, and CPU threads above 4. Every row below was measured on MIX2 (11.21 GB), expert cache 3840 MB, `-cmoe`, MTP draft `n=2`, `-fa on`, q4_0/q4_0 KV, context 8192, `temp 0`, `seed 42`, `cache_prompt false`, `n_predict 96`, 4 threads unless stated. Each process served two identical requests; the tables quote the second one, which runs on already-compiled graphs. Values in parentheses are independent repeat runs of the same configuration.

Prompts are assembled from files in this repository, so every row can be rebuilt with `scripts/probe.ps1`:

| Prompt | Composition | Tokens |
|---|---|---|
| medium | `benchmarks/corpus/eval_zh.txt`, first 1,400 characters | 788 |
| long | all of `eval_zh.txt` + `README.zh-CN.md`[0:2000] | 2,239 |
| extra long | all of `eval_zh.txt` + `README.zh-CN.md`[0:2000] + [2000:4000] + [4000:6000] | 4,607 |

The 5,283-token prompt behind the tables above is not in the repository, so those rows cannot be rebuilt from the repository alone. The rows below stand on their own and are not comparable to them: different prompt, different length.

### `-ub` / `-b` — prefill is batching-bound only while the prompt fits in one ubatch

`-ub` is silently clamped to `-b` (`src/llama-context.cpp:351`), so `-ub 4096` needs `-b 4096` to take effect. `-b` on its own did nothing measurable: `-b 4096 -ub 512` gave 117.4 tok/s on the 2,239-token prompt against 114.5 and 117.7 for two `-b 2048` runs of the same configuration.

Prefill, tok/s, second request (repeats in parentheses):

| Prompt | `-ub 128` | `-ub 256` | `-ub 512` | `-ub 1024` | `-ub 2048` | `-ub 4096` |
|---|---|---|---|---|---|---|
| 788 tok | — | — | 151.7 (151.6) | — | **184.6** | 183.6 |
| 2,239 tok | 71.1 | 94.0 | 114.5 (117.7) | 135.3 | 148.7 (148.8) | **160.0** (160.1) |
| 4,607 tok | — | — | 89.8 | — | 84.8 (85.0) | 88.0 (88.0), one crash in three runs |

Decode, tok/s, same runs:

| Prompt | `-ub 512` | `-ub 2048` | `-ub 4096` | Acceptance / mean len |
|---|---|---|---|---|
| 788 tok | 22.80 | 22.75 | 22.81 | 0.479 / 1.98, 0.474 / 1.94, 0.474 / 1.94 |
| 2,239 tok | 22.77 (24.34) | 23.24 (23.76) | 24.11 (24.31) | 0.631, 0.605, 0.580 |
| 4,607 tok | 20.25 | 25.81 (24.93) | 25.28 (25.78) | 0.479, 0.727, 0.688 |

Decode does not depend on ubatch size. The 788-token rows are the cleanest control: the three configurations accepted almost the same fraction of drafts (0.479 against 0.474) and decoded within 0.3% of each other. At 2,239 and 4,607 tokens the decode columns do move, but always in step with the acceptance column — changing the ubatch split changes the KV numerics slightly, the model emits different tokens, and speculative acceptance follows the text, not the batch size. The 4,607-token row is the extreme case: acceptance 0.479 → 0.727 alone accounts for decode 20.25 → 25.81.

Reading this honestly:

- **788 and 2,239 tokens: a real gain.** +22% prefill from `-ub 2048` at 788 tokens, +26–30% at 2,239, and +36–40% from `-ub 4096` at 2,239 — reproduced to 0.3% or better on repeat runs. In both cases the prompt then fits in a single ubatch instead of being cut into two or five pieces.
- **4,607 tokens: no gain, and the log says why.** The same prompt at `-ub 512` runs at 127 tok/s over its first 2,048 tokens, 76 tok/s over the next 2,043, and 53 tok/s over the final 512. Per-token cost rises with position, so total time is set by attention over the growing KV cache and the ubatch split barely moves it. This is also why every prefill number in this repository falls as the prompt gets longer without anything being wrong.
- **Why prefill responds to batching at all:** with `-cmoe` the GPU expert cache is skipped for any ubatch larger than 32 tokens (`src/llama-moe-cache.cpp:794`), so every prefill token computes its experts on the CPU. Decode runs 1–3 tokens per step and does hit the cache, which is why `-ub` moves prefill and not decode.
- **`-ub 4096` is not safe here.** One of three runs at the 4,607-token prompt died with `device lost on Vulkan0` right after prefill. `-ub 2048` completed five runs across the three prompt lengths with no failure. The cause was not established.

**Recommendation:** add `-ub 2048 -b 2048`. It is worth +22% prefill on short prompts and +26–30% on medium ones, costs nothing measurable on decode, does nothing on long prompts, and has not failed.

### `--spec-draft-p-min` — works as designed, loses throughput

The parameter is consumed by the MTP drafter (`common/speculative.cpp:2340`): a draft token whose top-1 probability is below the floor is discarded and drafting stops for that sequence. It is a single-token threshold, not cumulative, and `0.00` disables it. 34-token prompt, `-ub 512`:

| `p_min` | Decode tok/s | Acceptance | Mean len |
|---|---|---|---|
| 0.00 (default) | **23.51** | 0.495 | 1.98 |
| 0.20 | 23.31 | 0.500 | 1.98 |
| 0.50 | 21.40 (21.46) | 0.800 | 2.21 |
| 0.80 | 20.19 | 0.865 | 2.19 |

Acceptance rises monotonically with the floor and throughput falls monotonically with it — the filter buys a better ratio out of a smaller number of drafted tokens. At `p_min 0.5` acceptance goes from 0.495 to 0.800 while decode drops 9%, reproduced twice. **Keep the default.**

### Thread count — 6 and 8 threads run, and buy nothing

The "6 threads → compute error" row below **does not reproduce**. 4-core/8-thread Xeon E-2174G, 34-token prompt unless stated:

| Setting | Decode tok/s | Result |
|---|---|---|
| `-t 4` (baseline) | 23.51 | ok |
| `-t 6` | 23.63 | ok |
| `-t 6 -td 4` | 23.70 | ok |
| `-t 6 -ub 256` | 23.58 | ok |
| `-t 6 -ub 128` | 23.57 | ok |
| `-t 8 -ub 256` | 23.53 | ok |
| `-t 6`, no MTP draft | 21.40 | ok |
| `-t 6`, Q4_K_M 19 GB, cache 3840 | 18.36 | ok (control at `-t 4`: 18.50) |

On the 2,239-token prompt, where CPU-side expert work is the bottleneck, extra threads still change nothing: prefill 148.97 with `-t 6`, 148.75 with `-t 4`, 148.63 with `-tb 8`, 148.67 with `-tb 6` — a 0.2% spread across all four. `-t` is only broadcast to backends that register `ggml_backend_set_n_threads`, and the Vulkan backend does not (`ggml/src/ggml-vulkan/ggml-vulkan.cpp:17650-17678`), so it can only affect the CPU half of the graph, and that half is already saturated at 4 threads. **Leave it at 4.**

## Rejected configurations

Every row was run, not estimated.

| Configuration | Result |
|---|---|
| `-ncmoe 99` + cache 4608 | 15.70 tok/s, acceptance 0.551, mean len 2.09 |
| `--no-kv-offload` + cache 3968 | 9.34 tok/s — every token reads all 40 layers of KV over PCIe |
| `--moe-cache-cpu-share 0.6` | connection dropped hard |
| `--no-mmap` | load failure (19 GB anonymous allocation) |
| 6 threads | compute error in the earlier round; does not reproduce — eight configurations ran fine, see above |
| MTP `n=3` | 21.42 tok/s, mean len 3.24 but higher per-step cost |
| ngram-cache, no MTP | 16.57 tok/s |
| MTP + ngram combined | 25.24 tok/s on the old engine, still below pure MTP |
| MTP draft swapped to Q2_K | 22.37 tok/s, acceptance collapsed |
| `-ncmoe 8` + cache 4608 | `unable to allocate Vulkan0 buffer` at load |
| `-ncmoe 8` + cache 5120 | same |
| `GGML_VK_NO_BARRIER` (all or deferred) | crash in `llama-moe-cache.cpp:201` |
| `GGML_VK_PERF_LOGGER=1` | crash |
| `DISABLE_FUSION` / `DISABLE_DESCRIPTOR_REUSE` / `DISABLE_ASYNC` | all slower |
| `GGML_VK_FORCE_MMVQ=1` | no change |
| `GGML_VK_MAX_NODES_PER_SUBMIT=4096` | no change |
| `-tb 3` / `-tb 6` | no change |
| `t=2` | `ErrorDeviceLost` |

## Cross-build comparison

Numbers below come from different engines and prompts and are **not** directly comparable to the final round. They are included because they explain why the smallest model is not the fastest one. The UD-Q2_K_XL figure in particular is higher than the headline number only because its engine build and prompt differ; the final round fixes prompt, engine, and sampling for every row.

| Build | Size | Decode | Condition |
|---|---|---|---|
| Q1_0 | 4.95 GB | 17.3 | entirely in VRAM |
| UD-Q2_K_XL | 11.45 GB | 28.24 | earlier engine build and a shorter prompt; not comparable |
| Q2_K (repacked) | 12.05 GB | −3.6% to −4.5% vs baseline | AVX2 repack patch; range across two paired runs |
| CPU-only baseline | 19.13 GB | ~3.5 | no GPU offload, 289 ms/turn |

The Q1_0 row is the important one: it fits in VRAM, avoids all PCIe traffic, and still loses to MIX2 by 30% (cross-build, directional only). Weight size is not the lever — expert traffic and speculative acceptance are.

## Perplexity (quality)

Measured with `llama-perplexity` from the same pinned commit, CPU backend, 4 threads, `-c 512 --chunks 2` over `benchmarks/corpus/eval_zh.txt` (a 2,038-character Chinese technical text about battery ageing, written for this repo; the first 1,024 tokens are scored). Same file, same tokenizer, same settings for all three builds.

| Build | Expert bits | BPW | PPL | Δ vs Q4_K_M | Decode (GPU) |
|---|---|---|---|---|---|
| Q4_K_M | 4.5 (q4_K) | 4.74 | **5.96** ± 0.54 | — | 21.94 |
| MIX3 | 3.5 (q3_K) | 3.53 | 6.58 ± 0.61 | +10.4% | 22.94 |
| MIX2 | 2.625 (q2_K) | 2.78 | 7.13 ± 0.68 | +19.5% | 24.87 |

Reading this table honestly:

- The error bars overlap partially. MIX2 vs Q4_K_M is outside the combined interval; MIX2 vs MIX3 is not comfortably outside it.
- One corpus, one language, 1,024 tokens, single run. This is a directional signal, not a benchmark.
- Perplexity is not task accuracy. A 19.5% PPL increase on technical prose says the model is more surprised by this kind of text; it does not say how many reasoning or coding questions it will now fail.
- The pattern is monotonic in bit width, which is what you would expect if the measurement is measuring anything real.

Reproduce:

```powershell
llama-perplexity -m Qwen3.6-35B-A3B-MIX2.gguf -f benchmarks/corpus/eval_zh.txt -c 512 --chunks 2 -t 4
```

Raw output for all three builds is in [`benchmarks/perplexity/`](../benchmarks/perplexity/): `Q4_K_M.log`, `MIX3.log`, `MIX2.log`, each with the commit hash and exact command in its header. All three were re-run and reproduced the same numbers to four decimals.

## Measurement noise

Throughput on this machine varies 1–2% between identical runs on a quiet machine, and 26–30 tok/s spread across different prompts at the same configuration. **Differences under 2% are not meaningful** unless reproduced 2–3 times. Every throughput number in this repository was measured at least twice; the perplexity figures are single runs, which is sufficient because the tool is deterministic for a fixed file and model.

The prefill-batching sweep above was run with the desktop in use, and it shows what that costs. Repeats of an identical configuration agreed within 0.3% on prefill (151.72/151.64, 148.66/148.75, 84.77/85.01), but the 2,239-token `-ub 512` configuration measured 114.5 tok/s in a run that overlapped unrelated CPU work and 117.7 tok/s on an idle machine — prefill is CPU-side work too, just less exposed than decode. Decode drifted further: 22.77 and 24.34 tok/s for the same configuration, minutes apart. On a machine that is doing something else, treat decode differences under ~7% as noise, and measure prefill and decode separately rather than trusting a single combined run.

## What the host CPU caps

With `-cmoe`, every prefill token computes its experts on the CPU: the GPU expert cache is skipped whenever a ubatch exceeds 32 tokens (`src/llama-moe-cache.cpp:794`). Prefill therefore partly measures the host, and the thread sweep above says where that lands — 4 and 6 threads differ by 0.2% on a 2,239-token prompt, so the limit is not thread scheduling. Decode is affected one level down: experts that miss the 3,840 MB cache are computed on the CPU, and that time sits under every generated token.

The machine is a 4-core Xeon E-2174G (8 threads) with DDR4-2667. No second host was available, so what follows is an expectation, not a measurement, and it is not quoted as a number anywhere in this repository: a host with more cores or higher memory bandwidth should raise prefill and shorten the CPU-expert share of decode, and the MIX2-over-Q4_K_M gap should narrow, because the smaller model leaves less expert work for the CPU. Whether that holds on another platform is untested.
## Raw logs

Throughput logs from the earlier rounds are not included: they contain machine-specific paths and engine build hashes that are meaningless outside the original session, and those rounds used different llama.cpp commits and a different prompt. The perplexity logs are included, because they are the only quality evidence here and the numbers are meant to be checked. To reproduce any throughput row, run `scripts/probe.ps1` with the same prompt and settings.

## Engine experiments, December 2026

A second round tried to move decode by changing the engine rather than the flags. Every row below ran on the same machine, prompt, sampling, and MIX2 model. Baseline: 25.31–25.71 tok/s at `-Cache 3840`.

### Motivation

Decode was decomposed as ~3.7 ms PCIe upload, 3–4 ms CPU expert work, and ~32 ms GPU. If the GPU share were dominated by per-layer dispatch, collapsing gate and up into one tensor would cut MoE dispatches from 120 to 80 per token, and that should show up directly in throughput.

### gate/up merge: implemented, no gain

`scripts/merge_gate_up.py` rewrote all 40 layers into `ffn_gate_up_exps` by byte-exact concatenation — no requantization, 653 tensors copied verbatim, 40 up tensors dropped. The output is the same 11.21 GiB and loads correctly; llama.cpp takes the merged path (`src/llama-graph.cpp:2571`).

| Configuration | Decode tok/s | Note |
|---|---|---|
| Baseline `-Cache 3840` | 25.71 / 25.34 | reference |
| Merged `-Cache 3840` | load failure | the 2.68 GB cache block no longer fits |
| Merged `-Cache 2560` | 24.03 | unmerged control at 2560: 24.29 |

The merged model needs roughly 0.6 GB more device memory before the same cache fits, and at an identical 2,599 slots it is 1% slower, not faster. **Dispatch count is not the decode bottleneck.**

### Shader row count

ggml-vulkan computes 4 rows per shader for GCN k-quants (`ggml-vulkan.cpp:3324`). Both directions were rebuilt and measured at `-Cache 3840`:

| `rm_kq` | Decode tok/s |
|---|---|
| 1 | 23.37 |
| 4 (default) | 25.71 / 25.34 |
| 8 | 23.70 |

The shipped value is already the optimum.

### Cache size

| `-Cache` | Slots | Decode tok/s | Hit rate |
|---|---|---|---|
| 2560 | 2599 | 24.29 | 77.6% |
| 3840 | 3899 | 25.71 / 25.34 | 83.5% |
| 4096 | 4160 | 26.06 / 25.61 | 84.5% |
| 4352 | 4420 | 24.66 | — |

4096 and 3840 are within noise of each other; 4352 is worse. Nothing to take here.

### Other switches

| Change | Decode tok/s | Verdict |
|---|---|---|
| `GGML_VK_FORCE_MMVQ=1` | 25.40 | already active by default |
| `GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1` | 20.97 | −18% |
| MTP draft requantized to Q8_0 (1.85 GiB) | 25.11 | acceptance unchanged |

The Q8_0 draft row is the informative one: acceptance stayed at exactly 0.65698 (113 accepted / 172 generated), so speculative acceptance is a property of the routing, not of draft precision. A larger draft is pure cost.

### Why the GPU share does not move

`GGML_VK_PERF_LOGGER` crashes in this build, but a prefill-only run printed this before the assertion fired:

```
MUL_MAT q4_K m=8192 n=1140 k=2048: 27935.7 us (1368.96 GFLOPS/s)
```

1.37 TFLOPS on the attention matmuls, which is what a GCN part should do. The MoE path is different: 267 cached experts per token, each a 2048×512 matvec, at roughly 90 µs apiece — about 38 GFLOPS, a 3% duty cycle.

`mul_mat_vec_q2_k.comp` is not obviously wasteful. It uses 16 threads per 256-weight block, packs four `unpack8` results per 32-bit word, and folds the second scale row into a separate accumulator. The cost is structural to Q2_K: two scale rows per block force two FMA chains over the same weights, and the per-block `barrier()` on a 64-wide wavefront is not free. Removing either requires a different quantization format, which costs more bytes than it saves — measured worse, see the PPL table above.

### Net

No configuration in this round beat 25.7 tok/s by more than noise; repeats stayed in 25.3–25.7. The levers left are a different quantization format (measured worse) or a shader rewrite, and neither is a parameter change. Both were later tried on the Q4 path — see "Third round: rewriting the engine, not the parameters" at the end of this file.

Artifacts from this round, kept for reproduction:

- `models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-MIX2-GU.gguf` — the merged-gate model (loads only with `-Cache` ≤ 3072)
- `models/qwen3.6-35b-a3b-mtp/mtp-Qwen3.6-35B-A3B-Q8_0.gguf` — the Q8_0 draft

---

## Second round: Q4_K_M as the baseline, 21.07 → 24.29 tok/s

December 2026. The Q2_K/MIX2 line stopped at 25.7 tok/s and the reference moved to
Q4_K_M (19.13 GB) because Q2_K costs too much quality. Everything below is measured on
Q4_K_M, same corpus (`eval_zh`, 1144 prompt tokens, 200 generated), temperature 0,
MTP draft Q4_0, `-fa on`, KV q4_0.

### Making the profiler work

`GGML_VK_PERF_LOGGER` used to abort on `GGML_ASSERT(ctx->compute_ctx.expired())`: the
perf logger keeps the compute context alive across graphs, so the assert fired on the
second graph. Replacing the assert with `compute_ctx.reset()` in two places (graph
compute and preallocate in `ggml-vulkan.cpp`) makes it usable.

Its absolute numbers are inflated — it waits on a fence per graph, which drags a decode
step out to 3.7 s/token — but the per-op breakdown is the only view of where a step
goes. One layer at batch 3:

| op | time |
|---|---|
| MUL_MAT_ID q4_K gate_up, 8 experts | 761 µs |
| MUL_MAT_ID q4_K down, twice | 661 µs |
| ADD x11 | 269 µs |
| CPY x6 | 232 µs |
| GATED_DELTA_NET | 135 µs |
| CONT x2 / GET_ROWS x5 / norms / softmax | ~370 µs |
| q8_0 dense matvecs (q, k, v, o, shared expert) | ~1.7 ms |

Two things follow. Every trivial op costs 20–40 µs — on Polaris that is dispatch, not
arithmetic, and a layer carries about thirty of them. And the dense matvecs cost as
much as the MoE.

### The dense tensors were the surprise

The file is called Q4_K_M but its dense tensors are Q8_0:

| tensor | bytes |
|---|---|
| `ffn_*_exps`, 120 tensors, Q4_K | 17,280 MiB |
| `output.weight` Q8_0 | 515 MiB |
| `attn_qkv` Q8_0, 30 | 510 MiB |
| `attn_gate` Q8_0, 30 | 255 MiB |
| `ssm_out` Q8_0, 30 | 255 MiB |
| `attn_q` Q8_0, 10 | 170 MiB |
| remaining q8_0 | ~300 MiB |

1.9 GiB of Q8_0 is read once per token, more than the 566 MiB the MoE reads from VRAM
(320 expert hits × 1.77 MiB). In the profile `output.weight` alone is 8.57 ms/token at
63 GB/s.

### Requantizing only the dense tensors

`scripts/requant_dense.py` rewrites the GGUF: every expert tensor is copied byte-exact,
only the Q8_0 dense tensors are dequantized and requantized. gguf-py ships no numpy
K-quantizer, so dense goes to Q5_0 (5.5 bpw) and Q5_1 (6.0 bpw) — above the Q4_K
(4.5 bpw) a stock Q4_K_M uses on the same tensors.

251 tensors converted, 0.63 GiB smaller (18.5 GiB), experts untouched.

PPL, same corpus, ctx 512, 1835 tokens, `-cmoe`, cache 3072:

| model | PPL |
|---|---|
| Q4_K_M | 6.7609 ± 0.544 |
| Q4DENSE5 | 6.8596 ± 0.551 |

+1.5%, inside one standard error. For scale: MIX3 paid +10% PPL for +9% speed.

Both rows were re-run on the same corpus while closing the repository: 6.7607 ± 0.54387
and 6.8594 ± 0.55146, a 0.003% difference from the numbers above. The raw output is in
`benchmarks/perplexity/Q4_K_M-mix.log` and `benchmarks/perplexity/Q4DENSE5-mix.log`.

### The dense gain is smaller than the profile suggested

Cutting 0.63 GiB of dense reads should be ~7 ms. At the same hit rate it measured
~0.7 ms (4096/ub512: 22.18 → 22.51). The profiler inflates absolute times with its
per-graph fence, so the dense share was overestimated. The real dividend was the VRAM
freed: 0.63 GiB that goes straight into the expert cache, which raises the hit rate
2.5–3 points.

### Hit rate is the remaining lever, and it is capped

The cache holds 2274 slots at 3840 MiB on Q4 (1.77 MiB per expert), 22% of the 10240
(layer, expert) pairs. Offline replay of the trace:

- CRF-LRU steady state at 1811 slots: 75.4%
- best possible static selection (oracle top-1811): 80.7%
- pin the first half's hot experts, test on the second half: 77.99% vs 76.94% online

So a hot table is worth about one point and was dropped without spending a build on it.
`--moe-cache-cpu-share 0.25 / 0.5` measured 18.98 / 20.94 tok/s against 21.07 — the CPU
part neither overlaps nor pays for itself.

### Cache ladder

| model | cache MiB | ub | hit rate | upload MiB/token | tok/s |
|---|---|---|---|---|---|
| Q4_K_M | 3072 | 2048 | 75.2% | 118 | 21.07 |
| Q4_K_M | 3584 | 2048 | 78.6% | 102 | 22.05 |
| Q4_K_M | 3712 | 2048 | 79.2% | 99 | 21.99 |
| Q4_K_M | 4096 | 512 | 81.8% | 91 | 22.18 |
| Q4DENSE5 | 4096 | 512 | 81.7% | 92 | 22.51 |
| Q4DENSE5 | 4352 | 2048 | 82.8% | 86 | 22.61 |
| Q4DENSE5 | 4608 | 512 | 84.2% | 79 | 23.30 |
| Q4DENSE5 | 4864 | 1024 | 84.9% | 75 | 23.79 |
| Q4DENSE5 | 4864 | 512 | 84.9% | 76 | **24.29** |
| both | 5120 | 512 | — | — | OOM |

The 4096/512 pair is the clean A/B for the dense requantization: identical hit rate
(81.8% vs 81.7%), 22.18 → 22.51 tok/s. Everything above 4096 on Q4DENSE5 is the freed
VRAM being spent on cache slots.

4864 is the ceiling, and `-ub` matters twice over: it decides whether the 4864 MiB
cache fits at all, and a smaller ubatch also shortens the decode step (4864 MiB:
23.79 at ub 1024, 24.29 at ub 512). The price is prefill, 164 → 135 → 121 tok/s. For
long prompts, 4352/ub 2048 keeps full prefill speed for 1.7 tok/s of decode.

### Net

Q4_K_M goes from 21.07 to 24.29 tok/s (+15%) with PPL 6.76 → 6.86. What is left is not
parameter work:

- 566 MiB/token of expert weights read from VRAM by 80 small matvecs that run at
  10–14 GB/s, i.e. dispatch-bound rather than bandwidth-bound
- 76 MiB/token of PCIe upload, already 36% below the baseline
- ~30 glue dispatches per layer at 20–40 µs, plus one full `ggml_backend_synchronize`
  per layer at `llama-moe-cache.cpp:917` — the expert ids have to reach the CPU before
  the upload can be planned, and the routing is only known after that layer's top-k

Artifacts:

- `models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q4DENSE5.gguf` (18.5 GiB)
- `scripts/requant_dense.py`

---

## Third round: rewriting the engine, not the parameters

The instruction was to stop tuning flags and change the engine. Three changes were made
to actual engine code, compiled, and measured. None of them produced a speedup, and the
reasons are worth recording because they close off the direction.

All runs: `Q4DENSE5.gguf`, MTP draft Q4_0, `eval_zh.txt`, 1144 prompt / 200 generated,
`-cmoe --moe-cache-mib 4864 -ub 512 -fa on -ctk q4_0 -ctv q4_0`. The reference point is 24.29 tok/s.

| # | Change | Where | Result |
|---|--------|-------|--------|
| 1 | hoist the activation loads out of the row loop in the Q4_K matvec | `vulkan-shaders/mul_mat_vec_q4_k.comp` | 24.31 tok/s — neutral |
| 2 | rows per workgroup for the standard-quant matvec, 2 → 4 | `ggml-vulkan.cpp:3323` | `vk::Queue::submit: ErrorDeviceLost` |
| 3 | dense tensors Q5_0/Q5_1 → Q4_0 | `requant_dense.py --q5 Q4_0 --q6 Q4_0 --lmhead Q4_0` | 22 ms faster on paper, PPL 7.375 — rejected |

### 1. The Q4_K kernel already amortises its activation loads

`calc_superblock()` loaded the four `by10/by132/by20/by232` vectors inside the row loop, so
with `NUM_ROWS = 4` the same activations were fetched once per output row. Rewriting it with
the column loop outside and the row loop inside, so each block's activations are loaded once
and reused by four rows, is semantically identical and compiles clean.

Measured 24.31 tok/s against 24.29 for the unmodified kernel. Run-to-run spread on this
benchmark is about ±0.12 tok/s (a repeat of the reference point the same evening gave 24.41),
so the rewrite is neutral. The compiler was already commoning the loads, and the activations
come from L2 anyway: the per-layer activation footprint is 2048 floats × 3 columns = 24 KiB,
which fits the L2 slice comfortably. There is nothing to win here.

The kernel was left in the hoisted form; it is equal in speed and easier to read.

### 2. Raising the row count crashes the driver

`mul_mat_vec.comp` handles every standard quant (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0), which is the
whole dense path. Its workgroup computes `rm_stdq` rows at a time, 2 on GCN. Raising it to 4
should halve the activation-load traffic per weight byte, and the parameter had never been
swept for this model — only the k-quant equivalent `rm_kq` was, in the Q2 round.

The first decode request killed the queue: `decode() failed: vk::Queue::submit:
ErrorDeviceLost`. This is the same failure class as `-tb 3/6` and `-ub 4096` on this card. The
value was reverted; the build is back to `rm_stdq = 2` and reproduces 24.41 tok/s. Not a
runtime-tunable knob, and not retried.

### 3. Q4_0 dense: the bytes are there, the quality is not

The accounting says the dense tensors are the largest single cost. They are 1.9 GB read every
token — more than the 566 MiB of expert weights the cache actually touches — and they are read
at roughly 85 GB/s. Dropping them from 5.5/6.0 bit to 4.5 bit removes 0.89 GiB (the Q5_0
version only removed 0.63), which on paper is about 4 ms/token.

`Qwen3.6-35B-A3B-Q4DENSE4.gguf`, 18.24 GB, loads and runs. Measured quality:

| Dense tensors | Size | PPL (`ppl_mix.txt`, ctx 512, 3 chunks) |
|---|---|---|
| Q8_0 (original Q4_K_M) | 19.13 GB | 6.7609 ± 0.544 |
| Q5_0 / Q5_1 | 18.50 GB | 6.8596 ± 0.551 |
| Q4_0 | 18.24 GB | 7.3750 ± 0.596 |

+9.1% over the original, about 1.7 standard errors out. Q5_0 bought its 0.63 GiB for +1.5%;
Q4_0 wants another 0.26 GiB for +7.5% more. Given the starting point of this round — Q2 was
rejected for losing too much intelligence — that trade is not acceptable, so the file was kept
on disk for reference but is not part of any recommended configuration.

### Where the 41 ms actually goes

Derived from the perf-logger run, which inflates every absolute number because it fences after
each graph, so these are proportions rather than measurements:

- **dense tensors, ~22 ms** — 1.9 GB at ~85 GB/s. This is 38% of the card's 224 GB/s peak, and
  a matvec with three columns is not going to reach peak. It is the single largest item and it
  is pure weight reading; no shader change found so far moves it.
- **MoE, ~14 ms** — 566 MiB of expert weights read from VRAM plus 76 MiB/token pushed over PCIe.
  The dispatches that the profiler attributes to `MUL_MAT_ID` also contain the upload DMA queued
  ahead of them in the same command buffer, which is why they look like 10–14 GB/s.
- **glue, ~5 ms** — about 30 small dispatches per layer at 20–40 µs each.

The memory logger settles the question this round started with: device peak is 7.22 GiB of the
card's 8 GiB, so the expert banks are genuinely device-local and the slow MoE reads are not a
host-memory fallback. There is no free VRAM to grow the cache past 4864 MiB, and the cache is
what bounds the hit rate at 84.9%.

Artifacts from this round:

- `models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q4DENSE4.gguf` (18.24 GB, PPL 7.375 — reference only)
- `vulkan-shaders/mul_mat_vec_q4_k.comp.orig-hoist` — the pre-rewrite kernel, for diffing

---

## Fourth round: why shrinking the dense tensors cannot work here

The target this round was 22.2 tok/s with **no loss of quality**, and the first thing
tried was the obvious one: the dense tensors are 1.9 GiB of Q8_0, while every published
Q4_K_M gives them Q6_K. That is 0.43 GiB for free, or so it looks.

It is not free. `Qwen3.6-35B-A3B-Q6DENSE.gguf` (19,148 MiB, experts copied byte for byte
via `--tensor-type-file`) runs **20.36 tok/s at cache 4096 / ub 512**, against 22.18 for the
untouched model at the same settings. −8.2% for 432 MiB.

### The reason, and it closes the whole direction

The backend prints the device's feature set on every start:

```
fp16: 0 | bf16: 0 | fp4: 0 | int dot: 0 | matrix cores: none
```

Polaris under the AMD proprietary driver exposes no integer dot product and no fp16
arithmetic. Every quantised matvec therefore runs `dequantize4()` in fp32 followed by fp32
FMA — there is no DP4A path and no half-rate fp16 path to fall back on. The dense path is
limited by **dequantisation ALU, not by bandwidth**, which is why every attempt to shrink
it behaves the way it does:

| dense type | bpw | bytes | dequant cost | measured |
|---|---|---|---|---|
| Q8_0 (original) | 8.5 | 1.9 GiB | cheapest — scale × int8, no bit packing | **22.18** |
| Q5_1 / Q5_0 | 6.0 / 5.5 | 1.27 GiB | nibble unpack + min | 22.51 at equal hit rate |
| Q6_K | 6.56 | 1.47 GiB | 6-bit unpack from 256-weight superblocks | **20.36** |
| Q4_0 | 4.5 | 1.03 GiB | nibble unpack, no min | n/a (PPL 7.375) |

Q8_0 is the *fastest* dense format on this card despite being the largest, because its
dequantisation is one multiply. Q6_K is the slowest per byte and it shows immediately.
This also retro-explains the Q5_0 result from the previous round: the 0.7 ms it "gained"
from fewer bytes was mostly cancelled by more unpacking, and the real 2.1 tok/s came from
the VRAM it freed, not from the format.

So: **the dense tensors are already in their optimal format for this hardware.** Any
further "compress the dense weights" idea trades quality for a slowdown.

### What the freed VRAM was supposed to buy, and why it does not exist

The plan was to spend 432 MiB (dense) + ~450 MiB (smaller MTP draft) on cache slots.
Two dead ends:

- **The draft is not compressible in the way expected.** `mtp-...-Q4_0.gguf` is 1011 MiB;
  at Q2_K it is 861 MiB and at Q3_K_M 1000 MiB. The bulk is the 248k-entry embedding and
  output matrices, which do not shrink with the block format. 150 MiB is not worth the
  risk, so the draft stays Q4_0.
- **4096 MiB is a hard ceiling for the original model.** 4608 MiB fails to allocate at
  `-ub 512`, at `-ub 256`, and at `-c 4096` (dropping the KV cache by half does not help
  either). The failing allocation is 763 MB, and the model is 0.63 GiB larger than
  Q4DENSE5, which did fit 4864. There is no headroom left.

### The one thing that did work: ubatch 256

Never swept at this cache size, because earlier sweeps were done at 4864 where 512 won.
At cache 4096 on the original model:

| ubatch | decode | prefill | note |
|---|---|---|---|
| 512 | 22.18 | 164 tok/s | previous baseline |
| **256** | **22.50 / 22.59** | 92 tok/s | two runs, +1.6% |
| 128 | 21.55 | 67 tok/s | too small |

+1.6% with zero quality change, at the cost of prefill throughput. That is the lossless
ceiling on this card: **22.5–22.6 tok/s**.

### Net for the round

- Lossless best: **22.5–22.6 tok/s** (original Q4_K_M, cache 4096, ub 256, ctx 8192)
- Quality-neutral-but-slower: Q6DENSE 20.36
- The +15% figure from the previous round remains the Q4DENSE5 number, and it costs 1.5% PPL

Artifacts:

- `models/qwen3.6-35b-a3b/Qwen3.6-35B-A3B-Q6DENSE.gguf` (19,148 MiB — kept as the measured
  counter-example, not recommended for use)
- `scripts/dense-q6k.types.txt` — the `--tensor-type-file` that produces it
- `models/qwen3.6-35b-a3b-mtp/mtp-...-Q2_K.gguf`, `-Q3_K_M.gguf` — draft compression attempts
- `docs/Q4DENSE5-recipe.md` — the dense-requant recipe, written up for publishing



