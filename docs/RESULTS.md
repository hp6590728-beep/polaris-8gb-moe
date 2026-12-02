# Results

All decode numbers are server-native timings from llama.cpp's `/completion` endpoint, `temp 0`, `seed 42`, prompt cache disabled, fixed `n_predict 96`. Acceptance rate and mean accepted length come from the speculative decoder's own counters.

Unless stated otherwise: prompt is 5,283 Chinese tokens, context 8192, KV cache q4_0/q4_0, `-fa on`, 4 threads, MTP draft `n=2`.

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

## Rejected configurations

Every row was run, not estimated.

| Configuration | Result |
|---|---|
| `-ncmoe 99` + cache 4608 | 15.70 tok/s, acceptance 0.551, mean len 2.09 |
| `--no-kv-offload` + cache 3968 | 9.34 tok/s — every token reads all 40 layers of KV over PCIe |
| `--moe-cache-cpu-share 0.6` | connection dropped hard |
| `--no-mmap` | load failure (19 GB anonymous allocation) |
| 6 threads | compute error |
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

Throughput on this machine varies 1–2% between identical runs, and 26–30 tok/s spread across different prompts at the same configuration. **Differences under 2% are not meaningful** unless reproduced 2–3 times. Every throughput number in this repository was measured at least twice; the perplexity figures are single runs, which is sufficient because the tool is deterministic for a fixed file and model.

## Raw logs

Throughput logs from the earlier rounds are not included: they contain machine-specific paths and engine build hashes that are meaningless outside the original session, and those rounds used different llama.cpp commits and a different prompt. The perplexity logs are included, because they are the only quality evidence here and the numbers are meant to be checked. To reproduce any throughput row, run `scripts/probe.ps1` with the same prompt and settings.
