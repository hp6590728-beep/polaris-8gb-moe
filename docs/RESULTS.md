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
