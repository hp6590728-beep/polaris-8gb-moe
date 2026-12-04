# Qwen3.6 vs Qwen4 on the same footing

The two models are usually quoted at their own best operating points, which differ
in context length, expert cache and speculative decoding. This page removes those
differences and answers one question: with everything else equal, is Qwen4 slower?

Setup for every row: the same binary (`build-vk-master`, the patched master build),
the same 900-token Chinese prompt, 8192 context, `-lm none`, KV `q4_0/q4_0`,
`-fa on`, `temp 0`, `seed 42`, expert cache 4608 MiB, 3 threads, no draft model.
Three threads is Qwen4's tuned point and one below Qwen3.6's own (4 in
`docs/RESULTS.md`), so Qwen3.6's 16.22 may understate it; the comparison is chosen
to be equal, not to flatter either model.

## Decode without speculation

| model | decode | ms/token |
|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 16.22 tok/s | 61.6 |
| Qwen4-35B-A3B Q4_K_M | 15.82 tok/s | 63.2 |

2.5% apart. The 22.50 vs 15.75-16.03 gap in `docs/MAIN-RESULTS.md` is not this
comparison: the Qwen3.6 row there runs its MTP draft head, and the Qwen4 rows use
different cache/ubatch settings.

## PCIe traffic, from the engine's own counters

`llama_moe_cache:` reports hits, misses and uploaded bytes for ubatch <= 8, i.e.
decode. Same runs as above, read at the end of 200 generated tokens:

| model | hit rate | expert bytes touched per token | uploaded per token |
|---|---|---|---|
| Qwen3.6 | 77.8% | 566 MB | 120 MiB |
| Qwen4 | 95.3% | 581 MB | 27.2 MiB |

Both working-set figures agree with the traffic: 22.2% of 566 MB = 126 MB = 120 MiB,
which is the counter to the decimal. For Qwen4, 4.7% of 581 MB = 27 MB = 26 MiB
against 27.2 MiB measured; the extra is the quantization scales that ride along with
each expert. Qwen4 streams **4.4x fewer bytes** and is 2.5% slower, so at this
operating point the per-token cost is the 320 expert matvecs, not the host-to-device
copies.

## Routing traces

`LLAMA_MOE_CACHE_TRACE` over the same prompt, 200 tokens, analysed with
`scripts/moe_trace_compare.py` (2,730 slots = the 4608 MiB cache):

| model | distinct experts per layer (median, min-max) | consecutive-token overlap | LRU hit at 2,730 slots |
|---|---|---|---|
| Qwen3.6 | 138 / 256 (96-168) | 19.1% | 73.2% |
| Qwen4 | 73 / 256 (43-91) | 37.8% | 95.6% |

The simulated 95.6% lands on the engine's measured 95.3%, so the trace and the
counter agree. Qwen4's routing is the more concentrated, more reusable of the two;
the assumption that it is spread thinner and therefore defeats the cache is wrong.

## The draft head

| configuration | acceptance | mean len | decode |
|---|---|---|---|
| Qwen3.6, cache 3840, ub 512, t4, MTP n=2 | 0.970 (65/67) | 2.91 | 19.68 tok/s |
| Qwen4, cache 3584, ub 512, t3, MTP n=2 | 0.956 (65/68) | 2.91 | 21.71 tok/s |
| Qwen4, 32k, cache 3072, ub 512, t3, no draft | - | - | 14.67 tok/s |
| Qwen4, 32k, cache 3072, ub 512, t3, MTP n=2 | 0.956 | 2.91 | 21.13 tok/s |

Read the pairs, not the column: rows 1 and 2 differ in cache, threads and context,
so they say that the head runs on both models, not which model benefits more. The
one clean before/after is Qwen4 at 32k with everything but the head held fixed —
14.67 to 21.13 tok/s.

Two properties of the head matter here:

- **The gain is batching, not free tokens.** A step verifies three tokens against
  the same 320 experts, so the weight read is amortised. At 47.3 ms per output
  token and 2.91 tokens per step, a step costs 138 ms for three tokens; three
  separate tokens cost 204 ms.
- **It needs 991,898,624 B of VRAM.** At 32k with a 4096 MiB cache the Vulkan
  allocation fails and the server does not start. At 32k the real choice is
  4096 MiB without a draft (15.54 tok/s) or 3072 MiB with one (21.13 tok/s).

Acceptance is a property of the text as much as of the head: this prompt makes the
model repeat itself, which is the easy case for any draft. These numbers should be
read as an upper bound for this input, not as a constant.

## What this changes in the rest of the repo

- The Qwen4 "decode ceiling is PCIe bandwidth" argument is withdrawn. The measured
  traffic is 27 MiB/token, not 425 MB, and the two models run at the same speed
  while moving 4.4x different amounts.
- The "MTP does not pay on Qwen4" entry in `docs/QWEN4-BASELINE.md` is withdrawn;
  it does not reproduce at the same cache and ubatch.
