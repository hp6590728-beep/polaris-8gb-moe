# Main results / 主结论

One card, one engine, three deliverables, **no change to the shipped weights**:

| # | what runs | decode | prefill | precision |
|---|---|---|---|---|
| 1 | Qwen3.6-35B-A3B **Q4_K_M**, text, MTP draft n=2 | 22.50 tok/s @8k | 92 tok/s | exactly as shipped |
| 2 | Qwen4-35B-A3B **Q4_K_M**, text | 15.75-16.03 tok/s @4k, 15.54 @32k | 78.5 tok/s (900 tok, ub 128) / 156 tok/s (ub 1024, 32k) | PPL 4.4897 both with and without the patch |
| 3 | Qwen4-35B-A3B **Q4_K_M + vision projector**, image in, text out | 14.5-14.6 tok/s | 314 image tokens in 16-21 s | same LM weights, BF16 projector |

Hardware for every number: **Radeon RX 590 GME, 8 GB, Polaris (gfx803), Vulkan backend**,
Xeon E-2174G, 64 GB RAM, Windows. KV `q4_0`, `-fa on`, `temp 0`, `-lm none`. Qwen3.6 was
measured at 8k context (its prompt is 5,283 tokens); Qwen4 at 4k unless stated.

Result 1 is the repository's original baseline and still the fastest thing here.
Result 2 is the same idea applied to a bigger, newer model with a different
tokenizer and a lightning indexer. Result 3 is result 2 plus the 903 MB
`mmproj-Qwen4-35B-A3B-BF16.gguf` projector: **this is the only configuration in the
repo that can read an image**, and it is counted as a separate deliverable because
it costs speed (about 1.3 tok/s) and needs its own flags.

The decode column mixes two things: row 1 runs Qwen3.6's MTP draft head, rows 2-3
do not. Without any draft, on one binary, one prompt, one 4608 MiB cache and the
same 3 threads, the two models are **16.22 and 15.82 tok/s** - 2.5% apart. The
traffic difference is in the other direction: 120 vs 27.2 MiB of experts per token.
`docs/Q36-VS-Q4.md` has that comparison and the counters behind it.

## What each one actually needs

1. **Qwen3.6 Q4_K_M** — self-compiled Vulkan build, `-cmoe` expert cache in VRAM,
   optional MTP draft head. Details and the full tuning matrix: `docs/RESULTS.md`.
   The 24.3 tok/s tier in that document requantizes the dense tensors and is *not*
   the untouched baseline; 22.50 tok/s is.
2. **Qwen4 Q4_K_M** — needs three things Qwen3.6 does not: a llama.cpp master build
   (the `qwen4` pre-tokenizer is not in older releases), `-lm none` (mmap costs 2.4x
   on prefill: 33 vs 78 tok/s), and on any card without `shaderFloat16` -
   which is every Polaris - `patches/0002-vulkan-fp32-lightning-indexer.patch`.
   Without the patch 10 of the 40 layers run the indexer on the CPU and decode
   falls to 13.6 tok/s.
3. **Qwen4 + projector** — add `--mmproj ... --no-mmproj-offload`. The projector on
   the CPU keeps decode at 14.5 tok/s and costs ~9 s per image; on the GPU it gives
   47 tok/s image prefill but drops decode to 10.7 tok/s because it takes VRAM from
   the expert cache. Break-even is around a 2400-token answer.
   Thinking must be disabled (`chat_template_kwargs.enable_thinking=false`) or the
   whole token budget goes to `reasoning_content` and nothing is answered.

## Precision

Both Qwen4 configurations run the GGUF exactly as published. The only engine change
is an fp32 variant of an existing shader, and it is checkable: `llama-perplexity`
on the same 8x512-token corpus gives **4.4897 +/- 0.20896** with the patch and
**4.4897 +/- 0.20896** on a build of the same source where the indexer still falls
back to the CPU. At the recommended 32k / 4096 / ub 1024 point the same corpus gives
4.4853 +/- 0.20806, a 0.1% shift caused by the larger prefill batch, not the patch.
Both perplexity runs are committed under `benchmarks/perplexity/`.

Qwen3.6 numbers are untouched weights throughout; the 24.29 tok/s "Q4DENSE5" build
in RESULTS.md is a separate, optional requantization and is labelled as such.

## Reproduction

```powershell
# 1. Qwen3.6, untouched Q4_K_M
.\scripts\serve-q4.ps1 -Profile lossless -Model Qwen3.6-35B-A3B-Q4_K_M.gguf

# 2. Qwen4, text, 4k / maximum decode
.\scripts\serve-qwen4.ps1 -Context 4096 -Cache 4992 -UBatch 128

# 2b. Qwen4, text, 32k default
.\scripts\serve-qwen4.ps1

# 3. Qwen4 + vision
.\scripts\serve-qwen4.ps1 -Mmproj mmproj-Qwen4-35B-A3B-BF16.gguf -MmprojOnCpu

# measure any of them
.\scripts\bench-qwen4.ps1 -Model Qwen4-35B-A3B-Q4_K_M.gguf -Cache 4992 -UBatch 128 -Threads 3 -Tag x
.\scripts\bench-qwen4.ps1 -Model Qwen4-35B-A3B-Q4_K_M.gguf -Mmproj mmproj-Qwen4-35B-A3B-BF16.gguf -Image test.png -Cache 4864 -Threads 3 -MmprojOnCpu -Tag vis
```

The `bench-qwen4.ps1` image mode disables thinking by default; pass `-Think` to see
the reasoning trace instead.

## Scope, and what is deliberately not claimed

- Qwen3.6 in this repository is **text only**: there is no `mmproj` for it here, so
  it cannot read images. Vision is a Qwen4 result.
- Prefill rate depends on prompt length: 92 tok/s (Qwen3.6) and 79/156 tok/s
  (Qwen4) are measured on different prompts and are not a like-for-like comparison.
  Decode is the comparable number.
- Decode is not bounded by PCIe traffic at the operating point: the engine's own
  counters show 27.2 MiB of expert copies per token for Qwen4 (95.3% cache hit) and
  120 MiB for Qwen3.6 (77.8%), while both run at ~16 tok/s. What is left is the 320
  small expert matvecs per token. Do not quote a "bandwidth ceiling" for this card:
  an earlier version of this page did, from an estimate that the counters refute.
- MTP pays when the 991,898,624 B draft head fits in VRAM. Qwen4 at 32k with
  everything else fixed goes 14.67 -> 21.13 tok/s by giving up 1 GiB of cache
  (4096 -> 3072); at a 4096 MiB cache the head does not load at all. Qwen3.6's
  22.50 tok/s already has this head on. The earlier "MTP does not pay on Qwen4"
  entry does not reproduce at the same cache and ubatch and is withdrawn.
- Everything here was measured on one card, one driver, one Windows install. The
  numbers are reproducible on this machine and on the same class of hardware; they
  are not a promise for RDNA or for 4 GB cards.
