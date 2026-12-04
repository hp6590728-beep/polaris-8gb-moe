# Changelog

## 2026-12-04 (correction) — engine counters, and two withdrawn conclusions

- Added `docs/Q36-VS-Q4.md`: Qwen3.6 and Qwen4 on one binary, one prompt, one
  cache, same threads and no draft head — 16.22 vs 15.82 tok/s. Also the like-for-like
  MTP comparison and the routing traces.
- **Withdrew "the decode ceiling is PCIe bandwidth".** Reading the engine's own
  counters at the end of a 200-token run: Qwen4 hits 95.3% and uploads 27.2 MiB per
  token, Qwen3.6 hits 77.8% and uploads 120 MiB — and they run at the same speed.
  The 425 MB / 27% / 6.6 GB/s chain in `docs/QWEN4-BASELINE.md` was an estimate and
  is gone, along with the "an overlap would be worth 25 tok/s" projection built on it.
- **Withdrew "MTP does not pay on Qwen4".** The head needs 991,898,624 B of VRAM and
  does not fit next to a 4096 MiB cache at 32k (Vulkan OOM); with 3072 MiB it takes
  that run from 14.67 to 21.13 tok/s at acceptance 0.956. At 8k / cache 3584 it is
  21.71 tok/s. The old 13.49 tok/s / 48.8% entry does not reproduce at the same
  settings and is marked as such rather than explained.
- Annotated the Qwen3.6 row in `docs/MAIN-RESULTS.md` and both READMEs as *with the
  MTP draft head*, which is what the 22.50 tok/s includes.
- Added `scripts/gguf_probe.py` (reads a GGUF header and lists router tensors) and
  `scripts/moe_trace_compare.py` (concentration and LRU hit from a `MCT1` trace),
  plus the two traces they were run on under `benchmarks/traces/`.

## 2026-12-04 (earlier) — the deliverables in one page

- Added `docs/MAIN-RESULTS.md`, linked from the top of both READMEs: the three
  results this repository stands behind, with the numbers side by side —
  Qwen3.6-35B-A3B Q4_K_M text (22.50 tok/s decode), Qwen4-35B-A3B Q4_K_M text
  (15.75-16.03 tok/s decode at 4k, 15.54 at 32k), and Qwen4 Q4_K_M with its
  `mmproj` projector (14.5-14.6 tok/s decode, images read correctly), all on the
  same RX 590 GME. It also states what the numbers are not: prefill rates come
  from different prompt lengths, Qwen3.6 here has no vision projector, and rows 1
  and 2-3 are not one comparison (row 1 carries Qwen3.6's draft head).
- Corrected the Qwen4 comparison table in both READMEs: the 92 tok/s prefill is a
  5,283-token measurement and 159 tok/s is a 900-token one, so they are now
  labelled as not comparable; the 32k decode row states the cache/ub it came from.
  The stale "15.0 tok/s / 159" line in the quickstart is now 15.54 / 156.
- `serve-qwen4.ps1` said the default was cache 4768 in its example block while the
  parameter was 4096. Fixed the comment, not the parameter.
- `bench-qwen4.ps1` pins the 14 GB per-layer embedding to the CPU by default, as
  `serve-qwen4.ps1` always did — the documented benchmarks ran that way, the
  script did not. `-PleOnCpu:$false` opts out. Added `-MmprojOnCpu` so the vision
  recipe no longer depends on `-ExtraArgs`, which collapses into one string when
  the script is called with `-File` and fails to start the server.
- Both serve scripts take their model and server paths from `EMBER_*` environment
  variables when set, instead of only from hardcoded development paths.
- Closed the evidence gap on the Q4 dense requant: re-ran `llama-perplexity` on both
  models over `ppl_mix.txt` and committed the raw logs
  (`benchmarks/perplexity/Q4_K_M-mix.log`, `Q4DENSE5-mix.log`). They reproduce the
  documented 6.7609 / 6.8596 to within 0.003% (6.7607 / 6.8594).
- Fixed `-ctz` → `-ctk` in the third-round command line, "Polaris 30" → "Polaris 20"
  for the 590 GME, and added `patches/0002` and the Qwen4 files to the repository
  layout listing.
- Second review pass, same day: the recommended-work-point table in QWEN4-BASELINE
  still quoted 15.0 / 159 for the 32k default (now 15.54 / 156), the prefill TL;DR now
  says which context 159.2 belongs to, the post-patch decode table is marked as a
  first sweep that reads ~2% low, the Q4DENSE5 recipe no longer calls Q6DENSE the
  release build (its own benchmarks rejected it), and the vision row reads 14.5-14.6.
- Re-ran Qwen4 perplexity from both builds and committed the raw output:
  `benchmarks/perplexity/qwen4-q4km-patched.log` and `qwen4-q4km-base.log`, both
  4.4897 +/- 0.20896. The corpus is now in the repository as
  `benchmarks/corpus/ppl_qwen4.txt`. The "greedy output is byte-identical" sentence is
  gone: it was true when checked, but that output was never archived, and perplexity
  is the evidence that is.
- `serve-q4.ps1` and `serve-qwen4.ps1` now stop with the flag that fixes a wrong path
  (`EMBER_*` or `-Model` / `-Exe`) instead of trying to load 19-33 GB from a directory
  that only exists on the development machine.

## 2026-12-04 (evening) — the Qwen4 "variance" was mmap, and vision now actually answers

- Found the cause of the numbers that did not reproduce in the late-afternoon runs.
  It was not heat and not the page cache: `-lm auto` (mmap) makes prefill read the
  18 GB of expert weights back off the SSD. One variable, same binary, same prompt:
  `-lm none` 78.1-78.8 tok/s prefill and 15.8-16.0 decode, `-lm auto` 33.0 prefill
  and 15.04 decode. Both scripts already pass `-lm none`; the outliers were
  hand-run commands that did not.
- Thermal throttling is ruled out with LiteMonitor's 1-minute history: GPU peak
  68 C, GPU clock up to 1420 MHz, CPU peak 83 C at a pinned 4291 MHz.
- `bench-qwen4.ps1` now disables Qwen4's default thinking in image mode. Without it
  the whole token budget went to `reasoning_content` and the answer came back
  empty - the vision runs looked slower than they were and printed nothing.
  `-Think` restores the old behaviour. Verified again end to end: a 512x512 image
  containing "7391" is read back as `7391`.
- Re-measured the documented operating points with the corrected command set:
  4k / cache 4992 / ub 128 -> 15.75-16.03 decode, 78.5 prefill; 32k / 4096 / ub
  1024 -> 15.54 decode, 156 prefill.
- Documented why the remaining overlap idea is not a patch: cross-layer prefetch is
  impossible because layer i+1's expert selection comes from layer i's output. The
  quantitative half of that bullet (copies worth 40-45 ms of a 63 ms token) is
  withdrawn - the counters measure 27 MiB per token, not 425 MB.

## 2026-12-04 — Qwen4 baseline, vision, and a Vulkan indexer patch

- Added `docs/QWEN4-BASELINE.md`: the full Qwen4-35B-A3B Q4_K_M matrix on the same
  card, including the VRAM envelope (cache ceiling per context), the vision work
  points (projector on GPU vs CPU), and the perplexity check.
- Text decode goes from 10.38 tok/s to 15.5 tok/s with the original weights; the
  gain is `patches/0002-vulkan-fp32-lightning-indexer.patch`. The Vulkan lightning
  indexer required `shaderFloat16`, so 10 of Qwen4's 40 layers ran it on the CPU.
  The patch adds an fp32-accumulating variant of the same shader; devices that do
  have `shaderFloat16` keep the original path.
- Perplexity is unchanged: 4.4897 +/- 0.20896 on an 8x512-token corpus for both
  the patched engine and a build of the same source without it.
- Vision works with `mmproj-Qwen4-35B-A3B-BF16.gguf`. Projector on CPU: 14.6 tok/s
  decode, 19.5 tok/s image prefill. Projector on GPU: 10.7 tok/s decode, 47 tok/s
  image prefill.
- Added `scripts/bench-qwen4.ps1` (text and image modes), `scripts/serve-qwen4.ps1`
  (now defaults to the measured operating point: 32k ctx, cache 4096, ub 1024, t3,
  MTP off) and updated `scripts/probe.ps1` for the single `-ot` list form.

## 2026-12-04 — Project renamed to Ember

- The project is now called **Ember** (余烬): reigniting computing potential in hardware everyone else has written off.
- The repository slug stays `polaris-8gb-moe` on purpose. Existing links, clones, citations and search results keep resolving, so the old name remains part of the project's address even though it is no longer its name.
- In the documentation, "Polaris" continues to mean the AMD GCN 4th-gen GPU generation (RX 470/480/570/580/590), never the project.
- Nothing technical changed in this rename. No code, quantization recipe, launcher flag or measured number was touched. The edits are limited to `README.md`, `README.zh-CN.md`, `LICENSE`, the author line of `patches/0001-repack-q2K-enable-avx2.patch`, and this file.
