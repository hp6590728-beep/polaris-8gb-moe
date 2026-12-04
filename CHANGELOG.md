# Changelog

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
  (now defaults to the measured operating point: 32k ctx, cache 4768, ub 128, t3,
  MTP off) and updated `scripts/probe.ps1` for the single `-ot` list form.

## 2026-12-04 — Project renamed to Ember

- The project is now called **Ember** (余烬): reigniting computing potential in hardware everyone else has written off.
- The repository slug stays `polaris-8gb-moe` on purpose. Existing links, clones, citations and search results keep resolving, so the old name remains part of the project's address even though it is no longer its name.
- In the documentation, "Polaris" continues to mean the AMD GCN 4th-gen GPU generation (RX 470/480/570/580/590), never the project.
- Nothing technical changed in this rename. No code, quantization recipe, launcher flag or measured number was touched. The edits are limited to `README.md`, `README.zh-CN.md`, `LICENSE`, the author line of `patches/0001-repack-q2K-enable-avx2.patch`, and this file.
