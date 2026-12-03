# polaris-8gb-moe

**Running a 35B-parameter MoE language model at 25 tok/s on a 2018 AMD Polaris GPU — no ROCm, no CUDA, no cloud.**

A complete, reproducible record of squeezing Qwen3.6-35B-A3B onto an RX 590 GME (8 GB, 256 GB/s) using a self-compiled Vulkan backend, expert-level CPU offload, speculative decoding, and **custom mixed-precision quantization**.

If you own an RX 470 / 480 / 570 / 580 / 590, this is for you. Those cards were dropped from ROCm in v5.x and are ignored by every mainstream inference guide. They still work — they just need to be configured differently from an RTX card.

```
RX 590 GME 8GB · Xeon E-2174G · 64GB DDR4-2667 · Windows 11 · Vulkan
Qwen3.6-35B-A3B (35B total / 3B active, 256 experts, 40 layers)
→ 24.87 tok/s decode, 80.5 tok/s prefill, 8K context
```

> **Pinned versions.** The numbers here were produced with llama.cpp commit `bf062c60187c94a50aa292ed79fda3e1f0e03ab1` (Vulkan inference) and `b12858` (CPU `llama-quantize`). The flags `--moe-cache-mib`, `--spec-type draft-mtp` and `-cmoe` change between releases; if you build a different commit, check `llama-server --help` before assuming they behave the same.

## Fast path

Two commands, assuming `llama-server.exe` is on `PATH` and you already have the Q4_K_M model plus the MTP draft head:

```powershell
# 1. build the mixed-precision expert build (3-9 minutes, CPU only; output defaults to <name>-MIX2.gguf)
.\scripts\quantize_mix.ps1 -InputModel Qwen3.6-35B-A3B-Q4_K_M.gguf -Preset mix2 -OutputModel Qwen3.6-35B-A3B-MIX2.gguf

# 2. serve it
.\scripts\start_qwen_mix.ps1 -Model Qwen3.6-35B-A3B-MIX2.gguf -Draft mtp-Qwen3.6-35B-A3B-Q4_0.gguf -Cache 3840
```

If Windows refuses to run the scripts (`... cannot be loaded because running scripts is disabled`), either unblock once with `Unblock-File .\scripts\*.ps1` or invoke them as `powershell -ExecutionPolicy Bypass -File .\scripts\start_qwen_mix.ps1 -Model ...`.

---

## Why this exists

Polaris (GCN 4th gen) has no ROCm support and no INT8 dot-product instructions. Every guide assumes you either have enough VRAM for the whole model or you are out of luck:

| Hardware | Config | Decode |
|---|---|---|
| Radeon Pro 580 8 GB (Polaris) | Q4_K_M, `ncmoe 35`, Metal | 9.83 tok/s |
| RX 480 4 GB | Q4_K_M, `ncmoe 48` | 3.41 tok/s |
| RX 7800 XT 16 GB (RDNA3, 576 GB/s) | Q4_K_M, layer offload | ~13 tok/s |
| **RX 590 GME 8 GB (this repo)** | **MIX2 + 3840 MB expert cache + MTP** | **24.87 tok/s** |
> Third-party rows come from community benchmark submissions collected by [ToshLLM](https://toshllm.com/es/benchmarks/model/qwen3-coder-30b-a3b) and [RunLLMLocal](https://runllmlocal.com/model/qwen3-30b-a3b/). They ran Qwen3-Coder-30B-A3B (128 experts) with different prompts and engines, so they indicate order of magnitude, not a controlled comparison. Only the RX 590 row is measured here.

The 7800 XT has 2.25× the memory bandwidth of the RX 590 and is still slower, because it offloads whole transformer layers instead of individual experts. That is the entire point of this repository: **on a small-VRAM card, how you split the model matters more than how fast the card is.**

---

## Results

All numbers measured on the same machine, same prompt (5,283 Chinese tokens), `temp 0`, `seed 42`, `n_predict 96`, cache disabled between runs. Model: Qwen3.6-35B-A3B.

| Build | Experts | File size | BPW | Decode | Prefill |
|---|---|---|---|---|---|
| Stock Q4_K_M | q4_K | 19.13 GB | 4.74 | 21.94 | 69.4 |
| MIX3 (this repo) | q3_K | 14.25 GB | 3.53 | 22.94 | 69.8 |
| **MIX2 (this repo)** | **q2_K** | **11.21 GB** | **2.78** | **24.87** | **80.5** |

Baseline before any tuning was 18.63 tok/s. Net gain from all work in this repo: **+33.5%**.

Prefill and decode on the same run, MIX2:

```
prompt: 5283 tokens in 65.6 s  → 80.5 tok/s
decode: 96 tokens in 3.86 s    → 24.87 tok/s (40.2 ms/token)
speculative acceptance: 0.737, mean accepted length 2.47
```

---

## The three things that actually matter

Everything else in this repo is detail. These three moves produced almost all of the gain.

### 1. Expert-level offload, not layer-level

`-cmoe` (`--cpu-moe`) keeps **all** expert tensors in system RAM; `-ncmoe N` offloads only the experts of the first N layers. Either way the active experts are paged into VRAM on demand through a fixed-size cache (`--moe-cache-mib`). Because a 35B-A3B model only touches ~3B parameters per token, the PCIe traffic is a fraction of what whole-layer offload would cost.

On this machine 3840 MB is the ceiling. On the MIX2 build, 4352 measures slower and 4608 fails to allocate; on the 19 GB stock build anything above 3840 fails at load with `Compute error`.

### 2. Move `token_embd` off the GPU

The token embedding matrix is only touched for a single row lookup during decode, but sits fully resident in VRAM. Relocating it to CPU with `-ot 'token_embd\.weight=CPU'` costs almost nothing and frees ~180 MB — enough to raise the expert cache from 3584 to 3840 MB, which was worth **+1.8%** (21.56 to 21.94 tok/s).

### 3. MTP speculative decoding

The model ships a multi-token-prediction draft head. Running it with `--spec-type draft-mtp --spec-draft-n-max 2` produces ~2.5 accepted tokens per main-model forward pass. Without it, every forward pass yields exactly one token and the measured gain disappears.

---

## Custom mixed-precision quantization

This is the part that is not in any llama.cpp guide.

Stock `llama-quantize` applies one uniform recipe. For Qwen3.6-35B-A3B that recipe is wrong for this hardware, because **88% of the file is expert weights**:

| Tensor | Type in stock Q4_K_M | Size |
|---|---|---|
| `ffn_{gate,up,down}_exps` × 40 layers | q4_K | **16.9 GB** |
| attention (`attn_q/k/v/output`) × 40 | q4_K / q8_0 | ~1.7 GB |
| `output.weight` | q8_0 | 0.33 GB |
| `token_embd.weight` | q4_K | 0.18 GB |
| shared-expert tensors | q8_0 | 0.32 GB |

Compressing the non-expert tensors — which is what most "slim" recipes do — can recover at most 400 MB. Compressing the experts is what changes the game:

```powershell
llama-quantize --allow-requantize --pure `
  --tensor-type 'ffn_.*_exps\.weight=q2_K' `
  --output-tensor-type q4_0 --token-embedding-type q4_0 `
  Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-MIX2.gguf Q4_K_M
```

Result: 19.13 GB → 11.21 GB, experts at 2.625 bit, everything else untouched at 4-bit or better.

**Two pitfalls, both documented in [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md):**

- Without `--pure`, the `Q4_K_M` mixed recipe *upgrades* attention from q4_K to q6_K and the output grows to **20.05 GB** — larger than the input.
- Quantizing takes 3–9 minutes. Run it as a detached process; if the parent shell is killed mid-write you get a file with an unwritten GGUF header that fails with `invalid magic characters`.

---

## Accuracy vs. speed

Smaller is not automatically faster on this card — a smaller model fits more experts in the 3840 MB cache, but a lower bit width also lowers speculative acceptance (measured: 0.737 on MIX2, 0.551 with every expert remote).

| Quant | File | BPW | PPL | Decode | Notes |
|---|---|---|---|---|---|
| Q1_0 | 4.95 GB | 1.23 | — | 17.3 | Fits entirely in VRAM; cross-build row (different engine and prompt), directional only. |
| Q2_0 | 9.55 GB | 2.37 | — | — | Not benchmarked in the final round. |
| **MIX2** | **11.21 GB** | **2.78** | **7.13** | **24.87** | Best speed. Experts at q2_K. |
| Q2_K | 12.05 GB | 2.99 | — | — | Uniform q2_K; only compared in the AVX2 repack A/B, not in the final round. |
| MIX3 | 14.25 GB | 3.53 | 6.58 | 22.94 | Experts at q3_K. |
| Q4_K_M | 19.13 GB | 4.74 | 5.96 | 21.94 | Unmodified upstream build. Slower than every smaller build above. |

Two honest caveats:

- **Quality: measured, but narrowly.** Perplexity over the same 1,024-token Chinese text: 5.96 for Q4_K_M, 6.58 for MIX3, 7.13 for MIX2 — +10.4% and +19.5% against the reference. That is a directional signal on one corpus, not a task evaluation. Caveats and the reproduction command are in [docs/RESULTS.md](docs/RESULTS.md).
- **The Q1_0 row proves size alone is not the lever.** A 4.95 GB model that fits entirely in VRAM runs *slower* than an 11.21 GB model that does not, because the bottleneck is per-token expert traffic plus speculative acceptance, not raw weight size.

---

## You do not need 64 GB of RAM

The machine used here has 64 GB, but that is not what makes it fast. **System RAM capacity only decides whether the model loads; speed is set by the 8 GB VRAM pool and PCIe 3.0 bandwidth.**

| Build | Weights | Runtime overhead | Practical RAM |
|---|---|---|---|
| MIX2 | 11.21 GB | ~2.5 GB | **16 GB works, 24 GB comfortable** |
| MIX3 | 14.25 GB | ~2.5 GB | 20 GB minimum, 24 GB comfortable |
| Stock Q4_K_M | 19.13 GB | ~2.5 GB | 24 GB minimum, 32 GB comfortable |

Going from 64 GB to 32 GB would not change the tok/s figure — the expert cache lives in VRAM, and the weights are read sequentially. What extra RAM buys you is the ability to keep several quantizations on disk cache at once, and headroom if you also run a browser or an IDE.

The 64 GB configuration in this repo is simply what the workstation had. A 16 GB machine running MIX2 with a 3840 MB cache is projected to be the same speed, as long as nothing else is competing for memory. That projection follows from the memory accounting above; it was not verified on 16 GB hardware.

---

## Quick start

### Get the model

This repository does not redistribute weights. You need a GGUF of Qwen3.6-35B-A3B in the same layout (40 layers, 256 experts, top-8, `ffn_{gate,up,down}_exps` tensor naming) plus the matching MTP draft head. Check the tensor names against the inventory in [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md) first: if they differ, the method still applies but every regex has to be re-derived. The same approach works on Qwen3-30B-A3B and Qwen3-Coder-30B-A3B, which are mirrored more widely.

```powershell
# 1. Build llama.cpp with Vulkan (see docs/BUILD.md — Polaris needs a few workarounds)
# 2. Get the base model
#    Qwen3.6-35B-A3B-Q4_K_M.gguf  (~19 GB)
#    mtp-Qwen3.6-35B-A3B-Q4_0.gguf (draft head, ~1 GB)
# 3. Build the mixed build
.\scripts\quantize_mix.ps1 -InputModel path\to\Q4_K_M.gguf -Preset mix2

# 4. Run
.\scripts\start_qwen_mix.ps1 -Model path\to\MIX2.gguf -Draft path\to\mtp-Q4_0.gguf
```

The server listens on `127.0.0.1:8098` with an OpenAI-compatible API.

To benchmark your own card:

```powershell
.\scripts\probe.ps1 -Model path\to\MIX2.gguf -Draft path\to\mtp.gguf -Cache 3840 -Tag baseline
```

---

## What did not work

Negative results are half the value here. All of these were measured, not assumed:

| Attempt | Result |
|---|---|
| `--moe-cache-cpu-share 0.6` | Connection dropped hard on Vulkan |
| `--no-kv-offload` (KV cache in RAM) | 9.34 tok/s — every token reads all 40 layers of KV over PCIe |
| `-ncmoe 99` + 4608 MB cache, stock Q4_K_M (19 GB) | 15.70 tok/s, acceptance 0.551 — note this is the 19 GB build, not MIX2 |
| `--no-mmap` (flag since removed upstream; current builds use `-lm none`) | Load failure, 19 GB anonymous allocation |
| MTP `n=3` | 21.42 tok/s — more accepted tokens, higher cost per step |
| ngram-cache instead of MTP | 16.57 tok/s standalone, 25.24 combined, worse than pure MTP |
| MoE cache eviction tuning (`crf_half_life` 128→2048, `n_class` 8→12, recompiled) | 21.73 tok/s — inside noise, reverted |
| `-ncmoe 8` + 4608/5120 MB cache | Out of device memory at load |
| `GGML_VK_NO_BARRIER`, `DISABLE_FUSION`, `DISABLE_ASYNC` | Crash or slower in every configuration |

Details and logs: [`docs/WHY-NOT-STRATA.md`](docs/WHY-NOT-STRATA.md).

---

## Where the remaining time goes

At 40.2 ms/token (MIX2), the budget roughly decomposes as:

| Component | Cost | Can it be reduced? |
|---|---|---|
| Expert transfer over PCIe | ~9.7 ms | Only with a bigger cache or smaller experts |
| Attention + output + KV read from VRAM | ~10 ms | Only by lowering attention precision |
| MTP draft model | ~6 ms | It is already net-positive |
| Compute and synchronization | ~8 ms | Polaris has no INT8 dot product |
| Unattributed difference | ~6.5 ms | The four rows above sum to 33.7 ms against 40.2 ms measured |

About 25 ms is independent of the expert cache. That is why further shrinking the model yields diminishing returns, and why 30+ tok/s on this card is not reachable by software alone.

---

## Repository layout

```
docs/
  HARDWARE.md          exact machine spec and why each part matters
  RESULTS.md           full benchmark matrix, all configurations
  QUANT-RECIPE.md      how to build MIX2 / MIX3, with the two pitfalls
  BUILD.md             compiling llama.cpp Vulkan on Windows + Polaris
  WHY-NOT-STRATA.md    analysis of why deeper memory tiering does not help here
scripts/
  quantize_mix.ps1     build a mixed-precision GGUF
  start_qwen_mix.ps1   tuned launcher
  probe.ps1            single-configuration benchmark harness
patches/
  0001-repack-q2K-enable-avx2.patch
benchmarks/
  README.md            measurement protocol
  corpus/eval_zh.txt   the text used for the perplexity numbers
  perplexity/*.log     raw llama-perplexity output for all three builds
```

---

## Limitations

- **Single machine, single model family.** Every tuning number comes from one RX 590 GME. The *method* (expert-level offload + custom expert quantization + MTP) should transfer to other Polaris cards and to other MoE models, but the specific cache size (3840 MB) will not.
- **Quality is one perplexity number.** No MMLU, no code benchmark, no human comparison. Perplexity on one Chinese corpus cannot tell you whether MIX2 will fail your specific task, only that it is measurably further from the reference than MIX3.
- **The host CPU is part of the measurement.** With `-cmoe`, prefill computes every expert on the CPU and decode computes every cache miss there. This machine is a 4-core Xeon E-2174G with DDR4-2667; more cores or memory bandwidth should move prefill and part of decode, but no second host was tested. See [docs/RESULTS.md](docs/RESULTS.md#what-the-host-cpu-caps).
- **Windows only.** The scripts are PowerShell. The llama.cpp flags are identical on Linux; only the launcher needs porting.
- **Qwen3.6-35B-A3B is a specific community model.** Tensor names in the quantization recipe (`ffn_*_exps.weight`) match its GGUF layout. Other architectures need the pattern adjusted.

---

## License

MIT. See [LICENSE](LICENSE).

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Vulkan backend compiled from source against Vulkan SDK 1.x with MSVC 14.44.
