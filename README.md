# Ember

**Reigniting old hardware — a 35B-parameter MoE language model at 24.3 tok/s on a 2018 AMD Polaris GPU, 22.5 tok/s of it with the original weights untouched.**

> Renamed from `polaris-8gb-moe` in December 2026. The repository URL is unchanged — `https://github.com/hp6590728-beep/polaris-8gb-moe` — so existing links and search results keep working. Below, "Polaris" always means the AMD GPU generation (GCN 4th gen), never the project.

Ember is a complete, reproducible record of squeezing Qwen3.6-35B-A3B onto an RX 590 GME (8 GB, 256 GB/s) using a self-compiled Vulkan backend, expert-level CPU offload, speculative decoding, and **custom mixed-precision quantization**.

**The three deliverables of this repository, with numbers, in one page: [docs/MAIN-RESULTS.md](docs/MAIN-RESULTS.md)** — Qwen3.6 Q4_K_M (text), Qwen4 Q4_K_M (text), and Qwen4 Q4_K_M with its vision projector.

If you own an RX 470 / 480 / 570 / 580 / 590, this is for you. Those cards were dropped from ROCm in v5.x and are ignored by every mainstream inference guide. They still work — they just need to be configured differently from an RTX card.

```
RX 590 GME 8GB · Xeon E-2174G · 64GB DDR4-2667 · Windows 11 · Vulkan
Qwen3.6-35B-A3B (35B total / 3B active, 256 experts, 40 layers)

Q4_K_M, dense tensors requantized   → 24.29 tok/s decode, 121 tok/s prefill, PPL +1.5%
Q4_K_M, untouched                   → 22.50 tok/s decode,  92 tok/s prefill, weights as shipped
MIX2 (experts at q2_K)              → 24.87 tok/s decode,  80 tok/s prefill, PPL +19.5%
```

The three lines are the same model on the same card at three points on the quality curve. Since a 19% perplexity increase is too much for real work, **Q4 is the baseline this repo stands behind**, and everything below about engine behaviour was measured on it.

"Untouched" means exactly that: no tensor was rewritten. It does not mean bit-identical output. The KV cache is quantized to `q4_0` and the GPU has no fp16 arithmetic, so token probabilities differ slightly from a CPU f32 run. Same weights, floating-point noise.

> **Pinned versions.** The numbers here were produced with llama.cpp commit `bf062c60187c94a50aa292ed79fda3e1f0e03ab1` (Vulkan inference) and `b12858` (CPU `llama-quantize`). The flags `--moe-cache-mib`, `--spec-type draft-mtp` and `-cmoe` change between releases; if you build a different commit, check `llama-server --help` before assuming they behave the same.

## Fast path

Assuming `llama-server.exe` is on `PATH` and you already have the Q4_K_M file plus the MTP draft head. All three tiers below are the same model on the same card; they differ only in what got requantized.

```powershell
# Tier 1 — the baseline this repo stands behind. Stock Q4_K_M, nothing rewritten.
.\scripts\serve-q4.ps1 -Profile lossless

# Tier 2 — 24.3 tok/s. Dense tensors to q5_0/q5_1, all 120 expert tensors byte-exact.
# Costs 1.5% perplexity (6.7609 -> 6.8596 on the same corpus) and a few minutes of CPU.
python .\scripts\requant_dense.py Qwen3.6-35B-A3B-Q4_K_M.gguf Qwen3.6-35B-A3B-Q4DENSE5.gguf
.\scripts\serve-q4.ps1 -Profile fast-decode -Model Qwen3.6-35B-A3B-Q4DENSE5.gguf

# Tier 3 (optional) — the q2_K expert build. 24.9 tok/s at PPL +19.5%, which is why it is not the baseline.
.\scripts\quantize_mix.ps1 -InputModel Qwen3.6-35B-A3B-Q4_K_M.gguf -Preset mix2
.\scripts\start_qwen_mix.ps1 -Model Qwen3.6-35B-A3B-MIX2.gguf -Draft mtp-Qwen3.6-35B-A3B-Q4_0.gguf -Cache 3840
```

Tiers 1 and 2 both run through `serve-q4.ps1`, whose profiles are `lossless` (4096 MB cache, ubatch 256), `fast-decode` (4864 / 512) and `fast-prefill` (4352 / 2048). Override `-Model`, `-Draft` or `-Exe` if your paths differ; `lossless` switches to the untouched file on its own when you do not pass `-Model`.

If Windows refuses to run the scripts (`... cannot be loaded because running scripts is disabled`), either unblock once with `Unblock-File .\scripts\*.ps1` or invoke them as `powershell -ExecutionPolicy Bypass -File .\scripts\serve-q4.ps1 -Profile lossless`.

## Qwen4: slower per token, but it sees

Qwen4-35B-A3B also runs here, at **15.5-16.0 tok/s decode** with the same untouched Q4_K_M weights, and it keeps its vision tower.

| | Qwen3.6 (the baseline above) | Qwen4 |
|---|---|---|
| decode, short context | 22.5 tok/s at 8k (with the MTP draft head) | 15.75-16.03 tok/s at 4k (cache 4992, ub 128) |
| decode, 32k context | not measured | 15.54 tok/s (cache 4096, ub 1024) |
| prefill | 92 tok/s on a 5,283-token prompt | 159 tok/s on a 900-token prompt (4k ctx, ub 1024), 78.5 (ub 128) |
| vision | separate `mmproj` file, not included here | works: 14.5-14.6 tok/s decode with the tower on the CPU, 47 tok/s image prefill with it on the GPU |
| expert upload per token | 120 MiB, 77.8% cache hit | 27.2 MiB, 95.3% cache hit |

No draft head, one binary, one prompt, one 4608 MiB cache, same 3 threads: the two
models are **16.22 and 15.82 tok/s**, 2.5% apart - while Qwen4 moves 4.4x less over
PCIe. The per-token cost is the 320 expert matvecs, not the copies. Full comparison:
`docs/Q36-VS-Q4.md`.

Prefill depends on prompt length — 92 and 159 are measured on different inputs and are not a like-for-like comparison; decode is.

Qwen4 needs two things Qwen3.6 does not: a build of llama.cpp master (the `qwen4` pre-tokenizer is not in older releases), and — on cards without `shaderFloat16`, which is every Polaris — `patches/0002-vulkan-fp32-lightning-indexer.patch`. That patch moves the lightning indexer back onto the GPU; without it 10 of the 40 layers run it on the CPU and decode drops to 13.6 tok/s.

```powershell
.\scripts\serve-qwen4.ps1                                # 32k context, cache 4096, ub 1024: 15.54 tok/s decode, 156 tok/s prefill
.\scripts\serve-qwen4.ps1 -Context 4096 -Cache 4992 -UBatch 128   # 15.75-16.03 tok/s decode, 78.5 tok/s prefill
.\scripts\serve-qwen4.ps1 -Mmproj mmproj-*.gguf -MmprojOnCpu   # vision, 14.5-14.6 tok/s decode
```

Full matrix, VRAM envelope, vision trade-offs and the perplexity check: [docs/QWEN4-BASELINE.md](docs/QWEN4-BASELINE.md).

The scripts default to the paths on the machine these numbers were measured on. To reuse them without editing: `EMBER_QWEN36_DIR`, `EMBER_QWEN36_MTP_DIR`, `EMBER_LLAMA_SERVER_QWEN36`, `EMBER_MODEL_DIR` and `EMBER_LLAMA_SERVER` override those defaults, and `-Model` / `-Draft` / `-Exe` override both.

---

## Why this exists

Polaris (GCN 4th gen) has no ROCm support and no INT8 dot-product instructions. Every guide assumes you either have enough VRAM for the whole model or you are out of luck:

| Hardware | Config | Decode |
|---|---|---|
| Radeon Pro 580 8 GB (Polaris) | Q4_K_M, `ncmoe 35`, Metal | 9.83 tok/s |
| RX 480 4 GB | Q4_K_M, `ncmoe 48` | 3.41 tok/s |
| RX 7800 XT 16 GB (RDNA3, 576 GB/s) | Q4_K_M, layer offload | ~13 tok/s |
| **RX 590 GME 8 GB (this repo)** | **Q4_K_M + 4096 MB expert cache + MTP** | **22.5 tok/s** |
> Third-party rows come from community benchmark submissions collected by [ToshLLM](https://toshllm.com/es/benchmarks/model/qwen3-coder-30b-a3b) and [RunLLMLocal](https://runllmlocal.com/model/qwen3-30b-a3b/). They ran Qwen3-Coder-30B-A3B (128 experts) with different prompts and engines, so they indicate order of magnitude, not a controlled comparison. Only the RX 590 row is measured here.

The 7800 XT has 2.25× the memory bandwidth of the RX 590 and is still slower, because it offloads whole transformer layers instead of individual experts. That is the entire point of Ember: **on a small-VRAM card, how you split the model matters more than how fast the card is.**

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

### The Q4 line, measured separately

Different protocol — `eval_zh.txt` (1,144 prompt tokens, 200 generated), `temp 0`, MTP draft q4_0, `-fa on`, `-ctk/-ctv q4_0`, 8K context. Cache and ubatch are the only things that vary, so the rows compare cleanly against each other but **not** against the 5,283-token table above.

| Build | Cache | ubatch | Decode | Prefill | PPL |
|---|---|---|---|---|---|
| Q4_K_M, untouched | 4096 | 512 | 22.18 | 164 | 6.7609 ± 0.544 |
| **Q4_K_M, untouched** | **4096** | **256** | **22.50 / 22.59** | 92 | same file |
| Q4DENSE5 (dense → q5_0/q5_1) | 4864 | 512 | **24.29** | 121 | 6.8596 ± 0.551 |
| Q6DENSE (dense → q6_K) | 4096 | 512 | 20.36 | — | not run |

Rows 1–2 are the same file: **ubatch 256 is worth +1.6% for free**, and costs prefill throughput. Row 3 is the +15% figure, and it buys that with 1.5% perplexity. Row 4 is the counter-example that explains the whole dense-tensor story below.

4096 MB is a hard ceiling for the untouched model — 4608 fails to allocate at `-ub 512`, at `-ub 256`, and at `-c 4096`. The failing allocation is 763 MB, and Q4DENSE5 only fits 4864 because it is 0.63 GiB smaller.

---

## The three things that actually matter

Everything else in this repo is detail. These three moves produced almost all of the gain.

### 1. Expert-level offload, not layer-level

`-cmoe` (`--cpu-moe`) keeps **all** expert tensors in system RAM; `-ncmoe N` offloads only the experts of the first N layers. Either way the active experts are paged into VRAM on demand through a fixed-size cache (`--moe-cache-mib`). Because a 35B-A3B model only touches ~3B parameters per token, the PCIe traffic is a fraction of what whole-layer offload would cost.

The ceiling is not a property of the card — it moves with the file. Measured here: **4096 MB on stock Q4_K_M** (4608 fails to allocate), **4864 MB on Q4DENSE5**, **3840 MB on MIX2** (4352 measures slower, 4608 is out of device memory). The 3840 figure that older write-ups quote came from a sweep predating the ubatch-256 and dense-requant work; treat any single number as belonging to one file at one ubatch, not to Polaris in general.

### 2. Move `token_embd` off the GPU

The token embedding matrix is only touched for a single row lookup during decode, but sits fully resident in VRAM. Relocating it to CPU with `-ot 'token_embd\.weight=CPU'` costs almost nothing and frees ~180 MB — enough for one more cache step, worth **+1.8%** in the sweep that found it (3584 → 3840 MB; later sweeps reached 4096 at ubatch 256).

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

## Why the dense tensors have to stay Q8_0

The obvious move on a VRAM-starved card is to shrink the 1.9 GiB of non-expert weights: stock Q4_K_M ships them at Q8_0, while every published recipe uses Q6_K there. It costs 432 MiB, it is the single largest per-token read, and it looks free.

It is not. The Vulkan backend prints the device's feature set on every start:

```
fp16: 0 | bf16: 0 | fp4: 0 | int dot: 0 | matrix cores: none
```

Polaris under the AMD proprietary driver exposes **no integer dot product and no fp16 arithmetic**. There is no DP4A path and no half-rate fp16 path. Every quantized matvec therefore runs `dequantize4()` in fp32 and then fp32 FMA, which makes the dense path **limited by dequantization ALU, not by bandwidth**. Measured, same protocol, same cache:

| Dense type | bpw | Size | Dequant work | Decode |
|---|---|---|---|---|
| Q8_0 (stock) | 8.5 | 1.9 GiB | one multiply per weight, no bit packing | **22.18** |
| Q5_1 / Q5_0 | 6.0 / 5.5 | 1.27 GiB | nibble unpack + min | 22.51 at equal hit rate |
| Q6_K | 6.56 | 1.47 GiB | 6-bit unpack inside 256-weight superblocks | **20.36** |
| Q4_0 | 4.5 | 1.03 GiB | nibble unpack | PPL 7.375, rejected |

Q8_0 is the **fastest** dense format on this card despite being the largest, because its dequantization is a single multiply. Q6_K saves 432 MiB and loses 8.2%.

That also explains why the Q4DENSE5 build's +15% does not come from the format: at equal hit rate it is worth +0.7 ms/token. All the gain is the 0.63 GiB it frees for cache slots, which lifts the hit rate from 81.8% to 84.9% and drops the upload from 91 to 76 MiB/token.

If you build DENSE5 yourself, `scripts/requant_dense.py` streams the GGUF, copies all 120 expert tensors byte for byte, and requantizes only the dense ones. `scripts/dense-q6k.types.txt` does the same through stock `llama-quantize --tensor-type-file`; it works because `llama-quant.cpp` skips tensors whose current type already equals the target (`bool quantize = cur_type != new_type;`), so the experts are copied rather than round-tripped. The Q6_K output is kept in the repo only as the measured counter-example.

---

## Accuracy vs. speed

Smaller is not automatically faster on this card — a smaller model fits more experts in the expert cache, but a lower bit width also lowers speculative acceptance (measured: 0.737 on MIX2, 0.551 with every expert remote).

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
| **Stock Q4_K_M (baseline)** | **19.13 GB** | ~2.5 GB | **24 GB minimum, 32 GB comfortable** |
| Q4DENSE5 | 18.5 GB | ~2.5 GB | 24 GB minimum, 32 GB comfortable |
| MIX3 | 14.25 GB | ~2.5 GB | 20 GB minimum, 24 GB comfortable |
| MIX2 (optional) | 11.21 GB | ~2.5 GB | 16 GB works, 24 GB comfortable |

Going from 64 GB to 32 GB would not change the tok/s figure — the expert cache lives in VRAM, and the weights are read sequentially. What extra RAM buys you is the ability to keep several quantizations on disk cache at once, and headroom if you also run a browser or an IDE.

The 64 GB configuration in this repo is simply what the workstation had. A 16 GB machine running MIX2 with a 3840 MB cache is projected to be the same speed, as long as nothing else is competing for memory; the Q4 baseline wants 24 GB because the file itself is 19 GB. That projection follows from the memory accounting above; it was not verified on 16 GB hardware.

---

## Quick start

### Get the model

This repository does not redistribute weights. You need a GGUF of Qwen3.6-35B-A3B in the same layout (40 layers, 256 experts, top-8, `ffn_{gate,up,down}_exps` tensor naming) plus the matching MTP draft head. Check the tensor names against the inventory in [docs/QUANT-RECIPE.md](docs/QUANT-RECIPE.md) first: if they differ, the method still applies but every regex has to be re-derived. The same approach works on Qwen3-30B-A3B and Qwen3-Coder-30B-A3B, which are mirrored more widely.

```powershell
# 1. Build llama.cpp with Vulkan (see docs/BUILD.md — Polaris needs a few workarounds)
# 2. Get the base model
#    Qwen3.6-35B-A3B-Q4_K_M.gguf  (~19 GB)
#    mtp-Qwen3.6-35B-A3B-Q4_0.gguf (draft head, ~1 GB)
# 3. Run it as it ships — this is the baseline, 22.5 tok/s at 4096 MB cache
.\scripts\serve-q4.ps1 -Profile lossless

# 4. Optional: requantize only the dense tensors, then run the 24.3 tok/s profile
python .\scripts\requant_dense.py path\to\Q4_K_M.gguf path\to\Q4DENSE5.gguf
.\scripts\serve-q4.ps1 -Profile fast-decode -Model path\to\Q4DENSE5.gguf
```

The server listens on `127.0.0.1:8080` with an OpenAI-compatible API.

To benchmark your own card:

```powershell
.\scripts\probe.ps1 -Model path\to\Qwen3.6-35B-A3B-Q4_K_M.gguf -Draft path\to\mtp.gguf -Cache 4096 -Tag baseline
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
| Dense tensors → Q6_K (`--tensor-type-file`, experts copied byte-exact) | 20.36 tok/s against 22.18 — −8.2% for 432 MiB |
| Dense tensors → Q4_0 | 18.24 GB, PPL 7.375 against 6.761 — rejected on quality |
| Q4_K shader: hoist activation loads out of the row loop | 24.31 against 24.29, inside noise; the compiler already commons them |
| Rows per workgroup for the standard-quant matvec, 2 → 4 | `vk::Queue::submit: ErrorDeviceLost`, reverted |
| MTP draft → Q2_K / Q3_K_M | 861 / 1000 MiB against 1011; the 248k-entry embedding dominates, so the saving is not worth touching it |
| `--moe-cache-cpu-share 0.25 / 0.5` on Q4 | 18.98 / 20.94 against 21.07 |
| Static hot-expert pinning (offline replay of a real trace) | Best possible static top-1811 set reaches 80.7% hit rate against 75.4% online; the ceiling is +1 point, not worth a rebuild |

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

About 25 ms is independent of the expert cache. That is why further shrinking the model yields diminishing returns.

It is also why this write-up does not claim a hard ceiling of 30 tok/s. What was measured is narrower: the three engine-level changes tried here — hoisting activation loads in the Q4_K matvec shader, changing rows per workgroup, and removing barriers — landed inside the noise or crashed the driver. On this stack, the obvious software levers are exhausted; that is not the same as proving no other route exists. A backend with integer dot products, a different attention kernel, or a larger cache enabled by a smaller dense footprint could all move the number.

---

## Repository layout

```
docs/
  HARDWARE.md          exact machine spec and why each part matters
  RESULTS.md           full benchmark matrix, all configurations
  QWEN4-BASELINE.md    the Qwen4 matrix, vision work points, and the indexer patch
  MAIN-RESULTS.md      the three deliverables and their numbers on one page
  Q36-VS-Q4.md         Qwen3.6 vs Qwen4 on one binary: decode, cache counters, routing
  QUANT-RECIPE.md      how to build MIX2 / MIX3, with the two pitfalls
  Q4DENSE5-recipe.md   the dense-only requant, written up on its own
  BUILD.md             compiling llama.cpp Vulkan on Windows + Polaris
  WHY-NOT-STRATA.md    analysis of why deeper memory tiering does not help here
scripts/
  quantize_mix.ps1     build a mixed-precision GGUF
  requant_dense.py     requantize only the dense tensors, experts copied byte-exact
  dense-q6k.types.txt  --tensor-type-file for the Q6_K counter-example
  start_qwen_mix.ps1   tuned launcher
  serve-q4.ps1         Q4 launcher, three profiles (fast-decode / fast-prefill / lossless)
  serve-qwen4.ps1      Qwen4 launcher
  bench-qwen4.ps1      Qwen4 benchmark harness, text and image
  probe.ps1            single-configuration benchmark harness
  probe_trace.ps1      the same, with cache-trace capture and cache-size mapping
  gguf_probe.py        read a GGUF header: expert count, router tensors, layer types
  moe_trace_compare.py concentration and LRU hit rate from a cache trace
patches/
  0001-repack-q2K-enable-avx2.patch
  0002-vulkan-fp32-lightning-indexer.patch
benchmarks/
  README.md            measurement protocol
  corpus/eval_zh.txt   the text used for the perplexity numbers
  corpus/eval_en.txt   the English half of the same protocol
  corpus/ppl_mix.txt   the second corpus used for all Q4 perplexity runs
  perplexity/*.log     raw llama-perplexity output for every build quoted here
  traces/*.mct         routing traces, 200 tokens each, both models, cache 4608
```

---

## What transfers to the next model

Qwen3.6-35B-A3B was the model Ember was built around; Qwen4 is measured above and is now
the second deliverable. Starting a new model from this protocol rather than from flags is
what made Qwen4 take an afternoon instead of a week.

What carried over unchanged:

- **Expert-level offload with a fixed VRAM cache.** Hit rate is what sets decode speed; everything else is detail. Budget the cache before touching anything else.
- **Measure speculative acceptance first.** Step time and accepted length multiply, so a change that helps one and hurts the other is easy to misread.
- **The `int dot: 0` / `fp16: 0` constraint.** Every quantization decision has to be validated in tokens/s. Smaller is routinely slower on this card, and the dense-tensor section above is the proof.

What had to be re-derived: the pre-tokenizer (a newer llama.cpp), the tensor inventory and
every regex in the quant recipe, the cache ceiling (a function of file size and KV shape,
not a constant), the bytes per expert slot, and one engine assumption — the lightning
indexer's fp16 requirement, which `patches/0002` removes.

---

## Limitations

- **Single machine, single model family.** Every tuning number comes from one RX 590 GME. The *method* (expert-level offload + custom expert quantization + MTP) should transfer to other Polaris cards and to other MoE models, but the specific cache ceiling (4096 MB on stock Q4_K_M, 4864 MB on the dense-requant build) will not.
- **Quality is one perplexity number.** No MMLU, no code benchmark, no human comparison. Perplexity on one Chinese corpus cannot tell you whether MIX2 will fail your specific task, only that it is measurably further from the reference than MIX3.
- **The host CPU is part of the measurement.** With `-cmoe`, prefill computes every expert on the CPU and decode computes every cache miss there. This machine is a 4-core Xeon E-2174G with DDR4-2667; more cores or memory bandwidth should move prefill and part of decode, but no second host was tested. See [docs/RESULTS.md](docs/RESULTS.md#what-the-host-cpu-caps).
- **Windows only.** The scripts are PowerShell. The llama.cpp flags are identical on Linux; only the launcher needs porting.
- **Qwen3.6-35B-A3B is a specific community model.** Tensor names in the quantization recipe (`ffn_*_exps.weight`) match its GGUF layout. Other architectures need the pattern adjusted.

---

## License

MIT. See [LICENSE](LICENSE).

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Vulkan backend compiled from source against Vulkan SDK 1.x with MSVC 14.44.
