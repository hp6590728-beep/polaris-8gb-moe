# Hardware

Everything in this repository was measured on one machine. This page documents it exactly, and explains which parts actually constrain throughput — because the answer is not the one most people expect.

## The machine

| Component | Model | Notes |
|---|---|---|
| Workstation | HP Z2 G4 Tower | 2018-era single-socket Xeon workstation |
| CPU | Intel Xeon E-2174G | 4 cores / 8 threads, 3.8 GHz base, 4.7 GHz turbo, 8 MB L3, Coffee Lake |
| RAM | 64 GB DDR4-2667 | 4 × 16 GB, dual channel |
| GPU | AMD Radeon RX 590 GME | Polaris 20, 2304 shaders, 8 GB GDDR5, 256-bit, 256 GB/s |
| GPU link | PCIe 3.0 x16 | 15.75 GB/s theoretical |
| OS | Windows 11 | |
| Backend | llama.cpp Vulkan, self-compiled | see [BUILD.md](BUILD.md) |

## Which parts matter

### VRAM capacity — the hard constraint

8 GB is the ceiling. The model does not fit, so the entire design is about *what* to keep resident. The budget at Q4_K_M looks like this:

| Item | VRAM | Resident? |
|---|---|---|
| Attention weights, all 40 layers | ~1.70 GB | yes — moving them costs a PCIe read per token |
| Output head (`output.weight`, q8_0) | ~0.33 GB | yes — needed every token |
| KV cache, 8K context, q4_0/q4_0 | ~0.40 GB | yes — offloading it drops throughput to 9.34 tok/s |
| Compute scratch buffers | ~1.0 GB | yes |
| MTP draft model | ~0.76 GB | yes — it is on the critical path |
| **Expert cache** | **3.84 GB** | **remainder** |
| Expert weights (total) | 16.9 GB | no — paged from RAM |

That 3.84 GB is the whole game. It is the number every other decision is tuned around.

### Memory bandwidth — the reason small builds are not automatically fast

256 GB/s is roughly a quarter of an RTX 3080 and less than half an RX 7800 XT. Every token reads the attention stack, the output head, and the KV cache from VRAM: about 2.5 GB per token at this context length, or ~10 ms at 256 GB/s.

This is why the Q1_0 build (4.95 GB, fits entirely in VRAM) still only reaches 17.3 tok/s: fitting in VRAM removes PCIe traffic but does nothing about the per-token VRAM read volume, and the lower bit width hurts speculative acceptance.

### PCIe 3.0 x16 — the other half of the cost

The experts that are not in the cache must arrive from system RAM. At MIX2 sizing (0.85 MB per expert, ~44% hit rate) that is roughly 152 MB per token, or ~9.7 ms at 15.75 GB/s.

PCIe generation is therefore a first-order performance factor on this class of machine. A PCIe 4.0 platform would cut that component in half; a PCIe 2.0 board would roughly double it.

### CPU — much less important than expected

The CPU does three jobs: run the un-cached expert *routing* logic, execute the MTP draft head's host-side work, and service the PCIe transfers. Four cores at 3.8 GHz is enough. Thread count beyond 4 was measured and did not help — 6 threads produced a compute error on this backend.

The CPU is not executing expert matmuls. Those stay on the GPU, which is the entire point of expert-level offload.

### System RAM capacity — the least important part

Detailed below, because it is the most common misconception.

## You do not need 64 GB

64 GB is what the workstation shipped with. It is not a requirement and it does not affect tok/s.

| Build | Weights on disk | Runtime overhead | Minimum RAM | Comfortable |
|---|---|---|---|---|
| MIX2 | 11.21 GB | ~2.5 GB | 16 GB | 24 GB |
| MIX3 | 14.25 GB | ~2.5 GB | 20 GB | 24 GB |
| Stock Q4_K_M | 19.13 GB | ~2.5 GB | 24 GB | 32 GB |
| Stock Q8_0 | ~36 GB | ~3 GB | 40 GB | 48 GB |

Why capacity barely matters:

1. **Weights are read sequentially, once per token, from page cache.** After the first pass the OS has them cached; the working set is bounded by the file size, not by total RAM.
2. **The expert cache lives in VRAM, not RAM.** Adding RAM does not enlarge it.
3. **Nothing is recomputed in RAM.** There is no CPU-side KV cache growth at these context lengths.

What extra RAM actually buys:

- Keeping several quantizations warm in page cache at once (useful when A/B testing).
- Headroom if you run a browser, IDE, or Docker alongside.
- The ability to load stock Q4_K_M at all — 19.13 GB plus overhead does not fit comfortably in 16 GB.

A 16 GB machine running MIX2 with a 3840 MB expert cache should reach the same throughput as this 64 GB machine, provided nothing else competes for memory. That specific comparison was not run on this hardware — it follows from the memory accounting above, not from a paired experiment, and is stated as such.

## Reproducing on other Polaris cards

| Card | VRAM | Bandwidth | Expected outcome |
|---|---|---|---|
| RX 470 4 GB | 4 GB | 224 GB/s | MIX2 only; expert cache ~1.5 GB, expect well under 15 tok/s |
| RX 480 / 570 4 GB | 4 GB | 224 GB/s | Same as above |
| RX 480 / 580 8 GB | 8 GB | 256 GB/s | Close to this repo; retune the cache ceiling, 4096 MB on stock Q4_K_M |
| RX 590 8 GB | 8 GB | 256 GB/s | Direct match |
| RX 590 GME 8 GB | 8 GB | 256 GB/s | This machine |

The cache size must be retuned per card — it is whatever is left after attention, KV, scratch, and the draft model. Use `--moe-cache-mib` and bisect; overshooting fails at load with `unable to allocate Vulkan0 buffer`, not at runtime.

## Cards that are not Polaris

The method transfers, the numbers do not. RDNA2/3 cards have INT8 dot-product instructions and 2–4× the bandwidth, so attention and output reads cost far less per token and the optimal cache size is much larger. A 16 GB card can hold a much bigger expert working set and does not need expert quantization as aggressive as MIX2.
