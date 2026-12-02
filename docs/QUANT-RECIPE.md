# Custom mixed-precision quantization

Stock `llama-quantize` applies one recipe to the whole model. On a small-VRAM card running a MoE model, that recipe is wrong: it spends its precision budget on tensors that are never re-read during decode, while the tensors that actually dominate PCIe traffic stay oversized.

This document explains how to build a per-tensor recipe, using Qwen3.6-35B-A3B as the worked example.

## 1. Find out what the file actually contains

Do not assume. Parse the GGUF header — it is a few hundred bytes, no need to load 19 GB.

```python
# gguf_types.py — print tensor types without loading data
import struct, collections, sys

path = sys.argv[1]
f = open(path, 'rb')
f.read(4)                                        # magic
f.read(4)                                        # version
n_tensors = struct.unpack('<Q', f.read(8))[0]
n_kv      = struct.unpack('<Q', f.read(8))[0]

SZ = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
T  = {0:'f32', 1:'f16', 2:'q4_0', 3:'q4_1', 6:'q5_0', 7:'q5_1', 8:'q8_0',
      9:'q8_1', 10:'q2_K', 11:'q3_K', 12:'q4_K', 13:'q5_K', 14:'q6_K',
      15:'q8_K', 19:'iq1_s', 20:'iq4_nl', 23:'iq4_xs', 30:'bf16'}

def rstr():
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8', 'replace')

for _ in range(n_kv):
    rstr()
    t = struct.unpack('<I', f.read(4))[0]
    if t == 8:
        rstr()
    elif t == 9:
        at = struct.unpack('<I', f.read(4))[0]
        n  = struct.unpack('<Q', f.read(8))[0]
        if at == 8:
            for _ in range(n): rstr()
        else:
            f.read(n * SZ[at])
    else:
        f.read(SZ[t])

hist = collections.Counter()
for _ in range(n_tensors):
    name = rstr()
    nd   = struct.unpack('<I', f.read(4))[0]
    dims = struct.unpack('<%dQ' % nd, f.read(8 * nd))
    tt   = struct.unpack('<I', f.read(4))[0]
    f.read(8)                                    # offset
    hist[(name, T.get(tt, str(tt)))] += 1

for (name, t), n in sorted(hist.items()):
    print(f'{name:45s} {t:8s} x{n}')
```

Two mistakes are easy to make and both produce garbage output:

- GGUF value types are not all 4 bytes. `uint64`/`int64`/`float64` are 8, `uint8`/`int8`/`bool` are 1.
- Strings are `uint64` length + bytes, and arrays of strings must be walked element by element.

If you get a `MemoryError` or an implausible tensor count, the KV parser is misaligned — fix the widths before trusting any output.

## 2. Read the actual result

For Qwen3.6-35B-A3B Q4_K_M (733 tensors, 19.13 GB):

| Tensor | Actual type | Total size |
|---|---|---|
| `ffn_{gate,up,down}_exps.weight` | q4_K | **16.9 GB** |
| `attn_q/k/v/output.weight` | q4_K (attn_v is q8_0) | ~1.7 GB |
| `output.weight` | **q8_0** | 0.33 GB |
| `token_embd.weight` | **q4_K** | 0.18 GB |
| `ffn_*_shexp.weight` | q8_0 | 0.32 GB |

Two things stand out:

1. **88% of the file is expert weights.** Any recipe that leaves experts at 4.5 bit cannot meaningfully shrink the model.
2. **`output` is q8_0 and `token_embd` is q4_K** — not q6_K as commonly assumed for `Q4_K_M`. Optimizing the wrong tensor wastes a quantization pass.

## 3. Build the recipe

The rule is simple: compress the experts (they dominate size and PCIe traffic), keep everything else at 4 bit or better (attention accuracy and the output head matter more than 400 MB).

```powershell
llama-quantize --allow-requantize --pure `
  --tensor-type 'ffn_.*_exps\.weight=q3_K' `
  --output-tensor-type q4_0 `
  --token-embedding-type q4_0 `
  Qwen3.6-35B-A3B-Q4_K_M.gguf `
  Qwen3.6-35B-A3B-MIX3.gguf `
  Q4_K_M
```

Swap `q3_K` for `q2_K` to get MIX2.

Measured output:

| Preset | Expert type | Result | BPW |
|---|---|---|---|
| mix3 | q3_K | 14.25 GB | 3.53 |
| mix2 | q2_K | 11.21 GB | 2.78 |

## 4. Pitfall one: `--pure` is not optional

Without `--pure`, the target type (`Q4_K_M`) re-applies its built-in mixed rules on top of your overrides. For this model that rule re-quantizes the remaining q4_K attention tensors (`attn_q`, `attn_k`) to q6_K. `attn_v` and `output.weight` are already q8_0 in this file and are not affected.

The result: `quant size = 20050.67 MiB` — **larger than the 19,580 MiB input**, slower, and with the expert compression you asked for barely visible in the total.

`--pure` disables the mixed rules and applies your per-tensor overrides literally, with the base type as fallback.

Check the two log lines before trusting a build:

```
llama_model_quantize_impl: model size  = 19580.60 MiB ( 4.7389 BPW)
llama_model_quantize_impl: quant size  = 14586.22 MiB ( 3.5302 BPW)
```

If `quant size` is not clearly smaller than `model size`, something in the recipe is upgrading tensors and the build is not what you think it is.

## 5. Pitfall two: detached process, or you get a broken file

Quantizing 19 GB takes 3–9 minutes. If the parent shell is killed mid-run (CI timeout, terminal closed, agent tool timeout), `llama-quantize` is terminated while the GGUF header is still unflushed, leaving a file of the correct apparent size that fails to load:

```
E gguf_init_from_reader: invalid magic characters: '????', expected 'GGUF'
```

The file looks complete — same byte count as a good build — but the first four bytes are zeros.

Run it detached:

```powershell
$args = @(
  '--allow-requantize','--pure',
  '--tensor-type','ffn_.*_exps\.weight=q2_K',
  '--output-tensor-type','q4_0',
  '--token-embedding-type','q4_0',
  $input, $output, 'Q4_K_M'
)
Start-Process -FilePath 'llama-quantize.exe' -ArgumentList $args `
  -NoNewWindow -PassThru -RedirectStandardError "$env:TEMP\quant.err"
```

Then poll for process exit rather than blocking. Verify the header afterwards:

```powershell
$bytes = [IO.File]::ReadAllBytes($output)
[System.Text.Encoding]::ASCII.GetString($bytes, 0, 4)
# must print: GGUF
```

## 6. Adapting to other models

The `--tensor-type` argument takes a regex matched with `std::regex_search`, i.e. an unanchored substring match, not a full-name match. `ffn_.*_exps\.weight` therefore also fires on any tensor name containing that fragment. On this model it hits exactly the 120 expert tensors and nothing else — `_shexp` (shared experts), the router gates, and the dense FFN all use different names — but always print the matched list before committing to a 20-minute quantization run. Anchor it explicitly if you are unsure: `^blk\.\d+\.ffn_.*_exps\.weight$` matches the expert tensors and nothing else on this model.

| Architecture family | Expert tensor pattern |
|---|---|
| Qwen MoE (`Qwen3*-*B-A3B`) | `ffn_.*_exps\.weight` |
| Mixtral-style (GGUF) | `ffn_(gate\|up\|down)_exps\.weight` — HF-side names (`ffn.experts.N.w1`) are rewritten during conversion, so match the GGUF names |
| DeepSeek-style MoE | `ffn_.*_exps\.weight` (check for `_shexp` shared experts) |

A quick way to validate: after quantizing, re-run `gguf_types.py` on the output and confirm the experts changed type and nothing else did.

## 7. Does low-bit expert quantization hurt quality?

Measured, narrowly. `llama-perplexity` from the pinned commit, CPU backend, `-c 512 --chunks 2` over the first 1,024 tokens of [`benchmarks/corpus/eval_zh.txt`](../benchmarks/corpus/eval_zh.txt):

| Build | Expert type | PPL | vs Q4_K_M |
|---|---|---|---|
| Q4_K_M | q4_K | **5.96** ± 0.54 | — |
| MIX3 | q3_K | 6.58 ± 0.61 | +10.4% |
| MIX2 | q2_K | 7.13 ± 0.68 | +19.5% |

So the real trade is +19.5% perplexity for +13.4% throughput (21.94 → 24.87 tok/s). If a wrong number is expensive in your use case, MIX3 is the better point on that curve: it gives back about half the perplexity for a third of the speed gain (+4.6% versus +13.4%).

Caveats, stated plainly: one corpus, one language, 1,024 tokens, single run, and the MIX3/MIX2 error bars overlap. Perplexity is not task accuracy — it measures surprise on prose, not whether a reasoning step or a code line comes out right. Full notes are in [`RESULTS.md`](RESULTS.md).

Run the same check on your own text before committing to a build — it costs about 30 seconds per model on four CPU threads:

```powershell
llama-perplexity -m Qwen3.6-35B-A3B-MIX2.gguf -f your_text.txt -c 512 --chunks 2 -t 4
```