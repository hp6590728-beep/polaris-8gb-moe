# Measurement protocol

Every number in this repository comes from the same procedure. If you are comparing your card against these results, follow it exactly — the differences between reasonable-looking protocols are larger than most tuning gains.

## Fixed conditions

| Parameter | Value | Why |
|---|---|---|
| Prompt | 5,283 Chinese tokens | Long enough to exercise expert routing, short enough to iterate |
| `n_predict` | 96 | Below that, warm-up noise dominates |
| `temperature` | 0 | Deterministic |
| `seed` | 42 | Reproducible sampling |
| `cache_prompt` | false | Prevents prefix reuse from masking the real prefill cost |
| `ignore_eos` | true | Guarantees the full 96 tokens |
| KV cache | q4_0 / q4_0 | Matches the shipped configuration |
| `-fa` | on | Flash attention path |

Prompt file: any consistent UTF-8 Chinese text around 5,000 tokens. Content matters — speculative acceptance varies with text, and throughput has been observed to swing 26–30 tok/s across prompts at identical settings. **Always compare runs on the same prompt.**

## What is measured

Server-native timings from `/completion`:

- `prompt_per_second` — prefill
- `predicted_per_second` — decode
- `predicted_ms / predicted_n` — per-token latency

Not measured externally. Wall-clock timing includes HTTP overhead and is systematically lower.

Speculative acceptance and mean accepted length are only written to the server log on flush, so the harness reads them from there rather than from the API response.

## Repeatability

On this machine, identical runs vary by **1–2%**. Anything below that is noise.

Rules applied throughout:

1. Every headline number was run at least twice.
2. Paired comparisons (A/B) were interleaved, not run in separate sessions.
3. A configuration was only called "better" if the gain exceeded 2% and reproduced.
4. Single-run results are marked as such in the tables.

Thermal state matters on a 175 W card. Consecutive long runs drift downward; allow a minute between heavy tests.

## Memory reporting

Peak VRAM comes from the server's own allocation log, not from a sampling tool, so it reflects what the backend actually reserved rather than instantaneous usage. Load failures (`unable to allocate Vulkan0 buffer`, `ErrorOutOfDeviceMemory`) are reported as they occur, not retried with smaller settings.

## Adding your own results

```powershell
.\scripts\probe.ps1 -Model <model> -Draft <draft> -Cache 3840 `
    -PromptFile .\prompt_zh.txt -Tag mycard-3840
```

Record: card model, VRAM, driver version, llama.cpp commit, cache size, and whether the result reproduced. A single run from an unknown commit is not comparable to the tables here.

## Perplexity

`corpus/eval_zh.txt` is a 2,038-character Chinese technical text about battery ageing, written for this repository so that it can be redistributed. The first 1,024 tokens are scored (`-c 512 --chunks 2`); anything shorter than 1,024 tokens is rejected by `llama-perplexity` at this context size.

```powershell
llama-perplexity -m <model>.gguf -f benchmarks/corpus/eval_zh.txt -c 512 --chunks 2 -t 4
```

Use the same file and the same context size for every build you compare. Perplexity is deterministic for a fixed file and model, so a single run is enough; the ± figure printed by the tool is a per-chunk standard error, not run-to-run noise.