<#
.SYNOPSIS
    Start llama-server on the dense-requantized Q4 model with the measured best settings.

.DESCRIPTION
    Both profiles were measured on 2026-12-04 with eval_zh (1144 prompt tokens,
    200 generated), temperature 0, MTP draft Q4_0; see docs/RESULTS.md.

      fast-decode    cache 4864 / ub 512    24.29 tok/s decode, 121 tok/s prefill
      fast-prefill   cache 4352 / ub 2048   22.61 tok/s decode, 164 tok/s prefill
      lossless       cache 4096 / ub 256    22.50 tok/s decode,  92 tok/s prefill
                     (untouched Q4_K_M: no tensor rewritten, but the KV cache is q4_0
                     and there is no fp16 on this GPU, so output is not bit-identical)

    The first two profiles use Q4DENSE5: all 17.3 GiB of Q4_K experts byte-exact, only
    the Q8_0 dense tensors requantized to Q5_0/Q5_1 (PPL 6.76 -> 6.86 on the same corpus).
    lossless uses the original file; its dense tensors must stay Q8_0, because that is the
    cheapest format to dequantize on this GPU (no integer dot, no fp16 - see RESULTS.md).

.EXAMPLE
    .\serve-q4.ps1 -Profile fast-prefill -Context 32768
#>
[CmdletBinding()]
param(
    [ValidateSet('fast-decode', 'fast-prefill', 'lossless')][string]$Profile = 'fast-decode',
    [int]$Context = 8192,
    [int]$Port = 8080,
    [int]$Threads = 4,
    [string]$ModelDir = $(if ($env:EMBER_QWEN36_DIR) { $env:EMBER_QWEN36_DIR } else { 'C:\Users\123\Desktop\workbuddy\大模型部署\models\qwen3.6-35b-a3b' }),
    [string]$DraftDir = $(if ($env:EMBER_QWEN36_MTP_DIR) { $env:EMBER_QWEN36_MTP_DIR } else { 'C:\Users\123\Desktop\workbuddy\大模型部署\models\qwen3.6-35b-a3b-mtp' }),
    [string]$Model,
    [string]$Draft,
    # The Qwen3.6 numbers were measured on this build (the Qwen4 results need build-vk-master).
    [string]$Exe = $(if ($env:EMBER_LLAMA_SERVER_QWEN36) { $env:EMBER_LLAMA_SERVER_QWEN36 } else { 'C:\dev\build-vk\bin\llama-server.exe' })
)

$ErrorActionPreference = 'Stop'

if (-not $Model) { $Model = Join-Path $ModelDir 'Qwen3.6-35B-A3B-Q4DENSE5.gguf' }
if (-not $Draft) { $Draft = Join-Path $DraftDir 'mtp-Qwen3.6-35B-A3B-Q4_0.gguf' }

# Fail with the flag that fixes it, not with a 19 GB load attempt on a path that
# only exists on the machine the numbers were measured on.
if (-not (Test-Path -LiteralPath $Model)) { throw "model not found: $Model - set EMBER_QWEN36_DIR or pass -Model" }
if (-not (Test-Path -LiteralPath $Draft)) { throw "draft model not found: $Draft - set EMBER_QWEN36_MTP_DIR or pass -Draft" }
if (-not (Test-Path -LiteralPath $Exe))   { throw "llama-server not found: $Exe - set EMBER_LLAMA_SERVER_QWEN36 or pass -Exe" }

# lossless runs the untouched Q4_K_M; dense tensors stay Q8_0 because that is the
# cheapest format to dequantize on this GPU (no int dot, no fp16, see RESULTS.md)
if ($Profile -eq 'lossless' -and -not $PSBoundParameters.ContainsKey('Model') -and -not $PSBoundParameters.ContainsKey('ModelDir')) {
    $Model = Join-Path $ModelDir 'Qwen3.6-35B-A3B-Q4_K_M.gguf'
}

$cache, $ub = switch ($Profile) {
    'fast-decode' { 4864, 512 }
    'fast-prefill' { 4352, 2048 }
    'lossless' { 4096, 256 }
}

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'

$args = @(
    '-m', $Model
    '-c', $Context
    '-ngl', '99'
    '-cmoe'
    '--moe-cache-mib', $cache
    '-fa', 'on'
    '-ctk', 'q4_0'
    '-ctv', 'q4_0'
    '-t', $Threads
    '-ub', $ub
    '-b', $ub
    '-np', '1'
    '-lm', 'none'
    '-md', $Draft
    '--spec-type', 'draft-mtp'
    '--spec-draft-n-max', '2'
    '--spec-draft-ngl', 'all'
    '--host', '127.0.0.1'
    '--port', $Port
    '-ot', 'token_embd\.weight=CPU'
)

Write-Host ("profile   : {0} (cache {1} MiB, ub {2})" -f $Profile, $cache, $ub)
Write-Host ("model     : {0}" -f (Split-Path $Model -Leaf))
Write-Host ("endpoint  : http://127.0.0.1:{0}" -f $Port)

& $Exe @args
