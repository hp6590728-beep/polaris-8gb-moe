<#
.SYNOPSIS
    Launch llama-server on Qwen4-35B-A3B Q4_K_M with the settings this card can hold.

.DESCRIPTION
    Qwen4 is not a drop-in replacement for Qwen3.6 on an 8 GB card. Three of its
    tensors do not fit anywhere near VRAM and must be pinned to the CPU explicitly:

      per_layer_token_embd   14.08 GB  (Q5_0, 160,003,584 x 128 n-gram table)
      token_embd             0.29 GB   (one row read per token)
      ffn_*_exps             ~18 GB    (kept in RAM by -cmoe, paged by --moe-cache-mib)

    Everything else — 81 BF16 hyper-connection mixers (0.69 GB), attention and
    Gated DeltaNet weights, the untied LM head and the MTP head — wants to stay
    resident, because it is re-read every token.

    Only 10 of the 40 layers keep a KV cache (the QSA layers); the 30 Gated
    DeltaNet layers carry a fixed f32 state (~2 MB each). That makes the KV type
    almost free compared with Qwen3.6: q8_0 costs ~2 MiB per 1K tokens here.

.PARAMETER Cache
    Expert cache in MiB (--moe-cache-mib). The card is full at ~7.3 GB, so the
    ceiling depends on context and ubatch: 4992 at 4k/ub128, 4608 at 4k/ub1024,
    4928 at 8k, 4864 at 16k, 4768 at 32k/ub128, 4096 at 32k/ub1024. One step above
    the ceiling does not fail to load - it collapses to ~10 tok/s, so keep a margin.

.PARAMETER MTP
    Draft tokens per step. 0 disables the head (`-md` is then not passed).
    Measured acceptance on Qwen4 is only ~49%, which does not pay for the
    991 MB the head takes away from the expert cache; leave it at 0.

.EXAMPLE
    .\serve-qwen4.ps1                       # 32k context, cache 4096, ub 1024, ~15.5 tok/s
.EXAMPLE
    .\serve-qwen4.ps1 -Context 4096 -Cache 4992 -UBatch 128   # ~15.8-16.0 tok/s
#>
[CmdletBinding()]
param(
    [int]$Context = 32768,
    [int]$Port = 8080,
    [int]$Threads = 3,
    [int]$Cache = 4096,
    [int]$UBatch = 1024,
    [int]$Batch = 2048,
    [int]$MTP = 0,
    [ValidateSet('q4_0', 'q8_0', 'f16')][string]$KVType = 'q4_0',
    [string]$ModelDir = $(if ($env:EMBER_MODEL_DIR) { $env:EMBER_MODEL_DIR } else { 'C:\Users\123\Desktop\workbuddy\大模型部署\models\qwen4' }),
    [string]$Model,
    [string]$Draft,
    [string]$Mmproj,
    [switch]$MmprojOnCpu,
    [string]$Exe = $(if ($env:EMBER_LLAMA_SERVER) { $env:EMBER_LLAMA_SERVER } else { 'C:\dev\build-vk-master\bin\llama-server.exe' }),
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

# Paths: -Model/-Draft win, then $ModelDir (default from EMBER_MODEL_DIR),
# then the names this repository was developed against.
if (-not $Model) { $Model = Join-Path $ModelDir 'Qwen4-35B-A3B-Q4_K_M.gguf' }
if (-not $Draft) { $Draft = Join-Path $ModelDir 'mtp-Qwen4-35B-A3B-Q4_K_M.gguf' }

# Fail with the flag that fixes it, not with a 33 GB load attempt on a path that
# only exists on the machine the numbers were measured on.
if (-not (Test-Path -LiteralPath $Model)) { throw "model not found: $Model - set EMBER_MODEL_DIR or pass -Model" }
if (-not (Test-Path -LiteralPath $Exe))   { throw "llama-server not found: $Exe - set EMBER_LLAMA_SERVER or pass -Exe" }

if ($Batch -lt $UBatch) { throw "Batch ($Batch) must be >= UBatch ($UBatch)" }

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'

$args = @(
    '-m', $Model
    '-c', $Context
    '-ngl', '99'
    '-cmoe'
    '--moe-cache-mib', $Cache
    '-fa', 'on'
    '-ctk', $KVType
    '-ctv', $KVType
    '-t', $Threads
    '-ub', $UBatch
    '-b', $Batch
    '-np', '1'
    '-lm', 'none'
    # -ot takes a comma-separated list; repeating the flag only keeps the last one.
    '-ot', 'token_embd\.weight=CPU,per_layer_token_embd\.weight=CPU'
    '--host', '127.0.0.1'
    '--port', $Port
)
if ($MTP -gt 0) {
    $args += @('-md', $Draft, '--spec-type', 'draft-mtp', '--spec-draft-n-max', "$MTP", '--spec-draft-ngl', 'all')
}
if ($Mmproj) {
    $args += @('--mmproj', $Mmproj)
    # the projector is 903 MB; keeping it on the CPU leaves the cache at ~4864
    if ($MmprojOnCpu) { $args += '--no-mmproj-offload' }
}
$args += $ExtraArgs

Write-Host ("model     : {0}" -f (Split-Path $Model -Leaf))
Write-Host ("draft     : {0} (MTP {1})" -f $(if ($MTP -gt 0) { Split-Path $Draft -Leaf } else { 'disabled' }), $MTP)
Write-Host ("cache     : {0} MiB   ub {1}   ctx {2}   kv {3}" -f $Cache, $UBatch, $Context, $KVType)
Write-Host ("endpoint  : http://127.0.0.1:{0}" -f $Port)

& $Exe @args
