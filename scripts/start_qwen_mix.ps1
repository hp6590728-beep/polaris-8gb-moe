<#
.SYNOPSIS
    Launch llama-server with the tuned configuration for Polaris + MoE.

.DESCRIPTION
    Wraps the flags that actually mattered on an RX 590 GME:

      -cmoe + --moe-cache-mib   expert-level offload with a fixed VRAM pool
      -ot token_embd=CPU        frees ~180 MB, lets the pool grow
      --spec-type draft-mtp     speculative decoding (~2.5 tokens per forward)
      -fa on -ctk/-ctv q4_0     quantized KV, keeps the cache in VRAM

    The cache size is the one number you must retune per card. Start at 3584 and
    bisect upward; overshooting fails at load, not at runtime.

.PARAMETER Model
    Main GGUF. Stock Q4_K_M or a quantize_mix.ps1 build.

.PARAMETER Draft
    MTP draft head GGUF. Omit to run without speculative decoding: every forward pass then yields one token, and the measured gain disappears (see docs/RESULTS.md).

.PARAMETER Cache
    Expert cache size in MiB. 3840 was the ceiling on an 8 GB Polaris card.

.PARAMETER UBatch
    Physical batch size. The defaults (512/2048) are what every number in
    docs/RESULTS.md was measured at. Raising both to 2048 is worth +22% prefill on
    a 788-token prompt and +30% on a 2,239-token one, changes nothing measurable on
    decode, and does nothing once the prompt is long enough that attention
    dominates. See the batching sweep in docs/RESULTS.md before changing it.

.PARAMETER Batch
    Logical batch size. Must be >= UBatch: llama.cpp clamps the ubatch down to the
    batch size without warning (src/llama-context.cpp:351).

.EXAMPLE
    .\start_qwen_mix.ps1 -Model D:\models\MIX2.gguf -Draft D:\models\mtp-Q4_0.gguf

.EXAMPLE
    .\start_qwen_mix.ps1 -Model D:\models\Q4_K_M.gguf -Draft D:\models\mtp.gguf -Cache 3584 -Context 16384
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$Model,

    [string]$Draft,

    [int]$Cache = 3840,

    [int]$Context = 8192,

    [int]$Threads = 4,

    [int]$UBatch = 512,

    [int]$Batch = 2048,

    [int]$Port = 8098,

    [string]$HostAddress = '127.0.0.1',

    [int]$DraftN = 2,

    [string]$Exe = 'llama-server.exe',

    [switch]$KeepTokenEmbeddingOnGPU,

    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

$Model = (Resolve-Path -LiteralPath $Model).Path
if ($Draft) { $Draft = (Resolve-Path -LiteralPath $Draft).Path }

$server = (Get-Command $Exe -ErrorAction SilentlyContinue).Source
if (-not $server) {
    $local = Join-Path $PSScriptRoot '..\bin\llama-server.exe'
    if (Test-Path -LiteralPath $local) {
        $server = (Resolve-Path -LiteralPath $local).Path
    } else {
        throw @"
llama-server.exe not found.
  - Put it on PATH, or
  - pass -Exe C:\path\to\llama-server.exe, or
  - build it yourself: docs/BUILD.md (Vulkan, Windows).
The pinned commit in this repo is bf062c60187c94a50aa292ed79fda3e1f0e03ab1.
"@
    }
}

# Polaris is stable on the graphics queue in this build.
$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'

$args = @(
    '-m', $Model
    '-c', $Context
    '-ngl', '99'
    '-cmoe'
    '--moe-cache-mib', $Cache
    '-fa', 'on'
    '-ctk', 'q4_0'
    '-ctv', 'q4_0'
    '-t', $Threads
    '-ub', $UBatch
    '-b', $Batch
    '-np', '1'
    '-lm', 'none'
    '--host', $HostAddress
    '--port', $Port
)

if (-not $KeepTokenEmbeddingOnGPU) {
    # Decode only does a row lookup here; keeping the matrix in VRAM wastes the
    # space the expert cache needs more.
    $args += @('-ot', 'token_embd\.weight=CPU')
}

if ($Draft) {
    $args += @(
        '-md', $Draft
        '--spec-type', 'draft-mtp'
        '--spec-draft-n-max', $DraftN
        '--spec-draft-ngl', 'all'
    )
}

$args += $ExtraArgs

Write-Host "llama-server"
Write-Host "  model  : $Model"
if ($Draft) { Write-Host "  draft  : $Draft (n=$DraftN)" }
Write-Host "  cache  : $Cache MiB"
Write-Host "  context: $Context"
Write-Host "  batch  : ub $UBatch / b $Batch, $Threads threads"
Write-Host "  listen : http://${HostAddress}:$Port"
Write-Host ''

& $server @args
