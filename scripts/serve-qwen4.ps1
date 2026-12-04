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
    Expert cache in MiB (--moe-cache-mib). The budget is ~8 GB minus ~2.5 GB of
    dense weights minus KV/state, so 4096-4608 is the plausible range; sweep it.

.PARAMETER MTP
    Draft tokens per step. 0 disables the head (`-md` is then not passed).

.EXAMPLE
    .\serve-qwen4.ps1 -Cache 4608 -UBatch 256 -MTP 2
#>
[CmdletBinding()]
param(
    [int]$Context = 8192,
    [int]$Port = 8080,
    [int]$Threads = 4,
    [int]$Cache = 4096,
    [int]$UBatch = 512,
    [int]$Batch = 2048,
    [int]$MTP = 2,
    [ValidateSet('q4_0', 'q8_0', 'f16')][string]$KVType = 'q4_0',
    [string]$Model = 'C:\Users\123\Desktop\models\qwen4\Qwen4-35B-A3B-Q4_K_M.gguf',
    [string]$Draft = 'C:\Users\123\Desktop\models\qwen4\mtp-Qwen4-35B-A3B-Q4_K_M.gguf',
    [string]$Exe = 'C:\dev\build-vk\bin\llama-server.exe',
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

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
$args += $ExtraArgs

Write-Host ("model     : {0}" -f (Split-Path $Model -Leaf))
Write-Host ("draft     : {0} (MTP {1})" -f $(if ($MTP -gt 0) { Split-Path $Draft -Leaf } else { 'disabled' }), $MTP)
Write-Host ("cache     : {0} MiB   ub {1}   ctx {2}   kv {3}" -f $Cache, $UBatch, $Context, $KVType)
Write-Host ("endpoint  : http://127.0.0.1:{0}" -f $Port)

& $Exe @args
