<#
.SYNOPSIS
    Benchmark Qwen4 (text or image) against a fixed request and report what the server measured.

.DESCRIPTION
    Starts llama-server with an explicit argument set, waits for /health, sends one
    deterministic request, reads the server's own timings, then stops the process.

    Two request modes:
      text  - POST /completion with a plain prompt
      image - POST /v1/chat/completions with one image as a data: URI, so the
              vision tower actually runs and its cost shows up in prompt_ms

    Everything that changes a number (ctx, ub, batch, cache, KV type, MTP depth,
    tensor placement) is a parameter, so two runs are comparable only when those
    match.

.PARAMETER Image
    Path to the image used in image mode. Qwen4's projector is 768 px / patch 16,
    so a large photo becomes thousands of vision tokens; keep test images small.

.PARAMETER NoCmoe
    Drop -cmoe. Use together with -CpuMoeLayers when you want llama.cpp's own
    per-layer CPU expert placement instead of the expert cache.

.PARAMETER CpuMoeLayers
    Value for --n-cpu-moe: keep the experts of the first N layers on the CPU.

.EXAMPLE
    .\bench-qwen4.ps1 -Model M.gguf -Cache 4864 -Predict 200 -Tag base

.EXAMPLE
    .\bench-qwen4.ps1 -Model M.gguf -Mmproj mmproj.gguf -Image .\test.png -Cache 3072 -Tag vision
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Mmproj,
    [string]$Draft,
    [int]$Cache = 4864,
    [int]$Context = 4096,
    [int]$UBatch = 512,
    [int]$Batch = 2048,
    [int]$Predict = 200,
    [int]$MTP = 0,
    [ValidateSet('q4_0', 'q8_0', 'f16')][string]$KVType = 'q4_0',
    [int]$Threads = 8,
    [int]$Port = 8098,
    [string]$Tag = 'run',
    [string]$Exe = 'llama-server.exe',
    [string]$Prompt,
    [string]$Image,
    [switch]$PleOnCpu = $true,
    [switch]$MmprojOnCpu,
    [switch]$NoCmoe,
    [switch]$Think,
    [int]$CpuMoeLayers = -1,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

$Model = (Resolve-Path -LiteralPath $Model).Path
if ($Draft)  { $Draft  = (Resolve-Path -LiteralPath $Draft).Path }
if ($Mmproj) { $Mmproj = (Resolve-Path -LiteralPath $Mmproj).Path }
if ($Image)  { $Image  = (Resolve-Path -LiteralPath $Image).Path }

$server = (Get-Command $Exe -ErrorAction SilentlyContinue).Source
if (-not $server) { throw "llama-server.exe not found: $Exe" }

if (-not $Prompt) { $Prompt = '请用三百字说明，为什么在小显存显卡上，把专家张量放在内存、只把激活专家搬进显存，会比整层卸载更快。' }

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'

$log = Join-Path ([IO.Path]::GetTempPath()) ("bench_{0}_{1}.log" -f $Tag, (Get-Date -Format 'HHmmss'))

$args = @(
    '-m', $Model
    '-c', $Context
    '-ngl', '99'
    '-fa', 'on'
    '-ctk', $KVType
    '-ctv', $KVType
    '-t', $Threads
    '-ub', $UBatch
    '-b', $Batch
    '-np', '1'
    '-lm', 'none'
    '--host', '127.0.0.1'
    '--port', $Port
)

if (-not $NoCmoe) {
    $args += @('-cmoe', '--moe-cache-mib', $Cache)
}
if ($CpuMoeLayers -ge 0) { $args += @('--n-cpu-moe', $CpuMoeLayers) }

# -ot takes one comma-separated list; repeating the flag keeps only the last value.
$otList = @('token_embd\.weight=CPU')
if ($PleOnCpu) { $otList += 'per_layer_token_embd\.weight=CPU' }
$args += @('-ot', ($otList -join ','))

if ($Mmproj) {
    $args += @('--mmproj', $Mmproj)
    if ($MmprojOnCpu) { $args += '--no-mmproj-offload' }
}
if ($Draft -and $MTP -gt 0) {
    $args += @('-md', $Draft, '--spec-type', 'draft-mtp', '--spec-draft-n-max', "$MTP", '--spec-draft-ngl', 'all')
}
$args += $ExtraArgs

$quoted = $args | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }
$proc = Start-Process -FilePath $server -ArgumentList $quoted `
    -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"

try {
    $base = "http://127.0.0.1:$Port"
    $deadline = (Get-Date).AddMinutes(15)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { throw "server exited during load (code $($proc.ExitCode)); see $log.err" }
        try {
            $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw "server did not become ready in 15 minutes" }

    if ($Image) {
        $bytes = [IO.File]::ReadAllBytes($Image)
        $mime  = if ($Image -match '\.png$') { 'image/png' } else { 'image/jpeg' }
        $uri   = "data:$mime;base64," + [Convert]::ToBase64String($bytes)
        $body = @{
            model      = 'qwen4'
            messages   = @(@{
                role    = 'user'
                content = @(
                    @{ type = 'text'; text = $Prompt },
                    @{ type = 'image_url'; image_url = @{ url = $uri } }
                )
            })
            max_tokens  = $Predict
            temperature = 0
            seed        = 42
            stream      = $false
            # thinking is on by default in the chat template and eats the whole
            # token budget before any answer is emitted, so it is off unless asked
            chat_template_kwargs = @{ enable_thinking = [bool]$Think }
        } | ConvertTo-Json -Depth 8
        $r = Invoke-RestMethod -Uri "$base/v1/chat/completions" -Method Post -Body $body `
            -ContentType 'application/json' -TimeoutSec 1800
        $t = $r.timings
        $answer = $r.choices[0].message.content
    } else {
        $body = @{
            prompt = $Prompt; n_predict = $Predict; temperature = 0; seed = 42
            cache_prompt = $false; ignore_eos = $true; stream = $false
        } | ConvertTo-Json -Depth 4
        $r = Invoke-RestMethod -Uri "$base/completion" -Method Post -Body $body `
            -ContentType 'application/json' -TimeoutSec 1800
        $t = $r.timings
        $answer = $r.content
    }

    $decode  = [math]::Round($t.predicted_per_second, 2)
    $prefill = [math]::Round($t.prompt_per_second, 2)
    $msPerTok = if ($t.predicted_per_second -gt 0) { [math]::Round(1000 / $t.predicted_per_second, 1) } else { 0 }

    Write-Host ''
    Write-Host ("[{0}] cache={1} ub={2} b={3} ctx={4} mtp={5} kv={6} img={7}" -f `
        $Tag, $Cache, $UBatch, $Batch, $Context, $MTP, $KVType, [bool]$Image)
    Write-Host ("  prompt   : {0} tok in {1:N0} ms  -> {2} tok/s" -f $t.prompt_n, $t.prompt_ms, $prefill)
    Write-Host ("  decode   : {0} tok in {1:N0} ms  -> {2} tok/s  ({3} ms/tok)" -f $t.predicted_n, $t.predicted_ms, $decode, $msPerTok)
    if ($t.draft_n -gt 0) {
        Write-Host ("  draft    : {0} tok, accepted {1}  -> acceptance {2:P1}" -f `
            $t.draft_n, $t.draft_n_accepted, ($t.draft_n_accepted / $t.draft_n))
    }
    if ($answer) {
        $flat = ($answer -replace '\s+', ' ').Trim()
        if ($flat.Length -gt 160) { $flat = $flat.Substring(0, 160) + '…' }
        Write-Host ("  answer   : {0}" -f $flat)
    }
    Write-Host "  log      : $log"
    Write-Host ''
} finally {
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
}
