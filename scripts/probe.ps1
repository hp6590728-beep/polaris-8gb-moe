<#
.SYNOPSIS
    Benchmark one configuration against a fixed prompt and report decode/prefill throughput.

.DESCRIPTION
    Starts llama-server, waits for readiness, sends a single completion request with
    deterministic settings, reads the server's own timings, and stops the process.

    This measures exactly what the server reports - no external stopwatch, no
    tokenizer guessing. The same protocol was used for every number in RESULTS.md.

.PARAMETER PromptFile
    UTF-8 text file used as the prompt. Keep one file per comparison set: throughput
    depends on prompt content because speculative acceptance changes with it.

.PARAMETER Predict
    Number of tokens to generate. 96 is enough to be stable and short enough to iterate.

.PARAMETER UBatch
    Physical batch size (-ub). 512 is the llama.cpp default and what every timing in
    docs/RESULTS.md used before the batching sweep. 2048 is worth up to +30% prefill
    for prompts that fit in one ubatch, and nothing for longer ones.

.PARAMETER Batch
    Logical batch size (-b). Must be >= UBatch, otherwise llama.cpp silently clamps
    the ubatch down (src/llama-context.cpp:351).

.EXAMPLE
    .\probe.ps1 -Model D:\m\MIX2.gguf -Draft D:\m\mtp.gguf -Cache 3840 -PromptFile .\prompt_zh.txt -Tag mix2-3840
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$Model,

    [string]$Draft,

    [int]$Cache = 3840,

    [string]$PromptFile,

    [int]$Predict = 96,

    [int]$Context = 8192,

    [int]$Threads = 4,

    [int]$UBatch = 512,

    [int]$Batch = 2048,

    [int]$Port = 8098,

    [string]$Tag = 'run',

    [string]$Exe = 'llama-server.exe',

    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'

$Model = (Resolve-Path -LiteralPath $Model).Path
if ($Draft) { $Draft = (Resolve-Path -LiteralPath $Draft).Path }

$prompt = if ($PromptFile) {
    Get-Content -LiteralPath $PromptFile -Raw -Encoding utf8
} else {
    '请用三百字说明，为什么在小显存显卡上，把专家张量放在内存、只把激活专家搬进显存，会比整层卸载更快。'
}

$server = (Get-Command $Exe -ErrorAction SilentlyContinue).Source
if (-not $server) {
    throw @"
llama-server.exe not found.
  - Put it on PATH, or
  - pass -Exe C:\path\to\llama-server.exe, or
  - build it yourself: docs/BUILD.md (Vulkan, Windows).
The pinned commit in this repo is bf062c60187c94a50aa292ed79fda3e1f0e03ab1.
"@
}

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'

$log = Join-Path ([IO.Path]::GetTempPath()) ("probe_{0}_{1}.log" -f $Tag, (Get-Date -Format 'HHmmss'))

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
    '--host', '127.0.0.1'
    '--port', $Port
    '-ot', 'token_embd\.weight=CPU'
)
if ($Draft) {
    $args += @('-md', $Draft, '--spec-type', 'draft-mtp', '--spec-draft-n-max', '2', '--spec-draft-ngl', 'all')
}
$args += $ExtraArgs

# Start-Process joins the array with spaces and does not quote, so any path
# containing a space would be split into separate arguments.
$quoted = $args | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }
$proc = Start-Process -FilePath $server -ArgumentList $quoted `
    -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"

try {
    # ---- wait for readiness -------------------------------------------------
    $base = "http://127.0.0.1:$Port"
    $deadline = (Get-Date).AddMinutes(10)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { throw "server exited during load (code $($proc.ExitCode)); see $log.err" }
        try {
            $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw "server did not become ready in 10 minutes" }

    # ---- one deterministic request -----------------------------------------
    $body = @{
        prompt        = $prompt
        n_predict     = $Predict
        temperature   = 0
        seed          = 42
        cache_prompt  = $false
        ignore_eos    = $true
        stream        = $false
    } | ConvertTo-Json -Depth 4

    $r = Invoke-RestMethod -Uri "$base/completion" -Method Post -Body $body `
        -ContentType 'application/json' -TimeoutSec 900

    # ---- report -------------------------------------------------------------
    $t = $r.timings
    $decode = [math]::Round($t.predicted_per_second, 2)
    $prefill = [math]::Round($t.prompt_per_second, 2)
    $msPerTok = if ($t.predicted_per_second -gt 0) {
        [math]::Round(1000 / $t.predicted_per_second, 1)
    } else { 0 }

    Write-Host ''
    Write-Host ("[{0}] cache={1} threads={2} ub={3} b={4}" -f $Tag, $Cache, $Threads, $UBatch, $Batch)
    Write-Host ("  prompt   : {0} tok in {1:N0} ms  -> {2} tok/s" -f $t.prompt_n, $t.prompt_ms, $prefill)
    Write-Host ("  decode   : {0} tok in {1:N0} ms  -> {2} tok/s  ({3} ms/tok)" -f $t.predicted_n, $t.predicted_ms, $decode, $msPerTok)

    # Speculative decoder counters are only flushed in the log.
    Start-Sleep -Seconds 1
    $accept = Select-String -Path $log -Pattern 'draft acceptance = ([0-9.]+).*mean len =\s*([0-9.]+)' |
              Select-Object -Last 1
    if ($accept) {
        Write-Host ("  spec     : acceptance {0}, mean len {1}" -f $accept.Matches[0].Groups[1].Value, $accept.Matches[0].Groups[2].Value)
    }

    Write-Host "  log      : $log"
    Write-Host ''
} finally {
    if (-not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
    }
}
