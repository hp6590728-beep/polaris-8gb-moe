<#
.SYNOPSIS
    Run one configuration with MoE cache tracing, then report throughput,
    per-checkpoint hit rates, and the trace file path.

.DESCRIPTION
    Same protocol as probe.ps1, plus:
      - LLAMA_MOE_CACHE_TRACE=<file> so the slot lookups can be replayed offline
      - a longer generation so the CRF-LRU has time to converge
      - the periodic "llama_moe_cache:" lines are extracted from the log, which
        works even though the process is force-stopped (no destructor needed)

.EXAMPLE
    .\probe_trace.ps1 -Model D:\m\MIX2.gguf -Draft D:\m\mtp.gguf -Trace .\t1.bin -Tag base
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$Draft,
    [int]$Cache = 3840,
    [string]$PromptFile,
    [int]$Predict = 200,
    [int]$Context = 8192,
    [int]$Threads = 4,
    [int]$UBatch = 2048,
    [int]$Batch = 2048,
    [int]$Port = 8099,
    [string]$Trace,
    [string]$Tag = 'trace',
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
    throw "llama-server.exe not found; pass -Exe C:\dev\build-vk\bin\llama-server.exe"
}

$env:GGML_VK_ALLOW_GRAPHICS_QUEUE = '1'
if ($Trace) {
    $Trace = [IO.Path]::GetFullPath($Trace)
    $env:LLAMA_MOE_CACHE_TRACE = $Trace
    if (Test-Path -LiteralPath $Trace) { Remove-Item -LiteralPath $Trace -Force }
} else {
    Remove-Item Env:\LLAMA_MOE_CACHE_TRACE -ErrorAction SilentlyContinue
}

$log = Join-Path ([IO.Path]::GetTempPath()) ("trace_{0}_{1}.log" -f $Tag, (Get-Date -Format 'HHmmss'))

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

$quoted = $args | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }

Write-Host "启动 [$Tag] cache=$Cache ub=$UBatch predict=$Predict"
Write-Host "  trace: $Trace"
$proc = Start-Process -FilePath $server -ArgumentList $quoted `
    -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"

try {
    $base = "http://127.0.0.1:$Port"
    $deadline = (Get-Date).AddMinutes(12)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) { throw "server 加载失败 (code $($proc.ExitCode)); 见 $log.err" }
        try {
            $h = Invoke-RestMethod -Uri "$base/health" -TimeoutSec 3
            if ($h.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw "server 12 分钟内未就绪" }

    $body = @{
        prompt       = $prompt
        n_predict    = $Predict
        temperature  = 0
        seed         = 42
        cache_prompt = $false
        ignore_eos   = $true
        stream       = $false
    } | ConvertTo-Json -Depth 4

    $r = Invoke-RestMethod -Uri "$base/completion" -Method Post -Body $body `
        -ContentType 'application/json' -TimeoutSec 1800

    $t = $r.timings
    Write-Host ''
    Write-Host ("[{0}] prompt {1} tok / {2:N0} ms -> {3} tok/s" -f $Tag, $t.prompt_n, $t.prompt_ms, [math]::Round($t.prompt_per_second,2))
    Write-Host ("[{0}] decode {1} tok / {2:N0} ms -> {3} tok/s ({4} ms/tok)" -f $Tag, $t.predicted_n, $t.predicted_ms, [math]::Round($t.predicted_per_second,2), [math]::Round(1000/$t.predicted_per_second,1))

    Start-Sleep -Seconds 2
    $accept = Select-String -Path $log -Pattern 'draft acceptance = ([0-9.]+).*mean len =\s*([0-9.]+)' | Select-Object -Last 1
    if ($accept) {
        Write-Host ("[{0}] spec acceptance {1}, mean len {2}" -f $Tag, $accept.Matches[0].Groups[1].Value, $accept.Matches[0].Groups[2].Value)
    }

    Write-Host ''
    Write-Host "--- 命中率检查点（每 1000 次 lookup，约 25 token）---"
    $stats = Select-String -Path $log -Pattern 'llama_moe_cache:' | ForEach-Object { $_.Line.Trim() }
    $i = 0
    foreach ($line in $stats) {
        $i++
        Write-Host ("  {0,3}: {1}" -f $i, $line)
    }
    Write-Host "  log: $log"
    Write-Host ''
} finally {
    if (-not $proc.HasExited) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
    if ($Trace -and (Test-Path -LiteralPath $Trace)) {
        Write-Host ("  trace 大小: {0:N0} 字节" -f (Get-Item -LiteralPath $Trace).Length)
    }
}
