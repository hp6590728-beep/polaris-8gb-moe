<#
.SYNOPSIS
    Build a mixed-precision GGUF for small-VRAM MoE inference.

.DESCRIPTION
    Compresses only the expert tensors (ffn_*_exps.weight) and leaves the rest of
    the model at Q4_K or better. Two pitfalls are handled automatically:

      1. --pure is always passed. Without it, the Q4_K_M mixed recipe upgrades
         attention to q6_K and the output ends up larger than the input.
      2. The quantizer runs as a detached process, and the GGUF magic is verified
         afterwards. A killed parent leaves a correctly-sized but unloadable file.

.PARAMETER InputModel
    Source GGUF. A Q4_K_M (or similar) build with expert tensors already present.

.PARAMETER Preset
    mix2 = experts at q2_K (fastest, ~11 GB for a 35B-A3B)
    mix3 = experts at q3_K (safer, ~14 GB)

.PARAMETER ExpertType
    Overrides Preset. Any llama.cpp type name: q2_K, q3_K, iq3_xs, ...

.PARAMETER OutputModel
    Defaults to <input basename>-MIX2.gguf next to the input.

.EXAMPLE
    .\quantize_mix.ps1 -InputModel D:\models\Qwen3.6-35B-A3B-Q4_K_M.gguf -Preset mix2

.EXAMPLE
    .\quantize_mix.ps1 -InputModel .\q4.gguf -ExpertType q3_K
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$InputModel,

    [ValidateSet('mix2', 'mix3')]
    [string]$Preset = 'mix2',

    [string]$ExpertType,

    [string]$OutputModel,

    [string]$LlamaQuantize = 'llama-quantize.exe',

    [ValidateSet('q4_0', 'q4_K', 'q5_K', 'q6_K', 'q8_0')]
    [string]$OutputTensorType = 'q4_0',

    [ValidateSet('q4_0', 'q4_K', 'q5_K', 'q6_K', 'q8_0')]
    [string]$TokenEmbeddingType = 'q4_0',

    [switch]$Force
)

$ErrorActionPreference = 'Stop'

# ---- resolve inputs ---------------------------------------------------------

$InputModel = (Resolve-Path -LiteralPath $InputModel).Path

if (-not $OutputModel) {
    $dir  = Split-Path -Parent $InputModel
    $base = [IO.Path]::GetFileNameWithoutExtension($InputModel)
    $suffix = if ($ExpertType) { $ExpertType.ToUpper() } else { $Preset.ToUpper() }
    $OutputModel = Join-Path $dir "$base-$suffix.gguf"
}

if ((Test-Path -LiteralPath $OutputModel) -and -not $Force) {
    throw "Output already exists: $OutputModel  (use -Force to overwrite)"
}

$expert = if ($ExpertType) {
    $ExpertType
} elseif ($Preset -eq 'mix2') {
    'q2_K'
} else {
    'q3_K'
}

$quantizer = (Get-Command $LlamaQuantize -ErrorAction SilentlyContinue).Source
if (-not $quantizer) {
    throw "llama-quantize not found: $LlamaQuantize  (pass -LlamaQuantize <path>)"
}

$srcGB = [math]::Round((Get-Item -LiteralPath $InputModel).Length / 1GB, 2)
Write-Host "Source : $InputModel ($srcGB GB)"
Write-Host "Output : $OutputModel"
Write-Host "Experts: $expert   output=$OutputTensorType   token_embd=$TokenEmbeddingType"

# ---- build the argument list ------------------------------------------------

# --pure is mandatory: it stops Q4_K_M's built-in mixed rules from upgrading
# attention to q6_K, which would make the output larger than the input.
$arguments = @(
    '--allow-requantize'
    '--pure'
    '--tensor-type'
    'ffn_.*_exps\.weight=' + $expert
    '--output-tensor-type'
    $OutputTensorType
    '--token-embedding-type'
    $TokenEmbeddingType
    $InputModel
    $OutputModel
    'Q4_K_M'
)

$log = Join-Path ([IO.Path]::GetTempPath()) ("quantize_{0}.log" -f (Get-Date -Format 'yyyyMMdd_HHmmss'))

Write-Host "Log    : $log"
Write-Host "Starting quantizer (expect 3-9 minutes for a 19 GB model)..."

# Detached: if this script is killed, the quantizer keeps running to completion.
# Start-Process joins the array with spaces and does not quote, so any path
# containing a space would be split into separate arguments.
$quoted = $arguments | ForEach-Object { if ($_ -match '\s') { '"{0}"' -f $_ } else { $_ } }
$proc = Start-Process -FilePath $quantizer -ArgumentList $quoted `
    -NoNewWindow -PassThru -RedirectStandardOutput $log -RedirectStandardError "$log.err"

$sw = [Diagnostics.Stopwatch]::StartNew()
while (-not $proc.HasExited) {
    Start-Sleep -Seconds 5
    if ($sw.Elapsed.TotalSeconds -gt 3600) {
        throw "Quantizer still running after 60 minutes; check $log"
    }
}

$sw.Stop()
Write-Host ("Quantizer exited with code {0} after {1:N0}s" -f $proc.ExitCode, $sw.Elapsed.TotalSeconds)

if ($proc.ExitCode -ne 0) {
    Get-Content "$log.err" -Tail 30 | Write-Host
    throw "Quantization failed"
}

# ---- verify ----------------------------------------------------------------

# A file written by a killed process has the right size but no GGUF header.
$magic = [Text.Encoding]::ASCII.GetString(
    [byte[]]([IO.File]::ReadAllBytes($OutputModel))[0..3])
if ($magic -ne 'GGUF') {
    throw "Output is not a valid GGUF (magic='$magic'). Delete it and re-run."
}

$outGB = [math]::Round((Get-Item -LiteralPath $OutputModel).Length / 1GB, 2)
$delta = [math]::Round(($outGB - $srcGB) / $srcGB * 100, 1)

Write-Host ''
Write-Host "Done: $srcGB GB -> $outGB GB  ($delta%)"

if ($outGB -ge $srcGB) {
    Write-Warning "Output is not smaller than input. The recipe is upgrading tensors - check that --pure was honoured and that the expert pattern matched."
}

# Surface the two summary lines that matter
Get-Content "$log.err" -ErrorAction SilentlyContinue |
    Select-String -Pattern 'model size|quant size' |
    ForEach-Object { Write-Host $_.Line }
