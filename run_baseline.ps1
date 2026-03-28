param(
    [Parameter(Mandatory = $true)]
    [string]$CleanManifest,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$ModelName = "small",
    [string]$Language = "Hindi",
    [ValidateSet("transcribe", "translate")]
    [string]$Task = "transcribe",
    [int]$DatasetLimit = 0,
    [int]$FleursLimit = 0,
    [string]$FleursConfig = "hi_in"
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\run_baseline_whisper.py"

$argsList = @(
    $script
    "--clean-manifest", $CleanManifest
    "--output-dir", $OutputDir
    "--model-name", $ModelName
    "--language", $Language
    "--task", $Task
    "--fleurs-config", $FleursConfig
)

if ($DatasetLimit -gt 0) {
    $argsList += @("--dataset-limit", $DatasetLimit)
}

if ($FleursLimit -gt 0) {
    $argsList += @("--fleurs-limit", $FleursLimit)
}

& $python @argsList
