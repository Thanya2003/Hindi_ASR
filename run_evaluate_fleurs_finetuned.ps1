param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$FleursConfig = "hi_in",
    [string]$Language = "hindi",
    [ValidateSet("transcribe", "translate")]
    [string]$Task = "transcribe",
    [int]$Limit = 0
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\evaluate_fleurs_finetuned.py"

$argsList = @(
    $script
    "--model-dir", $ModelDir
    "--output-dir", $OutputDir
    "--fleurs-config", $FleursConfig
    "--language", $Language
    "--task", $Task
)

if ($Limit -gt 0) {
    $argsList += @("--limit", $Limit)
}

& $python @argsList
