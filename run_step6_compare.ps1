param(
    [Parameter(Mandatory = $true)]
    [string]$BaselineSummary,

    [Parameter(Mandatory = $true)]
    [string]$FinetunedSummary,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\compare_step6_results.py"

$argsList = @(
    $script
    "--baseline-summary", $BaselineSummary
    "--finetuned-summary", $FinetunedSummary
    "--output-dir", $OutputDir
)

& $python @argsList
