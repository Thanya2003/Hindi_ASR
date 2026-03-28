param(
    [Parameter(Mandatory = $true)]
    [string]$Predictions,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [int]$SampleSize = 25
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\sample_step7_errors.py"

$argsList = @(
    $script
    "--predictions", $Predictions
    "--output-dir", $OutputDir
    "--sample-size", $SampleSize
)

& $python @argsList
