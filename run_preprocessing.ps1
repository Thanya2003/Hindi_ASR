param(
    [Parameter(Mandatory = $true)]
    [string]$InputManifest,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [double]$MinDuration = 0.7,
    [double]$MaxDuration = 30.0,
    [int]$MinChars = 2,
    [double]$ValidationRatio = 0.1,
    [ValidateSet("wav", "flac")]
    [string]$TargetFormat = "wav",
    [int]$SampleRate = 16000
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\preprocess_dataset.py"

$argsList = @(
    $script
    "--input-manifest", $InputManifest
    "--output-dir", $OutputDir
    "--min-duration", $MinDuration
    "--max-duration", $MaxDuration
    "--min-chars", $MinChars
    "--validation-ratio", $ValidationRatio
    "--target-format", $TargetFormat
    "--sample-rate", $SampleRate
)

& $python @argsList
