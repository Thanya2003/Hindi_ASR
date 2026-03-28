param(
    [Parameter(Mandatory = $true)]
    [string]$Input,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [int]$LowConfidenceReviewSize = 50
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\classify_spelling_quality.py"

$argsList = @(
    $script
    "--input", $Input
    "--output-dir", $OutputDir
    "--low-confidence-review-size", $LowConfidenceReviewSize
)

& $python @argsList
