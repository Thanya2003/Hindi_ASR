param(
    [Parameter(Mandatory = $true)]
    [string]$SampledErrors,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [int]$ExamplesPerCategory = 5
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\build_error_taxonomy.py"

$argsList = @(
    $script
    "--sampled-errors", $SampledErrors
    "--output-dir", $OutputDir
    "--examples-per-category", $ExamplesPerCategory
)

& $python @argsList
