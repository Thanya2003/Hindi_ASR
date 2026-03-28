param(
    [Parameter(Mandatory = $true)]
    [string]$Errors,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$FixType = "number_recognition_errors"
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\implement_step9_fix.py"

$argsList = @(
    $script
    "--errors", $Errors
    "--output-dir", $OutputDir
    "--fix-type", $FixType
)

& $python @argsList
