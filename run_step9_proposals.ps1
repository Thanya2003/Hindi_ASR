param(
    [Parameter(Mandatory = $true)]
    [string]$Taxonomy,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\propose_step9_fixes.py"

$argsList = @(
    $script
    "--taxonomy", $Taxonomy
    "--output-dir", $OutputDir
)

& $python @argsList
