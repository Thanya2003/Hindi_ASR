param(
    [Parameter(Mandatory = $true)]
    [string]$Input,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\cleanup_transcripts.py"

$argsList = @(
    $script
    "--input", $Input
    "--output-dir", $OutputDir
)

& $python @argsList
