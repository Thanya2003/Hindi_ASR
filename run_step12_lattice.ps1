param(
    [Parameter(Mandatory = $true)]
    [string]$Input,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$ReferenceColumn = "reference",
    [string]$AudioIdColumn = "audio_id",
    [string]$ModelColumns = "",
    [int]$AgreementThreshold = 2
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\lattice_evaluation.py"

$argsList = @(
    $script
    "--input", $Input
    "--output-dir", $OutputDir
    "--reference-column", $ReferenceColumn
    "--audio-id-column", $AudioIdColumn
    "--agreement-threshold", $AgreementThreshold
)

if ($ModelColumns) {
    $argsList += @("--model-columns", $ModelColumns)
}

& $python @argsList
