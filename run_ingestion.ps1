param(
    [Parameter(Mandatory = $true)]
    [string]$InputPath,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$Language = "hi",
    [int]$Limit = 0,
    [string]$AudioTemplate = "",
    [string]$TranscriptTemplate = "",
    [string]$MetadataTemplate = "",
    [switch]$SkipExisting,
    [int]$Timeout = 60
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\ingest_dataset.py"

$argsList = @(
    $script
    "--input", $InputPath
    "--output-dir", $OutputDir
    "--language", $Language
    "--timeout", $Timeout
)

if ($Limit -gt 0) {
    $argsList += @("--limit", $Limit)
}

if ($AudioTemplate) {
    $argsList += @("--audio-template", $AudioTemplate)
}

if ($TranscriptTemplate) {
    $argsList += @("--transcript-template", $TranscriptTemplate)
}

if ($MetadataTemplate) {
    $argsList += @("--metadata-template", $MetadataTemplate)
}

if ($SkipExisting) {
    $argsList += "--skip-existing"
}

& $python @argsList
