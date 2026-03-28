param(
    [Parameter(Mandatory = $true)]
    [string]$ModelDir,

    [Parameter(Mandatory = $true)]
    [string]$Manifest,

    [Parameter(Mandatory = $true)]
    [string]$OutputPath,

    [string]$Language = "hindi",
    [ValidateSet("transcribe", "translate")]
    [string]$Task = "transcribe"
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\evaluate_finetuned_whisper.py"

$argsList = @(
    $script
    "--model-dir", $ModelDir
    "--manifest", $Manifest
    "--output-path", $OutputPath
    "--language", $Language
    "--task", $Task
)

& $python @argsList
