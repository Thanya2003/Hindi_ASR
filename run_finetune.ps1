param(
    [Parameter(Mandatory = $true)]
    [string]$TrainManifest,

    [Parameter(Mandatory = $true)]
    [string]$ValidationManifest,

    [Parameter(Mandatory = $true)]
    [string]$OutputDir,

    [string]$ModelName = "openai/whisper-small",
    [string]$Language = "hindi",
    [ValidateSet("transcribe", "translate")]
    [string]$Task = "transcribe",
    [int]$PerDeviceTrainBatchSize = 4,
    [int]$PerDeviceEvalBatchSize = 4,
    [int]$GradientAccumulationSteps = 4,
    [double]$LearningRate = 1e-5,
    [int]$WarmupSteps = 100,
    [int]$MaxSteps = 1000,
    [int]$EvalSteps = 100,
    [int]$SaveSteps = 100,
    [int]$LoggingSteps = 25,
    [int]$SaveTotalLimit = 2
)

$python = Join-Path $PSScriptRoot "asr_env\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\finetune_whisper.py"

$argsList = @(
    $script
    "--train-manifest", $TrainManifest
    "--validation-manifest", $ValidationManifest
    "--output-dir", $OutputDir
    "--model-name", $ModelName
    "--language", $Language
    "--task", $Task
    "--per-device-train-batch-size", $PerDeviceTrainBatchSize
    "--per-device-eval-batch-size", $PerDeviceEvalBatchSize
    "--gradient-accumulation-steps", $GradientAccumulationSteps
    "--learning-rate", $LearningRate
    "--warmup-steps", $WarmupSteps
    "--max-steps", $MaxSteps
    "--eval-steps", $EvalSteps
    "--save-steps", $SaveSteps
    "--logging-steps", $LoggingSteps
    "--save-total-limit", $SaveTotalLimit
)

& $python @argsList
