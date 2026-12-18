[CmdletBinding()]
param(
    [string]$Python = 'python',
    [switch]$ContinueFromStep1000,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$checkpointDir = 'checkpoints/gpt2_dpppo_eps8'
$finalCheckpoint = "$checkpointDir/final"
$evaluationFile = 'results/gpt2_dpppo_eps8.jsonl'
$device = 'cuda'
$trainExtra = @()
$evalExtra = @()
$protectedCheckpoints = @($checkpointDir)
if ($ContinueFromStep1000) {
    $device = 'cpu'
    $finalCheckpoint = "$checkpointDir/checkpoint-step-2000"
    $evaluationFile = 'results/gpt2_dpppo_eps8_step2000.jsonl'
    $trainExtra = @('--resume-policy-from', "$checkpointDir/checkpoint-step-1000")
    $evalExtra = @('--reference-summary', 'results/gpt2_dpppo_eps8_step1000.summary.json')
    $protectedCheckpoints = @("$checkpointDir/checkpoint-step-1500", $finalCheckpoint)
}
$summaryFile = [IO.Path]::ChangeExtension($evaluationFile, '.summary.json')
$comparisonFile = [IO.Path]::ChangeExtension($evaluationFile, '.comparison.json')
$trainArgs = @(
    '-B', 'train.py', '--device', $device, '--target-epsilon', '8', '--delta', '1e-5',
    '--steps', '2000', '--output-dir', $checkpointDir
) + $trainExtra
$evalArgs = @(
    '-B', 'evaluate.py', '--model-path', $finalCheckpoint, '--out-jsonl', $evaluationFile
) + $evalExtra

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($DryRun) {
        Write-Output "Working directory: $PSScriptRoot"
        Write-Output ("$Python " + ($trainArgs -join ' '))
        Write-Output ("$Python " + ($evalArgs -join ' '))
        return
    }

    foreach ($path in ($protectedCheckpoints + @($evaluationFile, $summaryFile, $comparisonFile))) {
        if (Test-Path -LiteralPath $path) {
            throw "Output already exists: $path. Use the existing checkpoint or choose a separate output before rerunning."
        }
    }

    Write-Host 'Training the GPT-2 policy-stage DP-PPO baseline...'
    & $Python @trainArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Training failed with exit code $LASTEXITCODE. Evaluation was skipped."
    }

    Write-Host 'Evaluating the final checkpoint on the reference Reddit sample set...'
    & $Python @evalArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluation failed with exit code $LASTEXITCODE. The trained checkpoint is in $finalCheckpoint."
    }

    Write-Host "Training summary: $finalCheckpoint/training_summary.json"
    Write-Host "Evaluation summary: $summaryFile"
    Write-Host "Sample comparison: $comparisonFile"
}
finally {
    Pop-Location
}
