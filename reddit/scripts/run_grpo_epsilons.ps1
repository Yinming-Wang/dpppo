#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$PythonBin = '',
    [string]$SaveRoot = 'checkpoints',
    [string]$LogRoot = 'logs/grpo_epsilons',
    [ValidateRange(1, 2147483647)][int]$MaxSteps = 2000,
    [ValidateRange(1, 2147483647)][int]$SaveEverySteps = 500,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'reddit_runtime.ps1')
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    if ($MaxSteps % $SaveEverySteps -ne 0) {
        throw 'MaxSteps must be a multiple of SaveEverySteps.'
    }
    $PythonBin = Initialize-RedditRuntime -PythonBin $PythonBin -ProjectRoot $projectRoot
    foreach ($modelDir in @('checkpoints/sft', 'checkpoints/reward')) {
        foreach ($required in @('adapter_config.json', 'tokenizer_config.json')) {
            if (-not (Test-Path -LiteralPath (Join-Path $modelDir $required) -PathType Leaf)) {
                throw "Missing checkpoint file: $modelDir/$required"
            }
        }
        if (-not ((Test-Path -LiteralPath "$modelDir/adapter_model.safetensors" -PathType Leaf) -or
                  (Test-Path -LiteralPath "$modelDir/adapter_model.bin" -PathType Leaf))) {
            throw "Missing adapter weights: $modelDir"
        }
    }
    if (-not (Test-Path -LiteralPath 'checkpoints/reward/reward_model.pt' -PathType Leaf)) {
        throw 'Missing reward checkpoint: checkpoints/reward/reward_model.pt'
    }

    $epsilons = @('1', '2', '4', '8', 'inf')
    # Check every destination before starting the first GPU run.
    foreach ($epsilon in $epsilons) {
        $destination = Join-Path $SaveRoot "gpt2_dprankgrpo_eps$epsilon"
        if (Test-Path -LiteralPath $destination) {
            $isDirectory = Test-Path -LiteralPath $destination -PathType Container
            if (-not $isDirectory -or @(Get-ChildItem -LiteralPath $destination -Force).Count -gt 0) {
                throw "Output already exists: $destination. Use -SaveRoot with a new directory."
            }
        }
    }

    if (-not $DryRun) {
        $null = New-Item -ItemType Directory -Path $LogRoot -Force
    }
    $runStamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    Write-Host "Independent SFT starts: epsilon=1,2,4,8,inf; steps=$MaxSteps; save every $SaveEverySteps updates."
    Write-Host 'epsilon=inf uses rank advantages with zero ranking noise.'

    foreach ($epsilon in $epsilons) {
        $saveDir = Join-Path $SaveRoot "gpt2_dprankgrpo_eps$epsilon"
        $logPath = Join-Path $LogRoot "epsilon_${epsilon}_${runStamp}.log"
        $trainArgs = @(
            '-u', 'scripts/run_grpo.py',
            '--policy_init', 'checkpoints/sft',
            '--ref_model', 'checkpoints/sft',
            '--reward_model_dir', 'checkpoints/reward',
            '--dataset_config', 'comparisons',
            '--seed', '42', '--batch_size', '1', '--group_size', '4',
            '--epochs', '1', '--torch_dtype', 'bfloat16', '--lr', '1e-5',
            '--epsilon', $epsilon, '--relative_reward_clip', '1.0',
            '--max_steps', "$MaxSteps", '--save_every_steps', "$SaveEverySteps",
            '--save_dir', $saveDir
        )
        Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] Starting epsilon=$epsilon"
        Write-Host "Model: $saveDir | Log: $logPath"
        if ($DryRun) {
            Write-Host ($PythonBin + ' ' + ($trainArgs -join ' '))
            continue
        }

        # Windows PowerShell treats native stderr warnings as error records.
        # Preserve those in the log; use Python's exit code to detect failure.
        $ErrorActionPreference = 'Continue'
        try {
            & $PythonBin @trainArgs 2>&1 | Tee-Object -FilePath $logPath -ErrorAction Stop
            $trainingExitCode = $LASTEXITCODE
        }
        finally { $ErrorActionPreference = 'Stop' }
        if ($trainingExitCode -ne 0) {
            throw "Training failed for epsilon=$epsilon (exit $trainingExitCode). See $logPath"
        }
        $finalCheckpoint = Join-Path $saveDir "checkpoint-step-$MaxSteps/adapter_config.json"
        if (-not (Test-Path -LiteralPath $finalCheckpoint -PathType Leaf)) {
            throw "Training ended before checkpoint-step-$MaxSteps was saved. See $logPath"
        }
        Write-Host "Completed epsilon=$epsilon at step $MaxSteps."
    }
    if ($DryRun) { Write-Host 'Dry run complete; no training started.' }
    else { Write-Host 'All five epsilon runs completed.' }
}
finally { Pop-Location }
