#requires -Version 5.1
[CmdletBinding()]
param(
    [string]$PythonBin = '',
    [string]$CheckpointRoot = 'checkpoints',
    [string]$RewardModelPath = 'checkpoints/reward',
    [string]$OutRoot = '',
    [ValidateScript({ $_ -eq -1 -or $_ -gt 0 })][int]$NumSamples = 200,
    [ValidateRange(1, 2147483647)][int]$BatchSize = 1,
    [ValidateRange(1, 1023)][int]$MaxNewTokens = 128,
    [ValidateSet('validation', 'test')][string]$Split = 'validation',
    [int]$Seed = 42,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'reddit_runtime.ps1')
$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $projectRoot
try {
    $PythonBin = Initialize-RedditRuntime -PythonBin $PythonBin -ProjectRoot $projectRoot
    if (-not (Test-Path -LiteralPath (Join-Path $RewardModelPath 'reward_model.pt') -PathType Leaf)) {
        throw "Missing reward weights: $RewardModelPath/reward_model.pt"
    }
    if (-not $OutRoot) {
        $OutRoot = 'results/grpo_checkpoint_eval_' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    }
    if (-not [System.IO.Path]::IsPathRooted($OutRoot)) {
        $OutRoot = Join-Path (Get-Location) $OutRoot
    }
    $OutRoot = [System.IO.Path]::GetFullPath($OutRoot)
    if ((Test-Path -LiteralPath $OutRoot) -and
        (-not (Test-Path -LiteralPath $OutRoot -PathType Container) -or
         @(Get-ChildItem -LiteralPath $OutRoot -Force).Count -gt 0)) {
        throw "Results already exist: $OutRoot. Use a new -OutRoot."
    }
    $rows = New-Object 'System.Collections.Generic.List[object]'
    $summaryCsv = Join-Path $OutRoot 'summary.csv'
    Write-Host "Evaluating 20 checkpoints on the same first $NumSamples valid $Split samples; seed=$Seed."
    Write-Host "Results: $OutRoot"

    foreach ($epsilon in @('1', '2', '4', '8', 'inf')) {
        foreach ($step in @(500, 1000, 1500, 2000)) {
            $modelPath = Join-Path $CheckpointRoot "gpt2_dprankgrpo_eps$epsilon/checkpoint-step-$step"
            $runDir = Join-Path $OutRoot "epsilon_$epsilon/step_$step"
            $samplePath = Join-Path $runDir 'eval_results.jsonl'
            $metricsPath = Join-Path $runDir 'eval_results.summary.json'
            $logPath = Join-Path $runDir 'eval_results.log'
            $evalArgs = @(
                '-u', 'scripts/evaluation.py', '--model_path', $modelPath,
                '--reward_model_path', $RewardModelPath,
                '--dataset_config', 'comparisons', '--split', $Split,
                '--num_samples', "$NumSamples", '--batch_size', "$BatchSize",
                '--max_new_tokens', "$MaxNewTokens", '--seed', "$Seed",
                '--print_every', '10', '--show_examples', '0', '--out_jsonl', $samplePath
            )
            Write-Host "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] epsilon=$epsilon step=$step"
            if ($DryRun) {
                Write-Host ($PythonBin + ' ' + ($evalArgs -join ' '))
                continue
            }
            $null = New-Item -ItemType Directory -Path $runDir -Force
            $row = [pscustomobject][ordered]@{
                epsilon = $epsilon; step = $step; status = 'missing_checkpoint'
                samples = ''; average_reward = ''; rouge1 = ''; rouge2 = ''; rougeL = ''
                split = $Split; seed = $Seed; model_path = $modelPath
                data_jsonl = $samplePath; summary_json = $metricsPath; log_path = $logPath
            }
            $hasConfig = Test-Path -LiteralPath (Join-Path $modelPath 'adapter_config.json') -PathType Leaf
            $hasTokenizer = Test-Path -LiteralPath (Join-Path $modelPath 'tokenizer_config.json') -PathType Leaf
            $hasWeights = (Test-Path -LiteralPath (Join-Path $modelPath 'adapter_model.safetensors') -PathType Leaf) -or
                          (Test-Path -LiteralPath (Join-Path $modelPath 'adapter_model.bin') -PathType Leaf)
            if (-not ($hasConfig -and $hasWeights -and $hasTokenizer)) {
                "Missing or incomplete checkpoint: $modelPath" | Tee-Object -FilePath $logPath
            }
            else {
                $row.status = 'eval_failed'
                $ErrorActionPreference = 'Continue'
                try {
                    & $PythonBin @evalArgs 2>&1 | Tee-Object -FilePath $logPath -ErrorAction Stop
                    $evaluationExitCode = $LASTEXITCODE
                }
                finally { $ErrorActionPreference = 'Stop' }
                if ($evaluationExitCode -eq 0) {
                    $row.status = 'summary_error'
                    try {
                        $metrics = Get-Content -LiteralPath $metricsPath -Raw -Encoding UTF8 | ConvertFrom-Json
                        if (-not $metrics.samples -or [int]$metrics.samples -le 0) {
                            throw 'Summary must contain a positive sample count.'
                        }
                        foreach ($name in @('average_reward', 'rouge1', 'rouge2', 'rougeL')) {
                            if ($null -eq $metrics.$name) { throw "Summary missing $name" }
                            $value = [double]$metrics.$name
                            if ([double]::IsNaN($value) -or [double]::IsInfinity($value)) {
                                throw "Non-finite $name in summary"
                            }
                        }
                        $row.samples = [int]$metrics.samples
                        $row.average_reward = [double]$metrics.average_reward
                        $row.rouge1 = [double]$metrics.rouge1
                        $row.rouge2 = [double]$metrics.rouge2
                        $row.rougeL = [double]$metrics.rougeL
                        $row.status = 'ok'
                    }
                    catch { Write-Warning "Invalid summary: $metricsPath. $_" }
                }
                else { Write-Warning "Evaluation failed (exit $evaluationExitCode). See $logPath" }
            }
            Set-Content -LiteralPath (Join-Path $runDir 'eval_results.status') -Value $row.status -Encoding ASCII
            $rows.Add($row)
            # Persist successful work even if a later evaluation is interrupted.
            $rows | Export-Csv -LiteralPath $summaryCsv -NoTypeInformation -Encoding UTF8
        }
    }
    if ($DryRun) { Write-Host 'Dry run complete; no evaluation started.' }
    else {
        $report = $rows | Select-Object epsilon, step, status, samples, average_reward, rouge1, rouge2, rougeL |
            Format-Table -AutoSize | Out-String -Width 180
        $report | Set-Content -LiteralPath (Join-Path $OutRoot 'summary.txt') -Encoding UTF8
        Write-Host $report
        Write-Host "CSV: $summaryCsv"
        if (@($rows | Where-Object { $_.status -ne 'ok' }).Count -gt 0) {
            throw 'Some checkpoints are missing or failed. See summary.csv and individual logs.'
        }
    }
}
finally { Pop-Location }
