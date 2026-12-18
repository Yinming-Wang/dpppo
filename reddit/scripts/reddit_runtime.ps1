# Shared runtime selection for the Reddit training and evaluation launchers.
function Initialize-RedditRuntime {
    param([string]$PythonBin, [string]$ProjectRoot)
    if (-not $PythonBin) {
        if ($env:CONDA_PREFIX -and (Split-Path -Leaf $env:CONDA_PREFIX) -eq 'reddit-gpt2') {
            $PythonBin = Join-Path $env:CONDA_PREFIX 'python.exe'
        }
        else {
            $condaCommand = Get-Command conda.exe -ErrorAction SilentlyContinue
            if ($condaCommand) {
                $condaInfo = & $condaCommand.Source env list --json | ConvertFrom-Json
                if ($LASTEXITCODE -ne 0) { throw 'Unable to list Conda environments.' }
                foreach ($environmentDir in $condaInfo.envs) {
                    if ((Split-Path -Leaf $environmentDir) -eq 'reddit-gpt2') {
                        $PythonBin = Join-Path $environmentDir 'python.exe'
                        break
                    }
                }
            }
        }
        if (-not $PythonBin) {
            throw 'reddit-gpt2 Conda environment not found. Pass -PythonBin with its full python.exe path.'
        }
    }
    $pythonCommand = Get-Command $PythonBin -ErrorAction Stop
    $PythonBin = $pythonCommand.Source
    $env:PYTHONNOUSERSITE = '1'
    $sharedCache = Join-Path (Split-Path -Parent $ProjectRoot) 'imdb/.hf_cache'
    if (-not $env:HF_HOME -and (Test-Path -LiteralPath $sharedCache -PathType Container)) {
        $env:HF_HOME = $sharedCache
    }
    if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT = 'https://hf-mirror.com' }
    Write-Host "Python: $PythonBin (user site-packages disabled)"
    return $PythonBin
}
