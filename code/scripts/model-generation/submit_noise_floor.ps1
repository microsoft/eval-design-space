[CmdletBinding()]
param(
    [string]$Experiment,
    [switch]$Submit,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location -LiteralPath $root
try {
    $env:PYTHONIOENCODING = 'utf-8'
    $env:AMLT_AGENT_MODE = 'allow_azcli=1'
    $env:AZCOPY_AUTO_LOGIN_TYPE = 'AZCLI'
    if (-not $Experiment) {
        $Experiment = "noise-floor-mini-25-$(Get-Date -Format yyyyMMdd-HHmmss)"
    }
    if ($Experiment -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') {
        throw 'Experiment names may contain only letters, digits, hyphens, and underscores.'
    }

    $noiseRoot = Join-Path $root 'data\prompts\noise-floor'
    $plan = Get-Content -LiteralPath (Join-Path $noiseRoot 'experiments.json') -Raw | ConvertFrom-Json
    $inputs = Join-Path $noiseRoot 'inputs'
    $manifestPath = Join-Path $inputs 'manifest.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $expectedIds = @(0..24 | ForEach-Object { 'experiment-{0:D2}' -f $_ })
    if ($plan.experiment_count -ne 25 -or
        ($plan.experiments.id -join ',') -ne ($expectedIds -join ',') -or
        $plan.fixed_inputs -ne $true -or $plan.resample_between_experiments -ne $false -or
        $manifest.dataset_id -notmatch '^[a-f0-9]{64}$' -or
        $manifest.dataset_id -ne $plan.dataset_id) {
        throw 'Expected the prepared 25-experiment fixed-input noise-floor plan and matching manifest.'
    }
    $total = 0L
    foreach ($framework in @('armstrong', 'wang', 'yin')) {
        $entry = $manifest.frameworks.$framework
        $spec = $plan.frameworks.$framework
        if ($entry.file -ne "$framework.csv" -or $entry.rows -le 0 -or
            $entry.rows -ne $spec.requests_per_experiment_per_model -or
            $spec.indicator_source -ne $framework -or $spec.job_source -ne $framework) {
            throw "Invalid same-source noise-floor inputs: $framework"
        }
        $file = Get-Item -LiteralPath (Join-Path $inputs $entry.file)
        if ($file.Length -ne $entry.bytes -or
            (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ne $entry.sha256) {
            throw "Noise-floor input changed: $($entry.file). Nothing submitted."
        }
        $total += [long]$entry.rows * 25
    }
    if ($total -ne $plan.total_requests_per_model) {
        throw 'Noise-floor request totals do not match the plan.'
    }
    $remote = "datasets/EvaluationDimensions/$($manifest.dataset_id)"
    # --command is literal; only YAML command strings need $$ escaping.
    $command = @'
set -eu
for experiment in $(seq -w 0 24); do
    for framework in armstrong wang yin; do
        python scripts/model-generation/run.py \
            --framework "$framework" \
            --model gpt4o-mini \
            --manifest /mnt/prompts/NOISE_INPUTS/manifest.json \
            --snapshot-root /mnt/prompts/datasets/EvaluationDimensions \
            --output "$AMLT_OUTPUT_DIR/noise-floor/experiment-$experiment/$framework" \
            --rpm 13333 \
            --limit 0
    done
done
'@
    $command = $command.Replace('NOISE_INPUTS', $remote).Replace("`r`n", "`n")
    Write-Host "Experiment: $Experiment"
    Write-Host "GPT-4o mini only; 25 experiments x 3 original-framework configurations; $total logical requests."
    Write-Host 'One Amulet job runs the experiments sequentially in separate output directories.'
    if (-not $Submit) {
        Write-Host $command
        Write-Host 'Preview only. Nothing uploaded or submitted. Add -Submit to launch.'
        return
    }
    if (-not (Test-Path -LiteralPath '.amltconfig')) {
        throw 'Run scripts\model-generation\setup.ps1 first.'
    }
    Get-Command amlt -ErrorAction Stop | Out-Null
    $amltHelper = Join-Path $PSScriptRoot 'watchdog.py'
    & $Python $amltHelper --amlt schema validate amulet.yaml
    if ($LASTEXITCODE -ne 0) { throw 'Config validation failed. Nothing submitted.' }
    & $Python (Join-Path $PSScriptRoot 'upload_snapshot.py') --input-dir $inputs --config amulet.yaml
    if ($LASTEXITCODE -ne 0) { throw 'Snapshot upload/verification failed. Nothing submitted.' }
    & $Python $amltHelper --amlt run amulet.yaml $Experiment --command $command --sku 10C3 --sla Premium --description "25 fixed-input same-source experiments; GPT-4o mini only; $total requests" --yes
    if ($LASTEXITCODE -ne 0) {
        throw 'Submission failed. Inspect the error and job status before retrying.'
    }
    & $Python $amltHelper --amlt --json-tables status $Experiment
    if ($LASTEXITCODE -ne 0) { throw 'Submission returned success, but status verification failed.' }
} finally {
    Pop-Location
}
