[CmdletBinding()]
param(
    [ValidateSet('armstrong', 'wang', 'yin')]
    [string[]]$Frameworks = @('armstrong', 'wang', 'yin'),
    [ValidateSet('mistral7b', 'llama8b')]
    [string[]]$Models = @('mistral7b', 'llama8b'),
    [string]$Python = 'python',
    [string]$EndpointUrl = 'http://GCRSANDBOX468',
    [string]$OutputRoot = 'results\vllm-instruct',
    [ValidateRange(1, 100000)]
    [int]$BatchSize = 2000,
    [switch]$Full,
    [switch]$Run
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$runner = Join-Path $PSScriptRoot 'run_vllm.py'
if (-not [System.IO.Path]::IsPathRooted($OutputRoot)) {
    $OutputRoot = Join-Path $repoRoot $OutputRoot
}
$limit = 32
if ($Full) { $limit = 0 }
foreach ($framework in @('armstrong', 'wang', 'yin')) {
    if ($Frameworks -notcontains $framework) { continue }
    foreach ($model in $Models) {
        $model = $model.ToLowerInvariant()
        $output = Join-Path (Join-Path $OutputRoot $framework) $model
        $arguments = @(
            $runner, '--framework', $framework, '--model', $model,
            '--endpoint-url', $EndpointUrl, '--output', $output,
            '--batch-size', "$BatchSize", '--limit', "$limit"
        )
        if (-not $Run) { $arguments += '--dry-run' }
        Write-Host "Framework: $framework; model: $model; output: $output; execute: $Run"
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Stopped at $framework/$model. Saved results are retained; rerun to resume."
        }
    }
}
