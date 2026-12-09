[CmdletBinding()]
param(
    [string]$Experiment,
    [string[]]$Jobs = @(),
    [switch]$Full,
    [switch]$Submit
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location -LiteralPath $root
try {
    $env:PYTHONIOENCODING = "utf-8"
    $env:AMLT_AGENT_MODE = "allow_azcli=1"
    $env:AZCOPY_AUTO_LOGIN_TYPE = "AZCLI"
    $validJobs = @("armstrong-mini", "armstrong-nano", "armstrong-70b",
                   "wang-mini", "wang-nano", "wang-70b",
                   "yin-mini", "yin-nano", "yin-70b")
    foreach ($job in $Jobs) {
        if ($validJobs -notcontains $job) { throw "Unknown job: $job" }
    }
    if (-not $Experiment) {
        $mode = "smoke"
        if ($Full) { $mode = "full" }
        $Experiment = "evaluation-$mode-$(Get-Date -Format yyyyMMdd-HHmmss)"
    }
    if ($Experiment -notmatch '^[A-Za-z0-9][A-Za-z0-9_-]*$') {
        throw "Experiment names may contain only letters, digits, hyphens, and underscores."
    }
    if (-not (Test-Path -LiteralPath "inputs\manifest.json")) {
        throw "Prepare inputs first: python scripts\model-generation\prepare_inputs.py"
    }
    $manifests = @{}
    foreach ($framework in @("armstrong", "wang", "yin")) {
        $manifestPath = "inputs\$framework.manifest.json"
        if (-not (Test-Path -LiteralPath $manifestPath)) { $manifestPath = "inputs\manifest.json" }
        $manifests[$framework] = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    }
    $selectedJobs = $Jobs
    if ($selectedJobs.Count -eq 0) { $selectedJobs = $validJobs }
    $total = 0L
    foreach ($job in $selectedJobs) {
        $framework = ($job -split "-")[0]
        $rows = $manifests[$framework].frameworks.$framework.rows
        if ($Full) { $total += $rows } else { $total += [Math]::Min(10, $rows) }
    }
    $arguments = @("run", "amulet.yaml")
    $arguments += @($Jobs | ForEach-Object { ":$_" })
    $snapshots = @($selectedJobs | ForEach-Object {
        $manifests[($_ -split "-")[0]].dataset_id
    } | Select-Object -Unique)
    $arguments += @($Experiment, "--description", "Cross-study research: $total planned rows; snapshots $($snapshots -join ',')", "--yes")
    if ($Full) { $arguments += @("--", "--limit", "0") }
    Write-Host "$($selectedJobs.Count) jobs; $total planned logical requests (retries are additional)."
    Write-Host ("amlt " + (($arguments | ForEach-Object { '"' + $_ + '"' }) -join " "))
    if (-not $Submit) {
        Write-Host "Preview only. Nothing submitted. Add -Submit explicitly to launch."
        return
    }
    if (-not (Test-Path -LiteralPath ".amltconfig")) {
        throw "Run scripts\model-generation\setup.ps1 first."
    }
    foreach ($job in $selectedJobs) {
        $framework = ($job -split "-")[0]
        $snapshot = $manifests[$framework].dataset_id
        if (-not (Test-Path -LiteralPath "inputs\.uploaded-$snapshot-$framework") -and
            -not (Test-Path -LiteralPath "inputs\.uploaded-$snapshot")) {
            throw "Upload this exact prompt snapshot first: scripts\model-generation\setup.ps1 -UploadInputs -Frameworks $framework"
        }
    }
    & amlt schema validate amulet.yaml
    if ($LASTEXITCODE -ne 0) { throw "Config validation failed. Nothing submitted." }
    & amlt @arguments
    if ($LASTEXITCODE -ne 0) { throw "Submission failed. Inspect the error and job status before retrying." }
    & amlt --json-tables status $Experiment
    if ($LASTEXITCODE -ne 0) { throw "Submission returned success, but status verification failed." }
} finally {
    Pop-Location
}
