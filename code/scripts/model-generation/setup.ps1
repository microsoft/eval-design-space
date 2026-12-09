[CmdletBinding()]
param(
    [switch]$UploadInputs,
    [ValidateSet("armstrong", "wang", "yin")]
    [string[]]$Frameworks = @("armstrong", "wang", "yin"),
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Push-Location -LiteralPath $root
try {
    $env:PYTHONIOENCODING = "utf-8"
    $env:AMLT_AGENT_MODE = "allow_azcli=1"
    $env:AZCOPY_AUTO_LOGIN_TYPE = "AZCLI"

    & amlt schema validate amulet.yaml
    if ($LASTEXITCODE -ne 0) { throw "Amulet config validation failed." }

    & az account get-access-token --scope https://storage.azure.com/.default --query expiresOn -o tsv
    if ($LASTEXITCODE -ne 0) { throw "Azure storage authentication failed. Run az login and activate your role." }

    if (-not (Test-Path -LiteralPath ".amltconfig")) {
        & amlt project checkout EvaluationDimensions hchaunderspecification --project-dir .
        if ($LASTEXITCODE -ne 0) {
            throw "Could not check out EvaluationDimensions. Create it explicitly if needed: amlt project create EvaluationDimensions hchaunderspecification --project-dir ."
        }
    }

    $workspaceJson = & amlt --json-tables workspace list manifold --no-update
    if ($LASTEXITCODE -ne 0) { throw "Could not list registered workspaces." }
    $workspaces = ($workspaceJson -join "`n") | ConvertFrom-Json
    if (-not ($workspaces | Where-Object { $_.name -eq "v-hannahcha" })) {
        & amlt workspace add v-hannahcha --yes
        $addExit = $LASTEXITCODE
        $workspaceJson = & amlt --json-tables workspace list manifold --no-update
        if ($LASTEXITCODE -ne 0) { throw "Could not verify workspace registration." }
        $workspaces = ($workspaceJson -join "`n") | ConvertFrom-Json
        if (-not ($workspaces | Where-Object { $_.name -eq "v-hannahcha" })) {
            throw "Workspace registration failed (exit $addExit). No other workspace will be used."
        }
    }

    & amlt project set default-output-dir results
    if ($LASTEXITCODE -ne 0) { throw "Could not set output directory." }
    if (-not (Test-Path -LiteralPath "inputs\manifest.json")) {
        & $Python scripts\model-generation\prepare_inputs.py
        if ($LASTEXITCODE -ne 0) { throw "Input validation failed." }
    }
    if ($UploadInputs) {
        foreach ($framework in $Frameworks) {
            $manifestPath = "inputs\$framework.manifest.json"
            if (-not (Test-Path -LiteralPath $manifestPath)) { $manifestPath = "inputs\manifest.json" }
            & $Python scripts\model-generation\prepare_inputs.py --check --framework $framework --output $manifestPath
            if ($LASTEXITCODE -ne 0) { throw "$framework input snapshot changed. Prepare it again before uploading." }
            $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
            $destination = "datasets/EvaluationDimensions/$($manifest.dataset_id)"
            $filename = $manifest.frameworks.$framework.file
            & amlt storage upload -c amulet.yaml --storage-id prompts "data\prompts\$filename" "$destination/"
            if ($LASTEXITCODE -ne 0) { throw "Failed to upload $filename. No jobs were submitted." }
            Set-Content -LiteralPath "inputs\.uploaded-$($manifest.dataset_id)-$framework" -Value $destination -Encoding ASCII
            Write-Host "Uploaded $filename to $destination."
        }
    } else {
        Write-Host "Prompt upload was not requested. Run this script with -UploadInputs before submitting."
    }
    Write-Host "Setup finished. No jobs were submitted."
} finally {
    Pop-Location
}
