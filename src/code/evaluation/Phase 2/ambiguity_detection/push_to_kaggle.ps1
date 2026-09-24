# Push the converted dataset + training notebook to Kaggle and start a GPU run.
#
# Credentials: no ~/.kaggle/kaggle.json needed. Put your token in a ".env" file
# next to this script (copy .env.example -> .env), holding:
#     KAGGLE_USERNAME=your_kaggle_username
#     KAGGLE_KEY=your_kaggle_api_key
# The Kaggle CLI reads these as environment variables; this script loads the .env
# into the process env before calling it. (.env is gitignored — token stays local.)
#
# Prerequisites (one-time):
#   1. pip install kaggle
#   2. Fill in .env (see above), OR pass -Username and set $env:KAGGLE_KEY yourself.
#   3. Phone-verify your Kaggle account (required for GPU + internet in kernels).
#
# Usage:
#   .\push_to_kaggle.ps1                       # reads username+key from .env
#   .\push_to_kaggle.ps1 -Username otheruser   # override the .env username
#   .\push_to_kaggle.ps1 -SkipData             # kernel only (dataset already up)
#   .\push_to_kaggle.ps1 -EnvFile ..\..\.env   # use a different .env location

param(
    [string]$Username,
    [string]$EnvFile,
    [switch]$SkipData
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Import-DotEnv($path) {
    if (-not (Test-Path $path)) { return $false }
    foreach ($line in Get-Content $path) {
        $trimmed = $line.Trim()
        if ($trimmed -eq "" -or $trimmed.StartsWith("#")) { continue }
        $eq = $trimmed.IndexOf("=")
        if ($eq -lt 1) { continue }
        $key = $trimmed.Substring(0, $eq).Trim()
        $val = $trimmed.Substring($eq + 1).Trim().Trim('"').Trim("'")
        Set-Item -Path "Env:$key" -Value $val
    }
    Write-Host "Loaded credentials from $path"
    return $true
}

# Load .env: explicit -EnvFile, else next to this script, else repo-root .env.
$repoRoot = (Resolve-Path (Join-Path $here "..\..\..\..\..")).Path
# data/ moved out of the code tree in the merge -- it's no longer a sibling of this script.
$dataDir = Join-Path $repoRoot "src\data\processed\evaluation\exp01-07_baseline"
$envCandidates = @()
if ($EnvFile) { $envCandidates += $EnvFile }
$envCandidates += (Join-Path $here ".env")
$envCandidates += (Join-Path $repoRoot ".env")
$loaded = $false
foreach ($cand in $envCandidates) {
    if (Import-DotEnv $cand) { $loaded = $true; break }
}
if (-not $loaded) {
    Write-Host "No .env found (looked in: $($envCandidates -join '; '))." -ForegroundColor Yellow
    Write-Host "Relying on existing environment / ~/.kaggle/kaggle.json." -ForegroundColor Yellow
}

if (-not $Username) { $Username = $env:KAGGLE_USERNAME }
if (-not $Username) {
    throw "No Kaggle username. Set KAGGLE_USERNAME in .env or pass -Username."
}
# Kaggle CLI 2.x (installed here: 2.2.3) accepts KAGGLE_USERNAME/KAGGLE_KEY for READS
# but requires KAGGLE_API_TOKEN for WRITES (dataset create / kernel push). The classic
# key value works as that token, so mirror it across.
if (-not $env:KAGGLE_API_TOKEN -and $env:KAGGLE_KEY) { $env:KAGGLE_API_TOKEN = $env:KAGGLE_KEY }
if (-not $env:KAGGLE_KEY -and -not (Test-Path (Join-Path $env:USERPROFILE ".kaggle\kaggle.json"))) {
    throw "No KAGGLE_KEY in env and no ~/.kaggle/kaggle.json. Fill in .env (see .env.example)."
}

function Set-KaggleUsername($path) {
    $raw = Get-Content $path -Raw
    $new = $raw -replace "<KAGGLE_USERNAME>", $Username
    if ($new -ne $raw) { Set-Content -Path $path -Value $new -Encoding utf8 }
}

Set-KaggleUsername (Join-Path $dataDir "dataset-metadata.json")
Set-KaggleUsername (Join-Path $here "kaggle\kernel-metadata.json")

if (-not $SkipData) {
    Write-Host "== Pushing dataset $Username/clarifigraph-ambiguity-v1 =="
    $existing = kaggle datasets list -m -s "clarifigraph-ambiguity-v1" 2>$null | Out-String
    if ($existing -match "clarifigraph-ambiguity-v1") {
        kaggle datasets version -p $dataDir -m "update $(Get-Date -Format s)" --dir-mode zip
    }
    else {
        kaggle datasets create -p $dataDir --dir-mode zip
    }
    Write-Host "Waiting 60s for dataset processing before kernel push..."
    Start-Sleep -Seconds 60
}

Write-Host "== Pushing + starting kernel $Username/clarifigraph-ambiguity-modernbert =="
kaggle kernels push -p (Join-Path $here "kaggle")

Write-Host ""
Write-Host "Monitor:  kaggle kernels status $Username/clarifigraph-ambiguity-detection-modernbert"
Write-Host "Fetch  :  kaggle kernels output $Username/clarifigraph-ambiguity-detection-modernbert -p `"$here\results`""
