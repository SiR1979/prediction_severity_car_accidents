#requires -Version 7.2
<#
Run the committed DVC pipeline in a fresh directory and record its outcome
in local MLflow. Use a Windows Python environment with the repository's
runtime requirements and DVC 3.67.1 installed.

Exit code 3 means both dvc repro and the MLflow recorder returned non-zero.
If only one command returns 3, the launcher returns 1. The original codes
are printed for the commands that ran.

If prepare fails before data/pipeline exists, the launcher warns and
returns a pipeline failure. The MLflow recorder requires that directory
and is skipped in this case.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PythonExe,
    [Parameter(Mandatory)][string]$RawDirectory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

function Get-DvcLauncherExitCode {
    param([int]$DvcExit, [int]$TrackingExit = 0)

    $combinedFailureExitCode = 3
    if ($DvcExit -ne 0 -and $TrackingExit -ne 0) {
        return $combinedFailureExitCode
    }

    $exitCode = if ($DvcExit -ne 0) { $DvcExit } else { $TrackingExit }
    if ($exitCode -eq $combinedFailureExitCode) {
        return 1
    }
    return $exitCode
}

$repository = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$python = (Get-Item -LiteralPath $PythonExe).FullName
if ([IO.Path]::GetFileName($python) -ine 'python.exe' -or
    -not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Select the python.exe from the DVC runtime environment.'
}
$raw = (Get-Item -LiteralPath $RawDirectory).FullName
$rawNames = @(
    'usagers-2021.csv'
    'caracteristiques-2021.csv'
    'lieux-2021.csv'
    'vehicules-2021.csv'
)
foreach ($name in $rawNames) {
    $inputFile = Get-Item -LiteralPath (Join-Path $raw $name)
    if ($inputFile.PSIsContainer -or ($inputFile.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular reference data file: $name"
    }
}

foreach ($name in @('GIT_DIR', 'GIT_WORK_TREE', 'GIT_COMMON_DIR', 'GIT_INDEX_FILE',
                    'GIT_OBJECT_DIRECTORY', 'GIT_ALTERNATE_OBJECT_DIRECTORIES')) {
    if ([Environment]::GetEnvironmentVariable($name, 'Process')) {
        throw "Clear the Git environment override before running: $name"
    }
}
$sourceCommit = git --no-replace-objects -C $repository rev-parse --verify HEAD
if ($LASTEXITCODE -ne 0 -or $sourceCommit -cnotmatch '^[0-9a-f]{40}$') {
    throw 'Could not identify the pipeline source commit.'
}
$workingTreeStatus = git --no-optional-locks --no-replace-objects -C $repository status --porcelain=v1 --untracked-files=normal
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Could not check the working tree status. This run uses the committed HEAD snapshot.'
}
elseif ($workingTreeStatus) {
    Write-Warning 'The working tree has uncommitted changes. This run uses the committed HEAD snapshot.'
}
$version = & $python -m dvc --version
if ($LASTEXITCODE -ne 0 -or $version -ne '3.67.1') {
    throw 'The selected Python environment must have DVC 3.67.1 installed.'
}

$runId = 'dvc-' + [guid]::NewGuid().ToString('N')
$runRoot = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) "car-accident\dvc-runs\$runId"
$project = Join-Path $runRoot 'project'
$archive = Join-Path $runRoot 'source.zip'
New-Item -ItemType Directory -Path $runRoot | Out-Null
Write-Output "DVC_RUN_ID=$runId"
Write-Output "DVC_RUN_DIRECTORY=$runRoot"

git --no-replace-objects -C $repository archive --format=zip --output=$archive $sourceCommit
if ($LASTEXITCODE -ne 0) { throw 'Could not export the committed pipeline source.' }
Expand-Archive -LiteralPath $archive -DestinationPath $project
git -C $project init --quiet
if ($LASTEXITCODE -ne 0) { throw 'Could not initialise Git for the isolated DVC project.' }

$rawCopy = Join-Path $project 'data\raw'
$runDirectory = Join-Path $project 'data\pipeline'
if ((Test-Path -LiteralPath $rawCopy) -or (Test-Path -LiteralPath $runDirectory)) {
    throw 'The committed snapshot already contains a raw data or pipeline output directory.'
}
New-Item -ItemType Directory -Path $rawCopy | Out-Null
foreach ($name in $rawNames) {
    Copy-Item -LiteralPath (Join-Path $raw $name) -Destination (Join-Path $rawCopy $name)
}

$previousPath = $env:PATH
$previousAnalytics = $env:DVC_NO_ANALYTICS
$dvcExit = $null
Push-Location -LiteralPath $project
try {
    $env:PATH = (Split-Path -Parent $python) + [IO.Path]::PathSeparator + $previousPath
    $env:DVC_NO_ANALYTICS = '1'
    & $python -m dvc config --local cache.dir (Join-Path $runRoot 'cache')
    if ($LASTEXITCODE -ne 0) { throw 'Could not configure the isolated DVC cache.' }

    & $python -m dvc repro
    $dvcExit = $LASTEXITCODE
    Write-Output "DVC_REPRO_EXIT_CODE=$dvcExit"

    $gatePath = Join-Path $runDirectory 'acceptance_report.json'
    $gateStatus = $null
    if (Test-Path -LiteralPath $gatePath -PathType Leaf) {
        $gate = Get-Content -LiteralPath $gatePath -Raw | ConvertFrom-Json -AsHashtable
        $gateStatus = $gate['gate_status']
    }

    if ($dvcExit -eq 0 -and $gateStatus -cne 'passed') {
        throw 'DVC succeeded without a passing gate report.'
    }
    if ($dvcExit -ne 0 -and $gateStatus -ceq 'passed') {
        throw 'DVC failed despite a passing gate report. Recording would misrepresent the result.'
    }
    if (-not (Test-Path -LiteralPath $runDirectory -PathType Container)) {
        throw 'The DVC run produced no pipeline directory for the recorder.'
    }

    & $python -B -m src.tracking.track_stage_run `
        --orchestrator dvc --orchestrator-run-id $runId `
        --run-dir data/pipeline --raw-dir data/raw `
        --criteria src/acceptance_criteria.json --source-commit $sourceCommit `
        --tracking-uri http://127.0.0.1:5000 `
        --param quality_gate=team --param "dvc_exit_code=$dvcExit"
    $trackingExit = $LASTEXITCODE
    Write-Output "TRACKING_EXIT_CODE=$trackingExit"

    exit (Get-DvcLauncherExitCode -DvcExit $dvcExit -TrackingExit $trackingExit)
}
catch {
    if ($null -ne $dvcExit -and $dvcExit -ne 0) {
        Write-Warning $_.Exception.Message
        exit (Get-DvcLauncherExitCode -DvcExit $dvcExit)
    }
    throw
}
finally {
    Pop-Location
    $env:PATH = $previousPath
    $env:DVC_NO_ANALYTICS = $previousAnalytics
}
