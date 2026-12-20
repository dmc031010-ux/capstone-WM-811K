param(
    [switch]$Sync,
    [int]$Port = 5000,
    [string]$HostAddr = "127.0.0.1"
)

$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$VenvDir = "C:\Users\HoMe\AppData\Local\mlflow-venv"
$PyExe = Join-Path $VenvDir "Scripts\python.exe"
$MlflowExe = Join-Path $VenvDir "Scripts\mlflow.exe"
$DbUri = "sqlite:///F:/umm_export/umm_models/mlflow/mlflow.db"
$ArtifactRoot = "file:///F:/umm_export/umm_models/mlflow/artifacts"

if (-not (Test-Path $MlflowExe)) {
    Write-Error "MLflow executable not found at $MlflowExe"
    exit 1
}

if ($Sync) {
    & $PyExe (Join-Path $PSScriptRoot "sync_mlflow.py")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Output "Starting MLflow UI at http://${HostAddr}:${Port}"
& $MlflowExe ui --backend-store-uri $DbUri --default-artifact-root $ArtifactRoot --host $HostAddr --port $Port
