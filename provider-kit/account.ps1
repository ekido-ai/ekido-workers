# What this computer earned, or a signed note that it belongs to an Ekido account. The app runs this. Prints one line of JSON.
#   powershell -ExecutionPolicy Bypass -File .\account.ps1 earnings
#   powershell -ExecutionPolicy Bypass -File .\account.ps1 link --user-id <id>
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Run setup.ps1 first." }
$env:PYTHONPATH = "$PSScriptRoot\core;$PSScriptRoot\agent;$PSScriptRoot\runtime"
Set-Location $PSScriptRoot
& $py -m ekido_agent.account @args
exit $LASTEXITCODE
