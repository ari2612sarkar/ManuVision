# Launch TalapatraAI locally
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
uvicorn app.server:app --host 0.0.0.0 --port 8000
