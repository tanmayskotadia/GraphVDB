@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined PORT set "PORT=8080"
if defined MODEL_ORIGIN (
    echo This shortcut runs the local edition. Clear MODEL_ORIGIN first.
    goto failed
)
if /i "%~1"=="--no-browser" set "VECTORDB_NO_BROWSER=1"
powershell.exe -NoProfile -Command ^
  "$ErrorActionPreference='Stop';" ^
  "$port=[int]$env:PORT; if ($port -lt 1 -or $port -gt 65535 -or $env:PORT -notmatch '^[0-9]+$') {throw 'Invalid PORT'};" ^
  "$url='http://127.0.0.1:'+$port;" ^
  "New-Item -Path 'bin' -ItemType Directory -Force | Out-Null; $binary=Get-Item -LiteralPath '.\bin\db.exe' -ErrorAction SilentlyContinue;" ^
  "$sources=Get-ChildItem -File -Path 'backend','third_party' -Recurse;" ^
  "$rebuild=(-not $binary) -or ($sources.Where({$_.LastWriteTimeUtc -gt $binary.LastWriteTimeUtc}).Count -gt 0);" ^
  "function Test-VectorDBReady { try { return (Invoke-RestMethod ($url+'/items?versioned=1') -TimeoutSec 2 -MaximumRedirection 0).demo.dimension -gt 0 } catch { return $false } };" ^
  "if (-not (Test-VectorDBReady)) {" ^
  "  if ($rebuild) {" ^
  "    Write-Host 'Building VectorDB with MinGW...';" ^
  "    $target='bin\db-build-'+$PID+'.exe';" ^
  "    g++ -std=c++17 -D_WIN32_WINNT=0x0A00 -O2 -static backend/main.cpp -o $target -lws2_32 -lcrypt32;" ^
  "    if ($LASTEXITCODE -ne 0) {throw 'Build failed. The previous executable is unchanged.'};" ^
  "    Move-Item -LiteralPath $target -Destination '.\bin\db.exe' -Force;" ^
  "  };" ^
  "  $db=Start-Process -FilePath (Resolve-Path '.\bin\db.exe').Path -WorkingDirectory $PWD.Path -WindowStyle Hidden -PassThru;" ^
  "  for ($i=0; $i -lt 12; $i++) { Start-Sleep -Milliseconds 250; if ($db.HasExited) {throw 'Server exited. Check PORT and config/demo.json, or run bin\db.exe to see the error.'}; if (Test-VectorDBReady) {break} };" ^
  "  if ($i -eq 12) {throw 'VectorDB did not become ready.'};" ^
  "} elseif ($rebuild) {" ^
  "  Write-Warning 'Reusing a running server. Save snapshots and restart the server to pick up C++ changes.';" ^
  "};" ^
  "if (-not $env:OLLAMA_URL -and -not $env:OLLAMA_HOST) {" ^
  "  try { $null=Invoke-RestMethod 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 -MaximumRedirection 0 } catch {" ^
  "    $ollama=Get-Command ollama.exe -CommandType Application -ErrorAction SilentlyContinue;" ^
  "    if ($ollama) { Start-Process -FilePath $ollama.Source -ArgumentList 'serve' -WindowStyle Hidden -ErrorAction Continue } else { Write-Warning 'Ollama is offline. Numeric search is available.' }" ^
  "  }" ^
  "};" ^
  "Write-Host ('VectorDB is running at '+$url)"
if errorlevel 1 goto failed
if not defined VECTORDB_NO_BROWSER start "" "http://127.0.0.1:%PORT%/"
exit /b 0

:failed
if /i not "%~1"=="--no-browser" pause
exit /b 1
