# RegionMap をバックグラウンドで起動・停止する (Windows)。start.cmd / stop.cmd から呼ばれます。
#   start           起動(Bedrock サーバーも自動起動の設定どおりに起動)
#   stop [-Force]   停止(Bedrock サーバーはワールドを保存してから止まる)。生成中は -Force が必要
#   status          動いているかどうか
param(
    [Parameter(Position = 0)][ValidateSet("start", "stop", "status")][string]$Action = "status",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root "data"
$port = 8765
$cfgPath = Join-Path $data "config.json"
if (Test-Path $cfgPath) {
    try { $p = (Get-Content $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json).port; if ($p) { $port = [int]$p } } catch {}
}
$base = "http://127.0.0.1:$port"

function Test-Up {
    try { return (Invoke-RestMethod "$base/api/health" -TimeoutSec 2).app -eq "regionmap" } catch { return $false }
}

# Processes of this app (the .venv launcher and its Python) and of its Bedrock server. The health
# check alone is not enough: an app can stop answering while it is still shutting down.
function Get-Leftovers {
    $bds = (Join-Path $root "server\bedrock_server.exe").ToLower()
    @(Get-CimInstance Win32_Process -Filter "name='python.exe' or name='bedrock_server.exe'" | Where-Object {
        ($_.Name -eq "python.exe" -and $_.CommandLine -match '-m\s+regionmap\.app') -or
        ($_.Name -eq "bedrock_server.exe" -and $_.ExecutablePath -and $_.ExecutablePath.ToLower() -eq $bds) })
}

function Wait-Until([scriptblock]$cond, [int]$seconds) {
    $end = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $end) {
        if (& $cond) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

switch ($Action) {
    "status" {
        if (Test-Up) { Write-Host "RegionMap は動いています: http://localhost:$port/" } else { Write-Host "RegionMap は止まっています" }
    }
    "start" {
        if (Test-Up) { Write-Host "RegionMap はもう動いています: http://localhost:$port/"; exit 0 }
        $left = Get-Leftovers
        if ($left.Count) {
            Write-Host "終わりきっていない RegionMap か Bedrock サーバーが残っています(PID $(($left.ProcessId) -join ', '))。"
            Write-Host "しばらく待ってからもう一度起動するか、stop.cmd -Force で止めてください"
            exit 1
        }
        $py = Join-Path $root ".venv\Scripts\python.exe"
        if (-not (Test-Path $py)) { Write-Host "Python の環境 (.venv) がありません。先に uv sync を実行してください"; exit 1 }
        $logs = Join-Path $root "logs"
        New-Item -ItemType Directory -Force $logs | Out-Null
        $stamp = Get-Date -Format "yyyyMMdd-HHmmss"
        $out = Join-Path $logs "regionmap-$stamp.log"
        $err = Join-Path $logs "regionmap-$stamp.err.log"
        $proc = Start-Process -FilePath $py -ArgumentList "-m", "regionmap.app" -WorkingDirectory $root `
            -WindowStyle Hidden -RedirectStandardOutput $out -RedirectStandardError $err -PassThru
        if (-not (Wait-Until { Test-Up } 60)) {
            Write-Host "起動を確認できませんでした。ログを見てください: $err"
            exit 1
        }
        Write-Host "起動しました: http://localhost:$port/  (PID $($proc.Id))"
        Write-Host "合言葉: $data\token.txt   ログ: $out"
    }
    "stop" {
        if (-not (Test-Up)) {
            $left = Get-Leftovers
            if (-not $left.Count) { Write-Host "RegionMap は止まっています"; exit 0 }
            Write-Host "応答しないプロセスが残っています(PID $(($left.ProcessId) -join ', '))"
            if (-not (Wait-Until { (Get-Leftovers).Count -eq 0 } 30)) {
                if (-not $Force) { Write-Host "強制的に止める場合: stop.cmd -Force(保存されていない変更は失われます)"; exit 1 }
                Get-Leftovers | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            }
            Write-Host "停止しました"; exit 0
        }
        $tokPath = Join-Path $data "token.txt"
        if (-not (Test-Path $tokPath)) { Write-Host "合言葉のファイルがありません: $tokPath"; exit 1 }
        $tok = (Get-Content $tokPath -Raw).Trim()
        $q = if ($Force) { "?force=true" } else { "" }
        try {
            Invoke-RestMethod "$base/api/shutdown$q" -Method Post -Headers @{ Authorization = "Bearer $tok" } -TimeoutSec 10 | Out-Null
        } catch {
            $code = $_.Exception.Response.StatusCode.value__
            if ($code -eq 409) { Write-Host "生成中のため止めませんでした。強制する場合: stop.cmd -Force (生成は後で再開できます)"; exit 2 }
            if ($code -eq 401) { Write-Host "合言葉が違います: $tokPath"; exit 1 }
            throw
        }
        Write-Host "停止しています(Bedrock サーバーはワールドを保存してから止まります)..."
        # until the processes are gone, not only until the app stops answering
        if (-not (Wait-Until { (Get-Leftovers).Count -eq 0 } 90)) {
            $left = Get-Leftovers
            if (-not $Force) {
                Write-Host "90 秒たってもプロセスが残っています(PID $(($left.ProcessId) -join ', '))。強制的に止める場合: stop.cmd -Force"
                exit 1
            }
            $left | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
        }
        Write-Host "停止しました"
    }
}
