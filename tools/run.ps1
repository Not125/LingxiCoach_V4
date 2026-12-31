param(
    [switch]$NoPause
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$VenvPy = Join-Path $Root '.venv\Scripts\python.exe'
$Log = Join-Path $Root 'run.log'

function Write-Log {
    param([string]$Text)
    $line = "[$(Get-Date -Format 'HH:mm:ss')] $Text"
    Write-Host $line
    try { Add-Content -LiteralPath $Log -Value $line -Encoding UTF8 } catch { }
}

function Fail {
    param([string]$Text)
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Red
    Write-Host " 启动失败" -ForegroundColor Red
    Write-Host "==================================================" -ForegroundColor Red
    Write-Host $Text -ForegroundColor Yellow
    Write-Host ""
    Write-Host "日志：$Log"
    if (-not $NoPause) { Write-Host ""; Read-Host "按回车关闭窗口" | Out-Null }
    exit 1
}

Set-Location $Root
try { Remove-Item -LiteralPath $Log -Force -ErrorAction SilentlyContinue } catch { }

if (-not (Test-Path $VenvPy)) {
    Fail "还没有安装环境（缺少 .venv）。`n请先双击 install_windows.bat。"
}

& $VenvPy -c "import fastapi, uvicorn, ultralytics, cv2, lap" 2>$null
if ($LASTEXITCODE -ne 0) {
    Fail "依赖不完整。`n请重新双击 install_windows.bat。"
}

if (-not (Test-Path (Join-Path $Root 'models\yolo11n-pose.pt'))) {
    Fail "缺少模型文件 models\yolo11n-pose.pt。`n请重新解压完整的压缩包。"
}

$port = 8000
$busy = $false
try {
    $busy = [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
} catch { }
if ($busy) {
    Fail "端口 $port 已被占用。`n请关掉占用它的程序（常见是上一次启动的窗口没关），或用浏览器直接打开 http://127.0.0.1:$port 看看是不是已经在跑。"
}

Write-Host "=================================================="
Write-Host " 灵犀 · 体育课堂姿态分析 V4.0"
Write-Host "=================================================="
Write-Log "项目目录：$Root"
Write-Log "浏览器打开： http://127.0.0.1:$port"
Write-Log "关闭服务：在本窗口按 Ctrl+C"
Write-Host ""

# 经由 cmd.exe 合并 stdout/stderr：Windows PowerShell 5.1 在 Stop 模式下
# 会把 uvicorn 写到 stderr 的 INFO 日志当作终止错误，导致服务刚启动就误报失败。
# cmd 的 2>&1 在原生层合并，PowerShell 只会收到普通输出行。
$cmdLine = '"' + $VenvPy + '" -u -m app.main 2>&1'
& cmd.exe /d /s /c $cmdLine | Tee-Object -FilePath $Log -Append

$code = $LASTEXITCODE
Write-Host ""
if ($code -ne 0) {
    Fail "服务异常退出（返回码 $code）。请把 run.log 发给开发者。"
}
if (-not $NoPause) { Read-Host "服务已停止，按回车关闭窗口" | Out-Null }
exit 0
