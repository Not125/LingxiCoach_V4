param(
    [switch]$NoPause,   # 不等待按键（用于自动化测试）
    [switch]$SkipPip,   # 只建虚拟环境，不装依赖（用于自检）
    [switch]$Gpu        # 安装 CUDA 版 torch
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root '.venv'
$VenvPy = Join-Path $Venv 'Scripts\python.exe'
$Log = Join-Path $Root 'install.log'
$Req = Join-Path $Root 'requirements.txt'
$Model = Join-Path $Root 'models\yolo11n-pose.pt'

function Write-Log {
    param([string]$Text)
    $ts = Get-Date -Format 'HH:mm:ss'
    $line = "[$ts] $Text"
    Write-Host $line
    try { Add-Content -LiteralPath $Log -Value $line -Encoding UTF8 } catch { }
}

function Fail {
    param([string]$Text)
    Write-Host ""
    Write-Host "==================================================" -ForegroundColor Red
    Write-Host " 安装失败" -ForegroundColor Red
    Write-Host "==================================================" -ForegroundColor Red
    Write-Host $Text -ForegroundColor Yellow
    Write-Host ""
    Write-Host "完整日志已写入：$Log"
    Write-Host "请把这个 install.log 发给开发者。"
    if (-not $NoPause) { Write-Host ""; Read-Host "按回车关闭窗口" | Out-Null }
    exit 1
}

function Invoke-Step {
    # 运行外部命令并把输出写进日志；原生命令写 stderr 不会中断脚本
    param([string]$Exe, [string[]]$ArgList = @())
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $code = 0
    try {
        & $Exe @ArgList 2>&1 | ForEach-Object { Write-Log "    $_" }
        $code = $LASTEXITCODE
    } catch {
        Write-Log "    命令报错：$($_.Exception.Message)"
        $code = 1
    } finally {
        $ErrorActionPreference = $prev
    }
    return $code
}


# 每次运行重建日志，避免新旧混淆
try { Remove-Item -LiteralPath $Log -Force -ErrorAction SilentlyContinue } catch { }
New-Item -ItemType File -Path $Log -Force | Out-Null

Write-Host "=================================================="
Write-Host " 灵犀 · 体育课堂姿态分析 V4.0  安装程序"
Write-Host "=================================================="
Write-Log "project root: $Root"
Write-Log "OS: $([System.Environment]::OSVersion.VersionString)  PowerShell: $($PSVersionTable.PSVersion)"
Write-Log "64-bit process: $([System.Environment]::Is64BitProcess)"

# ---------------------------------------------------------------- 1. 找 Python
Write-Log "步骤 1/4：查找 Python"
$pyExe = $null
$pyArgs = @()

$probe = 'import sys; print(sys.version.split()[0]); print(sys.executable)'

function Test-Python {
    param([string]$Exe, [string[]]$PreArgs)
    try {
        $out = & $Exe @PreArgs -c $probe 2>&1
        if ($LASTEXITCODE -ne 0) { return $null }
        $lines = @($out | ForEach-Object { "$_".Trim() } | Where-Object { $_ -ne '' })
        if ($lines.Count -lt 2) { return $null }
        $ver = $lines[0]
        $real = $lines[1]
        # 排除 Microsoft Store 的占位 python.exe
        if ($real -like '*\WindowsApps\python.exe') { return $null }
        return [pscustomobject]@{ Version = $ver; Exe = $real }
    } catch {
        return $null
    }
}

$candidates = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    $candidates += @{ Exe = 'py'; Args = @('-3') }
}
if (Get-Command python -ErrorAction SilentlyContinue) {
    $candidates += @{ Exe = 'python'; Args = @() }
}
foreach ($base in @("$env:LOCALAPPDATA\Programs\Python", "$env:ProgramFiles\Python313",
                    "$env:ProgramFiles\Python312", "$env:ProgramFiles\Python311")) {
    if (Test-Path $base) {
        Get-ChildItem $base -Directory -Filter 'Python*' -ErrorAction SilentlyContinue | ForEach-Object {
            $exe = Join-Path $_.FullName 'python.exe'
            if (Test-Path $exe) { $candidates += @{ Exe = $exe; Args = @() } }
        }
    }
}

foreach ($c in $candidates) {
    $r = Test-Python -Exe $c.Exe -PreArgs $c.Args
    if ($r) {
        $major = [int]($r.Version.Split('.')[0])
        $minor = [int]($r.Version.Split('.')[1])
        Write-Log "  找到 Python $($r.Version)  ->  $($r.Exe)"
        if ($major -lt 3 -or ($major -eq 3 -and $minor -lt 9)) {
            Write-Log "  版本过低，跳过（需要 3.9 及以上）"
            continue
        }
        $pyExe = $r.Exe
        break
    }
}

if (-not $pyExe) {
    Fail @"
没有找到可用的 Python。

请安装 Python 3.11 或更新版本（3.14 也可以）：
  https://www.python.org/downloads/windows/

安装时务必勾选：
  [x] Add python.exe to PATH
  [x] py launcher

装完重新打开这个安装程序。
"@
}

Write-Log "使用解释器：$pyExe"

# ---------------------------------------------------------------- 2. 建虚拟环境
Write-Log "步骤 2/4：创建 .venv"

$needCreate = $true
if (Test-Path $VenvPy) {
    try {
        $v = & $VenvPy -c "import sys; print(sys.version.split()[0])" 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Log "  已存在可用的 .venv（Python $v），直接复用"
            $needCreate = $false
        }
    } catch { }
}

if ($needCreate) {
    if (Test-Path $Venv) {
        Write-Log "  发现损坏的 .venv，删除重建"
        Remove-Item -LiteralPath $Venv -Recurse -Force -ErrorAction SilentlyContinue
    }
    Write-Log "  执行：$pyExe -m venv .venv"
    $null = Invoke-Step -Exe $pyExe -ArgList @('-m', 'venv', $Venv)

    if (-not (Test-Path $VenvPy)) {
        # ensurepip 在部分环境（受限权限 / 特殊沙箱 / 杀软拦截）会失败，
        # 这里退一步：先建不带 pip 的环境，再把 pip 装进 site-packages。
        Write-Log "  ensurepip 失败，改用 --without-pip 方式重试"
        Remove-Item -LiteralPath $Venv -Recurse -Force -ErrorAction SilentlyContinue
        $null = Invoke-Step -Exe $pyExe -ArgList @('-m', 'venv', '--without-pip', $Venv)

        if (Test-Path $VenvPy) {
            Write-Log "  引导 pip 到 .venv\Lib\site-packages"
            $null = Invoke-Step -Exe $pyExe -ArgList @('-m', 'pip', 'install', '--no-warn-script-location',
                '--disable-pip-version-check', '--target', (Join-Path $Venv 'Lib\site-packages'), 'pip')
        }
    }

    if (-not (Test-Path $VenvPy)) {
        Fail @"
创建虚拟环境失败。

常见原因：
  1) 项目放在中文路径或很深的目录 —— 换到 D:\LingxiCoach_V4 这种纯英文短路径再试
  2) 杀毒软件拦截 —— 把项目目录加入白名单
  3) 磁盘空间不足 —— 需要至少 3 GB 空闲
  4) Python 安装不完整 —— 重装 Python 时勾选 "pip" 组件

完整报错在 install.log 里。
"@
    }

    $code = Invoke-Step -Exe $VenvPy -ArgList @('-m', 'pip', '--version')
    if ($code -ne 0) {
        Fail @"
虚拟环境里的 pip 不可用。

这在少数受限环境（企业安全策略、沙箱、杀软拦截）下会发生。
可以手动修复后再跑一次本安装程序：

  "$pyExe" -m ensurepip --upgrade
  或者把项目放到 D:\ 这类普通目录重试

完整报错在 install.log 里。
"@
    }
    Write-Log "  .venv 创建成功"
}

# ---------------------------------------------------------------- 3. 装依赖
Write-Log "步骤 3/4：安装依赖"
if ($SkipPip) {
    Write-Log "  已指定 -SkipPip，跳过"
} else {
    $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
    $null = Invoke-Step -Exe $VenvPy -ArgList @('-m', 'pip', 'install', '--upgrade', 'pip')

    if ($Gpu) {
        Write-Log "  安装 CUDA 版 torch（约 2.6 GB，慢）"
        $null = Invoke-Step -Exe $VenvPy -ArgList @('-m', 'pip', 'install',
            '--index-url', 'https://download.pytorch.org/whl/cu126',
            'torch==2.9.1+cu126', 'torchvision==0.24.1+cu126')
    }

    $pipCode = Invoke-Step -Exe $VenvPy -ArgList @('-m', 'pip', 'install', '-r', $Req)
    if ($pipCode -ne 0) {
        Fail @"
依赖安装失败（pip 返回 $pipCode）。

最常见原因是网络。可以先在浏览器打开 https://pypi.org 确认能访问，
或者换国内镜像重试：

  .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

完整报错在 install.log 里。
"@
    }
    Write-Log "  依赖安装完成"
}

# ---------------------------------------------------------------- 4. 自检
Write-Log "步骤 4/4：自检"

$missing = @()
if (-not $SkipPip) {
    foreach ($m in @('fastapi', 'uvicorn', 'ultralytics', 'cv2', 'numpy', 'scipy', 'lap')) {
        $null = & $VenvPy -c "import $m" 2>&1
        if ($LASTEXITCODE -ne 0) { $missing += $m }
    }
}
if ($missing.Count -gt 0) {
    Fail "以下模块导入失败：$($missing -join ', ')`n依赖没有装全，请重跑安装程序。"
}

if (-not (Test-Path $Model)) {
    Write-Log "  [警告] 缺少模型文件 models\yolo11n-pose.pt，分析功能将不可用"
} else {
    Write-Log "  模型文件正常：$([math]::Round((Get-Item $Model).Length / 1MB, 2)) MB"
}

$dev = "cpu"
try {
    $devOut = & $VenvPy -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>$null
    $dev = "$devOut".Trim()
} catch { }
Write-Log "  推理设备：$dev"

Write-Host ""
Write-Host "==================================================" -ForegroundColor Green
Write-Host " 安装完成" -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
Write-Host " 下一步：双击 run_windows.bat"
Write-Host " 然后浏览器打开 http://127.0.0.1:8000"
Write-Host " 日志：$Log"
if (-not $NoPause) { Write-Host ""; Read-Host "按回车关闭窗口" | Out-Null }
exit 0
