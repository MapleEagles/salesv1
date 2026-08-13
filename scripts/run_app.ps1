Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$AppPath = Join-Path $ProjectRoot "app.py"
$LogDir = Join-Path $ProjectRoot "logs"
$LauncherLog = Join-Path $LogDir "launcher.log"
$HealthCheckLog = Join-Path $LogDir "health_check.log"
$StdoutLog = Join-Path $LogDir "streamlit.stdout.log"
$StderrLog = Join-Path $LogDir "streamlit.stderr.log"
$PidFile = Join-Path $LogDir "streamlit.pid"
$AppUrl = "http://127.0.0.1:8501"
$OllamaTagsUrl = "http://127.0.0.1:11434/api/tags"
$RequiredOllamaModels = @("qwen3:14b", "bge-m3:latest")

function Write-Info {
    param([string]$Message)
    Write-Host $Message
}

function Find-OllamaExecutable {
    $Candidates = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
        (Join-Path $env:LOCALAPPDATA "Ollama\ollama.exe"),
        "C:\Program Files\Ollama\ollama.exe"
    )

    foreach ($Candidate in $Candidates) {
        if (Test-Path -LiteralPath $Candidate) {
            return $Candidate
        }
    }

    $Command = Get-Command ollama -ErrorAction SilentlyContinue
    if ($null -ne $Command) {
        return $Command.Source
    }

    return $null
}

function Test-HttpOk {
    param([string]$Url)
    try {
        $Response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
        return ($Response.StatusCode -ge 200 -and $Response.StatusCode -lt 500)
    }
    catch {
        return $false
    }
}

function Wait-HttpOk {
    param(
        [string]$Url,
        [int]$TimeoutSeconds
    )
    $Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $Deadline) {
        if (Test-HttpOk $Url) {
            return $true
        }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Open-AppBrowser {
    Start-Process $AppUrl | Out-Null
}

function Ensure-OllamaService {
    if (Test-HttpOk $OllamaTagsUrl) {
        Write-Info "Ollama 服务已运行。"
        return
    }

    $OllamaExe = Find-OllamaExecutable
    if (-not $OllamaExe) {
        throw "未找到 Ollama 可执行文件。请安装 Ollama，或确认 ollama.exe 位于常见安装目录。"
    }

    Write-Info "Ollama 服务未运行，正在后台启动：$OllamaExe"
    Start-Process -FilePath $OllamaExe -ArgumentList @("serve") -WindowStyle Hidden | Out-Null
    if (-not (Wait-HttpOk $OllamaTagsUrl 30)) {
        throw "Ollama 服务启动超时。请手动启动 Ollama 后重试。"
    }
    Write-Info "Ollama 服务启动成功。"
}

function Get-OllamaModelNames {
    $Response = Invoke-WebRequest -Uri $OllamaTagsUrl -UseBasicParsing -TimeoutSec 5
    $Payload = $Response.Content | ConvertFrom-Json
    $Names = @()
    foreach ($Model in $Payload.models) {
        if ($null -ne $Model.name) {
            $Names += [string]$Model.name
        } elseif ($null -ne $Model.model) {
            $Names += [string]$Model.model
        }
    }
    return $Names
}

function Ensure-OllamaModels {
    $AvailableModels = Get-OllamaModelNames
    $MissingModels = @()
    foreach ($Model in $RequiredOllamaModels) {
        if ($AvailableModels -notcontains $Model) {
            $MissingModels += $Model
        }
    }

    if ($MissingModels.Count -eq 0) {
        Write-Info "Ollama 模型已就绪：$($RequiredOllamaModels -join ', ')"
        return
    }

    Write-Info "缺少 Ollama 模型：$($MissingModels -join ', ')"
    if ($Host.Name -ne "ConsoleHost") {
        throw "缺少 Ollama 模型。请运行 scripts\setup_models.ps1 下载后重试。"
    }

    $Answer = Read-Host "是否现在自动下载缺失模型？输入 Y 确认"
    if ($Answer -notin @("Y", "y")) {
        throw "缺少 Ollama 模型，用户取消自动下载。请运行 scripts\setup_models.ps1 后重试。"
    }

    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $ProjectRoot "scripts\setup_models.ps1")
    if ($LASTEXITCODE -ne 0) {
        throw "Ollama 模型下载失败。请查看 logs\launcher.log。"
    }
}

function Get-Port8501Processes {
    $Connections = @(Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue)
    $Processes = @()
    foreach ($Connection in $Connections) {
        $ProcessInfo = Get-CimInstance Win32_Process -Filter ("ProcessId=" + $Connection.OwningProcess) -ErrorAction SilentlyContinue
        if ($null -ne $ProcessInfo) {
            $Processes += $ProcessInfo
        }
    }
    return $Processes
}

function Test-ProjectStreamlitRunning {
    foreach ($ProcessInfo in (Get-Port8501Processes)) {
        $CommandLine = [string]$ProcessInfo.CommandLine
        if ($CommandLine.Contains($ProjectRoot) -and $CommandLine.Contains("streamlit") -and $CommandLine.Contains("app.py")) {
            return $true
        }
    }
    return $false
}

function Test-Port8501Occupied {
    return (Test-Port8501Listening)
}

function Test-Port8501Listening {
    $Connections = @(Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue)
    if (@($Connections).Count -gt 0) {
        return $true
    }

    $NetstatOutput = @(netstat -ano -p tcp)
    foreach ($Line in $NetstatOutput) {
        $NormalizedLine = [regex]::Replace([string]$Line, "\s+", " ").Trim()
        if (
            $NormalizedLine -match "LISTENING" -and
            $NormalizedLine -match ":8501\s"
        ) {
            return $true
        }
    }

    return $false
}

function Normalize-ProcessPathEnvironment {
    $EnvironmentVariables = [System.Environment]::GetEnvironmentVariables("Process")
    $HasPath = $false
    $HasUpperPath = $false

    foreach ($Key in $EnvironmentVariables.Keys) {
        if ([string]$Key -ceq "Path") {
            $HasPath = $true
        }
        if ([string]$Key -ceq "PATH") {
            $HasUpperPath = $true
        }
    }

    if ($HasPath -and $HasUpperPath) {
        [System.Environment]::SetEnvironmentVariable("PATH", $null, "Process")
    }
}

function ConvertTo-ProcessArgumentLine {
    param([string[]]$Arguments)

    $EscapedArguments = @()
    foreach ($Argument in $Arguments) {
        $EscapedArgument = $Argument.Replace('"', '\"')
        if ($EscapedArgument -match "\s") {
            $EscapedArguments += '"' + $EscapedArgument + '"'
        }
        else {
            $EscapedArguments += $EscapedArgument
        }
    }

    return ($EscapedArguments -join " ")
}

function Get-LastLogLines {
    param(
        [string]$Path,
        [int]$LineCount = 100
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return @("[日志文件不存在] $Path")
    }

    $Lines = @(Get-Content -LiteralPath $Path -Tail $LineCount -ErrorAction SilentlyContinue)
    if (@($Lines).Count -eq 0) {
        return @("[日志文件为空] $Path")
    }
    return $Lines
}

function Write-StreamlitLogTail {
    Write-Info "Streamlit stdout 最后 100 行："
    foreach ($Line in (Get-LastLogLines $StdoutLog 100)) {
        Write-Host $Line
    }

    Write-Info "Streamlit stderr 最后 100 行："
    foreach ($Line in (Get-LastLogLines $StderrLog 100)) {
        Write-Host $Line
    }
}

function Start-StreamlitProcess {
    $StreamlitArgs = @(
        "-m",
        "streamlit",
        "run",
        $AppPath,
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8501",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false"
    )
    $StreamlitArgumentLine = ConvertTo-ProcessArgumentLine $StreamlitArgs

    if (Test-Path -LiteralPath $StdoutLog) {
        Remove-Item -LiteralPath $StdoutLog -Force
    }
    if (Test-Path -LiteralPath $StderrLog) {
        Remove-Item -LiteralPath $StderrLog -Force
    }

    Normalize-ProcessPathEnvironment

    $Process = Start-Process `
        -FilePath $PythonExe `
        -ArgumentList $StreamlitArgumentLine `
        -WorkingDirectory $ProjectRoot `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog `
        -PassThru `
        -WindowStyle Hidden

    $Deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $Deadline) {
        if ($Process.HasExited) {
            Write-Info "Streamlit 进程提前退出，退出码：$($Process.ExitCode)"
            Write-StreamlitLogTail
            return $null
        }

        if (Test-Port8501Listening) {
            Start-Sleep -Seconds 1
            if ($Process.HasExited) {
                Write-Info "Streamlit 进程在监听后立即退出，退出码：$($Process.ExitCode)"
                Write-StreamlitLogTail
                return $null
            }
            if (-not (Test-HttpOk $AppUrl) -and -not (Test-Port8501Listening)) {
                Write-Info "Streamlit 端口未稳定监听。"
                Write-StreamlitLogTail
                return $null
            }
            [System.IO.File]::WriteAllText($PidFile, [string]$Process.Id, [System.Text.UTF8Encoding]::new($false))
            Write-Info "Streamlit PID：$($Process.Id)"
            return $Process
        }

        Start-Sleep -Milliseconds 500
    }

    Write-Info "Streamlit 启动超时，30 秒内未监听 8501。"
    Write-StreamlitLogTail
    return $null
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Write-Info "项目目录：$ProjectRoot"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "未找到虚拟环境 Python：$PythonExe。请先创建 .venv 并安装依赖。"
}

if (-not (Test-Path -LiteralPath $AppPath)) {
    throw "未找到 Streamlit 入口文件：$AppPath。"
}

Ensure-OllamaService
Ensure-OllamaModels

Write-Info "运行健康检查..."
& $PythonExe (Join-Path $ProjectRoot "scripts\health_check.py")
if ($LASTEXITCODE -ne 0) {
    throw "健康检查失败。请查看 $HealthCheckLog 和 $LauncherLog。"
}

if (Test-ProjectStreamlitRunning) {
    Write-Info "检测到当前项目已经运行在 8501 端口，直接打开浏览器。"
    Open-AppBrowser
    exit 0
}

if (Test-Port8501Occupied) {
    throw "8501 端口已被其他应用占用。请关闭占用端口的应用后重试，或查看 logs\launcher.log。"
}

Write-Info "启动 Streamlit：$AppUrl"
$StreamlitProcess = Start-StreamlitProcess
if ($null -eq $StreamlitProcess) {
    exit 1
}

Open-AppBrowser
Write-Info "胶粘剂工程师已启动：$AppUrl"
exit 0
