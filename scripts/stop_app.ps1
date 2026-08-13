Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Port = 8501
$WaitSeconds = 10
$PidFile = Join-Path (Join-Path $ProjectRoot "logs") "streamlit.pid"

function Get-ListeningProcessIds {
    param([int]$PortNumber)

    try {
        $Connections = @(Get-NetTCPConnection -LocalPort $PortNumber -State Listen -ErrorAction SilentlyContinue)
    }
    catch {
        throw "查询 $PortNumber 端口监听进程失败：$($_.Exception.Message)"
    }

    $ProcessIds = @()
    foreach ($Connection in $Connections) {
        if ($null -ne $Connection.OwningProcess) {
            $ProcessIds += [int]$Connection.OwningProcess
        }
    }

    if (@($ProcessIds).Count -eq 0) {
        try {
            $NetstatOutput = @(netstat -ano -p tcp)
        }
        catch {
            throw "查询 $PortNumber 端口 netstat 监听进程失败：$($_.Exception.Message)"
        }

        foreach ($Line in $NetstatOutput) {
            $NormalizedLine = [regex]::Replace([string]$Line, "\s+", " ").Trim()
            if (
                $NormalizedLine -match "LISTENING" -and
                $NormalizedLine -match ":$PortNumber\s" -and
                $NormalizedLine -match "\s(?<pid>\d+)$"
            ) {
                $ProcessIds += [int]$Matches["pid"]
            }
        }
    }

    return @($ProcessIds | Sort-Object -Unique)
}

function Get-ProcessInfoById {
    param([int]$ProcessId)

    try {
        return Get-CimInstance Win32_Process -Filter ("ProcessId=" + $ProcessId) -ErrorAction Stop
    }
    catch {
        throw "无法读取 PID $ProcessId 的命令行信息：$($_.Exception.Message)"
    }
}

function Test-ProcessPathBelongsToProject {
    param(
        [int]$ProcessId,
        [string]$Root
    )

    try {
        $Process = Get-Process -Id $ProcessId -ErrorAction Stop
        $ProcessPath = [string]$Process.Path
    }
    catch {
        return $true
    }

    if ([string]::IsNullOrWhiteSpace($ProcessPath)) {
        return $true
    }

    return $ProcessPath.Contains($Root)
}

function Test-IsCurrentProjectStreamlit {
    param(
        [object]$ProcessInfo,
        [string]$Root
    )

    $CommandLine = [string]$ProcessInfo.CommandLine
    if ([string]::IsNullOrWhiteSpace($CommandLine)) {
        return $false
    }

    return (
        $CommandLine.Contains("streamlit") -and
        $CommandLine.Contains("app.py") -and
        $CommandLine.Contains($Root)
    )
}

function Stop-ProjectProcess {
    param([int]$ProcessId)

    try {
        Stop-Process -Id $ProcessId -Force -ErrorAction Stop
    }
    catch {
        throw "停止 PID $ProcessId 失败：$($_.Exception.Message)"
    }
}

function Read-RecordedProcessId {
    if (-not (Test-Path -LiteralPath $PidFile)) {
        return $null
    }

    try {
        $RawPid = (Get-Content -LiteralPath $PidFile -Raw -ErrorAction Stop).Trim()
        if ($RawPid -match "^\d+$") {
            return [int]$RawPid
        }
    }
    catch {
        Write-Host "读取 PID 文件失败，将回退到端口扫描：$($_.Exception.Message)"
    }

    return $null
}

function Remove-PidFile {
    if (Test-Path -LiteralPath $PidFile) {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }
}

function Get-ValidatedRecordedProcessId {
    $RecordedPid = Read-RecordedProcessId
    if ($null -eq $RecordedPid) {
        return $null
    }

    try {
        $ProcessInfo = Get-ProcessInfoById $RecordedPid
    }
    catch {
        Write-Host "PID 文件中的进程无效或不可读取，将回退到端口扫描：$RecordedPid"
        Remove-PidFile
        return $null
    }

    if (Test-IsCurrentProjectStreamlit $ProcessInfo $ProjectRoot) {
        Write-Host "使用 PID 文件中的本项目 Streamlit 进程：$RecordedPid"
        return $RecordedPid
    }

    Write-Host "PID 文件中的进程不属于本项目，忽略并回退到端口扫描：$RecordedPid"
    Remove-PidFile
    return $null
}

function Wait-PortReleased {
    param(
        [int]$PortNumber,
        [int[]]$StoppedProcessIds,
        [int]$TimeoutSeconds
    )

    $Deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $Deadline) {
        $RemainingProcessIds = @(Get-ListeningProcessIds $PortNumber)
        $RemainingStoppedIds = @($RemainingProcessIds | Where-Object { $StoppedProcessIds -contains $_ })
        if (@($RemainingStoppedIds).Count -eq 0) {
            return $true
        }
        Start-Sleep -Seconds 1
    }

    return $false
}

function Invoke-StopApp {
    $HadQueryError = $false
    $HadStopError = $false
    $StoppedProcessIds = @()
    $RecordedProcessId = Get-ValidatedRecordedProcessId
    if ($null -ne $RecordedProcessId) {
        $CandidateProcessIds = @($RecordedProcessId)
    }
    else {
        $CandidateProcessIds = @(Get-ListeningProcessIds $Port)
    }

    if (@($CandidateProcessIds).Count -eq 0) {
        Write-Host "8501 端口没有监听进程，本项目未运行。"
        return 0
    }

    foreach ($ProcessId in $CandidateProcessIds) {
        try {
            $ProcessInfo = Get-ProcessInfoById $ProcessId
        }
        catch {
            if (-not (Test-ProcessPathBelongsToProject $ProcessId $ProjectRoot)) {
                Write-Host "跳过非本项目进程 PID：$ProcessId"
                continue
            }
            Write-Host $_.Exception.Message
            $HadQueryError = $true
            continue
        }

        $ExecutablePath = [string]$ProcessInfo.ExecutablePath
        if (Test-IsCurrentProjectStreamlit $ProcessInfo $ProjectRoot) {
            Write-Host "发现本项目 Streamlit 进程 PID：$ProcessId"
            Write-Host "进程路径：$ExecutablePath"
            try {
                Stop-ProjectProcess $ProcessId
                $StoppedProcessIds += $ProcessId
                Write-Host "已停止 PID：$ProcessId"
            }
            catch {
                Write-Host $_.Exception.Message
                $HadStopError = $true
            }
        }
        else {
            Write-Host "跳过非本项目进程 PID：$ProcessId"
        }
    }

    if ($HadStopError) {
        return 1
    }

    if (@($StoppedProcessIds).Count -eq 0) {
        if ($HadQueryError) {
            return 1
        }
        Write-Host "未发现运行在 8501 端口上的本项目 Streamlit 进程。"
        return 0
    }

    if (-not (Wait-PortReleased $Port @($StoppedProcessIds) $WaitSeconds)) {
        Write-Host "已尝试停止本项目进程，但 8501 端口在 $WaitSeconds 秒内未释放。"
        return 1
    }

    Remove-PidFile
    Write-Host "本项目 Streamlit 已停止，8501 端口已释放。"
    return 0
}

try {
    $ExitCode = Invoke-StopApp
    exit $ExitCode
}
catch {
    Write-Host $_.Exception.Message
    exit 1
}
