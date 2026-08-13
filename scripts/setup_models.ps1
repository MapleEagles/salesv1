Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$RequiredModels = @("qwen3:14b", "bge-m3:latest")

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

$OllamaExe = Find-OllamaExecutable
if (-not $OllamaExe) {
    Write-Error "未找到 Ollama 可执行文件。请安装 Ollama for Windows，或确认 ollama.exe 位于常见安装目录。"
    exit 1
}

Write-Host "检查 Ollama 模型..."
$ListOutput = & $OllamaExe list
if ($LASTEXITCODE -ne 0) {
    Write-Error "ollama list 执行失败。请确认 Ollama 已启动。"
    exit $LASTEXITCODE
}

foreach ($Model in $RequiredModels) {
    if ($ListOutput -match [regex]::Escape($Model)) {
        Write-Host "已存在，跳过：$Model"
        continue
    }

    Write-Host "缺少模型，开始下载：$Model"
    & $OllamaExe pull $Model
    if ($LASTEXITCODE -ne 0) {
        Write-Error "模型下载失败：$Model"
        exit $LASTEXITCODE
    }
}

Write-Host "Ollama 模型检查完成。"
exit 0
