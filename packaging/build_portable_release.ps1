param(
    [string]$ReleaseName = "adhesive-engineer-portable",
    [switch]$SkipRuntime
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ReleaseRoot = Join-Path $ProjectRoot "release"
$PortableRoot = Join-Path $ReleaseRoot $ReleaseName
$SourceVenv = Join-Path $ProjectRoot ".venv"
$TargetVenv = Join-Path $PortableRoot ".venv"

function Assert-ChildPath {
    param(
        [string]$Parent,
        [string]$Child
    )
    $ParentPath = (Resolve-Path -LiteralPath $Parent).Path
    $ChildParent = Split-Path -Parent $Child
    if (-not (Test-Path -LiteralPath $ChildParent)) {
        New-Item -ItemType Directory -Force -Path $ChildParent | Out-Null
    }
    $FullChild = [System.IO.Path]::GetFullPath($Child)
    if (-not $FullChild.StartsWith($ParentPath, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to write outside release directory: $FullChild"
    }
}

function Copy-Directory {
    param(
        [string]$Source,
        [string]$Destination
    )
    if (Test-Path -LiteralPath $Destination) {
        Remove-Item -LiteralPath $Destination -Recurse -Force
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Recurse -Force
}

function Copy-FileIfExists {
    param(
        [string]$RelativePath
    )
    $Source = Join-Path $ProjectRoot $RelativePath
    if (Test-Path -LiteralPath $Source) {
        $Destination = Join-Path $PortableRoot $RelativePath
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
        Copy-Item -LiteralPath $Source -Destination $Destination -Force
    }
}

function Test-PowerShellSyntax {
    param([string]$Root)

    $ScriptFiles = Get-ChildItem -LiteralPath $Root -Recurse -File -Filter "*.ps1"
    foreach ($ScriptFile in $ScriptFiles) {
        $ParseErrors = $null
        [System.Management.Automation.Language.Parser]::ParseFile(
            $ScriptFile.FullName,
            [ref]$null,
            [ref]$ParseErrors
        ) | Out-Null

        if ($null -ne $ParseErrors -and $ParseErrors.Count -gt 0) {
            $Messages = ($ParseErrors | ForEach-Object { $_.Message }) -join "; "
            throw "PowerShell parser validation failed for $($ScriptFile.FullName): $Messages"
        }
    }
}

New-Item -ItemType Directory -Force -Path $ReleaseRoot | Out-Null
Assert-ChildPath $ReleaseRoot $PortableRoot
if (Test-Path -LiteralPath $PortableRoot) {
    Remove-Item -LiteralPath $PortableRoot -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $PortableRoot | Out-Null

$Files = @(
    "app.py",
    "README.md",
    "AGENTS.md",
    ".env.example",
    "requirements.txt",
    "requirements-lock.txt",
    "requirements-dev.txt"
)

foreach ($File in $Files) {
    Copy-FileIfExists $File
}

foreach ($Launcher in (Get-ChildItem -LiteralPath $ProjectRoot -File | Where-Object { $_.Extension -in @(".bat", ".vbs") })) {
    Copy-Item -LiteralPath $Launcher.FullName -Destination (Join-Path $PortableRoot $Launcher.Name) -Force
}

Copy-Directory (Join-Path $ProjectRoot "src") (Join-Path $PortableRoot "src")
Copy-Directory (Join-Path $ProjectRoot "scripts") (Join-Path $PortableRoot "scripts")
Copy-Directory (Join-Path $ProjectRoot "docs") (Join-Path $PortableRoot "docs")

foreach ($Directory in @(
    "data\documents",
    "data\chroma",
    "data\database",
    "data\exports",
    "data\evaluation",
    "logs"
)) {
    $Target = Join-Path $PortableRoot $Directory
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
}

if (-not $SkipRuntime) {
    if (-not (Test-Path -LiteralPath (Join-Path $SourceVenv "Scripts\python.exe"))) {
        throw "Project virtual environment Python was not found: $SourceVenv\Scripts\python.exe"
    }
    Write-Host "Copying Python runtime and dependencies. This may take a few minutes..."
    Copy-Directory $SourceVenv $TargetVenv
}

$PortableReadme = @(
    "# Adhesive Engineer portable release",
    "",
    "Double-click the Chinese-named launcher BAT file to start the app.",
    "",
    "- App URL: http://127.0.0.1:8501",
    "- Logs: logs\",
    "- Source PDFs: data\documents\",
    "- SQLite database: data\database\",
    "- Chroma vector index: data\chroma\",
    "",
    "Ollama models are not bundled in this release. First launch checks:",
    "",
    "- qwen3:14b",
    "- bge-m3:latest",
    "",
    "If models are missing, follow the launcher prompt or run:",
    "",
    "``````powershell",
    ".\scripts\setup_models.ps1",
    "``````"
)
$PortableReadme | Set-Content -Path (Join-Path $PortableRoot "PORTABLE_RELEASE_README.md") -Encoding UTF8

$StartWrapper = @(
    "@echo off",
    "chcp 65001 >nul",
    "setlocal EnableExtensions",
    "",
    'set "PROJECT_ROOT=%~dp0"',
    'set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"',
    'set "LOG_DIR=%PROJECT_ROOT%\logs"',
    'set "LAUNCHER_LOG=%LOG_DIR%\launcher.log"',
    "",
    'if not exist "%LOG_DIR%" mkdir "%LOG_DIR%"',
    "",
    'echo [%date% %time%] Starting Adhesive Engineer > "%LAUNCHER_LOG%"',
    'echo Project root: %PROJECT_ROOT% >> "%LAUNCHER_LOG%"',
    "",
    'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_app.ps1" >> "%LAUNCHER_LOG%" 2>>&1',
    'if errorlevel 1 (',
    '    echo.',
    '    echo Start failed. Check logs:',
    '    echo %LAUNCHER_LOG%',
    '    echo %LOG_DIR%\health_check.log',
    '    echo %LOG_DIR%\streamlit.stdout.log',
    '    echo %LOG_DIR%\streamlit.stderr.log',
    '    pause',
    '    exit /b 1',
    ')',
    "",
    "echo Adhesive Engineer started.",
    "exit /b 0"
)
$StartWrapper | Set-Content -Path (Join-Path $PortableRoot "start_app.bat") -Encoding ASCII

$HiddenWrapper = @(
    'Set shell = CreateObject("WScript.Shell")',
    'Set fso = CreateObject("Scripting.FileSystemObject")',
    'scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)',
    'batPath = fso.BuildPath(scriptDir, "start_app.bat")',
    'shell.Run """" & batPath & """", 0, False'
)
$HiddenWrapper | Set-Content -Path (Join-Path $PortableRoot "start_hidden.vbs") -Encoding ASCII

Test-PowerShellSyntax $PortableRoot

Write-Host "Portable release generated: $PortableRoot"
