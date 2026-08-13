param(
    [string]$InnoCompilerPath = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PortableRoot = Join-Path $ProjectRoot "release\adhesive-engineer-portable"
$ScriptPath = Join-Path $PSScriptRoot "adhesive-engineer.iss"

function Find-InnoCompiler {
    param([string]$RequestedPath)

    if ($RequestedPath -and (Test-Path -LiteralPath $RequestedPath)) {
        return $RequestedPath
    }

    $Candidates = @(
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    )
    foreach ($Candidate in $Candidates) {
        if (Test-Path -LiteralPath $Candidate) {
            return $Candidate
        }
    }

    $Command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($null -ne $Command) {
        return $Command.Source
    }

    return $null
}

if (-not (Test-Path -LiteralPath $PortableRoot)) {
    throw "Portable release was not found: $PortableRoot. Run packaging\build_portable_release.ps1 first."
}

$Compiler = Find-InnoCompiler $InnoCompilerPath
if (-not $Compiler) {
    throw "Inno Setup compiler ISCC.exe was not found. Install Inno Setup 6 and retry."
}

& $Compiler $ScriptPath
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Installer generated in release\installer."
exit 0
