[CmdletBinding()]
param(
    [int]$Port = 7860,
    [string]$HostAddress = "127.0.0.1",
    [switch]$NoBrowser,
    [switch]$Browser,
    [switch]$NoBootstrap,
    [switch]$NoAuth,
    [switch]$InsecureLan,
    [string]$AuthToken = "",
    [switch]$Help
)

# Keep "Continue" for Windows PowerShell 5.1 compatibility so native CLI stderr output
# (such as uv / python progress messages) never becomes a terminating NativeCommandError.
$ErrorActionPreference = "Continue"

if ($Help) {
    Write-Host "Usage: .\start.ps1 [-Port 7860] [-HostAddress 127.0.0.1] [-Browser|-NoBrowser] [-NoBootstrap] [-NoAuth] [-AuthToken TOKEN] [-InsecureLan]"
    Write-Host "  Tip: Run .\start.bat in VS Code (PowerShell or CMD) or double-click start.bat to bypass ExecutionPolicy automatically."
    exit 0
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"

function Test-SupportedPython {
    param([string]$Exe, [string[]]$PrefixArgs = @())
    try {
        & $Exe @PrefixArgs -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12)" 1>$null 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Invoke-BootstrapVenv {
    Write-Host "First-time setup: preparing Windows local virtual environment (.venv)..." -ForegroundColor Cyan
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($null -ne $uvCmd) {
        if (-not (Test-Path $VenvPython)) {
            & uv venv .venv --python 3.12 1>$null 2>$null
            if ($LASTEXITCODE -ne 0) {
                & uv venv .venv --python 3.11 1>$null 2>$null
                if ($LASTEXITCODE -ne 0) {
                    & uv venv .venv
                    if ($LASTEXITCODE -ne 0) {
                        Write-Host "Error: Failed creating .venv via uv." -ForegroundColor Red
                        exit 1
                    }
                }
            }
        }
        Write-Host "Installing LaunderLab dependencies via uv (--torch-backend=auto)..." -ForegroundColor Cyan
        $uvHelp = (& uv pip install --help 2>$null) -join "`n"
        if ($uvHelp -match "--torch-backend") {
            & uv pip install --python $VenvPython --torch-backend=auto -e .
        } else {
            & uv pip install --python $VenvPython -e .
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Error: uv dependency installation failed." -ForegroundColor Red
            exit 1
        }
        return
    }

    $candidates = @(
        @{ Exe = "py"; Args = @("-3.12") },
        @{ Exe = "py"; Args = @("-3.11") },
        @{ Exe = "python3.12"; Args = @() },
        @{ Exe = "python3.11"; Args = @() },
        @{ Exe = "python"; Args = @() }
    )
    $chosenExe = $null
    $chosenArgs = @()
    foreach ($cand in $candidates) {
        if (Get-Command $cand.Exe -ErrorAction SilentlyContinue) {
            if (Test-SupportedPython -Exe $cand.Exe -PrefixArgs $cand.Args) {
                $chosenExe = $cand.Exe
                $chosenArgs = $cand.Args
                break
            }
        }
    }

    if ($null -eq $chosenExe) {
        Write-Host "Error: Neither 'uv' nor Python 3.11/3.12 was found on Windows PATH." -ForegroundColor Red
        Write-Host "Recommended: install uv in PowerShell:" -ForegroundColor Yellow
        Write-Host "  winget install --id=astral-sh.uv -e"
        Write-Host "Or install Python 3.12 from https://www.python.org/downloads/windows/ (check 'Add python.exe to PATH'), then re-run .\start.bat."
        exit 1
    }

    if (-not (Test-Path $VenvPython)) {
        & $chosenExe @chosenArgs -m venv .venv
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Error: Failed creating .venv with $chosenExe." -ForegroundColor Red
            exit 1
        }
    }

    Write-Host "Installing LaunderLab dependencies via pip..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: Failed upgrading pip." -ForegroundColor Red
        exit 1
    }
    & $VenvPython -m pip install -e .
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Error: pip install -e . failed." -ForegroundColor Red
        exit 1
    }

    # Warn if an NVIDIA GPU exists but pip pulled CPU-only PyTorch.
    $hasNvidia = $false
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi 1>$null 2>$null
        if ($LASTEXITCODE -eq 0) { $hasNvidia = $true }
    }
    if ($hasNvidia) {
        & $VenvPython -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" 1>$null 2>$null
        if ($LASTEXITCODE -ne 0) {
            Write-Host ""
            Write-Host "WARNING: NVIDIA GPU detected, but pip installed a CPU-only PyTorch build." -ForegroundColor Yellow
            Write-Host "Stable Diffusion img2img requires CUDA PyTorch. Fix this easily by running:" -ForegroundColor Yellow
            Write-Host "  winget install --id=astral-sh.uv -e"
            Write-Host "  uv pip install --python .\.venv\Scripts\python.exe --torch-backend=auto --reinstall torch"
            Write-Host "Or select the Windows CUDA wheel command at https://pytorch.org/get-started/locally/."
            Write-Host ""
        }
    }
}

$NeedsInstall = $true
if (Test-Path $VenvPython) {
    & $VenvPython -c "import launderlab" 1>$null 2>$null
    if ($LASTEXITCODE -eq 0) { $NeedsInstall = $false }
}

if ($NeedsInstall) {
    if ($NoBootstrap) {
        Write-Host "Error: .venv is missing or launderlab is not installed (and -NoBootstrap was specified)." -ForegroundColor Red
        exit 1
    }
    Invoke-BootstrapVenv
}

& $VenvPython -c "import sys; assert (3, 11) <= sys.version_info[:2] <= (3, 12)" 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Warning: LaunderLab targets Python 3.11 or 3.12." -ForegroundColor Yellow
}

& $VenvPython -c "import socket, sys; s = socket.socket(); s.bind((sys.argv[1], int(sys.argv[2]))); s.close()" $HostAddress $Port 1>$null 2>$null
if ($LASTEXITCODE -ne 0) {
    $NextPort = $Port + 1
    Write-Host "Error: Port $Port on $HostAddress is already in use." -ForegroundColor Red
    Write-Host "Try another port: .\start.bat -Port $NextPort" -ForegroundColor Yellow
    exit 1
}

$UiArgs = @("-m", "launderlab", "ui", "--host", $HostAddress, "--port", "$Port")
if ($NoBrowser) {
    $UiArgs += "--no-browser"
} else {
    $UiArgs += "--browser"
}
if ($NoAuth) {
    $UiArgs += "--no-auth"
}
if ($InsecureLan) {
    $UiArgs += "--insecure-lan"
}
if ($AuthToken) {
    $UiArgs += @("--auth-token", $AuthToken)
}

Write-Host "Starting LaunderLab local interface on http://${HostAddress}:${Port} ..." -ForegroundColor Green
& $VenvPython @UiArgs
exit $LASTEXITCODE
