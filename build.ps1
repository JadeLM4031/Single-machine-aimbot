# aimbotNew build script (Nuitka)
#
# Usage:
#   .\build.ps1                 -> dist\main.dist\SystemMonitor.exe
#   .\build.ps1 -Onefile        -> single-file build (slower start)
#   .\build.ps1 -Python "E:\Python\python.exe"
#   .\build.ps1 -SkipChecks     -> skip pre-build selftest
#
# Prereq:
#   pip install nuitka ordered-set zstandard
#   Use Python 3.10: kmNet.cp310-win_amd64.pyd is a cp310 ABI extension.

param(
    [string]$Python = "",
    [switch]$Onefile,
    [switch]$SkipChecks,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# ---- 1. locate interpreter -------------------------------------------
# Precedence: -Python arg, AIMBOT_PYTHON env var, auto-detected conda env,
#             python on PATH.
# Never hard-code a machine-specific path.
if (-not $Python) {
    if ($env:AIMBOT_PYTHON -and (Test-Path $env:AIMBOT_PYTHON)) {
        $Python = $env:AIMBOT_PYTHON
    }
    else {
        # Windows 商店版 python.exe 是个 0 字节的 stub，装不了 Nuitka，
        # 而且 `python --version` 会弹商店。优先在 conda envs 里找
        # 真正带 Nuitka 的 3.10 解释器。
        $candidates = @()
        foreach ($base in @("$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniconda3",
                            "C:\ProgramData\anaconda3", "C:\ProgramData\miniconda3",
                            "E:\Python\anaconda3", "D:\Python\anaconda3")) {
            $envs = Join-Path $base "envs"
            if (Test-Path $envs) {
                Get-ChildItem $envs -Directory -ErrorAction SilentlyContinue | ForEach-Object {
                    $candidates += (Join-Path $_.FullName "python.exe")
                }
            }
        }
        $picked = ""
        foreach ($c in $candidates) {
            if (-not (Test-Path $c)) { continue }
            # 只认「3.10 + 能跑 nuitka」的解释器。
            #
            # 注意两点：
            # 1) 不能用 import nuitka 判断 —— 这个包没有 __version__ 属性，
            #    而且 import 成功不代表 CLI 可用。直接调 `-m nuitka --version` 最准。
            # 2) 探测期间必须临时关掉 ErrorActionPreference：
            #    python 往 stderr 写任何东西都会被 Stop 当成终止错误抛出，
            #    导致整个 foreach 被中断、永远选不到（这个坑踩过）。
            $prevEap = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            try {
                $ver = & $c -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
                if ($ver -eq "3.10") {
                    & $c -m nuitka --version 2>$null | Out-Null
                    if ($LASTEXITCODE -eq 0) { $picked = $c }
                }
            }
            catch { }
            finally { $ErrorActionPreference = $prevEap }
            if ($picked) { break }
        }
        if ($picked) {
            $Python = $picked
            Write-Host "[build] auto-detected: $Python" -ForegroundColor DarkGray
        }
        else {
            $cmd = Get-Command python -ErrorAction SilentlyContinue
            if ($cmd) { $Python = $cmd.Source }
        }
    }
}
if (-not $Python -or -not (Test-Path $Python)) {
    throw "Python interpreter not found. Pass -Python <path> or set AIMBOT_PYTHON."
}
Write-Host "[build] python: $Python" -ForegroundColor Cyan

# ---- 2. version and dependency checks --------------------------------
$pyVer = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
Write-Host "[build] python version: $pyVer"
if ($pyVer -ne "3.10") {
    Write-Warning "kmNet pyd is cp310. Python $pyVer may fail to import it."
}

# Check Nuitka availability via `-m nuitka --version`.
& $Python -m nuitka --version 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Nuitka missing. Run: $Python -m pip install nuitka ordered-set zstandard"
}

if (-not $SkipChecks) {
    Write-Host "[build] running selftest ..." -ForegroundColor Yellow
    & $Python "tools\selftest.py" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "selftest failed; aborting build (use -SkipChecks to override)"
    }
    Write-Host "[build] selftest passed" -ForegroundColor Green
}

# ---- 3. clean --------------------------------------------------------
# Ensure old SystemMonitor.exe is not running so Nuitka can overwrite it.
$running = Get-Process -Name "SystemMonitor" -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "[build] SystemMonitor.exe is running (PID $($running.Id -join ', ')), stopping it ..." -ForegroundColor Yellow
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
    $still = Get-Process -Name "SystemMonitor" -ErrorAction SilentlyContinue
    if ($still) {
        throw "SystemMonitor.exe is still running; please close it manually and retry."
    }
}
# IMPORTANT: dist\main.build is Nuitka's incremental cache.
# Deleting it every run throws away hours of work. Only -Clean removes it.
if ($Clean) {
    foreach ($p in @("dist", "main.build", "main.onefile-build")) {
        if (Test-Path $p) { Remove-Item $p -Recurse -Force }
    }
    Write-Host "[build] clean build requested (cache cleared)" -ForegroundColor Yellow
}
else {
    Write-Host "[build] incremental build (keeping dist\main.build cache)" -ForegroundColor Gray
}

# ---- 4. compile ------------------------------------------------------
# Use an explicit follow-whitelist instead of relying on nofollow.
#
# Why: with only --nofollow-import-to=tools, Nuitka still walks the tools
# package before deciding to skip it, and every tool script imports app +
# PySide6 + cv2 + numpy, which re-expands the graph into numpy.testing and
# all onnxruntime submodules. Observed: >30 min stuck in dependency
# analysis with 3.7 GB RSS and no main.build directory produced.
#
# --follow-import-to whitelists what we actually ship; everything else
# (tools, legacy, tests) is treated as an external/ignored import.
#
# legacy/ must never be followed: it imports torch, and if dependency
# analysis touches it, nvcuda.dll / cudart64_*.dll come back into the
# artifact and the "no CUDA traces" property is lost.
#
# no_docstrings strips docstrings so source comments do not land in the
# exe string table; -O drops asserts.
$nuitkaArgs = @(
    "-m", "nuitka",
    "--standalone",
    "--assume-yes-for-downloads",
    "--enable-plugin=pyside6",
    "--windows-console-mode=disable",
    "--output-dir=dist",
    "--output-filename=SystemMonitor.exe",
    "--company-name=System",
    "--product-name=System Monitor",
    "--file-version=1.0.0.0",
    "--product-version=1.0.0.0",
    # only follow the packages we ship
    "--follow-import-to=app",
    "--follow-import-to=ui",
    # never follow these
    "--nofollow-import-to=tools",
    "--nofollow-import-to=legacy",
    # legacy/ imports torch directly; keep this even with the torch* excludes
    # above, so the legacy module itself never gets analysed.
    "--nofollow-import-to=tests",
    "--nofollow-import-to=scratch",
    # keep numpy/opencv/onnxruntime as binary deps, do not compile their Python
    "--nofollow-import-to=numpy.testing",
    "--nofollow-import-to=numpy.f2py",
    "--nofollow-import-to=onnxruntime.tools",
    # torch / ultralytics are INSTALLED in the build env (used once to export
    # the .pt -> .onnx). Nuitka scans sys.path during dependency analysis and
    # onnxruntime probes for torch internally, so without an explicit
    # exclusion torch enters the graph and pulls in nvcuda.dll /
    # cudart64_*.dll at runtime -- the exact thing this project exists to
    # avoid. --nofollow-import-to=legacy only covers our own legacy/ dir,
    # it cannot block site-packages torch.
    "--nofollow-import-to=torch",
    "--nofollow-import-to=ultralytics",
    "--nofollow-import-to=torchvision",
    # onnxruntime: DO NOT use --nofollow-import-to=onnxruntime.
    #
    # Tried it: --nofollow-import-to and --include-package are mutually
    # exclusive for the same module, and nofollow wins. Nuitka prints
    #   "Not allowed to include module 'onnxruntime' due to 'Module is exact
    #    match of 'onnxruntime' instructed by user to not follow to'"
    # and ships ONLY the package_data (LICENSE/datasets/docs) while silently
    # dropping capi/*.dll -> runtime DLL load failure.
    #
    # What actually makes builds fast is the ccache in dist\main.build,
    # not excluding the package. Keep onnxruntime analysed normally and
    # let the incremental cache do its job.
    "--include-data-dir=assets=assets",
    "main.py"
)
# NOTE: no --python-flag here on purpose.
# Adding -O / no_docstrings changes every generated C file, so the
# incremental cache is fully invalidated and every build becomes a
# 30+ minute full rebuild. Those two strip docstrings/asserts, which is
# nice-to-have; correctness and build time win.
if ($Onefile) { $nuitkaArgs = @("--onefile") + $nuitkaArgs }

Write-Host "[build] compiling (first run takes 5-15 min) ..." -ForegroundColor Yellow
# Nuitka writes its progress to stderr. With $ErrorActionPreference='Stop'
# PowerShell turns the first stderr line (the "Used command line options"
# banner) into a terminating NativeCommandError, aborting the script before
# the resource copy and verification steps ever run.
# So: relax the preference around the native call and judge success by exit
# code only, which is what Nuitka actually guarantees.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    & $Python @nuitkaArgs 2>&1 | ForEach-Object { Write-Host $_ }
}
finally {
    $ErrorActionPreference = $prevEap
}
$nuitkaExit = $LASTEXITCODE
if ($nuitkaExit -ne 0) {
    Write-Host ""
    Write-Host "[build] ERROR: Nuitka exited with code $nuitkaExit" -ForegroundColor Red
    if (Test-Path "dist\main.dist\SystemMonitor.exe") {
        Write-Host "        Removing stale exe from previous build to avoid confusion." -ForegroundColor Yellow
        Remove-Item "dist\main.dist\SystemMonitor.exe" -Force -ErrorAction SilentlyContinue
    }
    Write-Host "        Common causes: 1) SystemMonitor.exe running  2) AV lock on dist  3) scons error in nuitka-crash-report.xml" -ForegroundColor Yellow
    throw "Nuitka compilation failed (exit $nuitkaExit)"
}

# ---- 5. copy runtime resources ---------------------------------------
$outDir = if ($Onefile) { "dist" } else { "dist\main.dist" }
foreach ($item in @("config.example.json", "kmNet.cp310-win_amd64.pyd")) {
    if (Test-Path $item) {
        Copy-Item $item $outDir -Force
        Write-Host "[build] copied $item" -ForegroundColor Gray
    }
}
if (Test-Path "models") {
    Copy-Item ".\models" $outDir -Recurse -Force
    Write-Host "[build] copied models/" -ForegroundColor Gray
}

# ---- 5b. conda libffi fix -------------------------------------------
# _ctypes.pyd imports "ffi.dll". Official CPython bundles libffi inside
# DLLs\ or links it statically, so Nuitka's DLL scan finds it. conda ships
# it as Library\bin\ffi-7.dll / ffi-8.dll and Nuitka's dependency walker
# does not look there.
#
# Symptom without this: the exe initialises the Python runtime, prints
# nothing at all, and exits with code 3 the moment main.py does `import
# ctypes`. Confirmed by --windows-console-mode=force + PYTHONVERBOSE, which
# stops at "LoadLibraryExW(...\_ctypes.pyd)".
$ffiTarget = Join-Path $outDir "ffi.dll"
if (-not (Test-Path $ffiTarget)) {
    $ffiCandidates = @()
    if ($env:CONDA_PREFIX) { $ffiCandidates += (Join-Path $env:CONDA_PREFIX "Library\bin") }
    $pyRoot = Split-Path -Parent $Python
    $ffiCandidates += (Join-Path $pyRoot "Library\bin")
    $ffiCandidates += (Join-Path $pyRoot "DLLs")
    $ffiCandidates += $pyRoot

    $foundFfi = $null
    foreach ($dir in ($ffiCandidates | Select-Object -Unique)) {
        if (-not (Test-Path $dir)) { continue }
        foreach ($name in @("ffi-8.dll", "ffi-7.dll", "ffi.dll", "libffi-8.dll", "libffi-7.dll")) {
            $p = Join-Path $dir $name
            if (Test-Path $p) { $foundFfi = $p; break }
        }
        if ($foundFfi) { break }
    }
    if ($foundFfi) {
        Copy-Item $foundFfi $ffiTarget -Force
        Write-Host "[build] copied libffi as ffi.dll (from $foundFfi)" -ForegroundColor Gray
    }
    else {
        Write-Host "[build] ERROR: libffi not found. _ctypes.pyd needs ffi.dll;" -ForegroundColor Red
        Write-Host "         the exe will exit with code 3 before doing anything." -ForegroundColor Red
    }
}

$exe = Join-Path $outDir "SystemMonitor.exe"
$sizeMB = if (Test-Path $exe) { [math]::Round((Get-Item $exe).Length / 1MB, 1) } else { 0 }

# ---- 6. verify the artifact can actually import its runtime deps ------
# --nofollow-import-to=onnxruntime trades build time for a runtime risk:
# the package is copied as data instead of compiled, so nothing proves at
# build time that capi/*.dll made it in. Check it explicitly rather than
# discovering it when the exe crashes on the user's machine.
Write-Host "[build] verifying artifact ..." -ForegroundColor Yellow
$verify = @(
    "onnxruntime\capi\onnxruntime.dll",
    "onnxruntime\capi\onnxruntime_pybind11_state.pyd",
    "directml.dll",
    "ffi.dll",
    "python310.dll"
)
$missing = @()
foreach ($rel in $verify) {
    if (-not (Test-Path (Join-Path $outDir $rel))) { $missing += $rel }
}

# DirectML.dll must sit next to onnxruntime_pybind11_state.pyd.
# Nuitka's dll-files plugin copies it to the output ROOT, but onnxruntime's
# pybind11 extension resolves it relative to onnxruntime\capi\. With the DLL
# in the wrong directory the DirectML provider silently fails to register
# and the session falls back to CPU (or errors out) without a clear message.
$dmlSiblings = @(
    (Join-Path $outDir "onnxruntime\capi\DirectML.dll"),
    (Join-Path $outDir "onnxruntime\capi\directml.dll")
)
$dmlPresent = $false
foreach ($d in $dmlSiblings) { if (Test-Path $d) { $dmlPresent = $true } }
if (-not $dmlPresent) {
    $dmlRoot = Get-ChildItem $outDir -Filter "directml.dll" -File -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($dmlRoot) {
        $dest = Join-Path $outDir "onnxruntime\capi\DirectML.dll"
        New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
        Copy-Item $dmlRoot.FullName $dest -Force
        Write-Host "[build] placed DirectML.dll next to onnxruntime capi" -ForegroundColor Gray
    }
    else {
        Write-Host "[build] WARNING: DirectML.dll not found anywhere in the artifact;" -ForegroundColor Yellow
        Write-Host "         inference will fall back to CPU." -ForegroundColor Yellow
    }
}
$cudaProviders = @(
    "onnxruntime\capi\onnxruntime_providers_cuda.dll",
    "onnxruntime\capi\onnxruntime_providers_tensorrt.dll"
)
foreach ($rel in $cudaProviders) {
    $p = Join-Path $outDir $rel
    if (Test-Path $p) {
        $mb = [math]::Round((Get-Item $p).Length / 1MB, 1)
        Remove-Item $p -Force
        Write-Host "[build] removed CUDA provider: $rel ($mb MB)" -ForegroundColor Gray
    }
}
if ($missing.Count -gt 0) {
    Write-Host "[build] ERROR: critical runtime files missing, the build is unusable:" -ForegroundColor Red
    foreach ($m in $missing) { Write-Host "    $m" -ForegroundColor Red }
    throw "artifact incomplete: $($missing.Count) missing file(s)"
}
Write-Host "[build] runtime binaries present" -ForegroundColor Green
foreach ($rel in @("kmNet.cp310-win_amd64.pyd", "config.example.json")) {
    if (-not (Test-Path (Join-Path $outDir $rel))) {
        Write-Host "[build] WARNING: $rel missing from output" -ForegroundColor Yellow
    }
}

# ---- 6b. CUDA / torch leakage check ---------------------------------
# The whole point of the ONNX+DirectML backend is that nvcuda.dll and
# cudart64_*.dll never enter the process. Build-flag review is not proof:
# check the actual artifact directory.
$forbidden = @(
    "torch", "ultralytics",
    "nvcuda.dll", "nvml.dll", "cudart64", "cublas64", "cudnn",
    "providers_cuda", "providers_tensorrt"
)
$leaks = @()
foreach ($f in (Get-ChildItem $outDir -Recurse -File -ErrorAction SilentlyContinue)) {
    $n = $f.Name.ToLower()
    foreach ($bad in $forbidden) {
        if ($n -like "*$bad*") { $leaks += $f.FullName.Replace($outDir, ""); break }
    }
}
if ($leaks.Count -gt 0) {
    Write-Host "[build] ERROR: torch/CUDA artifacts leaked into the build:" -ForegroundColor Red
    foreach ($l in ($leaks | Select-Object -First 15)) { Write-Host "    $l" -ForegroundColor Red }
    Write-Host "  Add the matching --nofollow-import-to and rebuild." -ForegroundColor Yellow
}
else {
    Write-Host "[build] no torch/CUDA artifacts (backend purity preserved)" -ForegroundColor Green
}

Write-Host ""
Write-Host "[build] done: $exe ($sizeMB MB)" -ForegroundColor Green

# ---- 7. smoke test: does it actually start and load the model? ------
# Exit code 3 with zero output is the classic "silently died before user
# code" signature (missing ffi.dll, missing onnxruntime capi, ...).
#
# Do NOT use QT_QPA_PLATFORM=offscreen here: the app reports bad config via
# a modal dialog, and offscreen hides it, so a config error looks exactly
# like a healthy idle process. Run it normally and judge by app.log.
$smokeCfg = Join-Path $outDir "config.json"
$createdCfg = $false
if (-not (Test-Path $smokeCfg) -and (Test-Path (Join-Path $outDir "config.example.json"))) {
    # Write via Python: Windows PowerShell's Set-Content -Encoding UTF8 adds a
    # BOM, which json.load rejects, producing a bogus "config error" dialog.
    & $Python -c @"
import json, sys
p = sys.argv[1]
cfg = json.load(open(p, encoding='utf-8'))
cfg['output_mode'] = 'simulated'
json.dump(cfg, open(p.replace('config.example.json','config.json'), 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
"@ (Join-Path $outDir "config.example.json")
    $createdCfg = $true
}

$smokeLog = Join-Path $outDir "app.log"
if (Test-Path $smokeLog) { Remove-Item $smokeLog -Force }

Write-Host "[build] smoke test: launching for 10s ..." -ForegroundColor Yellow
$proc = Start-Process -FilePath $exe -PassThru
Start-Sleep -Seconds 10

if ($proc.HasExited) {
    Write-Host "[build] ERROR: exe exited during smoke test (code $($proc.ExitCode))" -ForegroundColor Red
    Write-Host "        exit 3 = died before user code (check ffi.dll / capi dlls)" -ForegroundColor Red
}
else {
    $proc.Refresh()
    $title = $proc.MainWindowTitle
    $cuda = $proc.Modules |
        Where-Object { $_.ModuleName -match '^(torch|torch_cuda|cudart64|cublas64|cudnn|nvcuda\.dll)' } |
        Select-Object -ExpandProperty ModuleName
    Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue

    $logText = if (Test-Path $smokeLog) { Get-Content $smokeLog -Raw } else { "" }
    $modelOk = $logText -match "detector loaded.*provider=DmlExecutionProvider"

    if ($cuda) {
        Write-Host "[build] ERROR: process loaded CUDA/torch modules:" -ForegroundColor Red
        $cuda | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
    }
    elseif ($title -match "\u914d\u7f6e\u9519\u8bef|\u9519\u8bef") {
        Write-Host "[build] ERROR: app started with a config error dialog" -ForegroundColor Red
        Write-Host "        check config.example.json validity" -ForegroundColor Red
    }
    elseif (-not $modelOk) {
        Write-Host "[build] ERROR: window opened but the model did not load on DirectML" -ForegroundColor Red
        Write-Host "        see app.log in $outDir" -ForegroundColor Red
    }
    else {
        Write-Host "[build] smoke test passed: window up, DirectML model loaded, no torch/CUDA" -ForegroundColor Green
    }
}

if ($createdCfg) { Remove-Item $smokeCfg -Force -ErrorAction SilentlyContinue }

Write-Host ""
Write-Host "  1. copy config.example.json to config.json and fill in values" -ForegroundColor Gray
Write-Host "  2. put models under models\ and set model_path" -ForegroundColor Gray
Write-Host "  3. first run: use output_mode=simulated to verify the chain" -ForegroundColor Gray
