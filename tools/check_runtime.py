"""运行时特征检查：验证进程里有没有 CUDA / torch 痕迹。

这是迁移的最终目的：进程只加载 onnxruntime + DirectML，不碰 nvcuda。

做法：
    1. 在子进程里加载 Detector 并跑一次推理
    2. 用 psutil / ctypes 枚举该进程已加载的模块
    3. 检查是否有 nvcuda.dll / cudart64_*.dll / torch*.pyd
    4. 同时报告内存占用
"""

from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tools.console import utf8_stdout   # noqa: E402

utf8_stdout()

# 要检测的特征模块
FORBIDDEN = [
    "nvcuda.dll", "nvml.dll", "cudart64", "cublas64", "cudnn",
    "torch", "torch_cuda", "ultralytics",
]
EXPECTED = ["onnxruntime", "DirectML", "opencv", "numpy"]

CHILD_SCRIPT = r'''
import os, sys, ctypes, time
sys.path.insert(0, r"{root}")

from app.detector import Detector

model = os.path.join(r"{root}", "models", "PUBGV8_5w.onnx")
if not os.path.exists(model):
    model = os.path.join(r"{root}", "..", "aimbot", "models", "PUBGV8_320.onnx")
model = os.path.normpath(model)

det = Detector(model, imgsz=320)
det.load()

import numpy as np
frame = np.zeros((320, 320, 3), dtype="uint8")
# 跑 5 次预热 + 稳定
for _ in range(5):
    det.detect(frame, 0.5, [0, 1])

# 枚举本进程已加载模块
psapi = ctypes.WinDLL("psapi")
k32 = ctypes.WinDLL("kernel32")

psapi.EnumProcessModules.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                     ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
psapi.GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_wchar_p, ctypes.c_ulong]
k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
k32.OpenProcess.restype = ctypes.c_void_p
k32.CloseHandle.argtypes = [ctypes.c_void_p]

PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010
h = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, os.getpid())

mods = []
arr = (ctypes.c_void_p * 1024)()
needed = ctypes.c_ulong()
if psapi.EnumProcessModules(h, arr, ctypes.sizeof(arr), ctypes.byref(needed)):
    count = needed.value // ctypes.sizeof(ctypes.c_void_p)
    for i in range(count):
        buf = ctypes.create_unicode_buffer(260)
        if psapi.GetModuleFileNameExW(h, arr[i], buf, 260):
            mods.append(buf.value)

k32.CloseHandle(h)

print("PROVIDER=" + det.provider)
print("MODCOUNT=" + str(len(mods)))
for m in mods:
    print("MOD=" + m)

# 内存占用
class PMC(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]

psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
h2 = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, os.getpid())
pmc = PMC()
pmc.cb = ctypes.sizeof(PMC)
if psapi.GetProcessMemoryInfo(h2, ctypes.byref(pmc), pmc.cb):
    print("WS_MB=" + str(round(pmc.WorkingSetSize / 1024 / 1024, 1)))
    print("PEAK_MB=" + str(round(pmc.PeakWorkingSetSize / 1024 / 1024, 1)))
k32.CloseHandle(h2)
'''


def main() -> int:
    root_escaped = ROOT.replace("\\", "\\\\")
    script = CHILD_SCRIPT.format(root=root_escaped)

    print("=" * 72)
    print("运行时特征检查：进程是否加载了 CUDA / torch")
    print("=" * 72)

    import tempfile

    fd, path = tempfile.mkstemp(suffix=".py", text=True)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(script)

    try:
        proc = subprocess.run(
            [sys.executable, path],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180,
        )
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    out = proc.stdout or ""
    err = proc.stderr or ""

    if proc.returncode != 0:
        print("子进程失败：")
        print(err[-3000:])
        return 1

    provider = ""
    modules = []
    ws = peak = 0.0

    for line in out.splitlines():
        if line.startswith("PROVIDER="):
            provider = line.split("=", 1)[1]
        elif line.startswith("MOD="):
            modules.append(line.split("=", 1)[1])
        elif line.startswith("WS_MB="):
            ws = float(line.split("=", 1)[1])
        elif line.startswith("PEAK_MB="):
            peak = float(line.split("=", 1)[1])

    print(f"\n[1] 推理后端: {provider}")
    print(f"[2] 已加载模块数: {len(modules)}")
    print(f"[3] 内存占用: 工作集 {ws:.1f} MB  峰值 {peak:.1f} MB")

    lower = [m.lower() for m in modules]

    print("\n[4] 特征模块检查")
    found_forbidden = []
    for key in FORBIDDEN:
        hits = [m for m, lm in zip(modules, lower) if key.lower() in lm]
        if hits:
            found_forbidden.append((key, hits[0]))
            print(f"    ✗ 发现 {key}: {os.path.basename(hits[0])}")
        else:
            print(f"    ✓ 无 {key}")

    print("\n[5] 预期模块检查")
    found_expected = []
    for key in EXPECTED:
        hits = [m for m, lm in zip(modules, lower) if key.lower() in lm]
        if hits:
            found_expected.append(key)
            print(f"    ✓ {key}: {os.path.basename(hits[0])}")
        else:
            print(f"    - {key}: 未加载")

    print("\n[6] 判定")
    ok = not found_forbidden
    if ok:
        print("    ✓ 进程内无任何 CUDA / torch / ultralytics 痕迹")
    else:
        print(f"    ✗ 仍有 {len(found_forbidden)} 类特征残留")

    print("\n" + "=" * 72)
    print("结论:", "通过" if ok else "未通过")
    print("=" * 72)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
