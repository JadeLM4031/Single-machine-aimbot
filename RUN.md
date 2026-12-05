# 运行与打包

本项目有两台机器相关的固定事实，先讲清楚，避免踩坑：

| 事实 | 说明 |
|---|---|
| **必须 Python 3.10** | `kmNet.cp310-win_amd64.pyd` 是 cp310 ABI。3.9 / 3.11 / 3.12 一律 `ImportError` |
| **必须用 `yolo8-demo` 环境** | 本机唯一装了 PySide6 + dxcam + onnxruntime-directml 的 3.10 环境 |

---

## 一、直接运行（改代码后立刻看效果）

```powershell
cd E:\Temp\aimbotNew
E:\Python\anaconda3\envs\yolo8-demo\python.exe main.py
```

一行版本：

```powershell
& E:\Python\anaconda3\envs\yolo8-demo\python.exe E:\Temp\aimbotNew\main.py
```

想更省事，建一个 `run.bat` 放项目根目录：

```bat
@echo off
cd /d %~dp0
E:\Python\anaconda3\envs\yolo8-demo\python.exe main.py
pause
```

### 为什么不能直接敲 `python main.py`

PATH 里的 `python` 是 **Anaconda base（3.9.13）**，没有 PySide6，
而且 3.9 加载不了 cp310 的 `kmNet`。会直接报 `ModuleNotFoundError`。

### 验证环境是否完好

```powershell
$py = 'E:\Python\anaconda3\envs\yolo8-demo\python.exe'
& $py -V                                  # 应为 3.10.x
& $py -c "import kmNet, PySide6, dxcam, onnxruntime; print('OK')"
& $py tools\selftest.py                   # 应为 128 通过 / 0 失败
```

---

## 二、打包成 exe（分发用）

```powershell
cd E:\Temp\aimbotNew
.\build.ps1 -Python 'E:\Python\anaconda3\envs\yolo8-demo\python.exe'
```

产物：`dist\main.dist\SystemMonitor.exe`

首次 5~15 分钟，之后走 `dist\main.build` 增量缓存会快很多。
彻底重建加 `-Clean`，跳过热身自检加 `-SkipChecks`。

### 脚本会自动做的事

1. 校验解释器版本（非 3.10 只警告不中断）
2. 跑 `selftest.py`，不通过就中止
3. Nuitka standalone 编译（`--enable-plugin=pyside6`）
4. 复制 `config.example.json` / `kmNet.cp310-win_amd64.pyd` / `models/`
5. 把 conda 的 `ffi-7.dll` 复制成 `ffi.dll`（**漏了这步 exe 会静默退出 code 3**）
6. 把 `DirectML.dll` 挪到 `onnxruntime\capi\` 旁边（否则 DirectML provider 注册失败）
7. 删除产物里的 CUDA provider DLL
8. 扫描产物确认无 `nvcuda.dll` / `cudart64` / torch 泄漏
9. 启动 exe 跑 10 秒冒烟：窗口起来 + `provider=DmlExecutionProvider` + 无 CUDA 模块

---

## 三、本机打包的已知障碍

**没有 MSVC C++ 编译器。** Nuitka 在 Windows 上默认要 MSVC，
本机只装了 VS Installer 而没有 VC++ 工作负载，所以 Nuitka 会退回 MinGW/gcc。

早前的 `nuitka-crash-report.xml` 记录的正是这个：

```
completion="error exit message (1)"
exit_message="Failed unexpectedly in Scons C backend compilation."
c_compiler="MinGW64" the_cc_name="gcc"
```

### 方案 A：装 MSVC（推荐，产物最稳）

下载 **Visual Studio 2022 Build Tools**，勾选：
「使用 C++ 的桌面开发」→ 含 MSVC v143 生成工具 + Windows 10/11 SDK。

装完验证：

```powershell
& 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe' `
  -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
  -property installationPath
```

有输出即为成功，然后直接跑 `.\build.ps1`。

### 方案 B：让 Nuitka 走 MinGW（不装 VS）

```powershell
$py = 'E:\Python\anaconda3\envs\yolo8-demo\python.exe'
& $py -m nuitka --assume-yes-for-downloads --mingw64 --version
```

首次会自动下载 MinGW64 工具链。之后 `build.ps1` 会自动检测到它。

> MinGW 对 PySide6 + onnxruntime 这种大二进制包偶发链接失败。
> 真失败了再回方案 A，不要硬扛。

---

## 四、运行 exe 时的注意事项

- exe 旁边的 `config.json` 才是生效配置（不是项目根目录那份）
- `models\` 必须跟 exe 同目录，或者在 config 里写绝对路径
- `kmNet.cp310-win_amd64.pyd` 必须在 exe 同目录（脚本已自动复制）
- 首次不确定链路是否通，先把 `output_mode` 改成 `"simulated"`，
  勾「模拟时常按触发键」，看预览里的准心跟不跟得上
- 确认没问题再改回 `"kmbox"` 并填 IP / 端口 / UUID
