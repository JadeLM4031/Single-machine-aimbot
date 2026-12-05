@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=E:\Python\anaconda3\envs\yolo8-demo\python.exe"

if not exist "%PY%" (
    echo [错误] 找不到 Python 3.10 环境：%PY%
    echo 本项目需要 Python 3.10（kmNet.cp310-win_amd64.pyd 是 cp310 ABI）
    pause
    exit /b 1
)

"%PY%" main.py
if errorlevel 1 (
    echo.
    echo [程序异常退出] 错误码 %errorlevel%
    pause
)
