@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Matrix Studio - 大模型矩阵可视化工坊
set PYTHONUTF8=1
set MATRIX_STUDIO_PORT=7865
echo ============================================================
echo   Matrix Studio 大模型矩阵可视化工坊
echo   地址: http://127.0.0.1:7865
echo   关闭此窗口即停止服务（仅本地回环地址监听，不对外网开放）
echo ============================================================
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:7865"
python -X utf8 app.py
pause
