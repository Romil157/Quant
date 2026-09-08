@echo off
title AegisQuant - Institutional Quantitative Finance Platform
setlocal enabledelayedexpansion

:: Ensure src is on PYTHONPATH so quant package resolves seamlessly
if defined PYTHONPATH (
    set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
) else (
    set "PYTHONPATH=%~dp0src"
)

set "INTERACTIVE=1"
if not "%~1"=="" (
    set "INTERACTIVE=0"
    if /i "%~1"=="api" goto API
    if /i "%~1"=="cli" goto CLI
    if /i "%~1"=="config" goto CLI
    if /i "%~1"=="backtest" goto BACKTEST
    if /i "%~1"=="benchmark" goto BENCHMARK
    if /i "%~1"=="download" goto DOWNLOAD
    if /i "%~1"=="test" goto TEST
    if /i "%~1"=="tests" goto TEST
    if /i "%~1"=="lint" goto LINT
    if /i "%~1"=="dashboard" goto DASHBOARD
    if /i "%~1"=="1" goto API
    if /i "%~1"=="2" goto CLI
    if /i "%~1"=="3" goto BACKTEST
    if /i "%~1"=="4" goto BENCHMARK
    if /i "%~1"=="5" goto DOWNLOAD
    if /i "%~1"=="6" goto TEST
    if /i "%~1"=="7" goto LINT
    if /i "%~1"=="8" goto DASHBOARD
    if /i "%~1"=="9" goto EXIT
    echo Unknown command: %~1
    echo Usage: run.bat [api^|cli^|backtest^|benchmark^|download^|test^|lint^|dashboard]
    exit /b 1
)

:MENU
cls
echo ==================================================================
echo       AegisQuant - Institutional Quantitative Platform
echo ==================================================================
echo.
echo Please select an execution workflow:
echo.
echo   [1] Start Production API Server (FastAPI @ http://localhost:8000)
echo   [2] View Platform Status and System Configuration
echo   [3] Run Event-Driven Backtest Simulation
echo   [4] Run Cross-Strategy Benchmark Suite (PSR, DSR, Bootstrap)
echo   [5] Ingest Market Data (Mock / Parquet / Yahoo Finance)
echo   [6] Execute Full Automated Test Suite (314 Tests via Pytest)
echo   [7] Run Static Linting and Type Verification (Ruff and Mypy)
echo   [8] Launch Interactive Research Portal (Streamlit @ :8501)
echo   [9] Exit
echo.
echo ==================================================================
set "CHOICE="
set /p CHOICE="Enter choice [1-9]: "

if "%CHOICE%"=="" goto MENU
if "%CHOICE%"=="1" goto API
if "%CHOICE%"=="2" goto CLI
if "%CHOICE%"=="3" goto BACKTEST
if "%CHOICE%"=="4" goto BENCHMARK
if "%CHOICE%"=="5" goto DOWNLOAD
if "%CHOICE%"=="6" goto TEST
if "%CHOICE%"=="7" goto LINT
if "%CHOICE%"=="8" goto DASHBOARD
if "%CHOICE%"=="9" goto EXIT

echo Invalid choice. Please try again.
ping 127.0.0.1 -n 2 >nul
goto MENU

:API
cls
echo Starting Production API Server...
echo API Documentation available at: http://localhost:8000/docs
echo Press Ctrl+C to stop the server.
echo.
call :EXEC_PY -m quant.production.api
goto DONE

:CLI
cls
echo Retrieving Quant System Configuration and Status...
echo.
call :EXEC_PY -m quant show-config
goto DONE

:BACKTEST
cls
echo Executing Event-Driven Backtest Simulation...
echo.
call :EXEC_PY scripts/run_backtest.py --config configs/backtest.yaml --strategy buy_and_hold
goto DONE

:BENCHMARK
cls
echo Executing Cross-Strategy Benchmark Suite with DSR and PSR...
echo.
call :EXEC_PY scripts/run_benchmark.py --start 2018-01-01 --end 2024-12-31 --symbols NIFTYBEES.NS JUNIORBEES.NS BANKBEES.NS GOLDBEES.NS LIQUIDBEES.NS
goto DONE

:DOWNLOAD
cls
echo Ingesting Sample Market Data...
echo.
call :EXEC_PY scripts/download_data.py --symbols RELIANCE.NS TCS.NS INFY.NS --start 2023-01-01 --end 2023-12-31 --provider mock
goto DONE

:TEST
cls
echo Executing Full Automated Test Suite (Pytest)...
echo.
call :EXEC_PY -m pytest
goto DONE

:LINT
cls
echo Executing Static Analysis (Ruff and Mypy)...
echo.
call :EXEC_PY -m ruff check .
call :EXEC_PY -m mypy src/quant
goto DONE

:DASHBOARD
cls
echo Launching Interactive Streamlit Research Portal at http://localhost:8501 ...
echo Press Ctrl+C to stop.
echo.
call :EXEC_PY -m streamlit run dashboard/app.py
goto DONE

:DONE
if "%INTERACTIVE%"=="0" exit /b 0
echo.
echo ==================================================================
echo Execution completed. Press any key to return to menu...
pause >nul
goto MENU

:EXIT
echo Exiting AegisQuant platform launcher.
exit /b 0

:EXEC_PY
where uv >nul 2>&1
if %errorlevel% equ 0 (
    uv run python %*
    exit /b %errorlevel%
)
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" %*
    exit /b %errorlevel%
)
python %*
exit /b %errorlevel%