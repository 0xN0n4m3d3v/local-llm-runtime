@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "BENCH=%ROOT%\bin\llm-runtime-bench.exe"

if not exist "%BENCH%" (
    echo ERROR: benchmark runner not found: "%BENCH%"
    exit /b 2
)

"%BENCH%" %*
exit /b %ERRORLEVEL%
