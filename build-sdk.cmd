@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

set "BACKEND=cpu"
set "CONFIG=release"
set "LINKAGE=static"
set "OUT_ROOT=%ROOT%\dist"
set "BUILD_ROOT=%ROOT%\build"
set "CLEAN=0"
set "SYCL_F16=0"
set "JOBS=%NUMBER_OF_PROCESSORS%"
set "ZE_LOADER_DLL="

:parse
if "%~1"=="" goto parsed
set "ARG=%~1"
if /i "!ARG!"=="help" goto usage
if /i "!ARG!"=="--help" goto usage
if /i "!ARG!"=="cpu" set "BACKEND=cpu"
if /i "!ARG!"=="cuda" set "BACKEND=cuda"
if /i "!ARG!"=="vulkan" set "BACKEND=vulkan"
if /i "!ARG!"=="sycl" set "BACKEND=sycl"
if /i "!ARG!"=="intel" set "BACKEND=sycl"
if /i "!ARG!"=="rocm" set "BACKEND=rocm"
if /i "!ARG!"=="amd" set "BACKEND=rocm"
if /i "!ARG!"=="sycl-f16" (
    set "BACKEND=sycl"
    set "SYCL_F16=1"
)
if /i "!ARG!"=="intel-f16" (
    set "BACKEND=sycl"
    set "SYCL_F16=1"
)
if /i "!ARG!"=="metal" set "BACKEND=metal"
if /i "!ARG!"=="debug" set "CONFIG=debug"
if /i "!ARG!"=="release" set "CONFIG=release"
if /i "!ARG!"=="dynamic" set "LINKAGE=dynamic"
if /i "!ARG!"=="static" set "LINKAGE=static"
if /i "!ARG!"=="clean" set "CLEAN=1"
if /i "!ARG:~0,4!"=="out:" set "OUT_ROOT=!ARG:~4!"
if /i "!ARG:~0,6!"=="build:" set "BUILD_ROOT=!ARG:~6!"
if /i "!ARG:~0,5!"=="jobs:" set "JOBS=!ARG:~5!"
shift
goto parse

:parsed
set "DIST=%OUT_ROOT%\local-llm-runtime\%BACKEND%-%LINKAGE%-%CONFIG%"
set "CARGO_TARGET_DIR=%BUILD_ROOT%\llr-%BACKEND%-%LINKAGE%-%CONFIG%"

if "%CLEAN%"=="1" (
    echo Cleaning "%CARGO_TARGET_DIR%" and "%DIST%"
    if exist "%CARGO_TARGET_DIR%" rmdir /S /Q "%CARGO_TARGET_DIR%"
    if exist "%DIST%" rmdir /S /Q "%DIST%"
    exit /b 0
)

where cargo >nul 2>&1
if errorlevel 1 (
    echo ERROR: cargo was not found on PATH.
    exit /b 1
)
where cmake >nul 2>&1
if errorlevel 1 (
    echo ERROR: cmake was not found on PATH.
    exit /b 1
)
where ninja >nul 2>&1
if not errorlevel 1 (
    set "CMAKE_GENERATOR=Ninja"
    set "CMAKE_GENERATOR_PLATFORM="
    set "CMAKE_GENERATOR_TOOLSET="
)
if not defined LLAMA_CMAKE_BUILD_PARALLEL_LEVEL set "LLAMA_CMAKE_BUILD_PARALLEL_LEVEL=%JOBS%"

set "PF86=%ProgramFiles(x86)%"
set "VSWHERE=%PF86%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
    for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
        set "VS_INSTALL=%%i"
    )
    if defined VS_INSTALL (
        set "VCVARS=!VS_INSTALL!\VC\Auxiliary\Build\vcvars64.bat"
        if exist "!VCVARS!" call "!VCVARS!" >nul
    )
)

if /i "%BACKEND%"=="sycl" (
    set "ONEAPI_SETVARS=!PF86!\Intel\oneAPI\setvars.bat"
    if not exist "!ONEAPI_SETVARS!" (
        echo ERROR: Intel oneAPI setvars.bat was not found at "!ONEAPI_SETVARS!".
        echo Install Intel oneAPI Base Toolkit or Intel Deep Learning Essentials, then retry.
        exit /b 1
    )
    call "!ONEAPI_SETVARS!" intel64 --force >nul
    if errorlevel 1 exit /b !ERRORLEVEL!

    where icx >nul 2>&1
    if errorlevel 1 (
        echo ERROR: icx was not found after oneAPI setvars.bat.
        exit /b 1
    )
    where sycl-ls >nul 2>&1
    if errorlevel 1 (
        echo WARNING: sycl-ls was not found; build can continue, but Intel GPU detection cannot be verified here.
    )
    for /f "tokens=*" %%i in ('where ze_loader.dll 2^>nul') do if not defined ZE_LOADER_DLL set "ZE_LOADER_DLL=%%i"
    if not defined LEVEL_ZERO_V1_SDK_PATH if exist "C:\llm-vcpkg\installed\x64-windows\include\level_zero\ze_api.h" if exist "C:\llm-vcpkg\installed\x64-windows\lib\ze_loader.lib" set "LEVEL_ZERO_V1_SDK_PATH=C:\llm-vcpkg\installed\x64-windows"

    set "CC=cl"
    set "CXX=icx"
    set "CMAKE_C_COMPILER=cl"
    set "CMAKE_CXX_COMPILER=icx"
)

set "FEATURES="
if /i "%BACKEND%"=="cuda" set "FEATURES=gpu-cuda,nvml"
if /i "%BACKEND%"=="vulkan" set "FEATURES=gpu-vulkan"
if /i "%BACKEND%"=="sycl" set "FEATURES=gpu-sycl"
if /i "%BACKEND%"=="sycl" if "%SYCL_F16%"=="1" set "FEATURES=gpu-sycl-f16"
if /i "%BACKEND%"=="metal" set "FEATURES=gpu-metal"
if /i "%BACKEND%"=="rocm" set "FEATURES=gpu-rocm"

if /i "%LINKAGE%"=="dynamic" (
    if defined FEATURES (
        set "FEATURES=%FEATURES%,llama-dynamic"
    ) else (
        set "FEATURES=llama-dynamic"
    )
)

set "PROFILE_DIR=release"
set "CARGO_PROFILE=--release"
if /i "%CONFIG%"=="debug" (
    set "PROFILE_DIR=debug"
    set "CARGO_PROFILE="
)

echo === local-llm-runtime SDK build ===
echo root:    "%ROOT%"
echo target:  "%CARGO_TARGET_DIR%"
echo dist:    "%DIST%"
echo backend: %BACKEND%
if /i "%BACKEND%"=="sycl" echo sycl-f16: %SYCL_F16%
if /i "%BACKEND%"=="sycl" if defined LEVEL_ZERO_V1_SDK_PATH echo level-zero-sdk: %LEVEL_ZERO_V1_SDK_PATH%
echo config:  %CONFIG%
echo linkage: %LINKAGE%
if defined CMAKE_GENERATOR echo cmake:   %CMAKE_GENERATOR%
echo jobs:    %JOBS%
echo.

pushd "%ROOT%" >nul
if defined FEATURES (
    cargo build %CARGO_PROFILE% --features "%FEATURES%"
) else (
    cargo build %CARGO_PROFILE%
)
set "BUILD_RC=%ERRORLEVEL%"
popd >nul
if not "%BUILD_RC%"=="0" exit /b %BUILD_RC%

set "TARGET_BIN=%CARGO_TARGET_DIR%\%PROFILE_DIR%"

if not exist "%DIST%\bin" mkdir "%DIST%\bin" >nul 2>&1
if not exist "%DIST%\lib" mkdir "%DIST%\lib" >nul 2>&1
if not exist "%DIST%\include" mkdir "%DIST%\include" >nul 2>&1
if not exist "%DIST%\bindings" mkdir "%DIST%\bindings" >nul 2>&1
if not exist "%DIST%\docs" mkdir "%DIST%\docs" >nul 2>&1

if exist "%TARGET_BIN%\local_llm_runtime.dll" (
    copy /Y "%TARGET_BIN%\local_llm_runtime.dll" "%DIST%\bin\local_llm_runtime.dll" >nul
    copy /Y "%TARGET_BIN%\local_llm_runtime.dll" "%DIST%\bin\local-llm-runtime-%BACKEND%.dll" >nul
)
if exist "%TARGET_BIN%\liblocal_llm_runtime.so" copy /Y "%TARGET_BIN%\liblocal_llm_runtime.so" "%DIST%\bin\" >nul
if exist "%TARGET_BIN%\liblocal_llm_runtime.dylib" copy /Y "%TARGET_BIN%\liblocal_llm_runtime.dylib" "%DIST%\bin\" >nul
if exist "%TARGET_BIN%\local_llm_runtime*.lib" copy /Y "%TARGET_BIN%\local_llm_runtime*.lib" "%DIST%\lib\" >nul
if exist "%TARGET_BIN%\liblocal_llm_runtime.a" copy /Y "%TARGET_BIN%\liblocal_llm_runtime.a" "%DIST%\lib\" >nul
if exist "%TARGET_BIN%\llm-runtime-bench.exe" copy /Y "%TARGET_BIN%\llm-runtime-bench.exe" "%DIST%\bin\" >nul
if exist "%TARGET_BIN%\llm-runtime-bench" copy /Y "%TARGET_BIN%\llm-runtime-bench" "%DIST%\bin\" >nul

for %%f in (llama.dll ggml.dll ggml-base.dll ggml-cpu.dll ggml-cuda.dll ggml-sycl.dll ggml-vulkan.dll ggml-metal.dll) do (
    if exist "%TARGET_BIN%\%%f" copy /Y "%TARGET_BIN%\%%f" "%DIST%\bin\" >nul
)
if /i "%BACKEND%"=="sycl" (
    if defined ZE_LOADER_DLL (
        copy /Y "%ZE_LOADER_DLL%" "%DIST%\bin\ze_loader.dll" >nul
    ) else (
        echo WARNING: ze_loader.dll was not found on PATH; Intel SYCL SDK may not be portable.
    )
    for %%f in (sycl8.dll ur_loader.dll ur_win_proxy_loader.dll sycl-jit.dll OpenCL.dll dnnl.dll mkl_sycl_blas.5.dll mkl_core.2.dll mkl_tbb_thread.2.dll tbb12.dll svml_dispmd.dll libmmd.dll ur_adapter_level_zero.dll ur_adapter_level_zero_v2.dll ur_adapter_opencl.dll clangFEWrapper.dll iga64.dll igc64.dll igdfcl64.dll ocloc64.dll opencl-clang264.dll ocloc.exe tcm.dll umf.dll libhwloc-15.dll common_clang64.dll libiomp5md.dll omptarget.dll omptarget.rtl.level0.dll omptarget.rtl.opencl.dll omptarget.rtl.unified_runtime.dll omptarget.sycl.wrap.dll xptifw.dll) do (
        for /f "tokens=*" %%i in ('where %%f 2^>nul') do (
            if %%~zi GTR 0 copy /Y "%%i" "%DIST%\bin\%%~nxi" >nul
        )
    )
)

copy /Y "%ROOT%\bindings\cpp\llm_runtime.hpp" "%DIST%\include\" >nul
xcopy /E /I /Y "%ROOT%\bindings" "%DIST%\bindings" >nul
if exist "%ROOT%\docs" xcopy /E /I /Y "%ROOT%\docs" "%DIST%\docs" >nul
if exist "%ROOT%\tools" xcopy /E /I /Y "%ROOT%\tools" "%DIST%" >nul

echo.
echo === local-llm-runtime SDK ready ===
echo %DIST%
exit /b 0

:usage
echo Usage:
echo   build-sdk.cmd [cpu^|cuda^|sycl^|intel^|vulkan^|rocm^|amd^|metal] [release^|debug] [static^|dynamic] [out:C:\llm-sdk] [build:C:\llm-build] [jobs:N]
echo   build-sdk.cmd [sycl-f16^|intel-f16] [same args]
echo   build-sdk.cmd clean [same backend/config/linkage/out/build/jobs args]
echo.
echo Default:
echo   build-sdk.cmd cpu release static out:C:\llm-sdk build:C:\llm-build
exit /b 0
