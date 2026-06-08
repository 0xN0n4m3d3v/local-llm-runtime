# Intel GPU backend: SYCL/oneAPI

Для Intel GPU у нас два пути:

- `sycl` / `gpu-sycl` - родной backend llama.cpp через Intel oneAPI, DPC++/SYCL, oneMKL, oneDNN и Level Zero.
- `vulkan` / `gpu-vulkan` - универсальный fallback, который уже работает на этой машине с Intel Iris Xe.

По документации llama.cpp SYCL backend в первую очередь рассчитан на Intel GPU: Arc, встроенный Arc и iGPU в Intel Core 11-го поколения и новее. Intel также пишет, что backend работает через Level Zero устройства и требует установленный Intel GPU driver плюс oneAPI Base Toolkit или Intel Deep Learning Essentials.

## Сборка

Полный SDK:

```bat
C:\llm-sdk\build-llm-stack.cmd all sycl release static out:C:\llm-sdk build:C:\b jobs:4
```

Только runtime:

```bat
C:\local-llm-runtime\build-sdk.cmd sycl release static out:C:\llm-sdk build:C:\b jobs:4
```

Alias `intel` делает то же самое:

```bat
C:\local-llm-runtime\build-sdk.cmd intel release static out:C:\llm-sdk build:C:\b jobs:4
```

FP16-вариант включается явно, потому что upstream документация рекомендует выбирать FP32/FP16 по результатам тестов на конкретной модели и железе:

```bat
C:\local-llm-runtime\build-sdk.cmd sycl-f16 release static out:C:\llm-sdk build:C:\b jobs:4
```

Сборщик сам вызывает:

```bat
C:\Program Files (x86)\Intel\oneAPI\setvars.bat intel64 --force
```

и выставляет CMake-компиляторы:

```text
CMAKE_C_COMPILER=cl
CMAKE_CXX_COMPILER=icx
GGML_SYCL=ON
GGML_SYCL_TARGET=INTEL
GGML_SYCL_SUPPORT_LEVEL_ZERO=ON
```

Если `setvars.bat` или `icx` не найдены, сборка останавливается с явной ошибкой.

## Автобалансер

`gpu_backend_compiled()` теперь знает backend `sycl`. Порядок при ошибочно включенных нескольких GPU features:

```text
cuda > metal > sycl > vulkan > cpu
```

Для CPU-сборки автобалансер теперь предупреждает и на `intel-shared`, а не молчит. Для Intel iGPU он рекомендует сначала `gpu-sycl` / `build-sdk.cmd sycl`, затем `gpu-vulkan` как fallback.

Python binding при `backend="auto"` ищет DLL в таком порядке на Windows/Linux:

```text
local-llm-runtime-cuda
local-llm-runtime-sycl
local-llm-runtime-vulkan
local-llm-runtime-cpu
local_llm_runtime
```

То есть если рядом с приложением лежит `local-llm-runtime-sycl.dll`, она будет подхвачена до Vulkan.

## Split mode для Intel SYCL

В llama.cpp SYCL официально описаны такие режимы выбора устройств:

- одно устройство: `--split-mode none --main-gpu DEVICE_ID`;
- несколько устройств: `--split-mode layer`;
- `row` для SYCL указан как known issue / unsupported.

Поэтому production-автобалансер не должен выбирать `row` для Intel SYCL как дефолт. Тестовый runner при этом может продолжать прогонять спорные режимы: падение или отказ отдельного кандидата записывается в общий `.log` и не валит весь suite.

## Проверка Intel машины

Перед SYCL-сборкой и запуском нужно проверить, что oneAPI видит GPU:

```bat
"C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 --force
sycl-ls
```

В списке должен быть Level Zero GPU, например:

```text
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Iris(R) Xe Graphics
```

На текущей машине проверено:

```text
[level_zero:gpu][level_zero:0] Intel(R) oneAPI Unified Runtime over Level-Zero, Intel(R) Iris(R) Xe Graphics 12.3.0 [1.6.34728]
```

Для выбора устройства можно использовать:

```bat
set ONEAPI_DEVICE_SELECTOR=level_zero:0
```

## Факт по Ministral 3B на Intel Iris Xe

Модель:

```text
C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
```

Standalone `llama.cpp` SYCL:

```bat
cmd /d /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul && set ONEAPI_DEVICE_SELECTOR=level_zero:0 && C:\llm-sdk\llama.cpp\sycl-Release\bin\llama-bench.exe -m C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf -p 19 -n 64 -b 128 -ub 128 -ngl 99 -sm none -mg 0 -t 2 -r 3"
```

Результат:

```text
pp19: около 25 tok/s
tg64: около 7.6 tok/s
tg64 с mmap off: около 6.0 tok/s
```

`pp` - prompt/prefill. Это не скорость генерации. Для генерации сравнивать `tg` в `llama-bench` и `eval_tps` в `llm-runtime-bench`.

`local-llm-runtime` SYCL dynamic, `--one-shot`, тот же Mistral:

```bat
cmd /d /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul && set ONEAPI_DEVICE_SELECTOR=level_zero:0 && C:\llm-sdk\local-llm-runtime\sycl-dynamic-release\bench-runtime.cmd --one-shot --model C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --out-dir C:\llm-sdk\bench-logs"
```

Результат:

```text
auto: 6.53 tok/s
cpu: 7.89 tok/s
```

Обычный suite с warmup/repeat на этой Intel SYCL связке нестабилен: после первого контекста повторное создание `llama_context` может падать с `UR_RESULT_ERROR_DEVICE_LOST`. Поэтому для проверки именно скорости GPU сейчас использовать `--one-shot`; для устойчивой локальной генерации на этой машине быстрее и стабильнее `vulkan`.

Тот же runtime через Vulkan, тот же `--one-shot`:

```text
auto: 10.35 tok/s
forced GPU modes: около 8.4-8.9 tok/s
cpu: 7.90 tok/s
```

Источники:

- https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
- https://www.intel.com/content/www/us/en/developer/articles/technical/run-llms-on-gpus-using-llama-cpp.html
