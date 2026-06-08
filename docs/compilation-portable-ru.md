# Руководство по компиляции local-llm-runtime с портативного диска

Этот репозиторий представляет собой переносимую рабочую область для сборки библиотеки `local-llm-runtime` (Rust `cdylib` с FFI для Go/Grinhaven) на различных машинах под любые графические ускорители (NVIDIA, Intel, AMD, Vulkan) и центральные процессоры.

---

## 🚀 Архитектура портативной компиляции

При переносе репозитория на внешнем накопителе ключевой проблемой являются **абсолютные пути к кэшу компилятора CMake/Cargo** и смена букв дисков (например, `D:\` на одной машине и `E:\` на другой). 

Чтобы избежать повреждения состояния сборки:
1. **Скрипт сборки перенаправляет кэш на хост-машину**: Все промежуточные файлы сборки Rust и C++ пишутся в локальную папку на системном диске `C:\llm-build`.
2. **Дистрибутив собирается на хост-машине**: Выходные бинарные файлы собираются в `C:\llm-sdk`.
3. **Репозиторий на внешнем диске остается чистым**: На диске `D:\` не создается папка `target/` с гигабайтами платформозависимых бинарных файлов и абсолютных путей.

---

## 🛠 Системные требования на хост-машине

Перед компиляцией убедитесь, что в системе установлены:
1. **Rust Toolchain**: `cargo` и `rustc` добавлены в PATH.
2. **Инструменты сборки**: `cmake` и `ninja` (или Visual Studio Build Tools).
3. **Visual Studio**: VC++ Build Tools (vcvars64.bat обнаруживается скриптом автоматически).
4. **Зависимости под конкретный бэкенд**:
   - **CUDA**: CUDA Toolkit (для `cuda`).
   - **SYCL**: Intel oneAPI Base Toolkit или Deep Learning Essentials (для `sycl`/`intel`).
   - **ROCm**: AMD ROCm SDK (для `rocm`/`amd`).
   - **Vulkan**: Vulkan SDK (для `vulkan`).

---

## 📋 Команды сборки (Примеры)

Запуск сборки осуществляется через командный файл `build.cmd` или `build-sdk.cmd` в корневой папке репозитория.

### Общий синтаксис:
```cmd
build-sdk.cmd [бэкенд] [конфигурация] [линковка] [out:путь_вывода] [build:путь_кэша] [jobs:потоки]
```

### Сетка поддерживаемых параметров:
* **Бэкенды (`[backend]`)**: `cpu` (дефолт), `cuda`, `vulkan`, `sycl` (или `intel`), `sycl-f16` (или `intel-f16`), `rocm` (или `amd`).
* **Конфигурация (`[config]`)**: `release` (дефолт), `debug`.
* **Линковка (`[linkage]`)**: `static` (дефолт), `dynamic`.
* **Путь вывода (`out:[path]`)**: Директория для скомпилированного SDK (дефолт: `C:\llm-sdk`).
* **Путь кэша (`build:[path]`)**: Директория для сборки (дефолт: `C:\llm-build`).

---

## 💡 Примеры команд сборки для каждого бэкенда

### 1. Центральный процессор (CPU)
Обычная сборка без использования графических карт:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd cpu release static
```

### 2. NVIDIA (CUDA)
Сборка с поддержкой CUDA ядер и аппаратным VRAM детектором NVML:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd cuda release static
```

### 3. Intel GPU (SYCL / Level Zero)
Сборка под видеокарты Intel (встроенные Iris Xe и дискретные Arc) с принудительным использованием быстрых матричных ядер MMQ:
* **Стандартная (рекомендуемая для смешанных вычислений CPU+GPU)**:
  ```cmd
  D:\local-llm-runtime-portable\build-sdk.cmd sycl release static
  ```
* **С поддержкой FP16 вычислений**:
  ```cmd
  D:\local-llm-runtime-portable\build-sdk.cmd sycl-f16 release static
  ```

### 4. AMD GPU (ROCm)
Сборка для видеокарт AMD Radeon под стек ROCm:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd rocm release static
```
или альтернативный синтаксис:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd amd release static
```

### 5. Кроссплатформенный GPU (Vulkan)
Сборка через Vulkan API, работающая на GPU любых производителей как надежный резервный вариант:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd vulkan release static
```

---

## 🧹 Очистка временных файлов сборки

Если вам необходимо очистить кэш компиляции на хост-машине для определенного бэкенда, выполните команду с параметром `clean`:
```cmd
D:\local-llm-runtime-portable\build-sdk.cmd clean cpu release static
```
*(Скрипт удалит промежуточные директории сборки в `C:\llm-build` и выходной бинарный пакет в `C:\llm-sdk`).*

---

## 📂 Структура артефактов после сборки

После успешной компиляции в папке назначения (по умолчанию `C:\llm-sdk\local-llm-runtime\[бэкенд]-static-release`) будут созданы:
* `bin\` — Динамическая библиотека `local_llm_runtime.dll` (и `local-llm-runtime-[бэкенд].dll` для загрузчика) + вспомогательные библиотеки среды выполнения (например, зависимые SYCL / Level Zero DLL для автономного запуска).
* `lib\` — Статическая библиотека `local_llm_runtime.lib`.
* `include\` — Заголовочный файл C++ `llm_runtime.hpp`.
* `bindings\` — FFI биндинги для вызова из других языков программирования (Go).
