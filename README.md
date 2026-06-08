# local-llm-runtime

[English](#english) | [Русский](#русский)

---

## English

`local-llm-runtime` is a high-performance in-process LLM inference engine and hardware auto-balancer. It compiles into a single compact native dynamic library (`.dll`, `.so`, `.dylib`) exposing a stable C ABI, allowing integration into Go, Python, C#, or C++ applications via standard FFI (e.g. `purego` in Go).

It vendors a customized version of `llama.cpp` featuring Qwen 3.5 hybrid SSM+attention architecture patches, ensuring GPU acceleration for next-gen models.

### ❓ What is this library for?

Traditional local LLM deployments require either heavy Python environments (PyTorch, Hugging Face Transformers) weighing tens of gigabytes, or separate background helper daemons (like Ollama or Llamafile) which must be pre-installed on the host system.

`local-llm-runtime` solves this by providing:
* **In-process LLM Inference**: Runs entirely in the memory space of the host process, eliminating the need to install or run external background services.
* **Stable C ABI**: Exposes a flat C FFI interface, making it easily loadable from languages that don't support Cgo compile paths (e.g., in Go via `purego` without needing GCC during Go compilation).
* **Hardware Auto-Balancer**: Automatically detects installed GPUs (NVIDIA, Intel Arc, AMD Radeon, or integrated graphics) and calculates the optimal split of neural network layers between VRAM and system RAM, maximizing speed while preventing Out-of-Memory (OOM) crashes.

### ⚙️ How does it work?

The library has a clean 3-layer architecture:
1. **Rust FFI C ABI Layer** (`src/`): Receives parameters from the host application (like the model path and performance options in a JSON string), queries hardware metrics via NVML (NVIDIA) or DXGI/Level Zero (Intel/Vulkan), and initializes the engine.
2. **C++ Binding Layer** (`vendor/llama-cpp-rs`): Serves as a safe bridge between Rust and the underlying C++ code.
3. **C++ llama.cpp Engine** (`vendor/llama-cpp-rs/llama-cpp-sys-2/llama.cpp`): Custom fork that compiles the C++ GGML/llama.cpp code directly into the target binary. It contains specialized patches for Qwen 3.5 hybrid attention+SSM structures to save VRAM on long contexts.
4. **Token Streaming (Callbacks)**: During inference, a Rust background thread runs the generation loop and calls a callback function pointer provided by the host application in real-time as tokens are generated.

### 📁 Project Structure

* `src/` — Core Rust orchestrator, hardware auto-balancer, and FFI wrapper.
* `bindings/` — Pre-generated FFI bindings for C++, C#, Node.js, and Python.
* `docs/` — Detailed technical specifications, API guides, and architecture docs.
* `vendor/` — Vendored repositories, including the patched `llama-cpp-rs` fork containing the C++ `llama.cpp` sources.
* `tools/` — Developer benchmarking and analysis utilities.

### 📦 Requirements

#### A. For End-Users (Runtime Requirements)
End-users of your application do **not** need to install Rust, CMake, Visual Studio, or CUDA/SYCL Toolkits. They only need:
1. **The compiled binary file** (`local_llm_runtime.dll` / `.so` / `.dylib`).
2. **An LLM model file in GGUF format** (e.g. `qwen3.5-7b-instruct.gguf`).
3. **Standard GPU Drivers** (NVIDIA, Intel, or AMD drivers installed via Windows Update or the vendor's site).
4. **Portable SYCL dependencies (Intel GPU only)**: For Intel GPU (SYCL) acceleration, runtime libraries (like `ze_loader.dll` and `sycl8.dll`) are required. The Windows build script `build-sdk.cmd` automatically bundles these DLL dependencies into the output `bin/` directory, making the runtime standalone and portable.

#### B. For Developers (Build-Time Requirements)
To compile the library from source, developers need:
1. **Rust Toolchain**: `cargo` and `rustc` (v1.75+ recommended).
2. **Build Tools**: `CMake` (v3.21+) and `Ninja` (highly recommended for fast C++ compilations).
3. **C++ Compiler**:
   * **Windows**: Visual Studio 2022 Build Tools (VC++ x64 tools).
   * **Linux**: GCC or Clang.
   * **macOS**: Xcode Command Line Tools.
4. **GPU SDKs (Backend-specific)**:
   * **NVIDIA CUDA**: CUDA Toolkit (v12.0+) and drivers.
   * **Intel GPU (SYCL)**: Intel oneAPI Base Toolkit (includes `dpcpp` compiler).
   * **AMD GPU (ROCm)**: ROCm SDK.
   * **Cross-vendor GPU (Vulkan)**: Vulkan SDK.

### 🔨 Compilation Instructions

#### Windows (using the orchestration script)

Run `build.cmd` in the root folder with parameters matching your target hardware:

```cmd
# 1. CPU-only build
build.cmd cpu release static

# 2. NVIDIA GPU (CUDA) build with hardware-level VRAM tracking (NVML)
build.cmd cuda release static

# 3. Intel GPU (SYCL / Level Zero) build (built-in and discrete Arc graphics)
build.cmd sycl release static

# 4. Cross-vendor GPU (Vulkan) build (supports NVIDIA, AMD, Intel, and integrated graphics)
build.cmd vulkan release static

# 5. AMD GPU (ROCm) build
build.cmd rocm release static
```

*By default, the compiled artifacts will be saved in `%ROOT%\dist` and the intermediate build caches in `%ROOT%\build` (fully self-contained).*

#### Linux & macOS (standard Cargo compilation)

You can compile using standard `cargo` commands with backend-specific feature flags:

```bash
# 1. CPU-only
cargo build --release

# 2. NVIDIA CUDA
cargo build --release --features gpu-cuda,nvml

# 3. Vulkan
cargo build --release --features gpu-vulkan

# 4. Apple Silicon (Metal)
cargo build --release --features gpu-metal

# 5. AMD ROCm
cargo build --release --features gpu-rocm
```

---

## Русский

`local-llm-runtime` — это высокопроизводительная встраиваемая библиотека локального инференса языковых моделей и аппаратного автобалансировщика. Она компилируется в динамическую библиотеку (`.dll`, `.so`, `.dylib`) с интерфейсом C ABI, что позволяет встраивать локальный инференс в любые сторонние приложения (на Go через `purego`, Python, C#, Node.js или C++).

Проект поставляется со встроенной кастомизированной версией `llama.cpp` с патчами поддержки гибридных сетей Qwen 3.5 (SSM+attention).

### ❓ Для чего нужна эта библиотека?

Обычный локальный инференс ИИ-моделей требует либо тяжелого Python-стека (PyTorch, Hugging Face Transformers) объемом в десятки гигабайт, либо установки и запуска фоновых служб (например, Ollama или Llamafile) в операционную систему.

`local-llm-runtime` решает эти проблемы, предоставляя:
* **Инференс в один процесс**: Генерация текста выполняется внутри адресного пространства хост-приложения, исключая необходимость развертывания внешних фоновых служб.
* **Стабильный C ABI**: Плоский интерфейс C FFI позволяет легко подключать инференс к языкам, не поддерживающим классический путь Cgo (например, в Go через `purego` без требования компилятора GCC на этапе компиляции).
* **Аппаратный автобалансировщик**: Автоматически сканирует доступные GPU (NVIDIA, Intel Arc, AMD Radeon, встроенные видеокарты) и рассчитывает оптимальную раскладку слоев нейросети между VRAM и ОЗУ хоста для достижения максимальной скорости генерации и предотвращения сбоев по нехватке памяти (OOM).

### ⚙️ Принцип работы

Библиотека имеет чистую трехслойную архитектуру:
1. **Слой Rust C-FFI API** (`src/`): Принимает параметры от хост-приложения (путь к модели, настройки в формате JSON), опрашивает драйверы оборудования через NVML (NVIDIA) или DXGI/Level Zero (Intel/Vulkan) и инициализирует движок.
2. **Слой C++ связок (bindings)** (`vendor/llama-cpp-rs`): Выступает безопасным мостом между Rust и нижележащим C++ кодом.
3. **C++ ядро llama.cpp** (`vendor/llama-cpp-rs/llama-cpp-sys-2/llama.cpp`): Кастомный форк `llama.cpp`, компилируемый компилятором C++ прямо в выходной бинарный файл. Содержит патчи Qwen 3.5 для поддержки гибридной архитектуры (attention+SSM) с экономией видеопамяти на длинных контекстах.
4. **Стриминг токенов (Callbacks)**: Инференс работает асинхронно в фоновом потоке, отправляя токены по мере генерации в переданный хост-приложением callback-указатель.

### 📁 Структура директорий

* `src/` — Исходный код автобалансировщика, планировщика памяти на Rust и обертки C ABI.
* `bindings/` — Заголовочные файлы и биндинги для C++, C#, Node.js и Python.
* `docs/` — Техническая документация, спецификация API и архитектурные схемы.
* `vendor/` — Сторонние зависимости, включая форк `llama-cpp-rs` с исходным кодом `llama.cpp` на C++.
* `tools/` — Утилиты для тестирования производительности инференса.

### 📦 Требования

#### А. Для конечных пользователей (Runtime требования)
Конечным пользователям вашего приложения **не нужно** устанавливать Rust, CMake, Visual Studio или SDK разработчиков. Им требуются только:
1. **Файл скомпилированной динамической библиотеки** (`local_llm_runtime.dll` / `.so` / `.dylib`).
2. **Модель нейросети в формате GGUF** (например, `qwen3.5-7b-instruct.gguf`).
3. **Стандартные видеодрайверы GPU** (NVIDIA, Intel или AMD, установленные в ОС).
4. **Портативные зависимости SYCL (только для Intel GPU)**: Для ускорения на картах Intel требуются файлы oneAPI (такие как `ze_loader.dll`, `sycl8.dll`). Скрипт сборки под Windows `build-sdk.cmd` автоматически находит и копирует их в директорию `bin/` рядом с основной DLL, делая дистрибутив полностью автономным и переносимым.

#### Б. Для разработчиков (Build-time требования)
Чтобы скомпилировать библиотеку из исходников самостоятельно, требуются:
1. **Компилятор Rust**: `cargo` и `rustc` (рекомендуется v1.75+).
2. **Инструменты сборки**: `CMake` (v3.21+) и `Ninja` (рекомендуется для ускорения компиляции C++).
3. **Компилятор C++**:
   * **Windows**: Visual Studio 2022 Build Tools (компилятор VC++ x64).
   * **Linux**: GCC или Clang.
   * **macOS**: Xcode Command Line Tools.
4. **GPU SDK (В зависимости от целевого бэкенда)**:
   * **NVIDIA CUDA**: CUDA Toolkit (v12.0+) и драйверы.
   * **Intel GPU (SYCL)**: Intel oneAPI Base Toolkit (включает компилятор `dpcpp`).
   * **AMD GPU (ROCm)**: ROCm SDK.
   * **Любые видеокарты (Vulkan)**: Vulkan SDK.

### 🔨 Инструкция по сборке

#### Windows (Через автоматический скрипт сборки)

Запустите `build.cmd` в корневой папке проекта с параметрами вашей целевой платформы:

```cmd
# 1. Сборка для процессора (CPU)
build.cmd cpu release static

# 2. Сборка для карт NVIDIA (CUDA + детектор памяти NVML)
build.cmd cuda release static

# 3. Сборка для карт Intel Arc / Iris Xe (SYCL)
build.cmd sycl release static

# 4. Сборка Vulkan (работает на любых видеокартах как резервный вариант)
build.cmd vulkan release static

# 5. Сборка для карт AMD (ROCm)
build.cmd rocm release static
```

*После успешной сборки готовые бинарные файлы будут скопированы в папку `%ROOT%\dist`, а временный кэш компиляции останется в `%ROOT%\build`.*

#### Linux и macOS (Стандартный запуск Cargo)

Для компиляции в Unix-подобных системах используйте стандартные команды `cargo` с указанием соответствующих фич:

```bash
# 1. Сборка под CPU
cargo build --release

# 2. Карты NVIDIA (CUDA)
cargo build --release --features gpu-cuda,nvml

# 3. Карты AMD (ROCm)
cargo build --release --features gpu-rocm

# 4. Apple Silicon (Metal)
cargo build --release --features gpu-metal

# 5. Универсальный Vulkan
cargo build --release --features gpu-vulkan
```
