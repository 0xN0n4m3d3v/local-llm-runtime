# Тестовый фреймворк автобалансера

`llm-runtime-bench.exe` - встроенный Rust-runner для проверки `local-llm-runtime` на реальном GGUF-файле. Он нужен для экспериментов на тестовых машинах: собрать один понятный лог, увидеть железо, выбранный автобалансером профиль и фактическую скорость разных режимов.

## Правило suite

Пользователь не выставляет параметры теста. Набор тестов фиксирован и версионирован:

- `suite_id`: `experimental-v1`
- `num_ctx`: `1024`
- `num_batch`: `128`
- `num_thread`: `0` (автовыбор)
- `num_predict`: `64`
- `warmup`: `1`
- `repeat`: `3`
- prompt: фиксированная короткая английская проверочная фраза

Снаружи передаются только путь к модели, папка для лога и служебные флаги вывода. Это сохраняет сравнимость прогонов между разными машинами.

Для диагностики backend-а есть режим:

```text
--one-shot
```

Он отключает warmup и запускает один repeat. Нужен, когда backend падает не на первой генерации, а при повторном создании контекста или освобождении GPU-ресурсов. Такой режим не заменяет полный suite, но дает честную скорость первого рабочего GPU-прогона.

## Что пишет лог

На каждый запуск создается только один файл:

- `llm-runtime-bench-YYYYMMDD-HHMMSS.log`

Внутри лога явно записываются:

- версия runtime-библиотеки;
- путь и размер модели;
- параметры suite;
- OS/архитектура;
- CPU cores, RAM/free RAM;
- обнаруженный `gpu_count`, `total_vram` или shared memory, `vram_source`;
- CPU ISA (`avx2`, `avx512`, `amx`, `neon`, `sve`);
- список устройств, которые видит llama.cpp;
- GGUF metadata;
- профиль, который предлагает текущий автобалансер;
- план кандидатов;
- результат каждого кандидата: load time, повторы, tokens/sec, ошибки;
- финальная сводка.

JSON и CSV файлы не создаются.

## Политика кандидатов

Фреймворк не должен быть консервативным. Его задача - пробовать режимы и фиксировать результат, даже если конкретная сборка или железо потом отклонит часть режимов.

Стандартный набор `experimental-v1`:

- `auto` - текущий автобалансер сам выбирает профиль;
- `cpu` - CPU baseline с `num_gpu=0`;
- `gpu_none_all` - forced `split_mode=0`;
- `gpu_layer_all` - forced `split_mode=1`;
- `gpu_row_all` - forced `split_mode=2`;
- `gpu_tensor_all` - forced `split_mode=3`;
- `gpu_layer_equal2_all` - `split_mode=1`, `tensor_split=[1,1]`;
- `gpu_row_equal2_all` - `split_mode=2`, `tensor_split=[1,1]`;
- `gpu_tensor_equal2_all` - `split_mode=3`, `tensor_split=[1,1]`.

Для forced GPU-кандидатов `num_gpu` выставляется не как `-1`, а как `block_count` из GGUF metadata. Это важно: в текущем FFI `num_gpu=-1` трактуется как режим, который автобалансер может заменить своим профилем, а тестовый фреймворк должен именно экспериментировать.

Ошибки загрузки или генерации не прерывают весь прогон. Они записываются в лог как результат конкретного кандидата.

Для Intel SYCL upstream llama.cpp считает рабочими дефолтами `split_mode=none` для одного устройства и `split_mode=layer` для нескольких устройств; `row` там указан как unsupported. Runner все равно оставляет спорные режимы в `experimental-v1`, потому что это тестовый фреймворк: нам нужно фиксировать реальные отказы и скорость на разных машинах, а не заранее прятать рискованные варианты.

## Как сравнивать скорость

В `llm-runtime-bench` смотреть:

```text
eval_tps_engine
avg_tps
best_tps
```

Это скорость генерации новых токенов. В `llama-bench` ей соответствует `tg`, например `tg64`. Поле `pp`, например `pp19`, это prompt/prefill. `pp` почти всегда выше и не сравнивается с generation TPS.

На текущей Intel Iris Xe с `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf`:

```text
llama.cpp SYCL pp19: около 25 tok/s
llama.cpp SYCL tg64: около 7.6 tok/s
llama.cpp SYCL tg64, mmap off: около 6.0 tok/s
local-llm-runtime SYCL auto, --one-shot: 6.53 tok/s
local-llm-runtime Vulkan auto, --one-shot: 10.35 tok/s
local-llm-runtime CPU, --one-shot: около 7.9 tok/s
```

Вывод: 25 tok/s было не генерацией. Для генерации Vulkan на этой машине быстрее SYCL; SYCL GPU работает в первом прогоне, но обычный repeat-suite нестабилен из-за повторного создания SYCL-контекста.

## Запуск из SDK

```bat
C:\llm-sdk\local-llm-runtime\cpu-static-release\bench-runtime.cmd --model C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --out-dir C:\llm-sdk\bench-logs
```

Проверить план без загрузки модели:

```bat
C:\llm-sdk\local-llm-runtime\cpu-static-release\bench-runtime.cmd --dry-run --model C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --out-dir C:\llm-sdk\bench-logs
```

GPU one-shot на SYCL:

```bat
cmd /d /c "call ""C:\Program Files (x86)\Intel\oneAPI\setvars.bat"" intel64 --force >nul && set ONEAPI_DEVICE_SELECTOR=level_zero:0 && C:\llm-sdk\local-llm-runtime\sycl-dynamic-release\bench-runtime.cmd --one-shot --model C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --out-dir C:\llm-sdk\bench-logs"
```

GPU one-shot на Vulkan:

```bat
C:\llm-sdk\local-llm-runtime\vulkan-static-release\bench-runtime.cmd --one-shot --model C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf --out-dir C:\llm-sdk\bench-logs
```
