# local-llm-runtime: экспортируемый C ABI

Этот документ описывает функции, которые реально экспортирует
`local_llm_runtime.dll`. Библиотека загружает GGUF-модели в процессе хоста и
запускает inference через vendored `llama.cpp`, без отдельного процесса Ollama.

Публичный заголовок: `include/llm_runtime.hpp`.

## Общие правила ABI

Все входные строки являются UTF-8 C-строками (`const char *`) с завершающим
нулем.

Строки, возвращаемые как `char *`, выделены библиотекой. Хост обязан освободить
их через `llm_runtime_free_string`. Нельзя освобождать их `free`,
`delete[]`, `CoTaskMemFree` или средствами другого runtime.

Строки, возвращаемые как `const char *`, принадлежат библиотеке. Их нельзя
освобождать.

Ошибки передаются через thread-local слот `llm_runtime_last_error`. Если функция
возвращает `NULL`, вызывающий код должен сразу прочитать
`llm_runtime_last_error` на том же OS-thread.

`llm_runtime_engine *` является непрозрачным handle. Его нельзя разыменовывать
на стороне хоста. Он создается `llm_runtime_load_model` и уничтожается
`llm_runtime_free_engine`.

Генерация внутри одного engine сериализована mutex-ом. Несколько engine могут
существовать одновременно, но один engine не исполняет две генерации
параллельно.

## Типы callback

```cpp
typedef struct llm_runtime_engine llm_runtime_engine;

typedef void (*llm_runtime_stream_callback)(
    void * user_data,
    const std::uint8_t * token_ptr,
    std::size_t token_len);

typedef void (*llm_runtime_log_callback)(
    std::int32_t level,
    const char * text);
```

`llm_runtime_stream_callback` вызывается во время streaming-генерации для
каждого фрагмента текста. `token_ptr` указывает на UTF-8 bytes, но это не
NUL-terminated строка; длину надо брать из `token_len`. Указатель действителен
только во время callback.

`llm_runtime_log_callback` принимает строки логов `llama.cpp` / `ggml`.
Уровни: `0 = NONE`, `1 = DEBUG`, `2 = INFO`, `3 = WARN`, `4 = ERROR`.

## JSON для загрузки модели

`options_json` в `llm_runtime_load_model` и
`llm_runtime_hardware_profile_json` имеет форму:

```json
{
  "options": {
    "num_ctx": 1024,
    "num_batch": 128,
    "num_gpu": 0,
    "num_thread": 4,
    "temperature": 0.0,
    "seed": 1,
    "num_predict": 64
  },
  "default_system": "optional system prompt",
  "template": "optional chat template override"
}
```

`options` опционален. Поля внутри `options` совпадают с runner/sampler
параметрами Ollama-подобного API. Основные поля:

- `num_ctx`: размер контекста.
- `num_batch`: batch для prompt/eval.
- `num_gpu`: количество GPU layers; `-1` означает "решить автоматически".
- `main_gpu`: индекс основной GPU.
- `use_mmap`: включить или выключить mmap.
- `num_thread`: число CPU threads; `0` означает "решить автоматически".
- `flash_attn_policy`: `0` выключить flash attention, `1` включить,
  отсутствие поля означает авто-выбор.
- `split_mode`: режим split для multi-GPU.
- `tensor_split`: доли split по GPU.
- `seed`: seed sampler-а; `-1` означает случайный seed.
- `num_predict`: максимум новых токенов; `-1` означает без явного лимита.
- `top_k`, `top_p`, `min_p`, `typical_p`, `temperature`.
- `repeat_last_n`, `repeat_penalty`, `presence_penalty`,
  `frequency_penalty`.
- `stop`: массив stop-строк.

При загрузке runtime читает GGUF metadata, считает hardware profile и
заполняет отсутствующие runner-поля (`num_gpu`, `num_ctx`, `num_batch`,
`num_thread`, `use_mmap`, `flash_attn_policy`, split hints). Явно заданные
поля вызывающего кода имеют приоритет.

## JSON для генерации

`request_json` в `llm_runtime_generate` и `llm_runtime_generate_stream` имеет
форму:

```json
{
  "messages": [
    {"role": "user", "content": "Reply with exactly: OK"}
  ],
  "options": {
    "num_predict": 16,
    "temperature": 0.0,
    "seed": 1
  },
  "default_system": "optional per-call system prompt",
  "template": "optional per-call template override"
}
```

`messages` является массивом `{role, content}`. `options` на этапе генерации
накладывается поверх load-time options: явно указанные поля заменяют базовые,
остальные наследуются от engine. `default_system` и `template` на один вызов
заменяют значения, выбранные при загрузке.

Ответ генерации:

```json
{
  "content": "generated text",
  "stop_reason": "Stop",
  "prompt_tokens": 16,
  "eval_tokens": 8,
  "duration_ms": 1541
}
```

## Экспортируемые функции

### `llm_runtime_last_error`

```cpp
const char * llm_runtime_last_error(void);
```

Возвращает текст последней ошибки на текущем OS-thread или `NULL`, если ошибки
нет.

Использование: вызывать сразу после функции, которая вернула `NULL` или иной
признак ошибки.

Владение памятью: возвращенный указатель принадлежит библиотеке. Освобождать
его нельзя. Указатель действителен до следующего FFI-вызова на этом же thread,
который очистит или изменит ошибку.

### `llm_runtime_free_string`

```cpp
void llm_runtime_free_string(char * ptr);
```

Освобождает строку, которую вернула одна из функций с результатом `char *`.

Использование: обязательно вызывать для результатов:
`llm_runtime_hardware_specs_json`,
`llm_runtime_hardware_profile_json`,
`llm_runtime_gguf_metadata`,
`llm_runtime_generate`,
`llm_runtime_generate_stream`,
`llm_runtime_devices_json`.

`NULL` является no-op.

Нельзя применять к строкам из `llm_runtime_last_error` и
`llm_runtime_version`, потому что они возвращают `const char *`, принадлежащий
библиотеке.

### `llm_runtime_version`

```cpp
const char * llm_runtime_version(void);
```

Возвращает версию crate/runtime, например `0.1.0`.

Использование: проверка совместимости loader-а с DLL, диагностический лог,
smoke-тест.

Владение памятью: указатель статический, освобождать нельзя.

### `llm_runtime_hardware_specs_json`

```cpp
char * llm_runtime_hardware_specs_json(void);
```

Сканирует текущее железо и возвращает JSON с общими характеристиками host-а:
RAM, VRAM, источник VRAM, число физических ядер, CPU ISA, количество GPU,
compute capability, AMD gfx id, Metal family, признак работы от батареи.

Эта функция не требует GGUF-файла и не загружает модель.

Возвращает `NULL` при ошибке сериализации/создания C-строки. Детали смотреть в
`llm_runtime_last_error`.

Владение памятью: результат освободить через `llm_runtime_free_string`.

Пример полей:

```json
{
  "free_system_ram": 123456789,
  "total_system_ram": 34359738368,
  "total_vram": 8589934592,
  "vram_source": "Dxgi",
  "physical_cores": 8,
  "gpu_count": 1,
  "cpu_isa": {
    "avx2": true,
    "avx512f": false,
    "avx512_vnni": false,
    "amx_int8": false,
    "neon": false,
    "sve": false
  }
}
```

### `llm_runtime_hardware_profile_json`

```cpp
char * llm_runtime_hardware_profile_json(
    const char * path,
    const char * options_json);
```

Считает профиль запуска для конкретного GGUF без полной загрузки модели в
engine. Функция читает metadata и размер файла, сканирует железо, затем
возвращает JSON с теми runner-настройками, которые будут применены при
`llm_runtime_load_model`.

`path`: путь к GGUF.

`options_json`: тот же JSON, что у `llm_runtime_load_model`. Может быть `NULL`,
тогда используется `{}`.

Возвращаемый JSON содержит:

- `model_path`: путь к модели.
- `hardware`: снимок железа.
- `profile`: выбранный tier и рекомендованные значения.
- `applied_runner_options`: итоговые runner options после слияния caller
  options и auto-profile.

Использование: показать пользователю/логу, почему runtime выбрал именно такой
`num_ctx`, `num_gpu`, `num_batch`, mmap и split policy.

Возвращает `NULL`, если путь/JSON невалиден, metadata GGUF не читается или
возникла ошибка сериализации. Детали смотреть в `llm_runtime_last_error`.

Владение памятью: результат освободить через `llm_runtime_free_string`.

### `llm_runtime_gguf_metadata`

```cpp
char * llm_runtime_gguf_metadata(const char * path);
```

Читает metadata GGUF-файла без загрузки tensor-ов модели.

`path`: путь к GGUF.

Возвращает компактный JSON:

```json
{
  "version": 3,
  "tensor_count": 236,
  "kv_count": 53,
  "architecture": "mistral3",
  "name": "ministral-3B-Instruct-2512",
  "context_length": 262144,
  "block_count": 26,
  "embedding_length": 3072,
  "vocab_size": 131072
}
```

Использование: быстрая проверка файла, UI-информация о модели, smoke-тест,
выбор шаблона или профиля до загрузки.

Возвращает `NULL`, если `path` равен `NULL`, не UTF-8, файл не открывается,
GGUF metadata не парсится или результат нельзя превратить в C-строку.
Детали смотреть в `llm_runtime_last_error`.

Владение памятью: результат освободить через `llm_runtime_free_string`.

### `llm_runtime_load_model`

```cpp
llm_runtime_engine * llm_runtime_load_model(
    const char * path,
    const char * options_json);
```

Загружает GGUF-модель и создает engine handle.

`path`: путь к GGUF.

`options_json`: load JSON. Может быть `NULL`, тогда используется `{}`.

Что делает внутри:

1. Парсит load options.
2. Читает GGUF metadata.
3. Считает hardware profile.
4. Заполняет отсутствующие runner options.
5. Загружает модель через `llama.cpp`.
6. Если caller не передал `template`, пытается подобрать chat template из GGUF
   metadata и встроенных шаблонов runtime.
7. Возвращает opaque `llm_runtime_engine *`.

Возвращает `NULL`, если входные строки невалидны, JSON не парсится, файл не
читается или `llama.cpp` не смог загрузить модель. Детали смотреть в
`llm_runtime_last_error`.

Владение памятью: handle освободить через `llm_runtime_free_engine`.

После `llm_runtime_free_engine` handle использовать нельзя.

### `llm_runtime_generate`

```cpp
char * llm_runtime_generate(
    llm_runtime_engine * engine,
    const char * request_json);
```

Выполняет обычную, не streaming-генерацию на уже загруженном engine.

`engine`: handle из `llm_runtime_load_model`.

`request_json`: generate JSON с `messages`, опциональными per-call `options`,
`default_system`, `template`.

Что делает внутри:

1. Проверяет `engine` и `request_json`.
2. Парсит JSON запроса.
3. Сбрасывает cancel flag для нового вызова.
4. Собирает prompt через template.
5. Сливает per-call options с load-time options.
6. Запускает `engine.generate`.
7. Возвращает JSON с `content`, `stop_reason`, `prompt_tokens`,
   `eval_tokens`, `duration_ms`.

Генерация внутри одного engine сериализована; параллельный вызов на тот же
handle будет ждать mutex.

Возвращает `NULL`, если handle/request невалидны, JSON не парсится или
генерация завершилась ошибкой. Детали смотреть в `llm_runtime_last_error`.

Владение памятью: результат освободить через `llm_runtime_free_string`.

### `llm_runtime_generate_stream`

```cpp
char * llm_runtime_generate_stream(
    llm_runtime_engine * engine,
    const char * request_json,
    llm_runtime_stream_callback callback,
    void * user_data);
```

Streaming-вариант `llm_runtime_generate`.

Входы и итоговый JSON такие же, как у `llm_runtime_generate`. Дополнительно
функция вызывает `callback(user_data, token_ptr, token_len)` для каждого
детокенизированного фрагмента до возврата финального JSON.

`callback` может быть `NULL`: тогда callback-и не вызываются, но генерация все
равно выполняется.

`user_data` не интерпретируется runtime-ом и передается обратно как есть.
Жизненным циклом `user_data` владеет хост.

Callback вызывается на потоке генерации. Он не должен надолго блокировать,
вызывать тяжелые UI-операции напрямую или освобождать engine.

`token_ptr` не NUL-terminated. Надо читать ровно `token_len` bytes. Указатель
нельзя сохранять после возврата callback.

Возвращает `NULL` по тем же причинам, что `llm_runtime_generate`.

Владение памятью: финальный JSON освободить через `llm_runtime_free_string`.

### `llm_runtime_cancel`

```cpp
void llm_runtime_cancel(llm_runtime_engine * engine);
```

Просит текущую in-flight генерацию остановиться на ближайшей проверке cancel
flag.

Функция idempotent. Ее можно вызывать из другого потока. Если генерация уже
завершилась, эффекта нет. Если `engine == NULL`, функция ничего не делает.

Важно: это кооперативная отмена, а не мгновенное уничтожение потока. Runtime
должен дойти до точки проверки отмены внутри генерации.

### `llm_runtime_set_log_sink`

```cpp
void llm_runtime_set_log_sink(llm_runtime_log_callback callback);
```

Устанавливает глобальный callback для логов `llama.cpp` / `ggml`.

`callback != NULL`: runtime перенаправляет строки логов в callback.

`callback == NULL`: runtime отключает host callback и ставит silent trampoline.

Callback должен оставаться валидным для всех последующих вызовов в библиотеку.
Если callback принадлежит managed-runtime (C#, Python, Node), wrapper обязан
удерживать delegate/function object от сборки мусора.

Уровни логов:

- `0`: NONE.
- `1`: DEBUG.
- `2`: INFO.
- `3`: WARN.
- `4`: ERROR.

Строка `text` принадлежит runtime/llama.cpp и действительна только на время
callback. Освобождать ее нельзя.

### `llm_runtime_devices_json`

```cpp
char * llm_runtime_devices_json(void);
```

Возвращает JSON-массив backend devices, которые видит собранный `llama.cpp` /
`ggml`.

Использование: диагностика, логирование доступных CPU/GPU backend-ов,
проверка, что runtime увидел нужную видеокарту.

Пример:

```json
[
  {
    "index": 0,
    "backend": "CPU",
    "type": "Cpu",
    "name": "CPU",
    "description": "..."
  }
]
```

Набор полей зависит от backend-а и платформы; для GPU может быть
`memory_total`.

Возвращает `NULL` при ошибке сериализации/создания C-строки. Детали смотреть в
`llm_runtime_last_error`.

Владение памятью: результат освободить через `llm_runtime_free_string`.

### `llm_runtime_ctx_strategy_floor`

```cpp
std::int32_t llm_runtime_ctx_strategy_floor(llm_runtime_engine * engine);
```

Возвращает текущий floor index стратегии контекста у engine.

Это нужно хосту, чтобы сохранить "минимально известный рабочий уровень" между
запусками. Тогда следующий процесс может не начинать discovery ladder с самого
начала.

Возвращает:

- `>= 0`: текущий floor index.
- `-1`: `engine == NULL` или не удалось взять lock.

Handle должен быть живым и полученным из `llm_runtime_load_model`.

### `llm_runtime_set_ctx_strategy_floor`

```cpp
void llm_runtime_set_ctx_strategy_floor(
    llm_runtime_engine * engine,
    std::int32_t floor);
```

Задает floor index стратегии контекста для engine.

Использование: после `llm_runtime_load_model`, до первой генерации, передать
значение, сохраненное ранее из `llm_runtime_ctx_strategy_floor`.

Если `engine == NULL` или `floor < 0`, функция ничего не делает.

На engine без ladder функция является no-op.

### `llm_runtime_free_engine`

```cpp
void llm_runtime_free_engine(llm_runtime_engine * engine);
```

Уничтожает engine handle, созданный `llm_runtime_load_model`.

Что освобождается:

- Rust `Box<dyn ModelEngine>`.
- Контекст `llama.cpp`.
- KV cache.
- CPU/GPU buffers, принадлежащие модели.

`NULL` является no-op.

После вызова указатель становится невалидным. Нельзя:

- вызывать `generate`/`cancel`/`ctx_strategy_floor` с этим handle;
- освобождать тот же handle второй раз;
- освобождать handle в callback-е streaming-генерации, которая еще идет.

## Минимальный порядок вызовов

```cpp
auto engine = llm_runtime_load_model(
    "C:\\llm-models\\model.gguf",
    "{\"options\":{\"num_ctx\":1024,\"num_gpu\":0}}");
if (!engine) {
    fprintf(stderr, "%s\n", llm_runtime_last_error());
    return;
}

char * response = llm_runtime_generate(
    engine,
    "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}],"
    "\"options\":{\"num_predict\":32}}");

if (!response) {
    fprintf(stderr, "%s\n", llm_runtime_last_error());
} else {
    puts(response);
    llm_runtime_free_string(response);
}

llm_runtime_free_engine(engine);
```

## Список экспортов текущей DLL

Проверено через `llvm-objdump -p local_llm_runtime.dll`:

- `llm_runtime_cancel`
- `llm_runtime_ctx_strategy_floor`
- `llm_runtime_devices_json`
- `llm_runtime_free_engine`
- `llm_runtime_free_string`
- `llm_runtime_generate`
- `llm_runtime_generate_stream`
- `llm_runtime_gguf_metadata`
- `llm_runtime_hardware_profile_json`
- `llm_runtime_hardware_specs_json`
- `llm_runtime_last_error`
- `llm_runtime_load_model`
- `llm_runtime_set_ctx_strategy_floor`
- `llm_runtime_set_log_sink`
- `llm_runtime_version`
