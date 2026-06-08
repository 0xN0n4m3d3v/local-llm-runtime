using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace LlmRuntime;

public sealed class LlmRuntimeException : Exception
{
    public LlmRuntimeException(string message) : base(message) { }
}

public sealed class LlmRuntimeLibrary : IDisposable
{
    private readonly IntPtr _native;
    private readonly FreeStringFn _freeString;
    private readonly LastErrorFn _lastError;
    private readonly VersionFn _version;
    private readonly StringResultFn _hardwareSpecsJson;
    private readonly String2ArgResultFn _hardwareProfileJson;
    private readonly StringArgResultFn _ggufMetadata;
    private readonly LoadModelFn _loadModel;
    private readonly GenerateFn _generate;
    private readonly GenerateStreamFn _generateStream;
    private readonly CancelFn _cancel;
    private readonly FreeEngineFn _freeEngine;
    private readonly StringResultFn? _devicesJson;
    private readonly CtxStrategyFloorFn? _ctxStrategyFloor;
    private readonly SetCtxStrategyFloorFn? _setCtxStrategyFloor;
    private readonly SetLogSinkFn? _setLogSink;
    private LogCallback? _logCallback;
    private bool _disposed;

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        PropertyNameCaseInsensitive = true,
    };

    public LlmRuntimeLibrary(string path)
    {
        _native = NativeLibrary.Load(path);
        _freeString = Load<FreeStringFn>("llm_runtime_free_string");
        _lastError = Load<LastErrorFn>("llm_runtime_last_error");
        _version = Load<VersionFn>("llm_runtime_version");
        _hardwareSpecsJson = Load<StringResultFn>("llm_runtime_hardware_specs_json");
        _hardwareProfileJson = Load<String2ArgResultFn>("llm_runtime_hardware_profile_json");
        _ggufMetadata = Load<StringArgResultFn>("llm_runtime_gguf_metadata");
        _loadModel = Load<LoadModelFn>("llm_runtime_load_model");
        _generate = Load<GenerateFn>("llm_runtime_generate");
        _generateStream = Load<GenerateStreamFn>("llm_runtime_generate_stream");
        _cancel = Load<CancelFn>("llm_runtime_cancel");
        _freeEngine = Load<FreeEngineFn>("llm_runtime_free_engine");
        _devicesJson = TryLoad<StringResultFn>("llm_runtime_devices_json");
        _ctxStrategyFloor = TryLoad<CtxStrategyFloorFn>("llm_runtime_ctx_strategy_floor");
        _setCtxStrategyFloor = TryLoad<SetCtxStrategyFloorFn>("llm_runtime_set_ctx_strategy_floor");
        _setLogSink = TryLoad<SetLogSinkFn>("llm_runtime_set_log_sink");
    }

    public string Version => PtrToUtf8(_version());

    public string LastError => PtrToUtf8(_lastError());

    public JsonDocument HardwareSpecs()
    {
        return JsonDocument.Parse(TakeString(_hardwareSpecsJson(), "hardware_specs"));
    }

    public JsonDocument HardwareProfile(
        string path,
        IDictionary<string, object?>? options = null,
        string? defaultSystem = null,
        string? template = null)
    {
        var payload = JsonSerializer.Serialize(
            new LoadOptionsPayload(options, defaultSystem, template),
            JsonOptions);
        IntPtr cPath = ToUtf8(path);
        IntPtr cPayload = ToUtf8(payload);
        try
        {
            return JsonDocument.Parse(TakeString(_hardwareProfileJson(cPath, cPayload), "hardware_profile"));
        }
        finally
        {
            Marshal.FreeHGlobal(cPath);
            Marshal.FreeHGlobal(cPayload);
        }
    }

    public JsonDocument GgufMetadata(string path)
    {
        IntPtr cPath = ToUtf8(path);
        try
        {
            return JsonDocument.Parse(TakeString(_ggufMetadata(cPath), "gguf_metadata"));
        }
        finally
        {
            Marshal.FreeHGlobal(cPath);
        }
    }

    public string DevicesJson()
    {
        if (_devicesJson is null)
        {
            return "[]";
        }
        return TakeString(_devicesJson(), "devices");
    }

    public LlmRuntimeEngine LoadModel(
        string path,
        IDictionary<string, object?>? options = null,
        string? defaultSystem = null,
        string? template = null)
    {
        var payload = JsonSerializer.Serialize(
            new LoadOptionsPayload(options, defaultSystem, template),
            JsonOptions);
        IntPtr cPath = ToUtf8(path);
        IntPtr cPayload = ToUtf8(payload);
        try
        {
            IntPtr handle = _loadModel(cPath, cPayload);
            if (handle == IntPtr.Zero)
            {
                throw new LlmRuntimeException(LastErrorOrDefault("load_model"));
            }
            return new LlmRuntimeEngine(this, handle);
        }
        finally
        {
            Marshal.FreeHGlobal(cPath);
            Marshal.FreeHGlobal(cPayload);
        }
    }

    public void SetLogSink(Action<int, string>? sink)
    {
        if (_setLogSink is null)
        {
            return;
        }
        if (sink is null)
        {
            _logCallback = null;
            _setLogSink(IntPtr.Zero);
            return;
        }

        _logCallback = (level, text) => sink(level, PtrToUtf8(text));
        _setLogSink(Marshal.GetFunctionPointerForDelegate(_logCallback));
    }

    internal GenerateResponse Generate(IntPtr engine, GenerateRequest request)
    {
        string payload = JsonSerializer.Serialize(request, JsonOptions);
        IntPtr cPayload = ToUtf8(payload);
        try
        {
            string json = TakeString(_generate(engine, cPayload), "generate");
            return JsonSerializer.Deserialize<GenerateResponse>(json, JsonOptions)
                ?? throw new LlmRuntimeException("llm_runtime.generate returned empty JSON");
        }
        finally
        {
            Marshal.FreeHGlobal(cPayload);
        }
    }

    internal GenerateResponse GenerateStream(IntPtr engine, GenerateRequest request, Action<string> onToken)
    {
        string payload = JsonSerializer.Serialize(request, JsonOptions);
        IntPtr cPayload = ToUtf8(payload);
        Exception? callbackError = null;
        StreamCallback callback = (_userData, tokenPtr, tokenLen) =>
        {
            try
            {
                int length = checked((int)tokenLen.ToUInt64());
                if (tokenPtr == IntPtr.Zero || length == 0)
                {
                    return;
                }
                byte[] bytes = new byte[length];
                Marshal.Copy(tokenPtr, bytes, 0, length);
                onToken(Encoding.UTF8.GetString(bytes));
            }
            catch (Exception ex)
            {
                callbackError = ex;
            }
        };

        try
        {
            string json = TakeString(
                _generateStream(engine, cPayload, callback, IntPtr.Zero),
                "generate_stream");
            GC.KeepAlive(callback);
            if (callbackError is not null)
            {
                throw new LlmRuntimeException("stream callback failed: " + callbackError.Message);
            }
            return JsonSerializer.Deserialize<GenerateResponse>(json, JsonOptions)
                ?? throw new LlmRuntimeException("llm_runtime.generate_stream returned empty JSON");
        }
        finally
        {
            Marshal.FreeHGlobal(cPayload);
        }
    }

    internal void Cancel(IntPtr engine) => _cancel(engine);

    internal int CtxStrategyFloor(IntPtr engine) => _ctxStrategyFloor?.Invoke(engine) ?? -1;

    internal void SetCtxStrategyFloor(IntPtr engine, int floor)
    {
        _setCtxStrategyFloor?.Invoke(engine, floor);
    }

    internal void FreeEngine(IntPtr engine) => _freeEngine(engine);

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _setLogSink?.Invoke(IntPtr.Zero);
        _disposed = true;
        NativeLibrary.Free(_native);
        GC.SuppressFinalize(this);
    }

    private T Load<T>(string name) where T : Delegate
    {
        return Marshal.GetDelegateForFunctionPointer<T>(NativeLibrary.GetExport(_native, name));
    }

    private T? TryLoad<T>(string name) where T : Delegate
    {
        return NativeLibrary.TryGetExport(_native, name, out IntPtr symbol)
            ? Marshal.GetDelegateForFunctionPointer<T>(symbol)
            : null;
    }

    private string TakeString(IntPtr ptr, string op)
    {
        if (ptr == IntPtr.Zero)
        {
            throw new LlmRuntimeException(LastErrorOrDefault(op));
        }
        try
        {
            return PtrToUtf8(ptr);
        }
        finally
        {
            _freeString(ptr);
        }
    }

    private string LastErrorOrDefault(string op)
    {
        string last = LastError;
        return string.IsNullOrWhiteSpace(last) ? $"llm_runtime.{op} failed" : last;
    }

    private static IntPtr ToUtf8(string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text + "\0");
        IntPtr ptr = Marshal.AllocHGlobal(bytes.Length);
        Marshal.Copy(bytes, 0, ptr, bytes.Length);
        return ptr;
    }

    private static string PtrToUtf8(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero)
        {
            return string.Empty;
        }
        int len = 0;
        while (Marshal.ReadByte(ptr, len) != 0)
        {
            len++;
        }
        byte[] bytes = new byte[len];
        Marshal.Copy(ptr, bytes, 0, len);
        return Encoding.UTF8.GetString(bytes);
    }

    private sealed record LoadOptionsPayload(
        [property: JsonPropertyName("options")] IDictionary<string, object?>? Options,
        [property: JsonPropertyName("default_system")] string? DefaultSystem,
        [property: JsonPropertyName("template")] string? Template);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void FreeStringFn(IntPtr ptr);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr LastErrorFn();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr VersionFn();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr StringResultFn();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr StringArgResultFn(IntPtr arg);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr String2ArgResultFn(IntPtr arg1, IntPtr arg2);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr LoadModelFn(IntPtr path, IntPtr optionsJson);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GenerateFn(IntPtr engine, IntPtr requestJson);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate IntPtr GenerateStreamFn(
        IntPtr engine,
        IntPtr requestJson,
        StreamCallback callback,
        IntPtr userData);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void StreamCallback(IntPtr userData, IntPtr tokenPtr, UIntPtr tokenLen);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void CancelFn(IntPtr engine);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void FreeEngineFn(IntPtr engine);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int CtxStrategyFloorFn(IntPtr engine);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void SetCtxStrategyFloorFn(IntPtr engine, int floor);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void SetLogSinkFn(IntPtr callback);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void LogCallback(int level, IntPtr text);
}

public sealed class LlmRuntimeEngine : IDisposable
{
    private readonly LlmRuntimeLibrary _lib;
    private IntPtr _handle;

    internal LlmRuntimeEngine(LlmRuntimeLibrary lib, IntPtr handle)
    {
        _lib = lib;
        _handle = handle;
    }

    public bool IsClosed => _handle == IntPtr.Zero;

    public GenerateResponse Generate(GenerateRequest request)
    {
        ThrowIfClosed();
        return _lib.Generate(_handle, request);
    }

    public GenerateResponse Stream(GenerateRequest request, Action<string> onToken)
    {
        ThrowIfClosed();
        return _lib.GenerateStream(_handle, request, onToken);
    }

    public void Cancel()
    {
        if (!IsClosed)
        {
            _lib.Cancel(_handle);
        }
    }

    public int CtxStrategyFloor()
    {
        return IsClosed ? -1 : _lib.CtxStrategyFloor(_handle);
    }

    public void SetCtxStrategyFloor(int floor)
    {
        if (!IsClosed)
        {
            _lib.SetCtxStrategyFloor(_handle, floor);
        }
    }

    public void Dispose()
    {
        if (_handle != IntPtr.Zero)
        {
            _lib.FreeEngine(_handle);
            _handle = IntPtr.Zero;
        }
        GC.SuppressFinalize(this);
    }

    ~LlmRuntimeEngine()
    {
        Dispose();
    }

    private void ThrowIfClosed()
    {
        if (IsClosed)
        {
            throw new ObjectDisposedException(nameof(LlmRuntimeEngine));
        }
    }
}

public sealed class ChatMessage
{
    [JsonPropertyName("role")]
    public string Role { get; set; } = "";

    [JsonPropertyName("content")]
    public string Content { get; set; } = "";
}

public sealed class GenerateRequest
{
    [JsonPropertyName("messages")]
    public IList<ChatMessage> Messages { get; set; } = new List<ChatMessage>();

    [JsonPropertyName("default_system")]
    public string? DefaultSystem { get; set; }

    [JsonPropertyName("template")]
    public string? Template { get; set; }

    [JsonPropertyName("options")]
    public IDictionary<string, object?>? Options { get; set; }
}

public sealed class GenerateResponse
{
    [JsonPropertyName("content")]
    public string Content { get; set; } = "";

    [JsonPropertyName("stop_reason")]
    public string StopReason { get; set; } = "";

    [JsonPropertyName("prompt_tokens")]
    public uint PromptTokens { get; set; }

    [JsonPropertyName("eval_tokens")]
    public uint EvalTokens { get; set; }

    [JsonPropertyName("duration_ms")]
    public ulong DurationMs { get; set; }
}
