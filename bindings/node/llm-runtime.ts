// TypeScript binding for local-llm-runtime through ffi-napi/ref-napi.
//
// Install in the host project:
//   npm install ffi-napi ref-napi

declare const require: any;

const ffi = require("ffi-napi");
const ref = require("ref-napi");

type Pointer = any;
type JsonObject = Record<string, unknown>;

const voidPtr = ref.refType(ref.types.void);
const NULL = ref.NULL as Pointer;

export interface LoadOptions {
  options?: JsonObject;
  default_system?: string;
  template?: string;
}

export interface ChatMessage {
  role: string;
  content: string;
}

export interface GenerateRequest {
  messages?: ChatMessage[];
  default_system?: string;
  template?: string;
  options?: JsonObject;
}

export interface GenerateResponse {
  content: string;
  stop_reason: string;
  prompt_tokens: number;
  eval_tokens: number;
  duration_ms: number;
}

export class LlmRuntimeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LlmRuntimeError";
  }
}

type Native = {
  llm_runtime_last_error(): Pointer;
  llm_runtime_free_string(ptr: Pointer): void;
  llm_runtime_version(): Pointer;
  llm_runtime_hardware_specs_json(): Pointer;
  llm_runtime_hardware_profile_json(path: string, optionsJson: string): Pointer;
  llm_runtime_gguf_metadata(path: string): Pointer;
  llm_runtime_load_model(path: string, optionsJson: string): Pointer;
  llm_runtime_generate(engine: Pointer, requestJson: string): Pointer;
  llm_runtime_generate_stream(engine: Pointer, requestJson: string, callback: Pointer, userData: Pointer): Pointer;
  llm_runtime_cancel(engine: Pointer): void;
  llm_runtime_free_engine(engine: Pointer): void;
  llm_runtime_devices_json(): Pointer;
  llm_runtime_ctx_strategy_floor(engine: Pointer): number;
  llm_runtime_set_ctx_strategy_floor(engine: Pointer, floor: number): void;
  llm_runtime_set_log_sink(callback: Pointer): void;
};

function isNull(ptr: Pointer | null | undefined): boolean {
  return ptr == null || ref.isNull(ptr);
}

function readCString(ptr: Pointer): string {
  if (isNull(ptr)) {
    return "";
  }
  return ref.readCString(ptr, 0);
}

function readBytes(ptr: Pointer, length: number): any {
  return ref.reinterpret(ptr, length, 0);
}

export class LlmRuntimeLibrary {
  private readonly native: Native;
  private logCallback?: Pointer;

  constructor(public readonly libraryPath: string) {
    this.native = ffi.Library(libraryPath, {
      llm_runtime_last_error: [voidPtr, []],
      llm_runtime_free_string: ["void", [voidPtr]],
      llm_runtime_version: [voidPtr, []],
      llm_runtime_hardware_specs_json: [voidPtr, []],
      llm_runtime_hardware_profile_json: [voidPtr, ["string", "string"]],
      llm_runtime_gguf_metadata: [voidPtr, ["string"]],
      llm_runtime_load_model: [voidPtr, ["string", "string"]],
      llm_runtime_generate: [voidPtr, [voidPtr, "string"]],
      llm_runtime_generate_stream: [voidPtr, [voidPtr, "string", voidPtr, voidPtr]],
      llm_runtime_cancel: ["void", [voidPtr]],
      llm_runtime_free_engine: ["void", [voidPtr]],
      llm_runtime_devices_json: [voidPtr, []],
      llm_runtime_ctx_strategy_floor: ["int32", [voidPtr]],
      llm_runtime_set_ctx_strategy_floor: ["void", [voidPtr, "int32"]],
      llm_runtime_set_log_sink: ["void", [voidPtr]],
    }) as Native;
  }

  version(): string {
    return readCString(this.native.llm_runtime_version());
  }

  lastError(): string {
    return readCString(this.native.llm_runtime_last_error());
  }

  hardwareSpecs(): JsonObject {
    return JSON.parse(this.takeString(this.native.llm_runtime_hardware_specs_json(), "hardware_specs"));
  }

  hardwareProfile(path: string, options: LoadOptions = {}): JsonObject {
    return JSON.parse(
      this.takeString(
        this.native.llm_runtime_hardware_profile_json(path, JSON.stringify(options)),
        "hardware_profile",
      ),
    );
  }

  ggufMetadata(path: string): JsonObject {
    return JSON.parse(this.takeString(this.native.llm_runtime_gguf_metadata(path), "gguf_metadata"));
  }

  devices(): JsonObject[] {
    return JSON.parse(this.takeString(this.native.llm_runtime_devices_json(), "devices")) as JsonObject[];
  }

  loadModel(path: string, options: LoadOptions = {}): LlmRuntimeEngine {
    const ptr = this.native.llm_runtime_load_model(path, JSON.stringify(options));
    if (isNull(ptr)) {
      throw new LlmRuntimeError(this.lastError() || "llm_runtime.load_model returned NULL");
    }
    return new LlmRuntimeEngine(this, ptr);
  }

  setLogSink(handler: ((level: number, text: string) => void) | null): void {
    if (handler == null) {
      this.logCallback = undefined;
      this.native.llm_runtime_set_log_sink(NULL);
      return;
    }
    this.logCallback = ffi.Callback("void", ["int32", voidPtr], (level: number, textPtr: Pointer) => {
      handler(level, readCString(textPtr));
    }) as Pointer;
    this.native.llm_runtime_set_log_sink(this.logCallback);
  }

  takeString(ptr: Pointer, op: string): string {
    if (isNull(ptr)) {
      throw new LlmRuntimeError(this.lastError() || `llm_runtime.${op} returned NULL`);
    }
    try {
      return readCString(ptr);
    } finally {
      this.native.llm_runtime_free_string(ptr);
    }
  }

  generate(engine: Pointer, request: GenerateRequest): GenerateResponse {
    const ptr = this.native.llm_runtime_generate(engine, JSON.stringify(request));
    return JSON.parse(this.takeString(ptr, "generate")) as GenerateResponse;
  }

  stream(engine: Pointer, request: GenerateRequest, onToken: (token: string) => void): GenerateResponse {
    let callbackError: unknown;
    const callback = ffi.Callback(
      "void",
      [voidPtr, voidPtr, "size_t"],
      (_userData: Pointer, tokenPtr: Pointer, tokenLen: number | bigint) => {
        try {
          const length = Number(tokenLen);
          if (!isNull(tokenPtr) && length > 0) {
            onToken(readBytes(tokenPtr, length).toString("utf8"));
          }
        } catch (error) {
          callbackError = error;
        }
      },
    ) as Pointer;

    const ptr = this.native.llm_runtime_generate_stream(engine, JSON.stringify(request), callback, NULL);
    const response = JSON.parse(this.takeString(ptr, "generate_stream")) as GenerateResponse;
    if (callbackError != null) {
      throw new LlmRuntimeError(`stream callback failed: ${String(callbackError)}`);
    }
    return response;
  }

  cancel(engine: Pointer): void {
    this.native.llm_runtime_cancel(engine);
  }

  freeEngine(engine: Pointer): void {
    this.native.llm_runtime_free_engine(engine);
  }

  ctxStrategyFloor(engine: Pointer): number {
    return this.native.llm_runtime_ctx_strategy_floor(engine);
  }

  setCtxStrategyFloor(engine: Pointer, floor: number): void {
    this.native.llm_runtime_set_ctx_strategy_floor(engine, floor);
  }
}

export class LlmRuntimeEngine {
  private closed = false;

  constructor(private readonly lib: LlmRuntimeLibrary, private handle: Pointer) {}

  generate(request: GenerateRequest): GenerateResponse {
    this.assertOpen();
    return this.lib.generate(this.handle, request);
  }

  stream(request: GenerateRequest, onToken: (token: string) => void): GenerateResponse {
    this.assertOpen();
    return this.lib.stream(this.handle, request, onToken);
  }

  cancel(): void {
    if (!this.closed) {
      this.lib.cancel(this.handle);
    }
  }

  ctxStrategyFloor(): number {
    return this.closed ? -1 : this.lib.ctxStrategyFloor(this.handle);
  }

  setCtxStrategyFloor(floor: number): void {
    if (!this.closed) {
      this.lib.setCtxStrategyFloor(this.handle, floor);
    }
  }

  close(): void {
    if (!this.closed) {
      this.lib.freeEngine(this.handle);
      this.closed = true;
    }
  }

  private assertOpen(): void {
    if (this.closed) {
      throw new LlmRuntimeError("engine is closed");
    }
  }
}
