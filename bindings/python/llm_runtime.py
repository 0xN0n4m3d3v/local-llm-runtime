"""ctypes binding for the local-llm-runtime C ABI.

The wrapper intentionally stays thin: local-llm-runtime accepts UTF-8 JSON strings
and returns UTF-8 JSON strings. Python owns only the wrapper objects; native
strings and engine handles are released through local-llm-runtime's exported free
functions.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any, Callable

JsonObject = dict[str, Any]
StreamHandler = Callable[[str], None]
LogHandler = Callable[[int, str], None]

_STREAM_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int32, ctypes.c_void_p)


class LlmRuntimeError(RuntimeError):
    """Raised when a local-llm-runtime FFI call returns NULL or fails."""


def _library_names(backend: str | None = None) -> list[str]:
    system = platform.system().lower()
    if system == "windows":
        suffix = ".dll"
        variants = ["cuda", "sycl", "vulkan", "cpu"]
    elif system == "darwin":
        suffix = ".dylib"
        variants = ["metal", "cpu"]
    else:
        suffix = ".so"
        variants = ["cuda", "sycl", "vulkan", "cpu"]

    if backend and backend != "auto":
        variants = [backend]

    names = [f"local-llm-runtime-{variant}{suffix}" for variant in variants]
    names.append(f"local_llm_runtime{suffix}" if system == "windows" else f"liblocal_llm_runtime{suffix}")
    return names


def find_library(backend: str | None = None, search_dirs: list[str | os.PathLike[str]] | None = None) -> Path:
    """Find a local-llm-runtime dynamic library.

    LLM_RUNTIME_DLL wins. Otherwise common deployment locations are probed.
    """

    env = os.environ.get("LLM_RUNTIME_DLL")
    if env:
        path = Path(env)
        if path.exists():
            return path
        raise LlmRuntimeError(f"LLM_RUNTIME_DLL points to a missing file: {path}")

    dirs = [Path.cwd(), Path(__file__).resolve().parent]
    if search_dirs:
        dirs.extend(Path(p) for p in search_dirs)
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent)

    for directory in dirs:
        for name in _library_names(backend or os.environ.get("LLM_RUNTIME_BACKEND")):
            candidate = directory / name
            if candidate.exists():
                return candidate

    searched = ", ".join(str(d) for d in dirs)
    raise LlmRuntimeError(f"local-llm-runtime library not found; searched: {searched}")


class Library:
    """Loaded local-llm-runtime dynamic library."""

    def __init__(self, path: str | os.PathLike[str] | None = None, *, backend: str | None = None) -> None:
        self.path = Path(path) if path is not None else find_library(backend=backend)
        self._lib = ctypes.CDLL(str(self.path))
        self._log_callback_ref: Any = None
        self._bind()

    def _bind(self) -> None:
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int32 = ctypes.c_int32

        self._lib.llm_runtime_last_error.argtypes = []
        self._lib.llm_runtime_last_error.restype = c_void_p

        self._lib.llm_runtime_free_string.argtypes = [c_void_p]
        self._lib.llm_runtime_free_string.restype = None

        self._lib.llm_runtime_version.argtypes = []
        self._lib.llm_runtime_version.restype = c_void_p

        self._lib.llm_runtime_hardware_specs_json.argtypes = []
        self._lib.llm_runtime_hardware_specs_json.restype = c_void_p

        self._lib.llm_runtime_hardware_profile_json.argtypes = [c_char_p, c_char_p]
        self._lib.llm_runtime_hardware_profile_json.restype = c_void_p

        self._lib.llm_runtime_gguf_metadata.argtypes = [c_char_p]
        self._lib.llm_runtime_gguf_metadata.restype = c_void_p

        self._lib.llm_runtime_load_model.argtypes = [c_char_p, c_char_p]
        self._lib.llm_runtime_load_model.restype = c_void_p

        self._lib.llm_runtime_generate.argtypes = [c_void_p, c_char_p]
        self._lib.llm_runtime_generate.restype = c_void_p

        self._lib.llm_runtime_generate_stream.argtypes = [c_void_p, c_char_p, c_void_p, c_void_p]
        self._lib.llm_runtime_generate_stream.restype = c_void_p

        self._lib.llm_runtime_cancel.argtypes = [c_void_p]
        self._lib.llm_runtime_cancel.restype = None

        self._lib.llm_runtime_free_engine.argtypes = [c_void_p]
        self._lib.llm_runtime_free_engine.restype = None

        self._lib.llm_runtime_devices_json.argtypes = []
        self._lib.llm_runtime_devices_json.restype = c_void_p

        self._lib.llm_runtime_ctx_strategy_floor.argtypes = [c_void_p]
        self._lib.llm_runtime_ctx_strategy_floor.restype = c_int32

        self._lib.llm_runtime_set_ctx_strategy_floor.argtypes = [c_void_p, c_int32]
        self._lib.llm_runtime_set_ctx_strategy_floor.restype = None

        self._lib.llm_runtime_set_log_sink.argtypes = [c_void_p]
        self._lib.llm_runtime_set_log_sink.restype = None

    @staticmethod
    def _utf8(value: str | os.PathLike[str]) -> bytes:
        return str(value).encode("utf-8")

    @staticmethod
    def _read_string(ptr: int | None) -> str:
        if not ptr:
            return ""
        return ctypes.string_at(ptr).decode("utf-8", errors="replace")

    def _take_string(self, ptr: int | None, op: str) -> str:
        if not ptr:
            raise LlmRuntimeError(self.last_error() or f"llm_runtime.{op} returned NULL")
        try:
            return self._read_string(ptr)
        finally:
            self._lib.llm_runtime_free_string(ptr)

    def last_error(self) -> str:
        return self._read_string(self._lib.llm_runtime_last_error())

    def version(self) -> str:
        return self._read_string(self._lib.llm_runtime_version())

    def hardware_specs(self) -> JsonObject:
        raw = self._take_string(self._lib.llm_runtime_hardware_specs_json(), "hardware_specs")
        return json.loads(raw)

    def hardware_profile(
        self,
        path: str | os.PathLike[str],
        *,
        options: JsonObject | None = None,
        default_system: str | None = None,
        template: str | None = None,
    ) -> JsonObject:
        payload: JsonObject = {}
        if options is not None:
            payload["options"] = options
        if default_system is not None:
            payload["default_system"] = default_system
        if template is not None:
            payload["template"] = template
        raw = self._take_string(
            self._lib.llm_runtime_hardware_profile_json(
                self._utf8(path),
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            ),
            "hardware_profile",
        )
        return json.loads(raw)

    def devices(self) -> list[JsonObject]:
        raw = self._take_string(self._lib.llm_runtime_devices_json(), "devices")
        return json.loads(raw)

    def gguf_metadata(self, path: str | os.PathLike[str]) -> JsonObject:
        raw = self._take_string(self._lib.llm_runtime_gguf_metadata(self._utf8(path)), "gguf_metadata")
        return json.loads(raw)

    def load_model(
        self,
        path: str | os.PathLike[str],
        *,
        options: JsonObject | None = None,
        default_system: str | None = None,
        template: str | None = None,
    ) -> "Engine":
        payload: JsonObject = {}
        if options is not None:
            payload["options"] = options
        if default_system is not None:
            payload["default_system"] = default_system
        if template is not None:
            payload["template"] = template

        ptr = self._lib.llm_runtime_load_model(
            self._utf8(path),
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        if not ptr:
            raise LlmRuntimeError(self.last_error() or "llm_runtime.load_model returned NULL")
        return Engine(self, ptr)

    def set_log_sink(self, handler: LogHandler | None) -> None:
        if handler is None:
            self._log_callback_ref = None
            self._lib.llm_runtime_set_log_sink(None)
            return

        def _callback(level: int, text_ptr: int | None) -> None:
            handler(level, self._read_string(text_ptr))

        callback = _LOG_CALLBACK(_callback)
        self._log_callback_ref = callback
        self._lib.llm_runtime_set_log_sink(ctypes.cast(callback, ctypes.c_void_p))


class Engine:
    """A loaded local-llm-runtime engine handle."""

    def __init__(self, lib: Library, ptr: int) -> None:
        self._lib = lib
        self._ptr = ptr

    @property
    def closed(self) -> bool:
        return not bool(self._ptr)

    def close(self) -> None:
        if self._ptr:
            self._lib._lib.llm_runtime_free_engine(self._ptr)
            self._ptr = 0

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def _request_json(
        self,
        *,
        messages: list[JsonObject] | None = None,
        options: JsonObject | None = None,
        default_system: str | None = None,
        template: str | None = None,
        request: JsonObject | None = None,
    ) -> bytes:
        if self.closed:
            raise LlmRuntimeError("engine is closed")
        payload: JsonObject = dict(request or {})
        if messages is not None:
            payload["messages"] = messages
        if options is not None:
            payload["options"] = options
        if default_system is not None:
            payload["default_system"] = default_system
        if template is not None:
            payload["template"] = template
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")

    def generate_json(self, request_json: str) -> str:
        if self.closed:
            raise LlmRuntimeError("engine is closed")
        ptr = self._lib._lib.llm_runtime_generate(self._ptr, request_json.encode("utf-8"))
        return self._lib._take_string(ptr, "generate")

    def generate(
        self,
        *,
        messages: list[JsonObject] | None = None,
        options: JsonObject | None = None,
        default_system: str | None = None,
        template: str | None = None,
        request: JsonObject | None = None,
    ) -> JsonObject:
        raw = self._request_json(
            messages=messages,
            options=options,
            default_system=default_system,
            template=template,
            request=request,
        )
        ptr = self._lib._lib.llm_runtime_generate(self._ptr, raw)
        return json.loads(self._lib._take_string(ptr, "generate"))

    def stream(
        self,
        on_token: StreamHandler,
        *,
        messages: list[JsonObject] | None = None,
        options: JsonObject | None = None,
        default_system: str | None = None,
        template: str | None = None,
        request: JsonObject | None = None,
    ) -> JsonObject:
        callback_error: BaseException | None = None

        def _callback(_user_data: int | None, token_ptr: int | None, token_len: int) -> None:
            nonlocal callback_error
            try:
                if token_ptr and token_len:
                    on_token(ctypes.string_at(token_ptr, token_len).decode("utf-8", errors="replace"))
            except BaseException as exc:  # callbacks cannot propagate through C safely
                callback_error = exc

        callback = _STREAM_CALLBACK(_callback)
        raw = self._request_json(
            messages=messages,
            options=options,
            default_system=default_system,
            template=template,
            request=request,
        )
        ptr = self._lib._lib.llm_runtime_generate_stream(
            self._ptr,
            raw,
            ctypes.cast(callback, ctypes.c_void_p),
            None,
        )
        response = json.loads(self._lib._take_string(ptr, "generate_stream"))
        if callback_error is not None:
            raise LlmRuntimeError("stream callback failed") from callback_error
        return response

    def cancel(self) -> None:
        if self._ptr:
            self._lib._lib.llm_runtime_cancel(self._ptr)

    def ctx_strategy_floor(self) -> int:
        if self.closed:
            return -1
        return int(self._lib._lib.llm_runtime_ctx_strategy_floor(self._ptr))

    def set_ctx_strategy_floor(self, floor: int) -> None:
        if not self.closed:
            self._lib._lib.llm_runtime_set_ctx_strategy_floor(self._ptr, int(floor))
