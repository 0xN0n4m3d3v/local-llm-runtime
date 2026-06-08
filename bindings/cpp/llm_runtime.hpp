#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(_WIN32) && !defined(LLM_RUNTIME_STATIC)
#  if defined(LLM_RUNTIME_BUILD)
#    define LLM_RUNTIME_API __declspec(dllexport)
#  else
#    define LLM_RUNTIME_API __declspec(dllimport)
#  endif
#else
#  define LLM_RUNTIME_API
#endif

extern "C" {

typedef struct llm_runtime_engine llm_runtime_engine;

typedef void (*llm_runtime_stream_callback)(
    void * user_data,
    const std::uint8_t * token_ptr,
    std::size_t token_len);

typedef void (*llm_runtime_log_callback)(std::int32_t level, const char * text);

LLM_RUNTIME_API const char * llm_runtime_last_error(void);
LLM_RUNTIME_API void llm_runtime_free_string(char * ptr);
LLM_RUNTIME_API const char * llm_runtime_version(void);
LLM_RUNTIME_API char * llm_runtime_hardware_specs_json(void);
LLM_RUNTIME_API char * llm_runtime_hardware_profile_json(const char * path, const char * options_json);
LLM_RUNTIME_API char * llm_runtime_gguf_metadata(const char * path);
LLM_RUNTIME_API llm_runtime_engine * llm_runtime_load_model(const char * path, const char * options_json);
LLM_RUNTIME_API char * llm_runtime_generate(llm_runtime_engine * engine, const char * request_json);
LLM_RUNTIME_API char * llm_runtime_generate_stream(
    llm_runtime_engine * engine,
    const char * request_json,
    llm_runtime_stream_callback callback,
    void * user_data);
LLM_RUNTIME_API void llm_runtime_cancel(llm_runtime_engine * engine);
LLM_RUNTIME_API void llm_runtime_set_log_sink(llm_runtime_log_callback callback);
LLM_RUNTIME_API char * llm_runtime_devices_json(void);
LLM_RUNTIME_API std::int32_t llm_runtime_ctx_strategy_floor(llm_runtime_engine * engine);
LLM_RUNTIME_API void llm_runtime_set_ctx_strategy_floor(llm_runtime_engine * engine, std::int32_t floor);
LLM_RUNTIME_API void llm_runtime_free_engine(llm_runtime_engine * engine);

}

namespace llm_runtime {

class error : public std::runtime_error {
public:
    explicit error(const std::string & message) : std::runtime_error(message) {}
};

inline std::string borrow_cstr(const char * ptr) {
    return ptr == nullptr ? std::string() : std::string(ptr);
}

inline std::string last_error() {
    return borrow_cstr(llm_runtime_last_error());
}

inline std::string version() {
    return borrow_cstr(llm_runtime_version());
}

inline std::string take_string(char * ptr, const char * op) {
    if (ptr == nullptr) {
        std::string msg = last_error();
        if (msg.empty()) {
            msg = std::string("llm_runtime.") + op + " returned null";
        }
        throw error(msg);
    }
    std::string out(ptr);
    llm_runtime_free_string(ptr);
    return out;
}

inline std::string hardware_specs_json() {
    return take_string(llm_runtime_hardware_specs_json(), "hardware_specs");
}

inline std::string hardware_profile_json(const std::string & path, const std::string & options_json = "{}") {
    return take_string(
        llm_runtime_hardware_profile_json(path.c_str(), options_json.c_str()),
        "hardware_profile");
}

inline std::string devices_json() {
    return take_string(llm_runtime_devices_json(), "devices");
}

inline std::string gguf_metadata_json(const std::string & path) {
    return take_string(llm_runtime_gguf_metadata(path.c_str()), "gguf_metadata");
}

inline void set_log_sink(llm_runtime_log_callback callback) {
    llm_runtime_set_log_sink(callback);
}

class engine {
public:
    engine() = default;

    explicit engine(llm_runtime_engine * handle) : handle_(handle) {
        if (handle_ == nullptr) {
            std::string msg = last_error();
            throw error(msg.empty() ? "llm_runtime_load_model returned null" : msg);
        }
    }

    engine(const engine &) = delete;
    engine & operator=(const engine &) = delete;

    engine(engine && other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}

    engine & operator=(engine && other) noexcept {
        if (this != &other) {
            reset();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ~engine() {
        reset();
    }

    bool valid() const noexcept {
        return handle_ != nullptr;
    }

    llm_runtime_engine * get() const noexcept {
        return handle_;
    }

    std::string generate_json(const std::string & request_json) {
        ensure_valid();
        return take_string(llm_runtime_generate(handle_, request_json.c_str()), "generate");
    }

    std::string generate_stream_json(
        const std::string & request_json,
        llm_runtime_stream_callback callback,
        void * user_data = nullptr) {
        ensure_valid();
        return take_string(
            llm_runtime_generate_stream(handle_, request_json.c_str(), callback, user_data),
            "generate_stream");
    }

    void cancel() noexcept {
        if (handle_ != nullptr) {
            llm_runtime_cancel(handle_);
        }
    }

    std::int32_t ctx_strategy_floor() const noexcept {
        return handle_ == nullptr ? -1 : llm_runtime_ctx_strategy_floor(handle_);
    }

    void set_ctx_strategy_floor(std::int32_t floor) noexcept {
        if (handle_ != nullptr) {
            llm_runtime_set_ctx_strategy_floor(handle_, floor);
        }
    }

    void reset() noexcept {
        if (handle_ != nullptr) {
            llm_runtime_free_engine(handle_);
            handle_ = nullptr;
        }
    }

private:
    void ensure_valid() const {
        if (handle_ == nullptr) {
            throw error("local-llm-runtime engine is closed");
        }
    }

    llm_runtime_engine * handle_ = nullptr;
};

inline engine load_model(const std::string & path, const std::string & options_json = "{}") {
    return engine(llm_runtime_load_model(path.c_str(), options_json.c_str()));
}

} // namespace llm_runtime

#undef LLM_RUNTIME_API
