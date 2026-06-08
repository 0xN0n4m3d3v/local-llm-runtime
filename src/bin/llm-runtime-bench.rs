use chrono::Local;
use local_llm_runtime::{
    llm_runtime_devices_json, llm_runtime_free_engine, llm_runtime_free_string,
    llm_runtime_generate, llm_runtime_gguf_metadata, llm_runtime_hardware_profile_json,
    llm_runtime_hardware_specs_json, llm_runtime_last_error, llm_runtime_load_model,
    llm_runtime_set_log_sink, llm_runtime_version,
};
use serde_json::{json, Value};
use std::env;
use std::ffi::{c_char, CStr, CString};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const SUITE_ID: &str = "experimental-v1";
const SUITE_TOKENS: i32 = 128;
const SUITE_CTX: i32 = 1024;
const SUITE_BATCH: i32 = 128;
const SUITE_THREADS: i32 = 0;
const SUITE_REPEAT: usize = 3;
const SUITE_WARMUP: usize = 1;
const SUITE_PROMPT: &str =
    "Write a compact benchmark paragraph about local inference. Keep going until the limit.";

#[derive(Debug, Clone)]
struct Args {
    model: PathBuf,
    out_dir: PathBuf,
    verbose: bool,
    dry_run: bool,
    one_shot: bool,
    only_candidate: Option<String>,
    candidate: Option<String>,
    child_log: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct Candidate {
    name: String,
    load_options: Value,
    note: String,
}

#[derive(Debug)]
struct RunRecord {
    repeat_index: usize,
    ok: bool,
    duration_ms: Option<u64>,
    wall_ms: Option<u128>,
    prompt_tokens: Option<u64>,
    eval_tokens: Option<u64>,
    eval_tps_engine: Option<f64>,
    eval_tps_wall: Option<f64>,
    stop_reason: Option<String>,
    error: Option<String>,
}

#[derive(Debug)]
struct CandidateResult {
    name: String,
    note: String,
    load_options: Value,
    load_ms: Option<u128>,
    warmups: usize,
    runs: Vec<RunRecord>,
    summary: Value,
    error: Option<String>,
}

#[derive(Debug, Clone)]
struct FinalRow {
    name: String,
    load_ms: String,
    ok_run: String,
    avg_tps: String,
    best_tps: String,
    worst_tps: String,
    error: String,
}

unsafe extern "C" fn silent_log_sink(_level: i32, _text: *const c_char) {}

fn main() {
    if let Err(err) = run() {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args(env::args().skip(1).collect())?;
    if args.model.as_os_str().is_empty() {
        return Err("model path is empty".to_string());
    }
    if !args.model.exists() {
        return Err(format!("model not found: {}", args.model.display()));
    }
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("create out dir {}: {e}", args.out_dir.display()))?;

    if !args.verbose {
        unsafe { llm_runtime_set_log_sink(Some(silent_log_sink)) };
    }

    let model_size = fs::metadata(&args.model).ok().map(|m| m.len());
    let metadata = ffi_json1(llm_runtime_gguf_metadata, &args.model).unwrap_or_else(error_json);
    let mut candidates = build_candidates(&metadata);
    if let Some(name) = args.only_candidate.as_deref() {
        candidates.retain(|candidate| candidate.name == name);
        if candidates.is_empty() {
            return Err(format!("unknown candidate: {name}"));
        }
    }
    if let Some(name) = args.candidate.as_deref() {
        return run_child_candidate(&args, &candidates, name);
    }

    let started_at = Local::now();
    let stamp = started_at.format("%Y%m%d-%H%M%S").to_string();
    let log_path = args.out_dir.join(format!("llm-runtime-bench-{stamp}.log"));
    let mut log = fs::File::create(&log_path)
        .map_err(|e| format!("create log {}: {e}", log_path.display()))?;

    let runtime_version = borrowed_cstr(llm_runtime_version());
    let hardware = ffi_json0(llm_runtime_hardware_specs_json).unwrap_or_else(error_json);
    let devices = ffi_json0(llm_runtime_devices_json).unwrap_or_else(error_json);
    let auto_profile = ffi_json2(
        llm_runtime_hardware_profile_json,
        &args.model,
        &load_payload(base_options()),
    )
    .unwrap_or_else(error_json);

    write_header(
        &mut log,
        &args,
        &runtime_version,
        &started_at.to_rfc3339(),
        model_size,
    )?;
    write_machine_section(&mut log, &hardware)?;
    write_devices_section(&mut log, &devices)?;
    write_model_section(&mut log, &metadata, model_size)?;
    write_auto_profile_section(&mut log, &auto_profile)?;

    write_candidate_plan(&mut log, &candidates)?;
    if args.dry_run {
        write_line(&mut log, "")?;
        write_line(
            &mut log,
            "DRY RUN: model was not loaded; no generation was executed.",
        )?;
        println!("dry run log written: {}", log_path.display());
        return Ok(());
    }

    let mut rows = Vec::new();
    for candidate in candidates {
        println!("== {} ==", candidate.name);
        let row = run_candidate_isolated(&args, &candidate, &mut log)?;
        print_final_row_summary(&row);
        rows.push(row);
    }

    write_final_summary(&mut log, &rows)?;
    println!("log written: {}", log_path.display());
    Ok(())
}

fn run_child_candidate(args: &Args, candidates: &[Candidate], name: &str) -> Result<(), String> {
    let candidate = candidates
        .iter()
        .find(|candidate| candidate.name == name)
        .ok_or_else(|| format!("unknown candidate: {name}"))?;
    let child_log = args
        .child_log
        .as_ref()
        .ok_or_else(|| "--child-log is required with --candidate".to_string())?;
    let mut log = fs::File::create(child_log)
        .map_err(|e| format!("create child log {}: {e}", child_log.display()))?;

    write_candidate_start(&mut log, candidate)?;
    let result = run_candidate(args, candidate, &mut log)?;
    print_candidate_summary(&result);
    write_candidate_result(&mut log, &result)?;
    let row = FinalRow::from_result(&result);
    write_child_final_row(&mut log, &row)?;
    Ok(())
}

fn run_candidate_isolated(
    args: &Args,
    candidate: &Candidate,
    log: &mut fs::File,
) -> Result<FinalRow, String> {
    let exe = env::current_exe().map_err(|e| format!("resolve current exe: {e}"))?;
    let child_log = args.out_dir.join(format!(
        ".llm-runtime-bench-{}-{}.tmp.log",
        std::process::id(),
        sanitize_file_part(&candidate.name)
    ));
    let _ = fs::remove_file(&child_log);

    let mut command = Command::new(exe);
    command
        .arg("--model")
        .arg(&args.model)
        .arg("--out-dir")
        .arg(&args.out_dir)
        .arg("--candidate")
        .arg(&candidate.name)
        .arg("--child-log")
        .arg(&child_log);
    if args.verbose {
        command.arg("--verbose");
    }
    if args.one_shot {
        command.arg("--one-shot");
    }

    let output = command
        .output()
        .map_err(|e| format!("run candidate subprocess {}: {e}", candidate.name))?;

    let child_text = fs::read_to_string(&child_log).unwrap_or_default();
    if !child_text.is_empty() {
        for line in child_text.lines() {
            if !line.starts_with("child_final_row\t") {
                write_line(log, line)?;
            }
        }
    } else {
        write_candidate_start(log, candidate)?;
    }
    let _ = fs::remove_file(&child_log);

    if let Some(row) = parse_child_final_row(&child_text) {
        if !output.status.success() {
            let exit = output
                .status
                .code()
                .map(|v| v.to_string())
                .unwrap_or_else(|| "terminated".to_string());
            write_line(
                log,
                &format!(
                    "post_result_process_exit: candidate={} exit={exit}",
                    candidate.name
                ),
            )?;
        }
        return Ok(row);
    }
    if output.status.success() {
        return Err(format!(
            "candidate {} completed without final row",
            candidate.name
        ));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let exit = output
        .status
        .code()
        .map(|v| v.to_string())
        .unwrap_or_else(|| "terminated".to_string());
    let mut error = format!("candidate subprocess failed: exit={exit}");
    let stderr_trimmed = stderr.trim();
    if !stderr_trimmed.is_empty() {
        error.push_str(&format!(" stderr={stderr_trimmed}"));
    }
    let stdout_trimmed = stdout.trim();
    if !stdout_trimmed.is_empty() {
        write_line(log, &format!("child_stdout: {stdout_trimmed}"))?;
    }
    if !args.one_shot && (candidate.name == "auto" || candidate.name.starts_with("gpu_")) {
        if let Some(row) = run_candidate_one_shot_series(args, candidate, log, &error)? {
            return Ok(row);
        }
    }
    write_line(log, "status: PROCESS_FAILED")?;
    write_line(log, &format!("error: {error}"))?;
    Ok(FinalRow::failed(&candidate.name, "-", &error))
}

fn run_candidate_one_shot_series(
    args: &Args,
    candidate: &Candidate,
    log: &mut fs::File,
    original_error: &str,
) -> Result<Option<FinalRow>, String> {
    let exe = env::current_exe().map_err(|e| format!("resolve current exe: {e}"))?;
    write_line(
        log,
        &format!("isolated_repeat_fallback: original_error={original_error}"),
    )?;

    let mut load = Vec::new();
    let mut tps = Vec::new();
    let mut failures = Vec::new();
    for idx in 0..SUITE_REPEAT {
        let child_log = args.out_dir.join(format!(
            ".llm-runtime-bench-{}-{}-one-shot-{idx}.tmp.log",
            std::process::id(),
            sanitize_file_part(&candidate.name)
        ));
        let _ = fs::remove_file(&child_log);

        let mut command = Command::new(&exe);
        command
            .arg("--model")
            .arg(&args.model)
            .arg("--out-dir")
            .arg(&args.out_dir)
            .arg("--candidate")
            .arg(&candidate.name)
            .arg("--child-log")
            .arg(&child_log)
            .arg("--one-shot");
        if args.verbose {
            command.arg("--verbose");
        }

        let output = command
            .output()
            .map_err(|e| format!("run isolated repeat {} #{idx}: {e}", candidate.name))?;
        let child_text = fs::read_to_string(&child_log).unwrap_or_default();
        let _ = fs::remove_file(&child_log);

        let exit = output
            .status
            .code()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "terminated".to_string());
        if let Some(row) = parse_child_final_row(&child_text) {
            let row_tps = parse_number(&row.avg_tps);
            let row_load = row.load_ms.parse::<u128>().ok();
            if row.ok_run == "1/1" {
                if let Some(v) = row_tps {
                    tps.push(v);
                }
                if let Some(v) = row_load {
                    load.push(v);
                }
            } else {
                failures.push(format!("#{idx}: ok/run={}", row.ok_run));
            }
            write_line(
                log,
                &format!(
                    "isolated_repeat: candidate={} repeat={idx} exit={exit} ok_run={} avg_tps={} error={}",
                    candidate.name, row.ok_run, row.avg_tps, row.error
                ),
            )?;
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let err = stderr.trim();
            failures.push(if err.is_empty() {
                format!("#{idx}: exit={exit}")
            } else {
                format!("#{idx}: exit={exit} stderr={err}")
            });
            write_line(
                log,
                &format!(
                    "isolated_repeat: candidate={} repeat={idx} exit={exit} ok_run=-/- avg_tps=- error=no final row",
                    candidate.name
                ),
            )?;
        }
    }

    if tps.is_empty() {
        write_line(log, "isolated_repeat_status: no successful one-shot rows")?;
        return Ok(None);
    }

    tps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let avg = tps.iter().sum::<f64>() / tps.len() as f64;
    let best = tps.last().copied().unwrap_or(avg);
    let worst = tps.first().copied().unwrap_or(avg);
    let load_ms = if load.is_empty() {
        "-".to_string()
    } else {
        (load.iter().sum::<u128>() / load.len() as u128).to_string()
    };
    let error = if failures.is_empty() {
        "-".to_string()
    } else {
        failures.join("; ")
    };
    write_line(
        log,
        &format!(
            "isolated_repeat_summary: ok={}/{} avg_tps={avg} best_tps={best} worst_tps={worst}",
            tps.len(),
            SUITE_REPEAT
        ),
    )?;
    Ok(Some(FinalRow {
        name: candidate.name.clone(),
        load_ms,
        ok_run: format!("{}/{}", tps.len(), SUITE_REPEAT),
        avg_tps: avg.to_string(),
        best_tps: best.to_string(),
        worst_tps: worst.to_string(),
        error,
    }))
}

fn run_candidate(
    args: &Args,
    candidate: &Candidate,
    log: &mut fs::File,
) -> Result<CandidateResult, String> {
    let model_c = cstring_path(&args.model)?;
    let load_payload = load_payload(candidate.load_options.clone());
    let load_c = CString::new(load_payload).map_err(|e| format!("load json contains NUL: {e}"))?;

    let load_start = Instant::now();
    let engine = unsafe { llm_runtime_load_model(model_c.as_ptr(), load_c.as_ptr()) };
    let load_ms = load_start.elapsed().as_millis();
    if engine.is_null() {
        let err = last_error();
        write_line(log, &format!("load_failed={err}"))?;
        return Ok(CandidateResult {
            name: candidate.name.clone(),
            note: candidate.note.clone(),
            load_options: candidate.load_options.clone(),
            load_ms: Some(load_ms),
            warmups: SUITE_WARMUP,
            runs: Vec::new(),
            summary: json!({"ok": false}),
            error: Some(err),
        });
    }

    let warmups = if args.one_shot { 0 } else { SUITE_WARMUP };
    let repeats = if args.one_shot { 1 } else { SUITE_REPEAT };

    for warmup_idx in 0..warmups {
        let request = request_payload(warmup_idx);
        let request_c =
            CString::new(request).map_err(|e| format!("warmup request contains NUL: {e}"))?;
        let ptr = unsafe { llm_runtime_generate(engine, request_c.as_ptr()) };
        if ptr.is_null() {
            write_line(log, &format!("warmup_failed={}", last_error()))?;
        } else {
            unsafe { llm_runtime_free_string(ptr) };
        }
    }

    let mut runs = Vec::new();
    for repeat_idx in 0..repeats {
        let request = request_payload(repeat_idx);
        let request_c = CString::new(request).map_err(|e| format!("request contains NUL: {e}"))?;
        let wall_start = Instant::now();
        let ptr = unsafe { llm_runtime_generate(engine, request_c.as_ptr()) };
        let wall_ms = wall_start.elapsed().as_millis();
        let run = if ptr.is_null() {
            RunRecord {
                repeat_index: repeat_idx,
                ok: false,
                duration_ms: None,
                wall_ms: Some(wall_ms),
                prompt_tokens: None,
                eval_tokens: None,
                eval_tps_engine: None,
                eval_tps_wall: None,
                stop_reason: None,
                error: Some(last_error()),
            }
        } else {
            let raw = unsafe { take_string(ptr) };
            match serde_json::from_str::<Value>(&raw) {
                Ok(value) => run_record_from_response(repeat_idx, wall_ms, value),
                Err(e) => RunRecord {
                    repeat_index: repeat_idx,
                    ok: false,
                    duration_ms: None,
                    wall_ms: Some(wall_ms),
                    prompt_tokens: None,
                    eval_tokens: None,
                    eval_tps_engine: None,
                    eval_tps_wall: None,
                    stop_reason: None,
                    error: Some(format!("parse generate response: {e}")),
                },
            }
        };
        write_line(
            log,
            &format!(
                "run_progress: candidate={} repeat={} ok={} eval_tps_engine={} error={}",
                candidate.name,
                repeat_idx,
                run.ok,
                opt_f64(run.eval_tps_engine),
                run.error.as_deref().unwrap_or("-")
            ),
        )?;
        runs.push(run);
    }

    unsafe { llm_runtime_free_engine(engine) };

    let summary = summarize_runs(&runs);
    Ok(CandidateResult {
        name: candidate.name.clone(),
        note: candidate.note.clone(),
        load_options: candidate.load_options.clone(),
        load_ms: Some(load_ms),
        warmups,
        runs,
        summary,
        error: None,
    })
}

fn run_record_from_response(repeat_index: usize, wall_ms: u128, value: Value) -> RunRecord {
    let duration_ms = value.get("duration_ms").and_then(Value::as_u64);
    let prompt_tokens = value.get("prompt_tokens").and_then(Value::as_u64);
    let eval_tokens = value.get("eval_tokens").and_then(Value::as_u64);
    let stop_reason = value
        .get("stop_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let eval_tps_engine = match (eval_tokens, duration_ms) {
        (Some(tokens), Some(ms)) if ms > 0 => Some(tokens as f64 / (ms as f64 / 1000.0)),
        _ => None,
    };
    let eval_tps_wall = match eval_tokens {
        Some(tokens) if wall_ms > 0 => Some(tokens as f64 / (wall_ms as f64 / 1000.0)),
        _ => None,
    };
    RunRecord {
        repeat_index,
        ok: true,
        duration_ms,
        wall_ms: Some(wall_ms),
        prompt_tokens,
        eval_tokens,
        eval_tps_engine,
        eval_tps_wall,
        stop_reason,
        error: None,
    }
}

fn summarize_runs(runs: &[RunRecord]) -> Value {
    let mut tps: Vec<f64> = runs.iter().filter_map(|r| r.eval_tps_engine).collect();
    tps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let ok_count = runs.iter().filter(|r| r.ok).count();
    let avg = if tps.is_empty() {
        None
    } else {
        Some(tps.iter().sum::<f64>() / tps.len() as f64)
    };
    let best = tps.last().copied();
    let worst = tps.first().copied();
    json!({
        "ok_count": ok_count,
        "run_count": runs.len(),
        "avg_eval_tps_engine": avg,
        "best_eval_tps_engine": best,
        "worst_eval_tps_engine": worst,
    })
}

fn build_candidates(metadata: &Value) -> Vec<Candidate> {
    let full_layers = full_gpu_layers(metadata);
    let equal_split_2 = Value::Array(vec![json!(1.0), json!(1.0)]);

    vec![
        candidate(
            "auto",
            auto_options(),
            "runtime auto-balancer decides num_gpu/split/main_gpu",
        ),
        candidate(
            "cpu",
            with_options(&[("num_gpu", json!(0))]),
            "standard CPU baseline: num_gpu=0",
        ),
        candidate(
            "gpu_none_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(0)),
                ("main_gpu", json!(0)),
            ]),
            "experimental probe: force all detected model layers with llama.cpp split_mode=none",
        ),
        candidate(
            "gpu_layer_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(1)),
                ("main_gpu", json!(0)),
            ]),
            "experimental probe: force all detected model layers with llama.cpp split_mode=layer",
        ),
        candidate(
            "gpu_row_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(2)),
                ("main_gpu", json!(0)),
            ]),
            "experimental probe: force all detected model layers with llama.cpp split_mode=row",
        ),
        candidate(
            "gpu_tensor_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(3)),
                ("main_gpu", json!(0)),
            ]),
            "experimental probe: force all detected model layers with llama.cpp split_mode=tensor",
        ),
        candidate(
            "gpu_layer_equal2_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(1)),
                ("main_gpu", json!(0)),
                ("tensor_split", equal_split_2.clone()),
            ]),
            "experimental probe: layer split with tensor_split=[1,1] even if hardware later rejects it",
        ),
        candidate(
            "gpu_row_equal2_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(2)),
                ("main_gpu", json!(0)),
                ("tensor_split", equal_split_2.clone()),
            ]),
            "experimental probe: row split with tensor_split=[1,1] even if hardware later rejects it",
        ),
        candidate(
            "gpu_tensor_equal2_all",
            with_options(&[
                ("num_gpu", json!(full_layers)),
                ("split_mode", json!(3)),
                ("main_gpu", json!(0)),
                ("tensor_split", equal_split_2),
            ]),
            "experimental probe: tensor split with tensor_split=[1,1] even if hardware later rejects it",
        ),
    ]
}

fn candidate(name: &str, load_options: Value, note: &str) -> Candidate {
    Candidate {
        name: name.to_string(),
        load_options,
        note: note.to_string(),
    }
}

fn with_options(overrides: &[(&str, Value)]) -> Value {
    let mut options = base_options();
    for (key, value) in overrides {
        options[*key] = value.clone();
    }
    options
}

fn full_gpu_layers(_metadata: &Value) -> i64 {
    -1
}

fn base_options() -> Value {
    json!({
        "num_ctx": SUITE_CTX,
        "num_batch": SUITE_BATCH,
        "num_thread": SUITE_THREADS,
        "num_predict": SUITE_TOKENS,
        "temperature": 0.0,
        "seed": 1,
    })
}

fn auto_options() -> Value {
    json!({
        "num_ctx": SUITE_CTX,
        "num_batch": SUITE_BATCH,
        "num_predict": SUITE_TOKENS,
        "temperature": 0.0,
        "seed": 1,
    })
}

fn load_payload(options: Value) -> String {
    json!({ "options": options }).to_string()
}

fn request_payload(seed_offset: usize) -> String {
    json!({
        "messages": [
            {
                "role": "user",
                "content": SUITE_PROMPT
            }
        ],
        "options": {
            "num_predict": SUITE_TOKENS,
            "temperature": 0.0,
            "seed": 1 + seed_offset as i32
        }
    })
    .to_string()
}

fn write_header(
    log: &mut fs::File,
    args: &Args,
    runtime_version: &str,
    started_at: &str,
    model_size: Option<u64>,
) -> Result<(), String> {
    write_line(log, "LLM RUNTIME BENCHMARK LOG")?;
    write_line(log, "=========================")?;
    write_line(log, &format!("started_at: {started_at}"))?;
    write_line(log, &format!("runtime_version: {runtime_version}"))?;
    write_line(log, &format!("suite_id: {SUITE_ID}"))?;
    write_line(log, "suite_policy: experimental probes are always listed; failing modes are data, not fatal errors")?;
    write_line(log, &format!("model_path: {}", args.model.display()))?;
    write_line(
        log,
        &format!("model_size: {}", format_bytes_opt(model_size)),
    )?;
    write_line(log, &format!("dry_run: {}", args.dry_run))?;
    write_line(log, &format!("one_shot: {}", args.one_shot))?;
    write_line(log, &format!("verbose_llama_logs: {}", args.verbose))?;
    write_line(log, "")?;
    write_line(log, "SUITE PARAMETERS")?;
    write_line(log, &format!("num_ctx: {SUITE_CTX}"))?;
    write_line(log, &format!("num_batch: {SUITE_BATCH}"))?;
    write_line(log, &format!("num_thread: {SUITE_THREADS}"))?;
    write_line(log, &format!("num_predict: {SUITE_TOKENS}"))?;
    write_line(
        log,
        &format!(
            "warmup_runs: {}",
            if args.one_shot { 0 } else { SUITE_WARMUP }
        ),
    )?;
    write_line(
        log,
        &format!(
            "repeat_runs: {}",
            if args.one_shot { 1 } else { SUITE_REPEAT }
        ),
    )?;
    write_line(log, &format!("prompt: {SUITE_PROMPT}"))
}

fn write_machine_section(log: &mut fs::File, hardware: &Value) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "MACHINE")?;
    write_line(log, &format!("os: {}", env::consts::OS))?;
    write_line(log, &format!("arch: {}", env::consts::ARCH))?;
    write_line(
        log,
        &format!(
            "cores: physical={} perf={} eff={}",
            field_text(hardware, &["physical_cores"]),
            field_text(hardware, &["perf_cores"]),
            field_text(hardware, &["eff_cores"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "ram: total={} free={}",
            format_bytes_field(hardware, &["total_system_ram"]),
            format_bytes_field(hardware, &["free_system_ram"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "detected_gpu_count: {}",
            field_text(hardware, &["gpu_count"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "detected_vram_or_shared: {} source={}",
            format_bytes_field(hardware, &["total_vram"]),
            field_text(hardware, &["vram_source"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "cpu_isa: avx2={} avx512f={} avx512_vnni={} amx_int8={} neon={} sve={}",
            field_text(hardware, &["cpu_isa", "avx2"]),
            field_text(hardware, &["cpu_isa", "avx512f"]),
            field_text(hardware, &["cpu_isa", "avx512_vnni"]),
            field_text(hardware, &["cpu_isa", "amx_int8"]),
            field_text(hardware, &["cpu_isa", "neon"]),
            field_text(hardware, &["cpu_isa", "sve"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "compute_cap: {} amd_gfx={} metal_family={} on_battery={}",
            field_text(hardware, &["compute_cap"]),
            field_text(hardware, &["amd_gfx"]),
            field_text(hardware, &["metal_family"]),
            field_text(hardware, &["on_battery"])
        ),
    )
}

fn write_devices_section(log: &mut fs::File, devices: &Value) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "LLAMA.CPP DEVICES")?;
    let Some(items) = devices.as_array() else {
        write_line(log, &format!("devices_error_or_raw: {devices}"))?;
        return Ok(());
    };
    if items.is_empty() {
        write_line(log, "device_count: 0")?;
        return Ok(());
    }
    write_line(log, &format!("device_count: {}", items.len()))?;
    for item in items {
        let kind = item
            .get("type")
            .or_else(|| item.get("device_type"))
            .map(value_text)
            .unwrap_or_else(|| "-".to_string());
        write_line(
            log,
            &format!(
                "device #{idx}: type={kind} backend={backend} name={name} memory_total={memory} description={description}",
                idx = field_text(item, &["index"]),
                backend = field_text(item, &["backend"]),
                name = field_text(item, &["name"]),
                memory = format_bytes_field(item, &["memory_total"]),
                description = field_text(item, &["description"]),
            ),
        )?;
    }
    Ok(())
}

fn write_model_section(
    log: &mut fs::File,
    metadata: &Value,
    model_size: Option<u64>,
) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "MODEL")?;
    write_line(log, &format!("file_size: {}", format_bytes_opt(model_size)))?;
    write_line(log, &format!("name: {}", field_text(metadata, &["name"])))?;
    write_line(
        log,
        &format!(
            "architecture: {} version={}",
            field_text(metadata, &["architecture"]),
            field_text(metadata, &["version"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "layout: blocks={} tensors={} kv={} vocab={} embedding={} native_ctx={}",
            field_text(metadata, &["block_count"]),
            field_text(metadata, &["tensor_count"]),
            field_text(metadata, &["kv_count"]),
            field_text(metadata, &["vocab_size"]),
            field_text(metadata, &["embedding_length"]),
            field_text(metadata, &["context_length"])
        ),
    )
}

fn write_auto_profile_section(log: &mut fs::File, profile: &Value) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "AUTO-BALANCER PROFILE")?;
    write_line(
        log,
        &format!(
            "profile: tier={} num_gpu={} split_mode={} main_gpu={} num_ctx={} num_batch={} num_thread={} use_mmap={}",
            field_text(profile, &["profile", "tier"]),
            field_text(profile, &["profile", "num_gpu"]),
            field_text(profile, &["profile", "split_mode"]),
            field_text(profile, &["profile", "main_gpu"]),
            field_text(profile, &["profile", "num_ctx"]),
            field_text(profile, &["profile", "num_batch"]),
            field_text(profile, &["profile", "num_thread"]),
            field_text(profile, &["profile", "use_mmap"])
        ),
    )?;
    write_line(
        log,
        &format!(
            "applied_options_for_auto_probe: num_gpu={} split_mode={} main_gpu={} num_ctx={} num_batch={} num_thread={} use_mmap={}",
            field_text(profile, &["applied_runner_options", "num_gpu"]),
            field_text(profile, &["applied_runner_options", "split_mode"]),
            field_text(profile, &["applied_runner_options", "main_gpu"]),
            field_text(profile, &["applied_runner_options", "num_ctx"]),
            field_text(profile, &["applied_runner_options", "num_batch"]),
            field_text(profile, &["applied_runner_options", "num_thread"]),
            field_text(profile, &["applied_runner_options", "use_mmap"])
        ),
    )?;
    if let Some(notes) = profile
        .get("profile")
        .and_then(|p| p.get("notes"))
        .and_then(Value::as_array)
    {
        for note in notes {
            write_line(log, &format!("note: {}", value_text(note)))?;
        }
    }
    Ok(())
}

fn write_candidate_plan(log: &mut fs::File, candidates: &[Candidate]) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "CANDIDATE PLAN")?;
    for (index, candidate) in candidates.iter().enumerate() {
        write_line(
            log,
            &format!(
                "{}. {} | {} | options={}",
                index + 1,
                candidate.name,
                candidate.note,
                candidate.load_options
            ),
        )?;
    }
    Ok(())
}

fn write_candidate_start(log: &mut fs::File, candidate: &Candidate) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, &format!("CANDIDATE {}", candidate.name))?;
    write_line(log, &format!("note: {}", candidate.note))?;
    write_line(log, &format!("load_options: {}", candidate.load_options))
}

fn write_candidate_result(log: &mut fs::File, result: &CandidateResult) -> Result<(), String> {
    write_line(log, &format!("result_note: {}", result.note))?;
    write_line(
        log,
        &format!("result_load_options: {}", result.load_options),
    )?;
    if let Some(error) = &result.error {
        write_line(log, &format!("status: LOAD_FAILED"))?;
        write_line(
            log,
            &format!(
                "load_ms: {}",
                result
                    .load_ms
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string())
            ),
        )?;
        write_line(log, &format!("error: {error}"))?;
        return Ok(());
    }

    write_line(log, "status: COMPLETED")?;
    write_line(
        log,
        &format!(
            "load_ms: {}",
            result
                .load_ms
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string())
        ),
    )?;
    write_line(log, &format!("warmups: {}", result.warmups))?;
    for run in &result.runs {
        write_line(
            log,
            &format!(
                "run #{idx}: ok={ok} duration_ms={duration} wall_ms={wall} prompt_tokens={prompt} eval_tokens={eval} eval_tps_engine={engine} eval_tps_wall={wall_tps} stop_reason={stop} error={error}",
                idx = run.repeat_index,
                ok = run.ok,
                duration = opt_u64(run.duration_ms),
                wall = opt_u128(run.wall_ms),
                prompt = opt_u64(run.prompt_tokens),
                eval = opt_u64(run.eval_tokens),
                engine = opt_f64(run.eval_tps_engine),
                wall_tps = opt_f64(run.eval_tps_wall),
                stop = run.stop_reason.as_deref().unwrap_or("-"),
                error = run.error.as_deref().unwrap_or("-"),
            ),
        )?;
    }
    write_line(
        log,
        &format!(
            "summary: ok={}/{} avg_tps={} best_tps={} worst_tps={}",
            field_text(&result.summary, &["ok_count"]),
            field_text(&result.summary, &["run_count"]),
            field_text(&result.summary, &["avg_eval_tps_engine"]),
            field_text(&result.summary, &["best_eval_tps_engine"]),
            field_text(&result.summary, &["worst_eval_tps_engine"])
        ),
    )
}

impl FinalRow {
    fn from_result(result: &CandidateResult) -> Self {
        let error = result.error.as_deref().unwrap_or("-");
        Self {
            name: result.name.clone(),
            load_ms: result
                .load_ms
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            ok_run: format!(
                "{}/{}",
                field_text(&result.summary, &["ok_count"]),
                field_text(&result.summary, &["run_count"])
            ),
            avg_tps: field_text(&result.summary, &["avg_eval_tps_engine"]),
            best_tps: field_text(&result.summary, &["best_eval_tps_engine"]),
            worst_tps: field_text(&result.summary, &["worst_eval_tps_engine"]),
            error: error.to_string(),
        }
    }

    fn failed(name: &str, load_ms: &str, error: &str) -> Self {
        Self {
            name: name.to_string(),
            load_ms: load_ms.to_string(),
            ok_run: "-/-".to_string(),
            avg_tps: "-".to_string(),
            best_tps: "-".to_string(),
            worst_tps: "-".to_string(),
            error: error.to_string(),
        }
    }
}

fn write_child_final_row(log: &mut fs::File, row: &FinalRow) -> Result<(), String> {
    write_line(
        log,
        &format!(
            "child_final_row\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            row.name, row.load_ms, row.ok_run, row.avg_tps, row.best_tps, row.worst_tps, row.error
        ),
    )
}

fn parse_child_final_row(text: &str) -> Option<FinalRow> {
    let line = text
        .lines()
        .rev()
        .find(|line| line.starts_with("child_final_row\t"))?;
    let parts: Vec<&str> = line.splitn(8, '\t').collect();
    if parts.len() != 8 {
        return None;
    }
    Some(FinalRow {
        name: parts[1].to_string(),
        load_ms: parts[2].to_string(),
        ok_run: parts[3].to_string(),
        avg_tps: parts[4].to_string(),
        best_tps: parts[5].to_string(),
        worst_tps: parts[6].to_string(),
        error: parts[7].to_string(),
    })
}

fn parse_number(value: &str) -> Option<f64> {
    if value == "-" {
        None
    } else {
        value.parse::<f64>().ok()
    }
}

fn write_final_summary(log: &mut fs::File, rows: &[FinalRow]) -> Result<(), String> {
    write_line(log, "")?;
    write_line(log, "FINAL SUMMARY")?;
    write_line(
        log,
        "candidate | load_ms | ok/run | avg_tps | best_tps | worst_tps | error",
    )?;
    for row in rows {
        write_line(
            log,
            &format!(
                "{} | {} | {}/{} | {} | {} | {} | {}",
                row.name,
                row.load_ms,
                row.ok_run.split('/').next().unwrap_or("-"),
                row.ok_run.split('/').nth(1).unwrap_or("-"),
                row.avg_tps,
                row.best_tps,
                row.worst_tps,
                row.error
            ),
        )?;
    }
    Ok(())
}

fn parse_args(raw: Vec<String>) -> Result<Args, String> {
    let mut args = Args {
        model: env::var("MODEL").map(PathBuf::from).unwrap_or_else(|_| {
            PathBuf::from(r"C:\llm-models\Ministral-3-3B-Instruct-2512-Q4_K_M.gguf")
        }),
        out_dir: env::var("BENCH_OUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(r"C:\llm-sdk\bench-logs")),
        verbose: false,
        dry_run: false,
        one_shot: false,
        only_candidate: None,
        candidate: None,
        child_log: None,
    };

    let mut i = 0;
    while i < raw.len() {
        let key = raw[i].as_str();
        match key {
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            "--model" => {
                i += 1;
                args.model = PathBuf::from(expect_value(&raw, i, key)?);
            }
            "--out-dir" => {
                i += 1;
                args.out_dir = PathBuf::from(expect_value(&raw, i, key)?);
            }
            "--verbose" => args.verbose = true,
            "--dry-run" => args.dry_run = true,
            "--one-shot" => args.one_shot = true,
            "--only-candidate" => {
                i += 1;
                args.only_candidate = Some(expect_value(&raw, i, key)?.to_string());
            }
            "--candidate" => {
                i += 1;
                args.candidate = Some(expect_value(&raw, i, key)?.to_string());
            }
            "--child-log" => {
                i += 1;
                args.child_log = Some(PathBuf::from(expect_value(&raw, i, key)?));
            }
            unknown => return Err(format!("unknown argument: {unknown}")),
        }
        i += 1;
    }

    Ok(args)
}

fn print_help() {
    println!(
        "Usage:\n  llm-runtime-bench.exe [--model C:\\path\\model.gguf] [--out-dir PATH]\n\n\
The benchmark parameters are fixed by suite experimental-v1 so results are comparable across machines.\n\
Only one .log file is written. JSON and CSV reports are intentionally not generated.\n\
Options:\n  --model PATH              GGUF model to benchmark (or MODEL env var)\n  --out-dir PATH            output directory (or BENCH_OUT_DIR env var)\n  --verbose                 keep llama.cpp logs visible\n  --dry-run                 write the planned experimental suite without loading the model\n  --one-shot                diagnostic: skip warmup and run one generation only\n  --only-candidate NAME     parent mode: run only one planned candidate"
    );
}

fn expect_value<'a>(raw: &'a [String], index: usize, key: &str) -> Result<&'a str, String> {
    raw.get(index)
        .map(String::as_str)
        .ok_or_else(|| format!("{key} requires a value"))
}

fn cstring_path(path: &Path) -> Result<CString, String> {
    CString::new(path.display().to_string()).map_err(|e| format!("path contains NUL: {e}"))
}

fn borrowed_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() }
}

unsafe fn take_string(ptr: *mut c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let out = CStr::from_ptr(ptr).to_string_lossy().into_owned();
    llm_runtime_free_string(ptr);
    out
}

fn last_error() -> String {
    let msg = borrowed_cstr(llm_runtime_last_error());
    if msg.is_empty() {
        "unknown runtime error".to_string()
    } else {
        msg
    }
}

fn ffi_json0(func: extern "C" fn() -> *mut c_char) -> Result<Value, String> {
    let ptr = func();
    if ptr.is_null() {
        return Err(last_error());
    }
    let raw = unsafe { take_string(ptr) };
    serde_json::from_str(&raw).map_err(|e| format!("parse JSON: {e}; raw={raw}"))
}

fn ffi_json1(
    func: unsafe extern "C" fn(*const c_char) -> *mut c_char,
    path: &Path,
) -> Result<Value, String> {
    let path_c = cstring_path(path)?;
    let ptr = unsafe { func(path_c.as_ptr()) };
    if ptr.is_null() {
        return Err(last_error());
    }
    let raw = unsafe { take_string(ptr) };
    serde_json::from_str(&raw).map_err(|e| format!("parse JSON: {e}; raw={raw}"))
}

fn ffi_json2(
    func: unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_char,
    path: &Path,
    json_payload: &str,
) -> Result<Value, String> {
    let path_c = cstring_path(path)?;
    let json_c = CString::new(json_payload).map_err(|e| format!("json contains NUL: {e}"))?;
    let ptr = unsafe { func(path_c.as_ptr(), json_c.as_ptr()) };
    if ptr.is_null() {
        return Err(last_error());
    }
    let raw = unsafe { take_string(ptr) };
    serde_json::from_str(&raw).map_err(|e| format!("parse JSON: {e}; raw={raw}"))
}

fn error_json(err: String) -> Value {
    json!({ "error": err })
}

fn write_line(log: &mut fs::File, line: &str) -> Result<(), String> {
    writeln!(log, "{line}").map_err(|e| format!("write log: {e}"))
}

fn field_text(value: &Value, path: &[&str]) -> String {
    get_path(value, path)
        .map(value_text)
        .unwrap_or_else(|| "-".to_string())
}

fn get_path<'a>(value: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cursor = value;
    for key in path {
        cursor = cursor.get(*key)?;
    }
    Some(cursor)
}

fn value_text(value: &Value) -> String {
    match value {
        Value::Null => "-".to_string(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

fn format_bytes_field(value: &Value, path: &[&str]) -> String {
    let bytes = get_path(value, path).and_then(Value::as_u64);
    format_bytes_opt(bytes)
}

fn format_bytes_opt(bytes: Option<u64>) -> String {
    let Some(bytes) = bytes else {
        return "-".to_string();
    };
    let gib = bytes as f64 / 1024.0 / 1024.0 / 1024.0;
    format!("{bytes} bytes ({gib:.2} GiB)")
}

fn opt_u64(value: Option<u64>) -> String {
    value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string())
}

fn opt_u128(value: Option<u128>) -> String {
    value
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string())
}

fn opt_f64(value: Option<f64>) -> String {
    value
        .map(|v| format!("{v:.3}"))
        .unwrap_or_else(|| "-".to_string())
}

fn sanitize_file_part(value: &str) -> String {
    value
        .chars()
        .map(|ch| match ch {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' => ch,
            _ => '_',
        })
        .collect()
}

fn print_final_row_summary(row: &FinalRow) {
    if row.error != "-" {
        println!(
            "  failed ok/run={} avg_tps={} error={}",
            row.ok_run, row.avg_tps, row.error
        );
    } else {
        println!(
            "  load_ms={} ok/run={} avg_tps={} best_tps={}",
            row.load_ms, row.ok_run, row.avg_tps, row.best_tps
        );
    }
}

fn print_candidate_summary(result: &CandidateResult) {
    if let Some(err) = &result.error {
        println!(
            "  load failed after {} ms: {err}",
            result
                .load_ms
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string())
        );
        return;
    }
    let avg = result
        .summary
        .get("avg_eval_tps_engine")
        .and_then(Value::as_f64);
    let best = result
        .summary
        .get("best_eval_tps_engine")
        .and_then(Value::as_f64);
    let ok = result
        .summary
        .get("ok_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = result
        .summary
        .get("run_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    println!(
        "  load_ms={} ok={}/{} avg_tps={} best_tps={}",
        result.load_ms.map(|v| v.to_string()).unwrap_or_default(),
        ok,
        total,
        avg.map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "n/a".to_string()),
        best.map(|v| format!("{v:.3}"))
            .unwrap_or_else(|| "n/a".to_string()),
    );
}
