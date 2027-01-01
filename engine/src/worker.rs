use prawn_engine::cpu::Decoder;
use prawn_engine::gpu::{GpuDecoder, MAX_SPEC_TOKENS};
use prawn_engine::npu::probe_npu;
use prawn_engine::npu_ov::{IntelNpuDecoder, NPU_MAX_SEQ, NPU_SPEC_BATCH};
use prawn_engine::quant::QuantProfile;
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::Tokenizer;

enum Engine<'a> {
    Cpu(Decoder<'a>),
    Gpu(GpuDecoder),
    Npu(IntelNpuDecoder),
}

impl Engine<'_> {
    fn reset(&mut self) {
        match self {
            Self::Cpu(d) => d.reset(),
            Self::Gpu(g) => g.reset(),
            Self::Npu(n) => n.reset(),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Cpu(d) => d.vocab_size(),
            Self::Gpu(g) => g.vocab_size(),
            Self::Npu(n) => n.vocab_size(),
        }
    }

    fn prefill_next(&mut self, ids: &[usize]) -> Result<usize, String> {
        match self {
            Self::Cpu(d) => argmax_checked(&d.prefill(ids)?),
            Self::Gpu(g) => g.prefill_argmax(ids),
            Self::Npu(n) => n.prefill_argmax(ids),
        }
    }

    fn step_next(&mut self, id: usize) -> Result<usize, String> {
        match self {
            Self::Cpu(d) => argmax_checked(&d.step(id)?),
            Self::Gpu(g) => g.step_argmax(id),
            Self::Npu(n) => n.step_argmax(id),
        }
    }

    fn step_logits(&mut self, id: usize) -> Result<Vec<f32>, String> {
        match self {
            Self::Cpu(d) => d.step(id),
            Self::Gpu(g) => g.step_logits(id),
            Self::Npu(n) => n.step_logits(id),
        }
    }

    fn verify_speculative(&mut self, tokens: &[usize]) -> Result<Vec<usize>, String> {
        match self {
            Self::Gpu(g) => g.verify_argmax(tokens),
            Self::Npu(n) => n.verify_argmax(tokens),
            Self::Cpu(_) => Err("speculative verify requires GPU or NPU".into()),
        }
    }

    fn rewind_spec(&mut self, pos: usize) {
        match self {
            Self::Gpu(g) => g.rewind(pos),
            Self::Npu(n) => n.rewind(pos),
            Self::Cpu(_) => {}
        }
    }

    fn spec_pos(&self) -> Option<usize> {
        match self {
            Self::Gpu(g) => Some(g.pos()),
            Self::Npu(n) if n.has_spec() => Some(n.pos()),
            _ => None,
        }
    }

    fn spec_max_tokens(&self) -> usize {
        match self {
            Self::Npu(_) => NPU_SPEC_BATCH,
            _ => MAX_SPEC_TOKENS,
        }
    }

    fn max_context(&self) -> usize {
        match self {
            Self::Npu(_) => NPU_MAX_SEQ,
            _ => 4096,
        }
    }

    fn backend_label(&self) -> String {
        match self {
            Self::Cpu(d) => format!("cpu({}t)", d.num_threads()),
            Self::Gpu(g) => format!("gpu:{}:{}", g.info().backend.to_ascii_lowercase(), g.info().name),
            Self::Npu(_) => "npu:intel_ai_boost".into(),
        }
    }
}

fn argmax_checked(logits: &[f32]) -> Result<usize, String> {
    if !logits.iter().all(|v| v.is_finite()) {
        return Err("nonfinite logits".into());
    }
    (0..logits.len())
        .rev()
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .ok_or_else(|| "no logits".into())
}

fn find_prawnq(dir: &Path) -> Option<PathBuf> {
    if let Ok(qfile) = std::env::var("PRAWN_QUANT_FILE") {
        let p = PathBuf::from(qfile);
        if p.is_file() {
            return Some(p);
        }
    }
    if dir.is_file() && dir.extension().and_then(|e| e.to_str()) == Some("prawnq") {
        return Some(dir.to_path_buf());
    }
    if std::env::var_os("PRAWN_QUANT").is_none() {
        for name in ["model.prawnq", "model-q4km.prawnq"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        // Auto-import a downloaded Q4_K_M `.gguf` file into `model-q4km.prawnq` once (~1-2s, lossless repack)!
        let gguf = if dir.is_file() && dir.extension().and_then(|e| e.to_str()) == Some("gguf") {
            Some(dir.to_path_buf())
        } else if dir.is_dir() {
            fs::read_dir(dir).ok().and_then(|entries| {
                entries
                    .flatten()
                    .map(|e| e.path())
                    .find(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
            })
        } else {
            None
        };
        if let Some(gguf_path) = gguf {
            let out_dir = if dir.is_file() {
                dir.parent().unwrap_or(Path::new("."))
            } else {
                dir
            };
            let target = out_dir.join("model-q4km.prawnq");
            if !target.is_file() {
                match prawn_engine::gguf::convert_gguf_to_prawnq(&gguf_path, &target) {
                    Ok(_) => return Some(target),
                    Err(e) => eprintln!("prawn-engine: GGUF import failed ({e})"),
                }
            } else {
                return Some(target);
            }
        }
    }
    None
}

fn load_engine<'a>(
    dir: &Path,
    backend_pref: &str,
    bf16_buf: &'a mut Vec<u8>,
) -> Result<(Engine<'a>, f64, String), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    if std::env::var_os("PRAWN_BF16").is_some() {
        let config = fs::read_to_string(dir.join("config.json"))?;
        *bf16_buf = fs::read(dir.join("model.safetensors"))?;
        let model = Decoder::load(&config, bf16_buf, 4096)?;
        return Ok((Engine::Cpu(model), t0.elapsed().as_secs_f64() * 1000.0, "bf16".into()));
    }

    let pref = backend_pref.to_ascii_lowercase();
    let allow_fallback = std::env::var("PRAWN_ALLOW_FALLBACK")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let prawnq = find_prawnq(dir);

    // Explicit native Intel AI Boost NPU request (or fallback-enabled auto-selection from hardware.py).
    if let Some(ref pq) = prawnq
        && pref == "npu"
    {
        match IntelNpuDecoder::load_prawnq(pq) {
            Ok(npu) => {
                return Ok((Engine::Npu(npu), t0.elapsed().as_secs_f64() * 1000.0, "prawnq-npu".into()));
            }
            Err(err) => {
                if !allow_fallback {
                    return Err(format!("NPU backend requested but unavailable: {err}").into());
                }
                eprintln!("prawn-engine: NPU unavailable ({err}), falling back to GPU/CPU");
            }
        }
    }

    // Attempt native GPU backend (Vulkan / Metal / DX12) when requested or in `auto` / NPU fallback mode.
    if let Some(ref pq) = prawnq
        && (matches!(pref.as_str(), "auto" | "gpu" | "vulkan" | "metal" | "dx12")
            || (pref == "npu" && allow_fallback))
    {
        // In `auto` mode, if no discrete GPU is present and a native Intel AI Boost NPU is ready, prefer NPU!
        if pref == "auto" && probe_npu().runtime_ready {
            let has_discrete = prawn_engine::gpu::enumerate_adapters_json()
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .any(|g| g["device_type"].as_str() == Some("DiscreteGpu"))
                })
                .unwrap_or(false);
            if !has_discrete {
                match IntelNpuDecoder::load_prawnq(pq) {
                    Ok(npu) => {
                        return Ok((Engine::Npu(npu), t0.elapsed().as_secs_f64() * 1000.0, "prawnq-npu".into()));
                    }
                    Err(err) => {
                        eprintln!("prawn-engine: NPU auto-init skipped ({err}), trying GPU");
                    }
                }
            }
        }
        let gpu_pref = if pref == "npu" { "auto" } else { pref.as_str() };
        match GpuDecoder::load_prawnq(pq, 4096, gpu_pref) {
            Ok(gpu) => {
                let mode = format!("prawnq-{}", gpu.info().backend.to_ascii_lowercase());
                return Ok((Engine::Gpu(gpu), t0.elapsed().as_secs_f64() * 1000.0, mode));
            }
            Err(err) => {
                if matches!(pref.as_str(), "gpu" | "vulkan" | "metal" | "dx12") && !allow_fallback {
                    return Err(format!("GPU backend requested ({pref}) but unavailable: {err}").into());
                }
                // Gracefully fall back to Q4KM CPU engine!
                eprintln!("prawn-engine: GPU unavailable ({err}), falling back to CPU");
            }
        }
    }

    if let Some(pq) = prawnq {
        let model = Decoder::load_prawnq(&pq, 4096)?;
        return Ok((Engine::Cpu(model), t0.elapsed().as_secs_f64() * 1000.0, "prawnq".into()));
    }

    let config = fs::read_to_string(dir.join("config.json"))?;
    let profile = std::env::var("PRAWN_QUANT")
        .ok()
        .and_then(|s| QuantProfile::parse(&s).ok())
        .unwrap_or(QuantProfile::Q4KM);
    let model = Decoder::packed_with_profile(&config, &dir.join("model.safetensors"), 4096, profile)?;
    Ok((
        Engine::Cpu(model),
        t0.elapsed().as_secs_f64() * 1000.0,
        profile.name().into(),
    ))
}

/// Lossless Suffix-N-Gram / Prompt-Lookup Drafter (0 extra RAM, < 0.01 ms CPU).
/// Matches the longest recent n-gram (n = 5, 4, 3) against prompt + generated history
/// to propose up to `max_draft` lookahead tokens for single-pass GPU verification.
/// Using n >= 3 avoids false-positive drafts on free-form prose (zero overhead when unmatched)
/// while accelerating coding, editing, refactoring, JSON/tool calls, and quoting by 2x-3.5x.
fn draft_ngram(history: &[usize], max_draft: usize) -> Vec<usize> {
    if max_draft == 0 || history.len() < 5 {
        return Vec::new();
    }
    let total = history.len();
    for n in (3..=5).rev() {
        if total <= n + 1 {
            continue;
        }
        let needle = &history[total - n..total];
        // Search backward so the most recent matching context wins!
        let mut i = total - n - 1;
        loop {
            if &history[i..i + n] == needle {
                let start = i + n;
                let avail = (total - start).min(max_draft);
                if avail > 0 {
                    return history[start..start + avail].to_vec();
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    Vec::new()
}

fn reply(engine: &mut Engine, tok: &Tokenizer, request: Value) -> Result<Value, String> {
    let start = Instant::now();
    let prompt = request["prompt"].as_str().ok_or("missing prompt")?;
    let max = request["max_tokens"].as_u64().unwrap_or(128).clamp(1, 512) as usize;
    let encoding = tok
        .encode(prompt, false)
        .map_err(|_| "tokenization failed")?;
    let mut ids = vec![0usize];
    ids.extend(encoding.get_ids().iter().map(|&v| v as usize));
    let max_ctx = engine.max_context();
    if ids.len() + max > max_ctx {
        return Err("context limit exceeded".into());
    }
    if request["reset"].as_bool().unwrap_or(false) {
        engine.reset();
    }
    let spec_enabled = engine.spec_pos().is_some()
        && std::env::var("PRAWN_SPECULATIVE").map(|v| v != "0").unwrap_or(true)
        && request["speculative"].as_bool().unwrap_or(true);

    let mut id = engine.prefill_next(&ids)?;
    let prefill = start.elapsed();
    let mut history = ids.clone();
    let mut output = vec![];
    let mut reason = "length";
    let mut spec_steps = 0usize;
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;

    while output.len() < max {
        if matches!(id, 1 | 130073) {
            reason = "stop";
            break;
        }
        output.push(id as u32);
        history.push(id);
        let rem = max - output.len();
        if rem == 0 {
            break;
        }

        if spec_enabled {
            let base_pos = engine.spec_pos().unwrap();
            let room = (max_ctx - 1).saturating_sub(base_pos + 1);
            let max_draft = (engine.spec_max_tokens() - 1).min(rem).min(room);
            let draft = draft_ngram(&history, max_draft);
            if !draft.is_empty() {
                spec_steps += 1;
                spec_proposed += draft.len();
                let mut batch = Vec::with_capacity(1 + draft.len());
                batch.push(id);
                batch.extend_from_slice(&draft);
                let preds = engine.verify_speculative(&batch)?;

                // Walk verified prefix: preds[0] is exact next token after `id`.
                let mut matched = 0usize;
                let mut next_tok = preds[0];
                let mut hit_eos = false;
                for j in 0..draft.len() {
                    if matches!(next_tok, 1 | 130073) {
                        hit_eos = true;
                        break;
                    }
                    if next_tok == draft[j] {
                        spec_accepted += 1;
                        matched += 1;
                        if output.len() < max {
                            output.push(next_tok as u32);
                            history.push(next_tok);
                        }
                        if output.len() >= max {
                            break;
                        }
                        next_tok = preds[j + 1];
                    } else {
                        break;
                    }
                }
                // Keep exact verified KV entries: `[base_pos .. base_pos + 1 + matched]`.
                engine.rewind_spec(base_pos + 1 + matched);
                if hit_eos {
                    reason = "stop";
                    break;
                }
                id = next_tok;
                continue;
            }
        }

        id = engine.step_next(id)?;
    }

    let decode_s = (start.elapsed() - prefill).as_secs_f64();
    let comp_tokens = output.len() + usize::from(reason == "stop");
    let text = tok.decode(&output, true).map_err(|_| "invalid output")?;
    Ok(json!({
        "text": text,
        "prompt_tokens": ids.len(),
        "completion_tokens": comp_tokens,
        "finish_reason": reason,
        "prefill_ms": prefill.as_millis(),
        "decode_ms": (decode_s * 1000.0).round() as u64,
        "decode_tps": if decode_s > 1e-6 { (comp_tokens as f64 / decode_s * 10.0).round() / 10.0 } else { 0.0 },
        "spec_steps": spec_steps,
        "spec_proposed": spec_proposed,
        "spec_accepted": spec_accepted,
        "backend": engine.backend_label(),
    }))
}

pub fn run(dir: &Path, bench: bool, backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = if dir.is_file() {
        dir.parent().unwrap_or(Path::new("."))
    } else {
        dir
    };
    let tokenizer =
        Tokenizer::from_file(tok_dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let mut bf16_buf = Vec::new();
    let (mut engine, load_ms, mode) = load_engine(dir, backend, &mut bf16_buf)?;
    if std::env::var_os("PRAWN_LOG_LOAD").is_some() {
        eprintln!(
            "{}",
            json!({"mode": mode, "load_ms": load_ms, "backend": engine.backend_label()})
        );
    }
    for line in io::stdin().lock().lines() {
        let line = line?;
        if bench {
            let n: usize = line.trim().parse()?;
            if !(1..=2048).contains(&n) {
                return Err("invalid prefix".into());
            }
            engine.reset();
            let start = Instant::now();
            let ids: Vec<_> = (0..n).map(|i| 100 + i % 300).collect();
            std::hint::black_box(engine.prefill_next(&ids)?);
            let ready = Instant::now();
            for i in 0..64 {
                std::hint::black_box(engine.step_next(500 + i)?);
            }
            let decode_s = ready.elapsed().as_secs_f64();
            let prefill_ms = (ready - start).as_secs_f64() * 1000.0;
            println!(
                "{}",
                json!({
                    "prefill_ms": prefill_ms.round() as u64,
                    "prefill_tps": n as f64 / (prefill_ms / 1000.0).max(1e-6),
                    "tps": 64.0 / decode_s,
                    "load_ms": load_ms.round() as u64,
                    "mode": mode,
                    "backend": engine.backend_label(),
                })
            );
            io::stdout().flush()?;
            continue;
        }
        let result = serde_json::from_str(&line)
            .map_err(|e| e.to_string())
            .and_then(|req| reply(&mut engine, &tokenizer, req));
        println!("{}", result.unwrap_or_else(|e| json!({"error": e})));
        io::stdout().flush()?;
    }
    Ok(())
}

/// Evaluate exact teacher-forced log-probabilities & optionally dump raw f32 logits
/// for full-vocabulary KL divergence and perplexity comparisons against BF16.
pub fn eval_logits(dir: &Path, backend: &str) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = if dir.is_file() {
        dir.parent().unwrap_or(Path::new("."))
    } else {
        dir
    };
    let tokenizer =
        Tokenizer::from_file(tok_dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let mut bf16_buf = Vec::new();
    let (mut engine, load_ms, mode) = load_engine(dir, backend, &mut bf16_buf)?;
    let vocab = engine.vocab_size();

    for line in io::stdin().lock().lines() {
        let req: Value = serde_json::from_str(&line?)?;
        let ids: Vec<usize> = if let Some(arr) = req["ids"].as_array() {
            arr.iter()
                .map(|v| v.as_u64().ok_or("bad id").map(|x| x as usize))
                .collect::<Result<Vec<_>, _>>()?
        } else if let Some(text) = req["text"].as_str() {
            let enc = tokenizer
                .encode(text, false)
                .map_err(|_| "tokenization failed")?;
            let mut v = vec![0usize];
            v.extend(enc.get_ids().iter().map(|&x| x as usize));
            v
        } else {
            return Err("expected ids or text".into());
        };
        if ids.len() < 2 {
            return Err("need at least 2 tokens".into());
        }
        let dump_path = req["dump_logits"].as_str();
        let mut dump_file = match dump_path {
            Some(p) => Some(io::BufWriter::new(fs::File::create(p)?)),
            None => None,
        };
        engine.reset();
        let mut total_nll = 0.0f64;
        let mut top1_ids = Vec::with_capacity(ids.len() - 1);
        for pos in 0..ids.len() - 1 {
            let logits = engine.step_logits(ids[pos])?;
            let target = ids[pos + 1];
            let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_exp = 0.0f64;
            let mut best_id = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &l) in logits.iter().enumerate() {
                sum_exp += ((l as f64) - max_l).exp();
                if l > best_v {
                    best_v = l;
                    best_id = i;
                }
            }
            let log_z = max_l + sum_exp.ln();
            let nll = log_z - (logits[target] as f64);
            total_nll += nll;
            top1_ids.push(best_id);
            if let Some(ref mut f) = dump_file {
                for &l in &logits {
                    f.write_all(&l.to_le_bytes())?;
                }
            }
        }
        if let Some(ref mut f) = dump_file {
            f.flush()?;
        }
        let count = ids.len() - 1;
        let mean_nll = total_nll / count as f64;
        println!(
            "{}",
            json!({
                "mode": mode,
                "backend": engine.backend_label(),
                "load_ms": load_ms.round() as u64,
                "tokens": count,
                "vocab": vocab,
                "mean_nll": mean_nll,
                "ppl": mean_nll.exp(),
                "top1": top1_ids,
                "ids": ids,
            })
        );
        io::stdout().flush()?;
    }
    Ok(())
}
