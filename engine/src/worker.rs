use prawn_engine::cpu::Decoder;
use prawn_engine::quant::QuantProfile;
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};
use tokenizers::Tokenizer;

fn reply(model: &mut Decoder, tok: &Tokenizer, request: Value) -> Result<Value, String> {
    let start = Instant::now();
    let prompt = request["prompt"].as_str().ok_or("missing prompt")?;
    let max = request["max_tokens"].as_u64().unwrap_or(128).clamp(1, 512) as usize;
    let encoding = tok
        .encode(prompt, false)
        .map_err(|_| "tokenization failed")?;
    let mut ids = vec![0usize];
    ids.extend(encoding.get_ids().iter().map(|&v| v as usize));
    if ids.len() + max > 4096 {
        return Err("context limit exceeded".into());
    }
    if request["reset"].as_bool().unwrap_or(false) {
        model.reset();
    }
    let mut logits = model.prefill(&ids)?;
    let prefill = start.elapsed();
    let mut output = vec![];
    let mut reason = "length";
    for i in 0..max {
        if !logits.iter().all(|v| v.is_finite()) {
            return Err("nonfinite logits".into());
        }
        let id = (0..logits.len())
            .rev()
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .ok_or("no logits")?;
        if matches!(id, 1 | 130073) {
            reason = "stop";
            break;
        }
        output.push(id as u32);
        if i + 1 < max {
            logits = model.step(id)?;
        }
    }
    let text = tok.decode(&output, true).map_err(|_| "invalid output")?;
    Ok(json!({
        "text": text,
        "prompt_tokens": ids.len(),
        "completion_tokens": output.len() + usize::from(reason == "stop"),
        "finish_reason": reason,
        "prefill_ms": prefill.as_millis(),
        "decode_ms": (start.elapsed() - prefill).as_millis(),
    }))
}

fn load_model<'a>(
    dir: &Path,
    bf16_buf: &'a mut Vec<u8>,
) -> Result<(Decoder<'a>, f64, &'static str), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    if std::env::var_os("PRAWN_BF16").is_some() {
        let config = fs::read_to_string(dir.join("config.json"))?;
        *bf16_buf = fs::read(dir.join("model.safetensors"))?;
        let model = Decoder::load(&config, bf16_buf, 4096)?;
        return Ok((model, t0.elapsed().as_secs_f64() * 1000.0, "bf16"));
    }
    if let Ok(qfile) = std::env::var("PRAWN_QUANT_FILE") {
        let p = Path::new(&qfile);
        let model = Decoder::load_prawnq(p, 4096)?;
        return Ok((model, t0.elapsed().as_secs_f64() * 1000.0, "prawnq"));
    }
    if dir.is_file() && dir.extension().and_then(|e| e.to_str()) == Some("prawnq") {
        let model = Decoder::load_prawnq(dir, 4096)?;
        return Ok((model, t0.elapsed().as_secs_f64() * 1000.0, "prawnq"));
    }
    if std::env::var_os("PRAWN_QUANT").is_none() {
        for name in ["model.prawnq", "model-q4km.prawnq"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                let model = Decoder::load_prawnq(&candidate, 4096)?;
                return Ok((model, t0.elapsed().as_secs_f64() * 1000.0, "prawnq"));
            }
        }
    }
    let config = fs::read_to_string(dir.join("config.json"))?;
    let profile = std::env::var("PRAWN_QUANT")
        .ok()
        .and_then(|s| QuantProfile::parse(&s).ok())
        .unwrap_or(QuantProfile::Q4KM);
    let model = Decoder::packed_with_profile(&config, &dir.join("model.safetensors"), 4096, profile)?;
    Ok((model, t0.elapsed().as_secs_f64() * 1000.0, profile.name()))
}

pub fn run(dir: &Path, bench: bool) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = if dir.is_file() {
        dir.parent().unwrap_or(Path::new("."))
    } else {
        dir
    };
    let tokenizer =
        Tokenizer::from_file(tok_dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let mut bf16_buf = Vec::new();
    let (mut model, load_ms, mode) = load_model(dir, &mut bf16_buf)?;
    if std::env::var_os("PRAWN_LOG_LOAD").is_some() {
        eprintln!(
            "{}",
            json!({"mode": mode, "load_ms": load_ms, "threads": model.num_threads()})
        );
    }
    for line in io::stdin().lock().lines() {
        let line = line?;
        if bench {
            let n: usize = line.trim().parse()?;
            if !(1..=2048).contains(&n) {
                return Err("invalid prefix".into());
            }
            model.reset();
            let start = Instant::now();
            let ids: Vec<_> = (0..n).map(|i| 100 + i % 300).collect();
            std::hint::black_box(model.prefill(&ids)?);
            let ready = Instant::now();
            for i in 0..64 {
                std::hint::black_box(model.step(500 + i)?);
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
                    "threads": model.num_threads(),
                })
            );
            io::stdout().flush()?;
            continue;
        }
        let result = serde_json::from_str(&line)
            .map_err(|e| e.to_string())
            .and_then(|req| reply(&mut model, &tokenizer, req));
        println!("{}", result.unwrap_or_else(|e| json!({"error": e})));
        io::stdout().flush()?;
    }
    Ok(())
}

/// Evaluate exact teacher-forced log-probabilities & optionally dump raw f32 logits
/// for full-vocabulary KL divergence and perplexity comparisons against BF16.
pub fn eval_logits(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let tok_dir = if dir.is_file() {
        dir.parent().unwrap_or(Path::new("."))
    } else {
        dir
    };
    let tokenizer =
        Tokenizer::from_file(tok_dir.join("tokenizer.json")).map_err(|e| e.to_string())?;
    let mut bf16_buf = Vec::new();
    let (mut model, load_ms, mode) = load_model(dir, &mut bf16_buf)?;
    let vocab = model.vocab_size();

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
        model.reset();
        let mut total_nll = 0.0f64;
        let mut top1_ids = Vec::with_capacity(ids.len() - 1);
        for pos in 0..ids.len() - 1 {
            let logits = model.step(ids[pos])?;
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
