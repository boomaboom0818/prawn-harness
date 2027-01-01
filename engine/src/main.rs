#![forbid(unsafe_code)]
use prawn_engine::cpu::Decoder;
use std::{env, fs, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("expected model directory, generation count and prompt IDs")?,
    );
    let count: usize = args.next().ok_or("missing count")?.parse()?;
    let prompt = args
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let limit = prompt.len().checked_add(count).ok_or("overflow")?;
    if prompt.is_empty() || count == 0 || limit > 4096 {
        return Err("require prompt, positive count and <=4096 total tokens".into());
    }
    let start = std::time::Instant::now();
    let bytes = fs::read(dir.join("model.safetensors"))?;
    let mut decoder = Decoder::load(
        &fs::read_to_string(dir.join("config.json"))?,
        &bytes,
        limit - 1,
    )?;
    let loaded = start.elapsed();
    let mut logits = decoder.prefill(&prompt)?;
    let ready = start.elapsed();
    for i in 0..count {
        if !logits.iter().all(|v| v.is_finite()) {
            return Err("nonfinite logits".into());
        }
        let id = (0..logits.len())
            .rev()
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap();
        if env::var_os("PRAWN_TEST_LOGITS").is_some() {
            println!("{}", serde_json::to_string(&logits)?)
        } else {
            println!("{id}")
        }
        if i + 1 < count {
            logits = decoder.step(id)?
        }
    }
    if env::var_os("PRAWN_TIMING").is_some() {
        eprintln!(
            "{}",
            serde_json::json!({"load_ms":loaded.as_secs_f64()*1000.,"prefill_ms":(ready-loaded).as_secs_f64()*1000.,"decode_ms":(start.elapsed()-ready).as_secs_f64()*1000.})
        );
    }
    Ok(())
}
