#![forbid(unsafe_code)]
mod worker;
use prawn_engine::cpu::Decoder;
use prawn_engine::quant::QuantProfile;
use std::{env, fs, path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let first = args
        .next()
        .ok_or("expected model directory, --worker, --bench, --quantize, --eval-logits or --hardware-info")?;

    if first == "--hardware-info" {
        println!(
            "{}",
            serde_json::json!({
                "cpu_default_threads": prawn_engine::pool::ThreadPool::default_threads(),
                "gpus": prawn_engine::gpu::enumerate_adapters_json(),
                "npu": prawn_engine::npu::npu_info_json(),
            })
        );
        return Ok(());
    }

    if first == "--worker" || first == "--bench" || first == "--eval-logits" {
        let path = PathBuf::from(args.next().ok_or("missing model path")?);
        let mut backend = env::var("PRAWN_BACKEND").unwrap_or_else(|_| "auto".into());
        while let Some(flag) = args.next() {
            if flag == "--backend" {
                backend = args.next().ok_or("missing backend value")?;
            } else {
                return Err(format!("unknown flag {flag}").into());
            }
        }
        if first == "--eval-logits" {
            return worker::eval_logits(&path, &backend);
        }
        return worker::run(&path, first == "--bench", &backend);
    }
    if first == "--import-gguf" {
        let src = PathBuf::from(args.next().ok_or("missing source .gguf path")?);
        let dst = PathBuf::from(args.next().ok_or("missing output .prawnq path")?);
        let start = Instant::now();
        let bytes = prawn_engine::gguf::convert_gguf_to_prawnq(&src, &dst)?;
        println!(
            "{}",
            serde_json::json!({
                "source": src.display().to_string(),
                "output": dst.display().to_string(),
                "bytes": bytes,
                "mib": (bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
                "elapsed_s": (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            })
        );
        return Ok(());
    }
    if first == "--quantize" {
        let src = PathBuf::from(args.next().ok_or("missing source model directory")?);
        let dst = PathBuf::from(args.next().ok_or("missing output .prawnq path")?);
        let mut profile = QuantProfile::Q4KM;
        let mut use_imatrix = true;
        while let Some(flag) = args.next() {
            if flag == "--profile" {
                let p = args.next().ok_or("missing profile value")?;
                profile = QuantProfile::parse(&p)?;
            } else if flag == "--no-imatrix" {
                use_imatrix = false;
            } else {
                return Err(format!("unknown flag {flag}").into());
            }
        }
        let start = Instant::now();
        let imp = if use_imatrix && src.join("tokenizer.json").is_file() {
            // Diverse general-domain calibration set (distinct from evaluation passages)
            // to estimate diagonal-Hessian activation importance E[x^2] per channel.
            const CALIB: &[&str] = &[
                "<|im_start|>user\nExplain Newton's second law and give a numerical example.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nNewton's second law states that F = m * a. For a 5 kg block accelerating at 3 m/s^2, the net force is 15 N.<|im_end|>",
                "<|im_start|>user\nWrite a binary search function in Python and explain its time complexity.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```\nEach step halves the search interval, giving O(log n) time.<|im_end|>",
                "<|im_start|>user\nHow does a heat exchanger transfer energy between two fluids, and what is the logarithmic mean temperature difference?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA heat exchanger transfers thermal energy through a solid wall without mixing the fluids. The heat transfer rate is Q = U * A * dT_lm, where dT_lm averages the temperature difference across inlet and outlet.<|im_end|>",
                "<|im_start|>user\nCompute the integral of 4x^3 - 6x + 2 from x = 0 to x = 2.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe antiderivative is x^4 - 3x^2 + 2x. Evaluating from 0 to 2 yields 16 - 12 + 4 = 8.<|im_end|>",
            ];
            let tok = tokenizers::Tokenizer::from_file(src.join("tokenizer.json"))
                .map_err(|e| e.to_string())?;
            let mut seqs = Vec::with_capacity(CALIB.len());
            for text in CALIB {
                let enc = tok.encode(*text, false).map_err(|e| e.to_string())?;
                let mut ids = vec![0usize];
                ids.extend(enc.get_ids().iter().map(|&v| v as usize));
                seqs.push(ids);
            }
            let cfg = fs::read_to_string(src.join("config.json"))?;
            let raw = fs::read(src.join("model.safetensors"))?;
            let mut ref_dec = Decoder::load(&cfg, &raw, 1024)?;
            Some(ref_dec.collect_importance(&seqs)?)
        } else {
            None
        };
        let bytes = Decoder::quantize_to_file_with_importance(&src, &dst, profile, imp.as_ref())?;
        println!(
            "{}",
            serde_json::json!({
                "profile": profile.name(),
                "imatrix": imp.is_some(),
                "bytes": bytes,
                "mib": (bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
                "elapsed_s": (start.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                "output": dst.display().to_string(),
            })
        );
        return Ok(());
    }

    let dir = PathBuf::from(first);
    let count: usize = args.next().ok_or("missing count")?.parse()?;
    let prompt = args
        .map(|s| s.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    let limit = prompt.len().checked_add(count).ok_or("overflow")?;
    if prompt.is_empty() || count == 0 || limit > 4096 {
        return Err("require prompt, positive count and <=4096 total tokens".into());
    }
    let start = Instant::now();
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
            serde_json::json!({
                "load_ms": loaded.as_secs_f64() * 1000.,
                "prefill_ms": (ready - loaded).as_secs_f64() * 1000.,
                "decode_ms": (start.elapsed() - ready).as_secs_f64() * 1000.,
            })
        );
    }
    Ok(())
}
