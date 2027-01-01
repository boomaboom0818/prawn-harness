//! Cross-platform Q4KM GPU inference engine (Vulkan / Metal / DX12 via wgpu).
//!
//! Runs all transformer layers, FP16 KV cache, RoPE, GQA attention, and argmax
//! on-GPU in a single command buffer per decode step (reading back only 4 bytes!)
//! and bounded chunks during prefill so desktop display frames stay smooth.

use crate::quant::{QK, QuantWeights, Tile4Q4K, Tile4Q6K};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use wgpu::util::DeviceExt;

const PRAWNQ_MAGIC: &[u8; 8] = b"PRAWNQ01";
const PARAM_ALIGN: usize = 256;
const MAX_DISPATCHES_PER_SUBMIT: usize = 1024;
const MAX_CHUNK: usize = 64;
pub const MAX_SPEC_TOKENS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Params {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    f0: f32,
    f1: f32,
    p4: u32,
    p5: u32,
}

impl Params {
    fn as_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.p0.to_le_bytes());
        out[4..8].copy_from_slice(&self.p1.to_le_bytes());
        out[8..12].copy_from_slice(&self.p2.to_le_bytes());
        out[12..16].copy_from_slice(&self.p3.to_le_bytes());
        out[16..20].copy_from_slice(&self.f0.to_le_bytes());
        out[20..24].copy_from_slice(&self.f1.to_le_bytes());
        out[24..28].copy_from_slice(&self.p4.to_le_bytes());
        out[28..32].copy_from_slice(&self.p5.to_le_bytes());
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuMatKind {
    Q4K,
    Q6K,
}

struct GpuMat {
    kind: GpuMatKind,
    buf: wgpu::Buffer,
}

struct GpuLayer {
    bg_in_norm: wgpu::BindGroup,
    q_kind: GpuMatKind,
    bg_q: wgpu::BindGroup,
    kv_kind: GpuMatKind,
    bg_kv: wgpu::BindGroup,
    bg_rope: wgpu::BindGroup,
    bg_attn: wgpu::BindGroup,
    o_kind: GpuMatKind,
    bg_o: wgpu::BindGroup,
    bg_post_norm: wgpu::BindGroup,
    gate_kind: GpuMatKind,
    bg_gate: wgpu::BindGroup,
    up_kind: GpuMatKind,
    bg_up: wgpu::BindGroup,
    down_kind: GpuMatKind,
    bg_down: wgpu::BindGroup,
    // Keep weight and KV buffers alive for the lifetime of the layer.
    _buffers: Vec<wgpu::Buffer>,
}

pub struct GpuInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub max_storage_binding: u32,
}

/// Enumerate all hardware wgpu adapters (Vulkan / Metal / DX12) for `--hardware-info`.
pub fn enumerate_adapters_json() -> Value {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12);
    let list: Vec<Value> = adapters
        .into_iter()
        .map(|a| {
            let info = a.get_info();
            let lim = a.limits();
            json!({
                "name": info.name,
                "vendor": info.vendor,
                "device": info.device,
                "device_type": format!("{:?}", info.device_type),
                "backend": format!("{:?}", info.backend),
                "driver": info.driver,
                "max_storage_buffer_binding_size": lim.max_storage_buffer_binding_size,
                "max_buffer_size": lim.max_buffer_size,
                "subgroups": a.features().contains(wgpu::Features::SUBGROUP),
            })
        })
        .collect();
    json!(list)
}

fn select_adapter(preferred: &str) -> Result<wgpu::Adapter, String> {
    let backends = match preferred.to_ascii_lowercase().as_str() {
        "vulkan" => wgpu::Backends::VULKAN,
        "metal" => wgpu::Backends::METAL,
        "dx12" => wgpu::Backends::DX12,
        _ => wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
    };
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends,
        ..Default::default()
    });
    let mut adapters: Vec<wgpu::Adapter> = instance
        .enumerate_adapters(backends)
        .into_iter()
        .filter(|a| {
            let info = a.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return false;
            }
            let low = info.name.to_ascii_lowercase();
            const VIRTUAL: &[&str] = &[
                "microsoft basic render",
                "parsec virtual",
                "vmware",
                "virtualbox",
                "hyper-v",
                "remote display",
                "citrix",
            ];
            !VIRTUAL.iter().any(|m| low.contains(m))
        })
        .collect();
    if adapters.is_empty() {
        return Err("no supported hardware GPU adapter found".into());
    }
    // Prefer DiscreteGpu -> IntegratedGpu (Metal on macOS reports IntegratedGpu).
    // Prefer Metal on Apple Silicon, DX12 on Qualcomm Adreno, and Vulkan on AMD/NVIDIA/Intel.
    adapters.sort_by_key(|a| {
        let info = a.get_info();
        let type_rank = match info.device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            _ => 2,
        };
        let is_adreno = info.name.to_ascii_lowercase().contains("adreno");
        let api_rank = match info.backend {
            wgpu::Backend::Metal => 0,
            wgpu::Backend::Dx12 if is_adreno => 1,
            wgpu::Backend::Vulkan => 1,
            wgpu::Backend::Dx12 => 2,
            _ => 3,
        };
        (type_rank, api_rank)
    });
    Ok(adapters.remove(0))
}

/// Transpose CPU 4-row Tile4Q4K into coalesced GPU row-major GpuBlockQ4K (37 u32s per block).
fn repack_q4k_for_gpu(tiles: &[Tile4Q4K], rows: usize, cols: usize) -> Vec<u32> {
    let n_sb = cols / QK;
    let mut out = vec![0u32; rows * n_sb * 37];
    for g in 0..rows / 4 {
        for sb in 0..n_sb {
            let t = &tiles[g * n_sb + sb];
            for r in 0..4 {
                let dst_base = ((g * 4 + r) * n_sb + sb) * 37;
                for c in 0..4 {
                    for w in 0..8 {
                        let b = &t.qs[c][r][4 * w..4 * w + 4];
                        out[dst_base + c * 8 + w] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
                out[dst_base + 32] = u32::from_le_bytes([t.sc[r][0], t.sc[r][1], t.sc[r][2], t.sc[r][3]]);
                out[dst_base + 33] = u32::from_le_bytes([t.sc[r][4], t.sc[r][5], t.sc[r][6], t.sc[r][7]]);
                out[dst_base + 34] = u32::from_le_bytes([t.m[r][0], t.m[r][1], t.m[r][2], t.m[r][3]]);
                out[dst_base + 35] = u32::from_le_bytes([t.m[r][4], t.m[r][5], t.m[r][6], t.m[r][7]]);
                out[dst_base + 36] = (t.d[r] as u32) | ((t.dmin[r] as u32) << 16);
            }
        }
    }
    out
}

/// Transpose CPU 4-row Tile4Q6K into coalesced GPU row-major GpuBlockQ6K (53 u32s per block).
fn repack_q6k_for_gpu(tiles: &[Tile4Q6K], rows: usize, cols: usize) -> Vec<u32> {
    let n_sb = cols / QK;
    let mut out = vec![0u32; rows * n_sb * 53];
    for g in 0..rows / 4 {
        for sb in 0..n_sb {
            let t = &tiles[g * n_sb + sb];
            for r in 0..4 {
                let dst_base = ((g * 4 + r) * n_sb + sb) * 53;
                for c in 0..4 {
                    for w in 0..8 {
                        let b = &t.ql[c][r][4 * w..4 * w + 4];
                        out[dst_base + c * 8 + w] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
                for h in 0..2 {
                    for w in 0..8 {
                        let b = &t.qh[h][r][4 * w..4 * w + 4];
                        out[dst_base + 32 + h * 8 + w] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    }
                }
                for s in 0..4 {
                    let b = &t.sc[r][4 * s..4 * s + 4];
                    out[dst_base + 48 + s] = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
                out[dst_base + 52] = t.d[r].to_bits();
            }
        }
    }
    out
}

fn u32_as_bytes(slice: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), std::mem::size_of_val(slice)) }
}

pub struct GpuDecoder {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: GpuInfo,
    h: usize,
    m: usize,
    dim: usize,
    heads: usize,
    kv: usize,
    vocab: usize,
    limit: usize,
    eps: f32,
    pos: usize,
    cached_tokens: Vec<usize>,
    chunk_tokens: usize,

    // Pipelines
    p_embed: wgpu::ComputePipeline,
    p_rmsnorm: wgpu::ComputePipeline,
    p_gemv_q4k: wgpu::ComputePipeline,
    p_gemv_q6k: wgpu::ComputePipeline,
    p_gemm_q4k: wgpu::ComputePipeline,
    p_gemm_q6k: wgpu::ComputePipeline,
    p_rope_cache: wgpu::ComputePipeline,
    p_attn: wgpu::ComputePipeline,
    p_silu_mul: wgpu::ComputePipeline,
    p_argmax1: wgpu::ComputePipeline,
    p_argmax2: wgpu::ComputePipeline,

    // Shared runtime buffers & bind groups
    params_buf: wgpu::Buffer,
    param_staging: Vec<u8>,
    tok_id_buf: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    logits_readback: wgpu::Buffer,
    argmax_out_buf: wgpu::Buffer,
    argmax_readback: wgpu::Buffer,

    bg_embed: wgpu::BindGroup,
    bg_silu: wgpu::BindGroup,
    bg_final_norm: wgpu::BindGroup,
    head_kind: GpuMatKind,
    bg_head: wgpu::BindGroup,
    bg_argmax1: wgpu::BindGroup,
    bg_argmax2: wgpu::BindGroup,

    layers: Vec<GpuLayer>,
    _keep_buffers: Vec<wgpu::Buffer>,
}

impl GpuDecoder {
    pub fn load_prawnq(path: &Path, limit: usize, preferred_backend: &str) -> Result<Self, String> {
        let adapter = select_adapter(preferred_backend)?;
        let ainfo = adapter.get_info();
        let alim = adapter.limits();
        if alim.max_storage_buffer_binding_size < 256 * 1024 * 1024 {
            return Err(format!(
                "GPU max_storage_buffer_binding_size ({} MiB) too small",
                alim.max_storage_buffer_binding_size / (1024 * 1024)
            ));
        }

        let req_limits = wgpu::Limits {
            max_storage_buffer_binding_size: alim.max_storage_buffer_binding_size,
            max_buffer_size: alim.max_buffer_size,
            max_compute_workgroup_storage_size: alim.max_compute_workgroup_storage_size.min(32768),
            max_compute_invocations_per_workgroup: 256,
            max_compute_workgroup_size_x: 256,
            ..wgpu::Limits::downlevel_defaults()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("prawn-gpu"),
            required_features: wgpu::Features::empty(),
            required_limits: req_limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| format!("GPU device init failed: {e}"))?;

        let info = GpuInfo {
            name: ainfo.name.clone(),
            backend: format!("{:?}", ainfo.backend),
            device_type: format!("{:?}", ainfo.device_type),
            max_storage_binding: alim.max_storage_buffer_binding_size,
        };

        // Respect resource budget: smaller prefill chunks on mobile/integrated GPUs or quiet mode
        // so Windows DWM / macOS WindowServer display frames stay smooth at 60-144 Hz!
        let default_chunk = if ainfo.device_type == wgpu::DeviceType::IntegratedGpu
            || std::env::var("PRAWN_BUDGET")
                .map(|v| v.eq_ignore_ascii_case("quiet"))
                .unwrap_or(false)
        {
            16
        } else {
            MAX_CHUNK
        };
        let chunk_tokens = std::env::var("PRAWN_GPU_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(default_chunk)
            .clamp(1, MAX_CHUNK);

        // Compile shaders once.
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("prawn-q4km-shaders"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prawn-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(32),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prawn-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let make_pipe = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let p_embed = make_pipe("embed_q8");
        let p_rmsnorm = make_pipe("rmsnorm");
        let p_gemv_q4k = make_pipe("gemv_q4k");
        let p_gemv_q6k = make_pipe("gemv_q6k");
        let p_gemm_q4k = make_pipe("gemm_q4k");
        let p_gemm_q6k = make_pipe("gemm_q6k");
        let p_rope_cache = make_pipe("rope_and_cache");
        let p_attn = make_pipe("gqa_attention");
        let p_silu_mul = make_pipe("silu_mul");
        let p_argmax1 = make_pipe("argmax_pass1");
        let p_argmax2 = make_pipe("argmax_pass2");

        // Parse .prawnq v2 header & stream tensors directly into VRAM!
        let err = |e: std::io::Error| e.to_string();
        let file = File::open(path).map_err(err)?;
        let file_len = file.metadata().map_err(err)?.len();
        let mut r = BufReader::with_capacity(4 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(err)?;
        if &magic != PRAWNQ_MAGIC {
            return Err("invalid .prawnq magic".into());
        }
        let mut hlen_buf = [0u8; 8];
        r.read_exact(&mut hlen_buf).map_err(err)?;
        let hlen = u64::from_le_bytes(hlen_buf);
        let mut hbytes = vec![0u8; hlen as usize];
        r.read_exact(&mut hbytes).map_err(err)?;
        let header: Value = serde_json::from_slice(&hbytes).map_err(|e| e.to_string())?;
        if header["format_version"] != 2 {
            return Err("unsupported .prawnq format version".into());
        }
        let c = &header["config"];
        let get_u = |k: &str| c[k].as_u64().ok_or_else(|| format!("missing {k}")).map(|v| v as usize);
        let h = get_u("hidden_size")?;
        let dim = get_u("head_dim")?;
        let m = get_u("intermediate_size")?;
        let heads = get_u("num_attention_heads")?;
        let kv_heads = get_u("num_key_value_heads")?;
        let kv = kv_heads * dim;
        let vocab = get_u("vocab_size")?;
        let n_layers = get_u("num_hidden_layers")?;
        let eps = c["rms_norm_eps"].as_f64().ok_or("missing eps")? as f32;
        let rope_theta = c["rope_theta"].as_f64().ok_or("missing rope_theta")? as f32;
        if dim > 128 || !dim.is_multiple_of(2) || !h.is_multiple_of(QK) || !m.is_multiple_of(QK) {
            return Err("unsupported model geometry for GPU backend".into());
        }

        let payload_start = 16 + hlen;
        let tensors = header["tensors"].as_object().ok_or("missing tensors")?;

        let mut read_entry = |name: &str| -> Result<(String, usize, usize, Vec<u8>), String> {
            let meta = tensors.get(name).ok_or_else(|| format!("missing {name}"))?;
            let kind = meta["kind"].as_str().ok_or("bad kind")?.to_string();
            let rows = meta["rows"].as_u64().ok_or("bad rows")? as usize;
            let cols = meta["cols"].as_u64().ok_or("bad cols")? as usize;
            let off = meta["offset"].as_u64().ok_or("bad offset")?;
            let bytes = meta["bytes"].as_u64().ok_or("bad bytes")? as usize;
            if payload_start + off + bytes as u64 > file_len {
                return Err(format!("out of bounds {name}"));
            }
            r.seek(SeekFrom::Start(payload_start + off)).map_err(err)?;
            let mut buf = vec![0u8; bytes];
            r.read_exact(&mut buf).map_err(err)?;
            Ok((kind, rows, cols, buf))
        };

        let make_storage = |label: &str, size: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16) as u64,
                usage,
                mapped_at_creation: false,
            })
        };

        let params_buf = make_storage(
            "params",
            MAX_DISPATCHES_PER_SUBMIT * PARAM_ALIGN,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let dummy_ro = make_storage("dummy_ro", 16, wgpu::BufferUsages::STORAGE);
        let dummy_aux = make_storage("dummy_aux", 16, wgpu::BufferUsages::STORAGE);
        let tok_id_buf = make_storage(
            "tok_ids",
            MAX_CHUNK * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let x_buf = make_storage(
            "x",
            MAX_CHUNK * h * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let y_buf = make_storage("y", MAX_CHUNK * h * 4, wgpu::BufferUsages::STORAGE);
        let q_buf = make_storage("q", MAX_CHUNK * h * 4, wgpu::BufferUsages::STORAGE);
        let kv_buf = make_storage("kv", MAX_CHUNK * 2 * kv * 4, wgpu::BufferUsages::STORAGE);
        let attn_buf = make_storage("attn", MAX_CHUNK * h * 4, wgpu::BufferUsages::STORAGE);
        let gate_buf = make_storage("gate", MAX_CHUNK * m * 4, wgpu::BufferUsages::STORAGE);
        let up_buf = make_storage("up", MAX_CHUNK * m * 4, wgpu::BufferUsages::STORAGE);
        let logits_buf = make_storage(
            "logits",
            MAX_SPEC_TOKENS * vocab * 4,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let logits_readback = make_storage(
            "logits_rb",
            vocab * 4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let am_val_buf = make_storage("am_val", MAX_SPEC_TOKENS * 256 * 4, wgpu::BufferUsages::STORAGE);
        let am_idx_buf = make_storage("am_idx", MAX_SPEC_TOKENS * 256 * 4, wgpu::BufferUsages::STORAGE);
        let argmax_out_buf = make_storage(
            "argmax_out",
            (MAX_SPEC_TOKENS * 4).max(16),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let argmax_readback = make_storage(
            "argmax_rb",
            (MAX_SPEC_TOKENS * 4).max(16),
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );

        let freqs: Vec<u32> = (0..dim / 2)
            .map(|i| rope_theta.powf(2.0 * i as f32 / dim as f32).to_bits())
            .collect();
        let freq_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("freqs"),
            contents: u32_as_bytes(&freqs),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let make_bg = |a: &wgpu::Buffer, b: &wgpu::Buffer, out: &wgpu::Buffer, aux: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &params_buf,
                            offset: 0,
                            size: wgpu::BufferSize::new(32),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: out.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: aux.as_entire_binding() },
                ],
            })
        };

        let upload_mat = |name: &str, kind: &str, rows: usize, cols: usize, raw: &[u8]| -> Result<GpuMat, String> {
            let qw = QuantWeights::from_bytes(kind, raw)?;
            let (mkind, words) = match qw {
                QuantWeights::Q4K(tiles) => (GpuMatKind::Q4K, repack_q4k_for_gpu(&tiles, rows, cols)),
                QuantWeights::Q6K(tiles) => (GpuMatKind::Q6K, repack_q6k_for_gpu(&tiles, rows, cols)),
                QuantWeights::Q5K(_) => return Err("GPU backend supports Q4KM (Q4K+Q6K) checkpoints".into()),
            };
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: u32_as_bytes(&words),
                usage: wgpu::BufferUsages::STORAGE,
            });
            Ok(GpuMat { kind: mkind, buf })
        };

        let upload_norm = |name: &str, raw: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(name),
                contents: raw,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };

        // Upload embeddings (Q8_0 as-is!)
        let (ekind, _, _, ebuf) = read_entry("model.embed_tokens")?;
        if ekind != "q8_0" {
            return Err("GPU backend expects q8_0 embed_tokens".into());
        }
        let embed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("embed_tokens"),
            contents: &ebuf,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bg_embed = make_bg(&embed_buf, &y_buf, &x_buf, &tok_id_buf);

        let (_, _, _, norm_raw) = read_entry("model.norm")?;
        let final_norm_buf = upload_norm("model.norm", &norm_raw);
        let bg_final_norm = make_bg(&final_norm_buf, &x_buf, &y_buf, &dummy_aux);

        let (hkind, hrows, hcols, hraw) = read_entry("lm_head")?;
        let head_mat = upload_mat("lm_head", &hkind, hrows, hcols, &hraw)?;
        let head_kind = head_mat.kind;
        let bg_head = make_bg(&head_mat.buf, &y_buf, &logits_buf, &dummy_aux);

        let bg_silu = make_bg(&dummy_ro, &up_buf, &gate_buf, &dummy_aux);
        let bg_argmax1 = make_bg(&dummy_ro, &logits_buf, &am_val_buf, &am_idx_buf);
        let bg_argmax2 = make_bg(&am_idx_buf, &am_val_buf, &y_buf, &argmax_out_buf);

        let mut layers = Vec::with_capacity(n_layers);
        let kv_cache_bytes = limit * kv * 2 * 2; // K + V in FP16 (2 bytes each)
        for i in 0..n_layers {
            let (_, _, _, in_raw) = read_entry(&format!("model.layers.{i}.input_layernorm"))?;
            let (_, _, _, post_raw) = read_entry(&format!("model.layers.{i}.post_attention_layernorm"))?;
            let in_norm_buf = upload_norm("in_norm", &in_raw);
            let post_norm_buf = upload_norm("post_norm", &post_raw);

            let (qk, qr, qc, qraw) = read_entry(&format!("model.layers.{i}.self_attn.q_proj"))?;
            let q_mat = upload_mat("q", &qk, qr, qc, &qraw)?;
            let (kvk, kvr, kvc, kvraw) = read_entry(&format!("model.layers.{i}.self_attn.kv_proj"))?;
            let kv_mat = upload_mat("kv", &kvk, kvr, kvc, &kvraw)?;
            let (ok, or, oc, oraw) = read_entry(&format!("model.layers.{i}.self_attn.o_proj"))?;
            let o_mat = upload_mat("o", &ok, or, oc, &oraw)?;
            let (gk, gr, gc, graw) = read_entry(&format!("model.layers.{i}.mlp.gate_proj"))?;
            let gate_mat = upload_mat("gate", &gk, gr, gc, &graw)?;
            let (uk, ur, uc, uraw) = read_entry(&format!("model.layers.{i}.mlp.up_proj"))?;
            let up_mat = upload_mat("up", &uk, ur, uc, &uraw)?;
            let (dk, dr, dc, draw) = read_entry(&format!("model.layers.{i}.mlp.down_proj"))?;
            let down_mat = upload_mat("down", &dk, dr, dc, &draw)?;

            let kv_cache_buf = make_storage("kv_cache", kv_cache_bytes, wgpu::BufferUsages::STORAGE);

            let bg_in_norm = make_bg(&in_norm_buf, &x_buf, &y_buf, &dummy_aux);
            let bg_q = make_bg(&q_mat.buf, &y_buf, &q_buf, &dummy_aux);
            let bg_kv = make_bg(&kv_mat.buf, &y_buf, &kv_buf, &dummy_aux);
            let bg_rope = make_bg(&freq_buf, &kv_buf, &q_buf, &kv_cache_buf);
            let bg_attn = make_bg(&kv_cache_buf, &q_buf, &attn_buf, &dummy_aux);
            let bg_o = make_bg(&o_mat.buf, &attn_buf, &x_buf, &dummy_aux);
            let bg_post_norm = make_bg(&post_norm_buf, &x_buf, &y_buf, &dummy_aux);
            let bg_gate = make_bg(&gate_mat.buf, &y_buf, &gate_buf, &dummy_aux);
            let bg_up = make_bg(&up_mat.buf, &y_buf, &up_buf, &dummy_aux);
            let bg_down = make_bg(&down_mat.buf, &gate_buf, &x_buf, &dummy_aux);

            layers.push(GpuLayer {
                bg_in_norm,
                q_kind: q_mat.kind,
                bg_q,
                kv_kind: kv_mat.kind,
                bg_kv,
                bg_rope,
                bg_attn,
                o_kind: o_mat.kind,
                bg_o,
                bg_post_norm,
                gate_kind: gate_mat.kind,
                bg_gate,
                up_kind: up_mat.kind,
                bg_up,
                down_kind: down_mat.kind,
                bg_down,
                _buffers: vec![
                    in_norm_buf,
                    post_norm_buf,
                    q_mat.buf,
                    kv_mat.buf,
                    o_mat.buf,
                    gate_mat.buf,
                    up_mat.buf,
                    down_mat.buf,
                    kv_cache_buf,
                ],
            });
        }

        let _keep_buffers = vec![
            dummy_ro,
            dummy_aux,
            x_buf,
            y_buf,
            q_buf,
            kv_buf,
            attn_buf,
            gate_buf,
            up_buf,
            am_val_buf,
            am_idx_buf,
            freq_buf,
            embed_buf,
            final_norm_buf,
            head_mat.buf,
        ];

        Ok(Self {
            device,
            queue,
            info,
            h,
            m,
            dim,
            heads,
            kv,
            vocab,
            limit,
            eps,
            pos: 0,
            cached_tokens: Vec::new(),
            chunk_tokens,
            p_embed,
            p_rmsnorm,
            p_gemv_q4k,
            p_gemv_q6k,
            p_gemm_q4k,
            p_gemm_q6k,
            p_rope_cache,
            p_attn,
            p_silu_mul,
            p_argmax1,
            p_argmax2,
            params_buf,
            param_staging: vec![0u8; MAX_DISPATCHES_PER_SUBMIT * PARAM_ALIGN],
            tok_id_buf,
            logits_buf,
            logits_readback,
            argmax_out_buf,
            argmax_readback,
            bg_embed,
            bg_silu,
            bg_final_norm,
            head_kind,
            bg_head,
            bg_argmax1,
            bg_argmax2,
            layers,
            _keep_buffers,
        })
    }

    pub fn info(&self) -> &GpuInfo {
        &self.info
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.cached_tokens.clear();
    }

    fn retain_prefix(&mut self, ids: &[usize]) -> usize {
        let common = self
            .cached_tokens
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = common.min(ids.len().saturating_sub(1));
        if keep < self.pos {
            self.pos = keep;
            self.cached_tokens.truncate(keep);
        }
        keep
    }

    /// Run a chunk of `1..=chunk_tokens` tokens in ONE GPU command buffer.
    /// `head_count`: 0 (prefill interior), 1 (last token), or `batch` (speculative verify ALL `K <= MAX_SPEC_TOKENS` tokens!).
    fn run_chunk_head(
        &mut self,
        tokens: &[usize],
        head_count: usize,
        want_argmax: bool,
    ) -> Result<Vec<usize>, String> {
        let batch = tokens.len();
        if batch == 0
            || batch > MAX_CHUNK
            || head_count > batch
            || head_count > MAX_SPEC_TOKENS
            || self.pos + batch > self.limit
        {
            return Err("invalid GPU chunk or context full".into());
        }
        let ids_u32: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        self.queue.write_buffer(&self.tok_id_buf, 0, u32_as_bytes(&ids_u32));

        // Record all dispatch parameters into contiguous staging buffer first!
        let mut p_idx = 0usize;
        let mut push_param = |p: Params| -> u32 {
            let off = p_idx * PARAM_ALIGN;
            self.param_staging[off..off + 32].copy_from_slice(&p.as_bytes());
            p_idx += 1;
            off as u32
        };

        let h = self.h as u32;
        let m = self.m as u32;
        let kv = self.kv as u32;
        let dim = self.dim as u32;
        let heads = self.heads as u32;
        let kv_heads = kv / dim;
        let base_pos = self.pos as u32;
        let limit = self.limit as u32;
        let batch_u = batch as u32;
        let head_u = head_count as u32;
        let head_tok_off = (batch - head_count.max(1)) as u32;
        let inv_sqrt_d = (self.dim as f32).sqrt().recip();

        let off_embed = push_param(Params { p0: h, p1: batch_u, ..Default::default() });
        let off_norm = push_param(Params { p0: h, p1: 0, f0: self.eps, ..Default::default() });
        let off_final_norm = push_param(Params { p0: h, p1: head_tok_off, f0: self.eps, ..Default::default() });
        let off_q = push_param(Params { p0: h, p1: h, p2: 0, p3: batch_u, ..Default::default() });
        let off_kv = push_param(Params { p0: 2 * kv, p1: h, p2: 0, p3: batch_u, ..Default::default() });
        let off_rope = push_param(Params { p0: h, p1: kv, p2: dim, p3: base_pos, p4: limit, p5: batch_u, ..Default::default() });
        let off_attn = push_param(Params { p0: h, p1: kv, p2: dim, p3: base_pos, p4: limit, f0: inv_sqrt_d, ..Default::default() });
        let off_o = push_param(Params { p0: h, p1: h, p2: 1, p3: batch_u, ..Default::default() });
        let off_gate = push_param(Params { p0: m, p1: h, p2: 0, p3: batch_u, ..Default::default() });
        let off_up = push_param(Params { p0: m, p1: h, p2: 0, p3: batch_u, ..Default::default() });
        let off_silu = push_param(Params { p0: batch_u * m, ..Default::default() });
        let off_down = push_param(Params { p0: h, p1: m, p2: 1, p3: batch_u, ..Default::default() });
        let off_head = push_param(Params { p0: self.vocab as u32, p1: h, p2: 0, p3: head_u.max(1), ..Default::default() });
        let off_am1 = push_param(Params { p0: self.vocab as u32, ..Default::default() });
        let off_am2 = push_param(Params::default());

        self.queue
            .write_buffer(&self.params_buf, 0, &self.param_staging[..p_idx * PARAM_ALIGN]);

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("prawn-step"),
        });

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prawn-forward"),
                timestamp_writes: None,
            });
            // 1. Embedding lookup
            pass.set_pipeline(&self.p_embed);
            pass.set_bind_group(0, &self.bg_embed, &[off_embed]);
            pass.dispatch_workgroups(h / 32, batch_u, 1);

            let is_decode = batch == 1;
            let p_q4 = if is_decode { &self.p_gemv_q4k } else { &self.p_gemm_q4k };
            let p_q6 = if is_decode { &self.p_gemv_q6k } else { &self.p_gemm_q6k };
            let gemm_y = if is_decode { 1 } else { batch_u.div_ceil(4) };

            for layer in &self.layers {
                // Input RMSNorm
                pass.set_pipeline(&self.p_rmsnorm);
                pass.set_bind_group(0, &layer.bg_in_norm, &[off_norm]);
                pass.dispatch_workgroups(batch_u, 1, 1);

                // Q projection
                pass.set_pipeline(if layer.q_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_q, &[off_q]);
                pass.dispatch_workgroups(h / 4, gemm_y, 1);

                // KV projection
                pass.set_pipeline(if layer.kv_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_kv, &[off_kv]);
                pass.dispatch_workgroups((2 * kv) / 4, gemm_y, 1);

                // RoPE + FP16 KV cache append
                pass.set_pipeline(&self.p_rope_cache);
                pass.set_bind_group(0, &layer.bg_rope, &[off_rope]);
                pass.dispatch_workgroups(heads + kv_heads, batch_u, 1);

                // Tiled 256-pos parallel FlashAttention
                pass.set_pipeline(&self.p_attn);
                pass.set_bind_group(0, &layer.bg_attn, &[off_attn]);
                pass.dispatch_workgroups(heads, batch_u, 1);

                // O projection + residual add into x_buf
                pass.set_pipeline(if layer.o_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_o, &[off_o]);
                pass.dispatch_workgroups(h / 4, gemm_y, 1);

                // Post RMSNorm
                pass.set_pipeline(&self.p_rmsnorm);
                pass.set_bind_group(0, &layer.bg_post_norm, &[off_norm]);
                pass.dispatch_workgroups(batch_u, 1, 1);

                // Gate & Up projections
                pass.set_pipeline(if layer.gate_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_gate, &[off_gate]);
                pass.dispatch_workgroups(m / 4, gemm_y, 1);

                pass.set_pipeline(if layer.up_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_up, &[off_up]);
                pass.dispatch_workgroups(m / 4, gemm_y, 1);

                // SiLU(gate) * up
                pass.set_pipeline(&self.p_silu_mul);
                pass.set_bind_group(0, &self.bg_silu, &[off_silu]);
                pass.dispatch_workgroups((batch_u * m).div_ceil(256), 1, 1);

                // Down projection + residual add into x_buf
                pass.set_pipeline(if layer.down_kind == GpuMatKind::Q4K { p_q4 } else { p_q6 });
                pass.set_bind_group(0, &layer.bg_down, &[off_down]);
                pass.dispatch_workgroups(h / 4, gemm_y, 1);
            }
        }

        if head_count > 0 {
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("prawn-head"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.p_rmsnorm);
                pass.set_bind_group(0, &self.bg_final_norm, &[off_final_norm]);
                pass.dispatch_workgroups(head_u, 1, 1);

                if head_count == 1 {
                    pass.set_pipeline(if self.head_kind == GpuMatKind::Q4K {
                        &self.p_gemv_q4k
                    } else {
                        &self.p_gemv_q6k
                    });
                    pass.set_bind_group(0, &self.bg_head, &[off_head]);
                    pass.dispatch_workgroups((self.vocab / 4) as u32, 1, 1);
                } else {
                    pass.set_pipeline(if self.head_kind == GpuMatKind::Q4K {
                        &self.p_gemm_q4k
                    } else {
                        &self.p_gemm_q6k
                    });
                    pass.set_bind_group(0, &self.bg_head, &[off_head]);
                    pass.dispatch_workgroups((self.vocab / 4) as u32, head_u.div_ceil(4), 1);
                }

                if want_argmax {
                    pass.set_pipeline(&self.p_argmax1);
                    pass.set_bind_group(0, &self.bg_argmax1, &[off_am1]);
                    pass.dispatch_workgroups(256, head_u, 1);

                    pass.set_pipeline(&self.p_argmax2);
                    pass.set_bind_group(0, &self.bg_argmax2, &[off_am2]);
                    pass.dispatch_workgroups(1, head_u, 1);
                }
            }
            if want_argmax {
                enc.copy_buffer_to_buffer(
                    &self.argmax_out_buf,
                    0,
                    &self.argmax_readback,
                    0,
                    (head_count * 4) as u64,
                );
            } else {
                enc.copy_buffer_to_buffer(
                    &self.logits_buf,
                    0,
                    &self.logits_readback,
                    0,
                    (self.vocab * 4) as u64,
                );
            }
        }

        self.queue.submit(Some(enc.finish()));
        self.pos += batch;
        self.cached_tokens.extend_from_slice(tokens);

        if head_count > 0 && want_argmax {
            let byte_len = (head_count * 4) as u64;
            let slice = self.argmax_readback.slice(0..byte_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = self.device.poll(wgpu::PollType::Wait);
            rx.recv()
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            let data = slice.get_mapped_range();
            let mut ids = Vec::with_capacity(head_count);
            for chunk in data.chunks_exact(4) {
                ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize);
            }
            drop(data);
            self.argmax_readback.unmap();
            Ok(ids)
        } else {
            let _ = self.device.poll(wgpu::PollType::Wait);
            Ok(Vec::new())
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn rewind(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
            self.cached_tokens.truncate(new_pos);
        }
    }

    /// Chunked prefill returning greedy next token ID with 4-byte GPU readback!
    pub fn prefill_argmax(&mut self, ids: &[usize]) -> Result<usize, String> {
        if ids.is_empty() || ids.len() > self.limit || ids.iter().any(|&id| id >= self.vocab) {
            return Err("invalid prompt".into());
        }
        let keep = self.retain_prefix(ids);
        let remaining = &ids[keep..];
        let chunks: Vec<&[usize]> = remaining.chunks(self.chunk_tokens).collect();
        let last_idx = chunks.len() - 1;
        let mut next_id = 0usize;
        for (i, chunk) in chunks.into_iter().enumerate() {
            let is_last = i == last_idx;
            let res = self.run_chunk_head(chunk, usize::from(is_last), true)?;
            if let Some(&id) = res.first() {
                next_id = id;
            }
        }
        Ok(next_id)
    }

    /// Single decode step returning greedy next token ID with 4-byte GPU readback!
    pub fn step_argmax(&mut self, id: usize) -> Result<usize, String> {
        self.run_chunk_head(&[id], 1, true)?
            .into_iter()
            .next()
            .ok_or_else(|| "missing argmax".into())
    }

    /// Speculative multi-token verification: runs `1..=MAX_SPEC_TOKENS` tokens in ONE GPU pass
    /// (reading weights ONCE!) and returns the exact greedy argmax prediction for every position!
    pub fn verify_argmax(&mut self, tokens: &[usize]) -> Result<Vec<usize>, String> {
        if tokens.is_empty() || tokens.len() > MAX_SPEC_TOKENS {
            return Err("invalid speculative batch size".into());
        }
        self.run_chunk_head(tokens, tokens.len(), true)
    }

    /// Single step returning full vocabulary f32 logits (for quality/KL-div verification!).
    pub fn step_logits(&mut self, id: usize) -> Result<Vec<f32>, String> {
        self.run_chunk_head(&[id], 1, false)?;
        let byte_len = (self.vocab * 4) as u64;
        let slice = self.logits_readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::Wait);
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let data = slice.get_mapped_range();
        let mut out = vec![0.0f32; self.vocab];
        for (dst, chunk) in out.iter_mut().zip(data.chunks_exact(4)) {
            *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        drop(data);
        self.logits_readback.unmap();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::Decoder;
    use crate::quant::QuantProfile;

    #[test]
    fn gpu_matches_cpu_on_synthetic_prawnq() {
        let tmp = std::env::temp_dir().join(format!("prawn_gpu_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let (h, d, m, heads, groups, vocab) = (256, 64, 256, 4, 2, 64);
        let kv = groups * d;
        let cfg = json!({
            "model_type": "llama",
            "hidden_act": "silu",
            "hidden_size": h,
            "head_dim": d,
            "intermediate_size": m,
            "num_attention_heads": heads,
            "num_key_value_heads": groups,
            "vocab_size": vocab,
            "max_position_embeddings": 128,
            "num_hidden_layers": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000,
            "tie_word_embeddings": false
        });
        std::fs::write(tmp.join("config.json"), cfg.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut data = Vec::<u8>::new();
        let mut seed = 987654321u64;
        let mut next_f32 = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / (1u32 << 24) as f32 - 0.5) * 0.12
        };
        let mut add = |name: &str, shape: &[usize], is_norm: bool| {
            let count: usize = shape.iter().product();
            let start = data.len();
            for _ in 0..count {
                let val = if is_norm { 1.0 } else { next_f32() };
                data.extend_from_slice(&((val.to_bits() >> 16) as u16).to_le_bytes());
            }
            header.insert(
                format!("{name}.weight"),
                json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        };
        add("model.embed_tokens", &[vocab, h], false);
        add("lm_head", &[vocab, h], false);
        add("model.norm", &[h], true);
        for i in 0..2 {
            add(&format!("model.layers.{i}.input_layernorm"), &[h], true);
            add(&format!("model.layers.{i}.post_attention_layernorm"), &[h], true);
            add(&format!("model.layers.{i}.self_attn.q_proj"), &[h, h], false);
            add(&format!("model.layers.{i}.self_attn.k_proj"), &[kv, h], false);
            add(&format!("model.layers.{i}.self_attn.v_proj"), &[kv, h], false);
            add(&format!("model.layers.{i}.self_attn.o_proj"), &[h, h], false);
            add(&format!("model.layers.{i}.mlp.gate_proj"), &[m, h], false);
            add(&format!("model.layers.{i}.mlp.up_proj"), &[m, h], false);
            add(&format!("model.layers.{i}.mlp.down_proj"), &[h, m], false);
        }
        let mut meta = serde_json::to_vec(&header).unwrap();
        while !meta.len().is_multiple_of(8) {
            meta.push(b' ');
        }
        let mut st_bytes = Vec::with_capacity(8 + meta.len() + data.len());
        st_bytes.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&meta);
        st_bytes.extend_from_slice(&data);
        std::fs::write(tmp.join("model.safetensors"), &st_bytes).unwrap();

        let prawnq = tmp.join("model.prawnq");
        Decoder::quantize_to_file(&tmp, &prawnq, QuantProfile::Q4KM).unwrap();

        let Ok(mut gpu) = GpuDecoder::load_prawnq(&prawnq, 128, "auto") else {
            let _ = std::fs::remove_dir_all(&tmp);
            return; // Headless CI without GPU skips cleanly.
        };
        let mut cpu = Decoder::load_prawnq(&prawnq, 128).unwrap();
        let prompt = [1usize, 5, 12, 3, 27, 9];
        let mut gpu_logits = vec![];
        let mut cpu_logits = vec![];
        for &id in &prompt {
            gpu_logits = gpu.step_logits(id).unwrap();
            cpu_logits = cpu.step(id).unwrap();
        }
        // Check high cosine similarity & matching argmax (GPU uses exact FP32 activations vs CPU Q8K).
        let dot: f64 = gpu_logits.iter().zip(&cpu_logits).map(|(&a, &b)| a as f64 * b as f64).sum();
        let na: f64 = gpu_logits.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = cpu_logits.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        assert!(cos > 0.995, "GPU vs CPU logit cosine too low: {cos}");

        // Also check chunked prefill_argmax matches sequential step_logits argmax!
        let seq_best = (0..gpu_logits.len())
            .max_by(|&a, &b| gpu_logits[a].total_cmp(&gpu_logits[b]))
            .unwrap();
        gpu.reset();
        let batch_best = gpu.prefill_argmax(&prompt).unwrap();
        assert_eq!(seq_best, batch_best, "GPU chunked prefill argmax diverged from sequential");

        // Verify multi-token speculative `verify_argmax` + `rewind` matches sequential step_argmax bit-for-bit!
        let mut seq_gen = vec![batch_best];
        let mut cur = batch_best;
        for _ in 0..7 {
            cur = gpu.step_argmax(cur).unwrap();
            seq_gen.push(cur);
        }
        // 1) Full-match draft (K=6: [t0, t1, t2, t3, t4, t5] -> predicts [t1..t6])
        gpu.reset();
        let _t0 = gpu.prefill_argmax(&prompt).unwrap();
        let base_pos = gpu.pos();
        let preds_all = gpu.verify_argmax(&seq_gen[0..6]).unwrap();
        assert_eq!(preds_all, seq_gen[1..7], "Speculative verify full-match diverged");

        // 2) Partial-match draft + rewind (mismatch at index 2 -> keep 3 KV entries and continue)
        gpu.reset();
        let _ = gpu.prefill_argmax(&prompt).unwrap();
        let mut bad_draft = seq_gen[0..5].to_vec();
        bad_draft[3] = (bad_draft[3] + 1) % vocab; // corrupt draft[2]
        let preds_part = gpu.verify_argmax(&bad_draft).unwrap();
        assert_eq!(preds_part[0], seq_gen[1]);
        assert_eq!(preds_part[1], seq_gen[2]);
        assert_eq!(preds_part[2], seq_gen[3]); // detects mismatch at bad_draft[3]
        gpu.rewind(base_pos + 3);
        let resumed = gpu.step_argmax(seq_gen[3]).unwrap();
        assert_eq!(resumed, seq_gen[4], "Post-rewind step diverged from sequential");

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
