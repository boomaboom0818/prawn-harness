//! Cross-platform NPU discovery and backend contract.
//!
//! Modern laptop NPUs (AMD Ryzen AI XDNA/XDNA2, Intel Core Ultra AI Boost,
//! Qualcomm Snapdragon X Hexagon) execute static compiled graphs (INT4/W4A16)
//! via DirectML / OpenVINO / VitisAI / QNN rather than arbitrary GPU shaders.
//! This module probes NPU availability cleanly and provides the integration seam
//! for native NPU graph execution without ever faking NPU offload.

use serde_json::{Value, json};

#[derive(Clone, Debug)]
pub struct NpuInfo {
    pub present: bool,
    pub vendor: Option<&'static str>,
    pub name: String,
    pub runtime_ready: bool,
    pub detail: String,
}

pub fn probe_npu() -> NpuInfo {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        return NpuInfo {
            present: true,
            vendor: Some("apple_ane"),
            name: "Apple Neural Engine".into(),
            runtime_ready: false,
            detail: "Metal GPU is primary on Apple Silicon for Q4KM inference.".into(),
        };
    }
    #[cfg(target_os = "windows")]
    {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".into());
        let sys32 = std::path::Path::new(&windir).join("System32");
        let dml = sys32.join("DirectML.dll").is_file();
        let ze = sys32.join("ze_loader.dll").is_file();
        let mut ov_npu = false;
        let repo = sys32.join("DriverStore").join("FileRepository");
        if let Ok(entries) = std::fs::read_dir(&repo) {
            for ent in entries.flatten() {
                let name = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("ovwrapn.inf_")
                    && ent.path().join("openvino_c.dll").is_file()
                    && ent.path().join("openvino_intel_npu_plugin.dll").is_file()
                {
                    ov_npu = true;
                    break;
                }
            }
        }
        if let Ok(hint) = std::env::var("PRAWN_NPU_HINT") {
            return NpuInfo {
                present: true,
                vendor: Some("custom_npu"),
                name: hint,
                runtime_ready: false,
                detail: format!(
                    "DirectML={}, LevelZero={}, OpenVINO_NPU={}",
                    if dml { "present" } else { "absent" },
                    if ze { "present" } else { "absent" },
                    if ov_npu { "present" } else { "absent" }
                ),
            };
        }
        if ov_npu && ze {
            return NpuInfo {
                present: true,
                vendor: Some("intel_ai_boost"),
                name: "Intel AI Boost NPU".into(),
                runtime_ready: false,
                detail: format!(
                    "LevelZero=present, DriverStore OpenVINO NPU=present, DirectML={}",
                    if dml { "present" } else { "absent" }
                ),
            };
        }
        return NpuInfo {
            present: false,
            vendor: None,
            name: String::new(),
            runtime_ready: false,
            detail: if dml {
                "DirectML.dll present; no dedicated NPU runtime detected.".into()
            } else {
                "No NPU runtime detected.".into()
            },
        };
    }
    #[cfg(not(any(
        target_os = "windows",
        all(target_os = "macos", target_arch = "aarch64")
    )))]
    {
        NpuInfo {
            present: false,
            vendor: None,
            name: String::new(),
            runtime_ready: false,
            detail: "No NPU detected.".into(),
        }
    }
}

pub fn npu_info_json() -> Value {
    let info = probe_npu();
    json!({
        "present": info.present,
        "vendor": info.vendor,
        "name": info.name,
        "runtime_ready": info.runtime_ready,
        "detail": info.detail,
    })
}
