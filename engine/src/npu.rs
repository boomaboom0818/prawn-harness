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
        let dml = std::path::Path::new(&windir)
            .join("System32")
            .join("DirectML.dll")
            .is_file();
        // Lightweight PnP PCI ID check via Windows Registry isn't required to link winreg;
        // Python hardware analyzer + wgpu probe cover full adapter discovery, while
        // PRAWN_NPU_HINT allows explicit testing on NPU machines.
        if let Ok(hint) = std::env::var("PRAWN_NPU_HINT") {
            return NpuInfo {
                present: true,
                vendor: Some("custom_npu"),
                name: hint,
                runtime_ready: false,
                detail: format!(
                    "DirectML={} — native NPU graph runner pending device validation.",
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
                "DirectML.dll present; no dedicated NPU PCI device claimed.".into()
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
