"""Cross-platform hardware analysis and resource-aware backend recommendation.

Inspects all GPUs (discrete, mobile, integrated, Apple Silicon), NPUs (AMD XDNA,
Intel AI Boost, Qualcomm Hexagon, Apple ANE), CPU topology, and memory headroom
without double-counting unified memory or starving foreground desktop apps.
"""
import ctypes as c
import os
import platform
import re
import subprocess
import sys
import uuid

MIB = 1024 * 1024
GIB = 1024 * MIB

# Default MiniCPM5-2B Q4KM footprint (weights + FP16 KV cache + scratch).
DEFAULT_MODEL_MIB = 1700
DEFAULT_KV_SCRATCH_MIB = 240

VENDOR_NAMES = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
    0x1414: "microsoft",
    0x106B: "apple",
    0x5143: "qualcomm",
    0x4D4F: "qualcomm",
}

VIRTUAL_SUBSTRINGS = (
    "microsoft basic render",
    "parsec virtual",
    "vmware",
    "virtualbox",
    "hyper-v",
    "remote display",
    "citrix",
)

# Known Windows NPU PCI & ACPI device prefixes and friendly-name markers.
# Covers AMD Ryzen 7040/8040 (XDNA1: 1502) & Ryzen AI 300/400 (XDNA2: 17F0/17F1),
# Intel Core Ultra Series 1/2/3 AI Boost (7D1D Meteor/Arrow, 643E Lunar, AD1D Arrow, B03E Panther),
# and Qualcomm Snapdragon X / X2 Hexagon NPU (ACPI: QCOM0D0A, QCOM0FF0, QCOM104F).
NPU_SIGNATURES = (
    ("amd_xdna2", "AMD Ryzen AI XDNA2 NPU", ("ven_1022&dev_17f0", "ven_1022&dev_17f1", "xdna2", "xdna 2")),
    ("amd_xdna", "AMD Ryzen AI XDNA NPU", ("ven_1022&dev_1502", "xdna", "ipu device", "amd npu", "npu compute accelerator")),
    ("intel_ai_boost", "Intel AI Boost NPU", ("ven_8086&dev_7d1d", "ven_8086&dev_ad1d", "ven_8086&dev_643e", "ven_8086&dev_b03e", "ai boost", "intel(r) npu")),
    ("qualcomm_hexagon", "Qualcomm Hexagon NPU", ("ven_qcom&dev_0d0a", "ven_qcom&dev_0ff0", "ven_qcom&dev_104f", "qcom0d0a", "qcom0ff0", "qcom104f", "hexagon", "qualcomm npu")),
)

# Intel Core Ultra integrated GPU PCI device IDs (Meteor/Lunar/Arrow/Panther Lake) that may
# surface generically as "Intel(R) Graphics" or "Intel(R) Arc(TM) ..." depending on driver build.
INTEL_CAPABLE_IGPU_DEVS = {
    0x7D55, 0x7D45, 0x7D51, 0x7D41,  # Meteor Lake & Arrow Lake-H/U Arc/Xe-LPG
    0x64A0, 0x64B0, 0x6420,          # Lunar Lake Arc 140V / 130V (Xe2)
    0xB080, 0xB081, 0xB082, 0xB090,  # Panther Lake Arc B390 / B370 (Xe3)
}


def _parse_macos_vm_stat(text):
    """Parse macOS `vm_stat` output and return reclaimable/available bytes."""
    if not text:
        return 0
    page_size = 16384
    m = re.search(r"page size of (\d+) bytes", text)
    if m:
        page_size = int(m.group(1))
    avail_pages = 0
    for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        km = re.search(rf"{re.escape(key)}:\s+(\d+)", text)
        if km:
            avail_pages += int(km.group(1))
    return avail_pages * page_size


def _memory_info():
    if sys.platform == "darwin":
        total = 0
        avail = 0
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], timeout=2)
            total = int(out.strip())
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            vm_out = subprocess.check_output(["vm_stat"], timeout=2, text=True)
            avail = _parse_macos_vm_stat(vm_out)
        except (OSError, ValueError, subprocess.SubprocessError):
            avail = 0
        if avail <= 0:
            try:
                lib = c.CDLL("/usr/lib/libSystem.B.dylib")
                lib.os_proc_available_memory.restype = c.c_uint64
                avail = int(lib.os_proc_available_memory())
            except (OSError, AttributeError):
                avail = 0
        if avail <= 0:
            avail = total // 2
        if total > 0:
            avail = min(avail, total)
        return total or avail, avail
    if os.name == "nt":
        class Memory(c.Structure):
            _fields_ = [
                ("length", c.c_uint), ("load", c.c_uint), ("total", c.c_uint64),
                ("available", c.c_uint64), ("rest", c.c_uint64 * 5),
            ]
        info = Memory()
        info.length = c.sizeof(info)
        if not c.windll.kernel32.GlobalMemoryStatusEx(c.byref(info)):
            raise OSError("Cannot read available RAM")
        return int(info.total), int(info.available)
    # Linux fallback via /proc/meminfo
    total = avail = 0
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    return total, avail


def available_ram():
    """Return available system RAM in bytes."""
    return _memory_info()[1]


def total_ram():
    """Return total installed system RAM in bytes."""
    return _memory_info()[0]


def _is_virtual_gpu(name, vendor_id):
    low = (name or "").lower()
    if vendor_id == 0x1414:
        return True
    return any(marker in low for marker in VIRTUAL_SUBSTRINGS)


def _classify_gpu(name, vendor_id, dedicated_mib):
    low = (name or "").lower()
    vendor = VENDOR_NAMES.get(vendor_id, "unknown")
    if vendor == "apple" or "apple m" in low:
        return "apple_silicon"
    # Discrete GPUs generally expose >= 1.5 GiB dedicated VRAM (RTX 3050=4GB, 4050=6GB,
    # 5050/5060/RX 7600/9060=8GB, Arc B580=12GB, RTX 5070/5080/RX 9070=12-16GB).
    if dedicated_mib >= 1536:
        mobile_tags = (
            "laptop", "mobile", "max-q", "m ",
            "6500m", "6600m", "7600m", "7700m", "7600s", "7700s",
            "a350m", "a370m", "a550m", "a730m", "a770m",
            "2050", "3050", "4050", "1650",
        )
        if any(tag in low for tag in mobile_tags):
            return "mobile_gpu"
        return "desktop_gpu"
    return "integrated_gpu"


def enumerate_gpus():
    """Enumerate all hardware GPUs (skipping virtual/software renderers and duplicate LUIDs)."""
    gpus = []
    if sys.platform == "darwin":
        if platform.machine().lower() in ("arm64", "aarch64"):
            tot_mib = total_ram() // MIB
            avail_mib = available_ram() // MIB
            gpu_name = "Apple Silicon GPU"
            try:
                brand = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"], timeout=2, text=True
                ).strip()
                if brand:
                    gpu_name = f"{brand} GPU" if "gpu" not in brand.lower() else brand
            except (OSError, subprocess.SubprocessError):
                pass
            gpus.append({
                "name": gpu_name,
                "vendor": "apple",
                "kind": "apple_silicon",
                "dedicated_mib": tot_mib,
                "available_vram_mib": avail_mib,
                "shared_mib": tot_mib,
                "api": "metal",
                "unified_memory": True,
            })
        return gpus

    if os.name != "nt":
        return gpus

    ptr = c.c_void_p

    def call(obj, slot, *types):
        table = c.cast(obj, c.POINTER(c.POINTER(ptr))).contents
        return c.WINFUNCTYPE(c.c_long, ptr, *types)(table[slot])

    def iid(value):
        return c.create_string_buffer(uuid.UUID(value).bytes_le)

    class Desc1(c.Structure):
        _fields_ = [
            ("name", c.c_wchar * 128),
            ("vendor", c.c_uint),
            ("device", c.c_uint),
            ("subsys", c.c_uint),
            ("rev", c.c_uint),
            ("dedicated", c.c_size_t),
            ("system", c.c_size_t),
            ("shared", c.c_size_t),
            ("luid", c.c_uint64),
            ("flags", c.c_uint),
        ]

    factory = ptr()
    seen_keys = set()
    vulkan_dll = os.path.isfile(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "vulkan-1.dll"))
    dx12_dll = os.path.isfile(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "d3d12.dll"))
    api = "vulkan" if vulkan_dll else ("dx12" if dx12_dll else "none")
    try:
        if c.windll.dxgi.CreateDXGIFactory1(iid("770aae78-f26f-4dba-a829-253c83d1b387"), c.byref(factory)):
            return gpus
        idx = 0
        while idx < 32:
            adapter = ptr()
            adapter3 = ptr()
            if call(factory, 12, c.c_uint, ptr)(factory, idx, c.byref(adapter)):
                break
            idx += 1
            try:
                desc = Desc1()
                if call(adapter, 10, ptr)(adapter, c.byref(desc)):
                    continue
                # Skip DXGI_ADAPTER_FLAG_SOFTWARE (2), virtual displays, and duplicate adapters.
                dedup_key = (desc.vendor, desc.device, desc.name.strip(), int(desc.dedicated) // MIB)
                if (desc.flags & 2) or _is_virtual_gpu(desc.name, desc.vendor) or dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                dedicated_bytes = int(desc.dedicated)
                shared_bytes = int(desc.shared)
                avail_bytes = dedicated_bytes
                if not call(adapter, 0, ptr, ptr)(adapter, iid("645967a4-1392-4310-a798-8053ce3e93fd"), c.byref(adapter3)):
                    info = (c.c_uint64 * 4)()
                    if not call(adapter3, 14, c.c_uint, c.c_uint, ptr)(adapter3, 0, 0, info):
                        budget_free = max(0, int(info[0]) - int(info[1]))
                        avail_bytes = min(dedicated_bytes, budget_free) if dedicated_bytes >= 1536 * MIB else budget_free
                dedicated_mib = dedicated_bytes // MIB
                kind = _classify_gpu(desc.name, desc.vendor, dedicated_mib)
                gpus.append({
                    "name": desc.name.strip(),
                    "vendor": VENDOR_NAMES.get(desc.vendor, "unknown"),
                    "device_id": int(desc.device),
                    "kind": kind,
                    "dedicated_mib": dedicated_mib,
                    "available_vram_mib": avail_bytes // MIB,
                    "shared_mib": shared_bytes // MIB,
                    "api": api,
                    "unified_memory": kind == "integrated_gpu",
                })
            finally:
                if adapter3:
                    call(adapter3, 2)(adapter3)
                if adapter:
                    call(adapter, 2)(adapter)
    except (OSError, AttributeError):
        return gpus
    finally:
        if factory:
            call(factory, 2)(factory)
    return gpus


def available_gpu():
    """Return best available hardware GPU memory budget in bytes (0 if none)."""
    gpus = enumerate_gpus()
    if not gpus:
        return 0
    best = max(gpus, key=lambda g: (g["kind"] in ("desktop_gpu", "mobile_gpu", "apple_silicon"), g["available_vram_mib"]))
    return int(best["available_vram_mib"]) * MIB


def detect_npu():
    """Detect mobile/laptop NPUs (AMD XDNA, Intel AI Boost, Qualcomm Hexagon, Apple ANE)."""
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return {
            "present": True,
            "vendor": "apple_ane",
            "name": "Apple Neural Engine",
            "runtime_ready": False,
            "detail": "Metal GPU is primary on Apple Silicon for Q4KM decoding.",
        }
    if os.name != "nt":
        return {"present": False, "vendor": None, "name": "", "runtime_ready": False, "detail": ""}

    sys32 = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32")
    dml = os.path.isfile(os.path.join(sys32, "DirectML.dll"))
    ze = os.path.isfile(os.path.join(sys32, "ze_loader.dll"))
    xrt = os.path.isfile(os.path.join(sys32, "xrt_core.dll")) or os.path.isfile(
        os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"), "AMD", "RyzenAI", "xrt_core.dll")
    )
    qnn = os.path.isfile(os.path.join(sys32, "QnnHtp.dll"))
    ov_npu = False
    repo = os.path.join(sys32, "DriverStore", "FileRepository")
    try:
        for entry in os.listdir(repo):
            low_e = entry.lower()
            if low_e.startswith("ovwrapn.inf_"):
                base = os.path.join(repo, entry)
                if os.path.isfile(os.path.join(base, "openvino_c.dll")) and os.path.isfile(
                    os.path.join(base, "openvino_intel_npu_plugin.dll")
                ):
                    ov_npu = True
            elif low_e.startswith("amdxdna") or low_e.startswith("ipu"):
                xrt = True
            elif "qcnsp" in low_e or "qcom_npu" in low_e or "hexagon" in low_e:
                qnn = True
    except OSError:
        pass
    # Query BOTH PCI (Intel AI Boost, AMD XDNA/XDNA2) AND ACPI (Qualcomm Snapdragon X / X2 Hexagon)
    # via lightweight Windows Registry scan (zero slow WMI/PowerShell calls).
    try:
        import winreg
        for enum_path in (r"SYSTEM\CurrentControlSet\Enum\PCI", r"SYSTEM\CurrentControlSet\Enum\ACPI"):
            try:
                root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, enum_path)
            except OSError:
                continue
            with root:
                i = 0
                while True:
                    try:
                        dev_id = winreg.EnumKey(root, i)
                    except OSError:
                        break
                    i += 1
                    low_id = dev_id.lower()
                    for vendor_key, label, markers in NPU_SIGNATURES:
                        id_markers = [m for m in markers if m.startswith("ven_") or m.startswith("qcom")]
                        if any(m in low_id for m in id_markers):
                            if vendor_key == "intel_ai_boost":
                                detail = (
                                    f"Detected {label} ({dev_id}); LevelZero={'present' if ze else 'absent'}, "
                                    f"OpenVINO_NPU={'present' if ov_npu else 'absent'}, DirectML={'present' if dml else 'absent'}."
                                )
                            elif vendor_key.startswith("amd_xdna"):
                                detail = (
                                    f"Detected {label} ({dev_id}); XDNA_driver={'present' if xrt else 'absent'}, "
                                    f"DirectML={'present' if dml else 'absent'}. Supports Ryzen AI 300/400 XDNA2 NPU + RDNA 3.5 Vulkan iGPU."
                                )
                            elif vendor_key == "qualcomm_hexagon":
                                detail = (
                                    f"Detected {label} ({dev_id}); QNN_driver={'present' if qnn else 'absent'}, "
                                    f"DirectML={'present' if dml else 'absent'}. Supports Snapdragon X/X2 Hexagon NPU + Adreno/ARM64."
                                )
                            else:
                                detail = f"Detected {label} ({dev_id}); DirectML={'present' if dml else 'absent'}."
                            return {
                                "present": True,
                                "vendor": vendor_key,
                                "name": label,
                                "runtime_ready": vendor_key == "intel_ai_boost" and ov_npu and ze,
                                "ov_npu_ready": vendor_key == "intel_ai_boost" and ov_npu and ze,
                                "xdna_driver_present": vendor_key.startswith("amd_xdna") and xrt,
                                "qnn_driver_present": vendor_key == "qualcomm_hexagon" and qnn,
                                "detail": detail,
                            }
    except OSError:
        pass
    return {"present": False, "vendor": None, "name": "", "runtime_ready": False, "detail": ""}


def budget_cpu_threads(logical_cores, budget="balanced"):
    """Pick CPU worker threads while leaving comfortable headroom for the user's other apps."""
    logical = max(1, int(logical_cores or 1))
    mode = (budget or "balanced").lower()
    if mode == "quiet":
        if logical <= 4:
            return max(1, logical // 2)
        return max(2, min(4, logical // 4))
    if mode == "max":
        return min(16, max(1, logical // 2 if logical >= 8 else logical))
    # "balanced" (default): keep at least ~50% of logical capacity free for Chrome/IDE/calls.
    # Cap 12..=22-thread Intel hybrid laptops (Core Ultra 125H=18T, 155H=22T) at 6 threads
    # so barrier-synced GEMV avoids spilling onto slow SoC-tile LP-E cores.
    if logical <= 2:
        return 1
    if logical <= 4:
        return max(2, logical - 1)
    if logical <= 8:
        return max(2, logical // 2)
    if logical <= 22:
        return min(6, logical // 2)
    return min(8, logical // 2)


def _is_capable_igpu(gpu):
    """Only offload to an iGPU when it has real compute shaders (Radeon 780M/890M/8060S, Intel Arc/Xe/Iris Xe, Adreno)."""
    if gpu.get("vendor") == "intel" and gpu.get("device_id") in INTEL_CAPABLE_IGPU_DEVS:
        return True
    low = gpu.get("name", "").lower()
    capable_markers = (
        "arc", "iris xe", "140v", "130v", "140t", "130t", "b390", "b370",
        "780m", "760m", "740m", "680m",
        "890m", "880m", "860m", "840m", "820m",
        "8060s", "8050s", "8040s",
        "radeon 7", "radeon 8", "adreno",
    )
    return any(m in low for m in capable_markers)


def recommend_backend(profile, model_mib=DEFAULT_MODEL_MIB, kv_mib=DEFAULT_KV_SCRATCH_MIB, budget="balanced"):
    """Pure, deterministic backend & resource-budget selector across every hardware tier."""
    mode = (budget or "balanced").lower()
    need_mib = model_mib + kv_mib
    ram_avail = profile["ram_available_mib"]
    gpus = profile.get("gpus", [])
    npu = profile.get("npu", {})
    threads = budget_cpu_threads(profile["cpu"]["logical_cores"], mode)

    # 1. Apple Silicon (Unified Memory — never double-count RAM and VRAM)
    for gpu in gpus:
        if gpu["kind"] == "apple_silicon":
            headroom = 2048 if mode != "max" else 1024
            if ram_avail >= need_mib + headroom or profile["ram_total_mib"] >= 8192 and ram_avail >= need_mib + 1024:
                chunk = 16 if mode == "quiet" else 32
                return {
                    "backend": "metal",
                    "fallback": ["cpu"],
                    "device": gpu["name"],
                    "device_class": "apple_silicon",
                    "label": f"{gpu['name']} · Metal GPU ({mode.title()})",
                    "threads": threads,
                    "gpu_chunk_tokens": chunk,
                    "vram_headroom_mib": headroom,
                    "process_priority": "below_normal" if mode != "max" else "normal",
                    "reason": "Unified Apple Silicon Metal GPU fits Q4KM model with OS headroom.",
                }

    # 2. Discrete Desktop or Mobile GPU (AMD RX 7600, NVIDIA RTX 3050/4050/4060, Intel Arc)
    discrete = [g for g in gpus if g["kind"] in ("desktop_gpu", "mobile_gpu") and g["api"] in ("vulkan", "dx12")]
    discrete.sort(key=lambda g: (g["available_vram_mib"], g["dedicated_mib"]), reverse=True)
    for gpu in discrete:
        is_small = gpu["dedicated_mib"] <= 4608  # 4 GB mobile GPU class (e.g. RTX 3050 4GB)
        headroom = (512 if is_small else 1024) if mode != "max" else 384
        if mode == "quiet":
            headroom += 256
        if gpu["available_vram_mib"] >= need_mib + headroom:
            if is_small or mode == "quiet":
                chunk = 16
            elif gpu["dedicated_mib"] >= 11264 and gpu["kind"] == "desktop_gpu":
                chunk = 64
            else:
                chunk = 32
            return {
                "backend": gpu["api"],
                "fallback": ["cpu"],
                "device": gpu["name"],
                "device_class": gpu["kind"],
                "label": f"{gpu['name']} · {gpu['api'].upper()} GPU ({mode.title()})",
                "threads": threads,
                "gpu_chunk_tokens": chunk,
                "vram_headroom_mib": headroom,
                "process_priority": "below_normal" if mode != "max" else "normal",
                "reason": f"Fits {need_mib} MiB Q4KM footprint in {gpu['available_vram_mib']} MiB free VRAM while keeping {headroom} MiB free for desktop apps.",
            }

    # 3. Mobile NPU (when a verified native NPU runtime is ready on the device)
    # Real 16 GB Intel Core Ultra laptops under multitasking (Chrome/IDE) often sit around
    # 3-4 GiB free physical RAM; Intel NPU B=1 resident footprint is ~1.87 GiB.
    npu_headroom = (1024 if profile["ram_total_mib"] >= 12288 else 1536) if mode != "max" else 768
    if mode == "quiet":
        npu_headroom += 256
    if npu.get("present") and npu.get("runtime_ready") and ram_avail >= need_mib + npu_headroom:
        return {
            "backend": "npu",
            "fallback": ["vulkan", "cpu"],
            "device": npu["name"],
            "device_class": "npu_laptop",
            "label": f"{npu['name']} · NPU ({mode.title()})",
            "threads": threads,
            "gpu_chunk_tokens": 16,
            "vram_headroom_mib": npu_headroom,
            "process_priority": "below_normal",
            "reason": "Dedicated mobile NPU runs Q4KM at ~0.2% CPU, keeping CPU and display GPU free for multitasking.",
        }

    # 4. Capable Integrated GPU (e.g., AMD Radeon 780M/890M, Intel Arc iGPU, Snapdragon Adreno)
    igpus = [g for g in gpus if g["kind"] == "integrated_gpu" and g["api"] in ("vulkan", "dx12") and _is_capable_igpu(g)]
    igpus.sort(key=lambda g: g["available_vram_mib"], reverse=True)
    for gpu in igpus:
        # Real 16 GB Windows laptops under normal multitasking (Chrome/IDE) often sit around
        # 3-4 GiB free physical RAM while Windows standby/shared GPU budget has 8-9 GiB free.
        headroom = (1024 if profile["ram_total_mib"] >= 12288 else 1536) if mode != "max" else 768
        if mode == "quiet":
            headroom += 256
        if ram_avail >= need_mib + headroom and gpu["available_vram_mib"] >= need_mib + 512:
            return {
                "backend": gpu["api"],
                "fallback": ["cpu"],
                "device": gpu["name"],
                "device_class": "integrated_gpu",
                "label": f"{gpu['name']} · Integrated GPU ({mode.title()})",
                "threads": threads,
                "gpu_chunk_tokens": 16,
                "vram_headroom_mib": headroom,
                "process_priority": "below_normal",
                "reason": "Capable integrated GPU accelerates Q4KM while reserving system RAM headroom.",
            }

    # 5. Universal Q4KM CPU Fallback (AVX-512 VNNI / AVX2+FMA / ARM64 NEON)
    suffix = f" ({npu['name']} detected — CPU fallback)" if npu.get("present") else ""
    return {
        "backend": "cpu",
        "fallback": [],
        "device": f"CPU ({threads} threads)",
        "device_class": "npu_laptop" if npu.get("present") else "cpu_only",
        "label": f"CPU · {threads} threads ({mode.title()}){suffix}",
        "threads": threads,
        "gpu_chunk_tokens": 32,
        "vram_headroom_mib": 0,
        "process_priority": "below_normal" if mode != "max" else "normal",
        "reason": "Runs Q4KM CPU engine with reserved cores and below-normal priority so other apps stay responsive.",
    }


def analyze_hardware(budget=None):
    """Run full first-launch hardware analysis and return profile + recommended engine config."""
    mode = (budget or os.environ.get("PRAWN_BUDGET", "balanced")).lower()
    tot_ram, avail_ram = _memory_info()
    logical = os.cpu_count() or 4
    arch = platform.machine().lower()
    arch_norm = "arm64" if arch in ("arm64", "aarch64") else "x86_64"
    plat = "macos" if sys.platform == "darwin" else ("windows" if os.name == "nt" else "linux")
    gpus = enumerate_gpus()
    npu = detect_npu()
    profile = {
        "platform": plat,
        "arch": arch_norm,
        "unified_memory": plat == "macos" and arch_norm == "arm64",
        "ram_total_mib": tot_ram // MIB,
        "ram_available_mib": avail_ram // MIB,
        "cpu": {
            "logical_cores": logical,
            "recommended_threads": budget_cpu_threads(logical, mode),
            "budget_mode": mode,
        },
        "gpus": gpus,
        "npu": npu,
    }
    profile["recommended"] = recommend_backend(profile, budget=mode)
    return profile
