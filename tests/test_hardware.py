import unittest

from prawn.hardware import _parse_macos_vm_stat, budget_cpu_threads, recommend_backend


class HardwareAnalyzerTests(unittest.TestCase):
    def _profile(self, ram_total, ram_avail, logical, gpus, npu=None, platform="windows", arch="x86_64"):
        return {
            "platform": platform,
            "arch": arch,
            "unified_memory": platform == "macos" and arch == "arm64",
            "ram_total_mib": ram_total,
            "ram_available_mib": ram_avail,
            "cpu": {"logical_cores": logical, "recommended_threads": budget_cpu_threads(logical)},
            "gpus": gpus,
            "npu": npu or {"present": False, "vendor": None, "name": "", "runtime_ready": False},
        }

    def test_desktop_rx7600_selected_over_igpu(self):
        prof = self._profile(
            32768, 20000, 32,
            gpus=[
                {"name": "AMD Radeon(TM) Graphics", "vendor": "amd", "kind": "integrated_gpu",
                 "dedicated_mib": 480, "available_vram_mib": 480, "shared_mib": 15900, "api": "vulkan"},
                {"name": "AMD Radeon RX 7600", "vendor": "amd", "kind": "desktop_gpu",
                 "dedicated_mib": 8128, "available_vram_mib": 7360, "shared_mib": 15900, "api": "vulkan"},
            ],
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["device"], "AMD Radeon RX 7600")
        self.assertEqual(rec["device_class"], "desktop_gpu")
        self.assertEqual(rec["threads"], 8)  # leaves 24 logical threads free
        self.assertEqual(rec["process_priority"], "below_normal")

    def test_mobile_rtx3050_4gb_selected_with_safe_chunking(self):
        prof = self._profile(
            16384, 9000, 16,
            gpus=[
                {"name": "Intel(R) UHD Graphics", "vendor": "intel", "kind": "integrated_gpu",
                 "dedicated_mib": 128, "available_vram_mib": 4096, "shared_mib": 8192, "api": "vulkan"},
                {"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "vendor": "nvidia", "kind": "mobile_gpu",
                 "dedicated_mib": 4096, "available_vram_mib": 3400, "shared_mib": 8192, "api": "vulkan"},
            ],
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["device_class"], "mobile_gpu")
        self.assertEqual(rec["gpu_chunk_tokens"], 16)  # small chunk prevents display stutter
        self.assertEqual(rec["vram_headroom_mib"], 512)

    def test_busy_4gb_gpu_falls_back_to_cpu_without_oom(self):
        prof = self._profile(
            16384, 9000, 16,
            gpus=[
                {"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "vendor": "nvidia", "kind": "mobile_gpu",
                 "dedicated_mib": 4096, "available_vram_mib": 1500, "shared_mib": 8192, "api": "vulkan"},
            ],
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "cpu")
        self.assertEqual(rec["threads"], 6)

    def test_apple_silicon_8gb_unified_memory(self):
        prof = self._profile(
            8192, 5200, 8,
            gpus=[
                {"name": "Apple Silicon GPU", "vendor": "apple", "kind": "apple_silicon",
                 "dedicated_mib": 8192, "available_vram_mib": 5200, "shared_mib": 8192, "api": "metal"},
            ],
            platform="macos", arch="arm64",
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "metal")
        self.assertEqual(rec["device_class"], "apple_silicon")
        self.assertEqual(rec["vram_headroom_mib"], 2048)

    def test_capable_igpu_radeon_780m_selected(self):
        prof = self._profile(
            16384, 10000, 16,
            gpus=[
                {"name": "AMD Radeon 780M Graphics", "vendor": "amd", "kind": "integrated_gpu",
                 "dedicated_mib": 512, "available_vram_mib": 6000, "shared_mib": 8192, "api": "vulkan"},
            ],
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["device_class"], "integrated_gpu")
        self.assertEqual(rec["gpu_chunk_tokens"], 16)

    def test_npu_laptop_uses_npu_when_ready_else_falls_back(self):
        npu_ready = {"present": True, "vendor": "amd_xdna", "name": "AMD Ryzen AI NPU", "runtime_ready": True}
        prof_ready = self._profile(16384, 9000, 16, gpus=[], npu=npu_ready)
        rec_ready = recommend_backend(prof_ready)
        self.assertEqual(rec_ready["backend"], "npu")
        self.assertEqual(rec_ready["device_class"], "npu_laptop")

        npu_pending = {**npu_ready, "runtime_ready": False}
        prof_pending = self._profile(16384, 9000, 16, gpus=[], npu=npu_pending)
        rec_pending = recommend_backend(prof_pending)
        self.assertEqual(rec_pending["backend"], "cpu")
        self.assertIn("AMD Ryzen AI NPU", rec_pending["label"])

    def test_quiet_budget_reduces_threads(self):
        self.assertEqual(budget_cpu_threads(16, "balanced"), 6)
        self.assertEqual(budget_cpu_threads(16, "quiet"), 4)
        self.assertEqual(budget_cpu_threads(8, "balanced"), 4)
        self.assertEqual(budget_cpu_threads(8, "quiet"), 2)

    def test_macos_vm_stat_parsing_and_m6_selection(self):
        sample = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free:                               1139673.\n"
            "Pages active:                              355926.\n"
            "Pages inactive:                            343387.\n"
            "Pages speculative:                          11730.\n"
            "Pages wired down:                          127779.\n"
            "Pages purgeable:                            10715.\n"
        )
        avail_mib = _parse_macos_vm_stat(sample) // (1024 * 1024)
        self.assertEqual(avail_mib, (1139673 + 343387 + 11730 + 10715) * 16384 // (1024 * 1024))
        prof = self._profile(
            32768, avail_mib, 12,
            gpus=[
                {"name": "Apple M6 GPU", "vendor": "apple", "kind": "apple_silicon",
                 "dedicated_mib": 32768, "available_vram_mib": avail_mib, "shared_mib": 32768, "api": "metal"},
            ],
            platform="macos", arch="arm64",
        )
        rec = recommend_backend(prof)
        self.assertEqual(rec["backend"], "metal")
        self.assertEqual(rec["device"], "Apple M6 GPU")
        self.assertEqual(rec["threads"], 6)
        self.assertEqual(rec["vram_headroom_mib"], 2048)

    def test_intel_core_ultra_125h_16gb_laptop_under_multitasking_load(self):
        # Matches real live telemetry from Vanessa (Samsung 940XGK, Core Ultra 5 125H, 16 GB RAM, 3.33 GiB free)
        # With DriverStore OpenVINO NPU present (runtime_ready=True), automatically selects Intel AI Boost NPU!
        prof_npu = self._profile(
            15890, 3407, 18,
            gpus=[
                {"name": "Intel(R) Arc(TM) Graphics", "vendor": "intel", "kind": "integrated_gpu",
                 "dedicated_mib": 128, "available_vram_mib": 9057, "shared_mib": 9057, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "intel_ai_boost", "name": "Intel AI Boost NPU", "runtime_ready": True},
        )
        rec_npu = recommend_backend(prof_npu, budget="balanced")
        self.assertEqual(rec_npu["backend"], "npu")
        self.assertEqual(rec_npu["device"], "Intel AI Boost NPU")
        self.assertEqual(rec_npu["device_class"], "npu_laptop")
        self.assertEqual(rec_npu["fallback"], ["vulkan", "cpu"])
        self.assertEqual(rec_npu["threads"], 6)  # avoids 18T Meteor Lake LP-E core cliff
        self.assertEqual(rec_npu["vram_headroom_mib"], 1024)

        # If OpenVINO NPU driver is absent (runtime_ready=False), cleanly selects Intel Arc Vulkan iGPU!
        prof_igpu = self._profile(
            15890, 3407, 18,
            gpus=[
                {"name": "Intel(R) Arc(TM) Graphics", "vendor": "intel", "kind": "integrated_gpu",
                 "dedicated_mib": 128, "available_vram_mib": 9057, "shared_mib": 9057, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "intel_ai_boost", "name": "Intel AI Boost NPU", "runtime_ready": False},
        )
        rec = recommend_backend(prof_igpu, budget="balanced")
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["device"], "Intel(R) Arc(TM) Graphics")
        self.assertEqual(rec["device_class"], "integrated_gpu")
        self.assertEqual(rec["threads"], 6)
        self.assertEqual(rec["gpu_chunk_tokens"], 16)
        self.assertEqual(rec["vram_headroom_mib"], 1024)

    def test_amd_ryzen_ai_300_400_xdna2_and_rdna35_selection(self):
        # Ryzen AI 300/400 (Strix/Krackan/Gorgon Point): XDNA2 NPU + Radeon 890M/860M/8060S iGPU
        prof_npu_ready = self._profile(
            32768, 18000, 24,
            gpus=[
                {"name": "AMD Radeon(TM) 890M Graphics", "vendor": "amd", "kind": "integrated_gpu",
                 "dedicated_mib": 512, "available_vram_mib": 12000, "shared_mib": 16384, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "amd_xdna2", "name": "AMD Ryzen AI XDNA2 NPU", "runtime_ready": True},
        )
        rec = recommend_backend(prof_npu_ready, budget="balanced")
        self.assertEqual(rec["backend"], "npu")
        self.assertEqual(rec["device"], "AMD Ryzen AI XDNA2 NPU")

        # Without optional AMD XDNA2 SDK installed, automatically falls back cleanly to RDNA 3.5 Vulkan iGPU!
        prof_zero_install = self._profile(
            16384, 5000, 16,
            gpus=[
                {"name": "AMD Radeon(TM) 860M Graphics", "vendor": "amd", "kind": "integrated_gpu",
                 "dedicated_mib": 512, "available_vram_mib": 8000, "shared_mib": 8192, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "amd_xdna2", "name": "AMD Ryzen AI XDNA2 NPU", "runtime_ready": False},
        )
        rec_igpu = recommend_backend(prof_zero_install, budget="balanced")
        self.assertEqual(rec_igpu["backend"], "vulkan")
        self.assertEqual(rec_igpu["device"], "AMD Radeon(TM) 860M Graphics")

    def test_intel_lunar_lake_generic_name_by_device_id(self):
        # Lunar Lake / Panther Lake drivers sometimes expose "Intel(R) Graphics" with PCI ID 0x64A0
        prof = self._profile(
            16384, 5200, 8,
            gpus=[
                {"name": "Intel(R) Graphics", "vendor": "intel", "device_id": 0x64A0, "kind": "integrated_gpu",
                 "dedicated_mib": 128, "available_vram_mib": 8000, "shared_mib": 8192, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "intel_ai_boost", "name": "Intel AI Boost NPU", "runtime_ready": False},
        )
        rec = recommend_backend(prof, budget="balanced")
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["threads"], 4)  # stays on 4 fast P-cores, avoids 4 LP-E cores

    def test_qualcomm_snapdragon_x_elite_adreno_and_hexagon(self):
        prof_adreno = self._profile(
            16384, 6500, 12,
            gpus=[
                {"name": "Qualcomm(R) Adreno(TM) X1-85 GPU", "vendor": "qualcomm", "kind": "integrated_gpu",
                 "dedicated_mib": 256, "available_vram_mib": 7500, "shared_mib": 8192, "api": "dx12"},
            ],
            npu={"present": True, "vendor": "qualcomm_hexagon", "name": "Qualcomm Hexagon NPU", "runtime_ready": False},
            arch="arm64",
        )
        rec = recommend_backend(prof_adreno, budget="balanced")
        self.assertEqual(rec["backend"], "dx12")
        self.assertEqual(rec["device_class"], "integrated_gpu")

    def test_rtx_5060_laptop_and_rx_9070_xt_desktop(self):
        prof_5060 = self._profile(
            16384, 9000, 16,
            gpus=[
                {"name": "NVIDIA GeForce RTX 5060 Laptop GPU", "vendor": "nvidia", "kind": "mobile_gpu",
                 "dedicated_mib": 8192, "available_vram_mib": 7200, "shared_mib": 8192, "api": "vulkan"},
            ],
        )
        rec_5060 = recommend_backend(prof_5060, budget="balanced")
        self.assertEqual(rec_5060["backend"], "vulkan")
        self.assertEqual(rec_5060["device_class"], "mobile_gpu")
        self.assertEqual(rec_5060["gpu_chunk_tokens"], 32)  # 8 GB mobile GPU safely handles 32-tok chunks

        prof_9070 = self._profile(
            32768, 22000, 16,
            gpus=[
                {"name": "AMD Radeon RX 9070 XT", "vendor": "amd", "kind": "desktop_gpu",
                 "dedicated_mib": 16384, "available_vram_mib": 15000, "shared_mib": 16384, "api": "vulkan"},
            ],
        )
        rec_9070 = recommend_backend(prof_9070, budget="balanced")
        self.assertEqual(rec_9070["backend"], "vulkan")
        self.assertEqual(rec_9070["device_class"], "desktop_gpu")


if __name__ == "__main__":
    unittest.main()
