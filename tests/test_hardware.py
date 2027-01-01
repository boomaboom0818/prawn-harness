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
        prof = self._profile(
            15890, 3407, 18,
            gpus=[
                {"name": "Intel(R) Arc(TM) Graphics", "vendor": "intel", "kind": "integrated_gpu",
                 "dedicated_mib": 128, "available_vram_mib": 9057, "shared_mib": 9057, "api": "vulkan"},
            ],
            npu={"present": True, "vendor": "intel_ai_boost", "name": "Intel AI Boost NPU", "runtime_ready": False},
        )
        rec = recommend_backend(prof, budget="balanced")
        self.assertEqual(rec["backend"], "vulkan")
        self.assertEqual(rec["device"], "Intel(R) Arc(TM) Graphics")
        self.assertEqual(rec["device_class"], "integrated_gpu")
        self.assertEqual(rec["threads"], 6)  # avoids 18T Meteor Lake LP-E core cliff
        self.assertEqual(rec["gpu_chunk_tokens"], 16)
        self.assertEqual(rec["vram_headroom_mib"], 1024)


if __name__ == "__main__":
    unittest.main()
