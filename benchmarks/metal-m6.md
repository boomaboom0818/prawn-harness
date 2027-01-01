# Prawn Metal projection correctness test

Synthetic BF16 projections compared with a double-precision CPU reference. This run measured numerical accuracy only.

**PASS — all 8 Metal projection tests passed.**

Hardware: Apple M6 (Mac18,5), 12 logical CPUs, 32 GiB RAM. Swift 6.4.4.

Preflight load averages were 1.41 / 1.38 / 1.38, with 91% system-wide memory free reported by `memory_pressure`.

| Columns × rows | decode_one max error | prefill_four max error |
|---|---:|---:|
| 37 × 9 | 2.3283e-9 | 4.3219e-9 |
| 2048 × 256 | 1.3990e-7 | 1.3990e-7 |
| 2048 × 2048 | 1.2449e-7 | 1.4133e-7 |
| 6144 × 2048 | 3.5015e-7 | 3.8151e-7 |

Worst absolute error was **3.8151e-7**, approximately 52× below the 2e-5 threshold.

Compiled with `swiftc -O` and executed once at `nice -n 15`. Exit code 0.

**Cleanup verified:** `/private/tmp/prawn.Yk9JqIEj` was removed and confirmed absent. No workspace, Splash, services, local models, network, installations, or sudo used.
