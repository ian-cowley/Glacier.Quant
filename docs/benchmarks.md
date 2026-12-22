# Glacier.Quant Empirical Benchmarks

All measurements on this page were executed directly in `Release` mode (`-c Release`) using `benchmarks/Glacier.Quant.Benchmarks`.

---

## Reference Hardware

### Workstation 1 — Windows 11 x64 (`AVX-512F` / `AvxVnni`)
- **CPU:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64, `AVX-512F=True`, `AVX2=True`, `FMA=True`, `24` threads)

### Workstation 2 — Apple Silicon M6 (`AdvSimd.Arm64`)
- **SoC / CPU:** Apple M6 (12 cores: 2 Super + 4 Performance + 6 Efficiency)
- **Unified Memory:** `32 GiB` (`128 B` cache line, `16384 B` page size)
- **OS:** `macOS 27.3.0` (Darwin `27.3.0`, `Arm64`)
- **Runtime:** `.NET 10.0.16` (Release `Arm64`, `AdvSimd=True`, `AdvSimd.Arm64=True`, `Dp.Arm64=True`)

---

## How to Reproduce

```bash
dotnet run --project benchmarks/Glacier.Quant.Benchmarks/Glacier.Quant.Benchmarks.csproj -c Release
```

---

## 1. Sylvester Block FWHT (`16,384` Floats, Normalized $H \cdot H = I$)

| Block Length | Baseline Latency | Optimized Latency | Optimized Throughput | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| `128` | 5.55 us (11.81 GB/s) | 2.25 us | 29.13 GB/s | 2.47x |
| `512` | 6.86 us (9.55 GB/s) | 3.22 us | 20.37 GB/s | 2.13x |
| `4096` | 7.90 us (8.29 GB/s) | 3.25 us | 20.14 GB/s | 2.43x |

---

## 2. Paley Type-I & Kronecker Paley-Sylvester Transforms

| Transform | Shape / Order | Baseline Latency | Optimized Latency | Throughput | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ApplyPaleyInPlace` | `m = 12` (500k iters) | 70.3 ns/call | 48.2 ns/call | — | 1.46x |
| `ApplyPaleyInPlace` | `m = 20` (500k iters) | 101.5 ns/call | 75.8 ns/call | — | 1.34x |
| `ApplyPaleyInPlace` | `m = 68` (500k iters) | 645.6 ns/call | 277.4 ns/call | — | 2.33x |
| `ApplyKroneckerPaleyInPlace` | `5120` (`20 * 256`, 5k iters) | 20.79 us (0.98 GB/s) | 5.41 us | 3.79 GB/s | 3.84x |
| `ApplyKroneckerPaleyInPlace` | `17408` (`68 * 256`, 5k iters) | 216.11 us (0.32 GB/s) | 45.40 us | 1.53 GB/s | 4.76x |

---

## 3. 65,536-State NariQ Codebook Decode (`0x83DCD12Du`)

| Implementation | Scope | Latency | Speedup |
| :--- | :--- | ---: | ---: |
| `DecodeStateScalar` | 1,000 full 65,536-state sweeps | 0.911 ns/state | 1.00x |
| `DecodeStateSwar` | 1,000 full 65,536-state sweeps | 0.594 ns/state | 1.53x |

---

## 4. NariQ `16x16` Tile Matrix (`5120 x 256`, 5,120 Tiles = 1.31M Weights)

| Bitrate | `DecodeTileInt8` | Decode Rate | `TileMatVecAdd` | MatVec Rate |
| :--- | ---: | ---: | ---: | ---: |
| `TRL2` (2-bit) | 3.81 ms | 0.34 Gw/s | 4.00 ms | 0.33 Gw/s |
| `TRL3` (3-bit) | 3.73 ms | 0.35 Gw/s | 3.95 ms | 0.33 Gw/s |
| `TRL4` (4-bit) | 3.94 ms | 0.33 Gw/s | 3.89 ms | 0.34 Gw/s |

---

## 5. TriAttention Offline Calibrator (`arXiv:2604.04921`)

| Workload | Shape | Latency | Throughput | Sidecar Size |
| :--- | :--- | ---: | ---: | ---: |
| `TriAttentionCalibrator.Calibrate` | `512` tokens, `L=16, H_kv=4, H_q=32, D=128, rope=64` | 93.81 ms | 5,458 tok/s | 24.1 KB (`GLTRIA01`) |

---

## 6. CSV-SVD `lm_head` Sidecar Builder (`STXCSV64`)

| Workload | Shape | Build Latency | Bound Violations | Exact Greedy | Mean Rows Evaluated |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `CsvSvdSidecarBuilder.Build` + `VerifySoundness` | `4096 x 512, rank=64, C=256` | 315.1 ms | 0 | 16 / 16 | 1.56% |

---

## 7. Edge INT8 Affine Quantization & `int32` GEMM (`BenchmarkDotNet v0.15.8 ShortRun`)

Reproduce with `dotnet run --project benchmarks/Glacier.Quant.Benchmarks/Glacier.Quant.Benchmarks.csproj -c Release -- --job short --filter *AffineQuantBenchmarks*`:

| Method | Shape / Scope | Before (`v1.6.0`) | After (`v1.6.1`, `AvxVnni` + AVX2 Requant) | StdDev | Allocated | Speedup |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `AffineQuantizer.QuantizePerTensor` (INT8 AVX2) | `65,536` floats | `8.738 us` | `7.780 us` | `0.236 us` | `0 B` | `1.12x` |
| `AffineQuantizer.DequantizePerTensor` (INT8 AVX2) | `65,536` floats | `5.019 us` | `3.933 us` | `0.373 us` | `0 B` | `1.28x` |
| `AffineQuantizer.QuantizePerChannel` (INT8) | `64 x 1024` | `12.831 us` | `7.223 us` | `0.061 us` | `0 B` | `1.78x` |
| `QuantizedGemmInt8.MatMulInt8` | `32x128 * 128x128` | `18.844 us` (`0 B`) | `7.710 us` | `0.105 us` | `0 B` | `2.44x` |
| `QuantizedGemmInt8.MatMulRequantizeInt8` | `32x128 * 128x128` | `429.280 us` (`1,072 B`) | `12.811 us` | `0.021 us` | `0 B` | `33.51x` |

---

## 8. Apple Silicon M6 ARM64 NEON (`AdvSimd.Arm64`, `v1.7.0`)

Measured in `Release` (`5` warmup / `40` timed iterations, `.NET 10.0.16` `Arm64`, `macOS 27.3.0`, single-thread medians):

| Benchmark | Shape | Median (ms) | Mean (ms) | p95 (ms) | Primary Throughput | Secondary | vs Scalar |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q8_0_dequantize` | `N=65536` | `0.0042` | `0.0042` | `0.0042` | **62.42 GB/s** | — | `5.59x` |
| `q4_k_dequantize` | `N=65536` | `0.0046` | `0.0046` | `0.0046` | **56.99 GB/s** | — | `4.66x` |
| `hadamard_sylvester_256` | `65536 floats (256x256)` | `0.0122` | `0.0120` | `0.0122` | **21.49 GB/s** | `0.09 ms` scalar | `7.75x` |
| `q8_0_quantize` | `N=65536` | `0.0172` | `0.0172` | `0.0173` | **15.24 GB/s** | — | `5.24x` |
| `q4_k_quantize` | `N=65536` | `0.0293` | `0.0297` | `0.0302` | **8.947 GB/s** (`8.95 GB/s`) | — | `3.85x` |
| `fp8_e4m3_quantize` | `N=65536` | `0.0363` | `0.0365` | `0.0364` | **7.222 GB/s** (`7.22 GB/s`) | — | `5.93x` |
| `fp8_e4m3_dequantize` | `N=65536` | `0.0160` | `0.0164` | `0.0163` | **16.38 GB/s** | — | `1.53x` |
| `htq2_gemv_soa` | `1024x1024 (1T)` | `0.0668` | `0.0674` | `0.0717` | **31.39 GFLOPS** | `4.415 GB/s` | `3.22x` |
| `htq3_gemv_soa` | `1024x1024 (1T)` | `0.0974` | `0.0969` | `0.1010` | **21.52 GFLOPS** | `4.371 GB/s` | `3.62x` |
| `nariq_dot_tile_row` | `4096 x 16` | `0.0127` | `0.0127` | `0.0145` | **322.52 M rows/s** | `10.32 GFLOPS` | `3.08x` |
