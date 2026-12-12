# Glacier.Quant Empirical Benchmarks

All measurements on this page were executed directly in `Release` mode (`-c Release`) using `benchmarks/Glacier.Quant.Benchmarks`.

---

## Reference Workstation

- **CPU:** AMD Ryzen AI 9 HX 370 (12C/24T Zen 5, AVX-512)
- **Discrete GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, `sm_89`)
- **Integrated GPU:** AMD Radeon 890M Graphics (RDNA 3.5)
- **RAM:** 31 GB
- **OS:** Windows 11 (`10.0.26300.0`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, Release x64, `AVX-512F=True`, `AVX2=True`, `FMA=True`, `24` threads)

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
