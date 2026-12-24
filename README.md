![Glacier.Quant Banner](assets/banner.jpg)

# Glacier.Quant

[![NuGet CI](https://github.com/ian-cowley/Glacier.Quant/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Quant/actions/workflows/publish-nuget.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Quant` (`v1.7.0`) is a pure C# tensor quantization library for compressing, calibrating, evaluating, and exporting neural network weights on `.NET 10+`.

It packs AVX-512F, AVX2, VNNI, and ARM64 NEON (`AdvSimd.Arm64` / `Dp.Arm64`) kernels for `Q4_K_M`, `Q8_0`, `FP8` E4M3, edge INT8/UINT8 affine GEMM, 1-bit/LittleBit-2, and HTQ2/HTQ3 SoA GEMV. It also ships `Q4NxCodec` (`Q4NX_Q4K`, `Q4NX_Q4_1`, `Q4NX_Q1_0` Bonsai 1-bit, and direct GGUF `BlockQ4_K` conversion), Sylvester/Paley Hadamard rotations, NariQ `TRL1..TRL6` trellis decoding, TriAttention KV calibration (`GLTRIA01`), `STXCSV64` CSV-SVD `lm_head` sidecars, PTQ calibrators (`AWQ`, `GPTQ`, `imatrix`), KL evaluation, and streaming `GGUF` / `Safetensors` writers.

![Glacier.Quant Overview](assets/overview.jpg)

## Quick Start

```bash
dotnet add package Glacier.Quant
```

```csharp
using Glacier.Quant.Kernels;

float[] weights = new float[16_384];
for (int i = 0; i < weights.Length; i++)
    weights[i] = ((i % 29) - 14) * 0.1f;

// Normalized block Sylvester FWHT (H * H = I) + AVX-512 / AVX2 Q8_0 quantization
HadamardTransform.ApplySylvesterInPlace(weights, blockLen: 512);
var q8Blocks = new BlockQ8_0[weights.Length / BlockQ8_0.BlockSize];
SimdQuantizer.QuantizeRowQ8_0(weights, q8Blocks);
```

## Highlights

Measured in `Release` on Windows 11 with an AMD Ryzen AI 9 HX 370 (AVX-512F, 24 threads):

| Workload / Capability | Scope / Config | Measured Result | Key Types |
| :--- | :--- | ---: | :--- |
| **`HadamardTransform.ApplySylvesterInPlace`** | 16,384 floats, `blockLen = 128` / `512` | **2.25 us** (`29.13 GB/s`) / **3.22 us** | `HadamardTransform` |
| **`HadamardTransform.ApplyKroneckerPaleyInPlace`** | `5120` (`20 * 256`) / `17408` (`68 * 256`) | **5.41 us** (`3.84x`) / **45.40 us** (`4.76x`) | `HadamardTransform` |
| **`QuantizedGemmInt8` (`MatMulInt8` / `Requantize`)** | `32x128 * 128x128` (`ShortRun`) | **7.710 us** (`2.44x`) / **12.811 us** (`33.51x`, `0 B`) | `AffineQuantizer`, `QuantizedGemmInt8` |
| **`NariQTrellisCodec.DecodeStateSwar`** | 65,536-state codebook (`TRL1..TRL6`) | **0.594 ns/state** (`1.53x` vs scalar) | `NariQTrellisCodec` |
| **`TriAttentionCalibrator` & `CsvSvdSidecarBuilder`** | `L=16` (`512` tok) / `4096x512` (`STXCSV64`) | **93.81 ms** (`24.1 KB`) / **315.1 ms** (`0` violations) | `TriAttentionCalibrator`, `CsvSvdSidecarBuilder` |
| **PTQ Calibration, Eval & Streaming Export** | `AWQ`, `GPTQ`, `imatrix`, LittleBit-2, KL | `Log1p`-stabilized KL + `GgufWriter` v3 | `AwqCalibrator`, `GptqCalibrator`, `GgufWriter` |
| **FastFlowLM XDNA 2 NPU Weight Codec** | `32x256` tiles: `Q4NX_Q4K`, `Q4NX_Q4_1`, `Q4NX_Q1_0` | `4.625` / `5.0` / `1.125 bpw` + GGUF `BlockQ4_K` refit | `Q4NxCodec`, `FlmDtype` |

Measured in `Release` on Apple M6 (`macOS 27.3.0`, `.NET 10.0.16` `Arm64`, `AdvSimd.Arm64`, single-thread medians):

| ARM64 NEON Kernel | Shape / Scope | Apple M6 Result | vs Scalar |
| :--- | :--- | ---: | ---: |
| **`Q8_0` / `Q4_K` Dequantize** | `N = 65,536` floats | **62.42 GB/s** (`0.0042 ms`) / **56.99 GB/s** (`0.0046 ms`) | `5.59x` / `4.66x` |
| **`Q8_0` / `Q4_K` Quantize** | `N = 65,536` floats | **15.24 GB/s** (`0.0172 ms`) / **8.95 GB/s** (`0.0293 ms`) | `5.24x` / `3.85x` |
| **`FP8` E4M3 Quantize / Dequantize** | `N = 65,536` floats | **7.22 GB/s** (`0.0363 ms`) / **16.38 GB/s** (`0.0160 ms`) | `5.93x` / `1.53x` |
| **Sylvester FWHT (`hadamard_sylvester_256`)** | `65,536` floats (`256x256`) | **21.49 GB/s** (`0.0122 ms`) | `7.75x` |
| **`HTQ2` / `HTQ3` SoA GEMV** | `1024 x 1024` (`1T`) | **31.39 GFLOPS** (`0.0668 ms`) / **21.52 GFLOPS** (`0.0974 ms`) | `3.22x` / `3.62x` |
| **NariQ `nariq_dot_tile_row`** | `4096 x 16` | **322.52 M rows/s** (`10.32 GFLOPS`, `0.0127 ms`) | `3.08x` |

See [docs/benchmarks.md](docs/benchmarks.md) for all measured block lengths, bitrates, and reproduction commands.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — install `Glacier.Quant`, run Hadamard outlier rotation, and quantize `Q8_0` blocks
- [User Manual](docs/manual.md) — kernels, affine INT8 GEMM, NariQ trellis, LittleBit-2, calibrators, evaluators, and GGUF/Safetensors I/O
- [Architecture](docs/architecture.md) — block formats, SWAR/SIMD designs, ADMM/Cholesky conditioning, and streaming writers
- [Benchmarks](docs/benchmarks.md) — workstation specs and complete microbenchmark tables
- [Demo Sample](samples/Glacier.Quant.Demo/Program.cs) & [Changelog](CHANGELOG.md) — `Q8_0` / `Q4_K` round-trip demo and release notes (`v1.3.0`–`v1.7.0`)

## Part of the Glacier Ecosystem

`Glacier.Quant` supplies quantization blocks, rotations, and sidecar builders across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference)** | Consumes `GLTRIA01` TriAttention sidecars, `STXCSV64` LM heads, and quantized block formats |
| **[Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor)** | N-dimensional strided tensors, autograd, and layers feeding quantized weights |
| **[Glacier.Engine](https://github.com/ian-cowley/Glacier.Engine)** | Pairs `STXCSV64` sidecars and `H_2048` Walsh-Hadamard weights on AMD Strix Point APUs |
| **[Glacier.Tune](https://github.com/ian-cowley/Glacier.Tune)** | Fine-tunes and merges quantized `Q4_K`/`Q6_K`/`Q8_0` GGUF models |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
