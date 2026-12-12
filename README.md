![Glacier.Quant Banner](assets/banner.jpg)

# Glacier.Quant

[![NuGet CI](https://github.com/ian-cowley/Glacier.Quant/actions/workflows/publish-nuget.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Quant/actions/workflows/publish-nuget.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)
![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)
![NativeAOT](https://img.shields.io/badge/NativeAOT-Compatible-brightgreen.svg)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)

`Glacier.Quant` is a cross-platform .NET 10+ tensor quantization library for compressing, calibrating, evaluating, and exporting neural network weights in pure C#. It provides SIMD quantization kernels (`Q4_K_M`, `Q8_0`, `FP8`, 1-bit binary), edge INT8/UINT8 affine quantization and `int32` GEMM, sub-1-bit LittleBit-2 codecs, Hadamard rotations, NariQ trellis decoding (`TRL1..TRL6`), PTQ calibrators (`AWQ`, `GPTQ`, `imatrix`), and streaming `GGUF` / `Safetensors` writers.

---

## Install

```bash
dotnet add package Glacier.Quant
```

Or build and test from source:

```bash
git clone https://github.com/ian-cowley/Glacier.Quant.git
cd Glacier.Quant
dotnet test Glacier.Quant.slnx -c Release
```

---

## Quick Start

Apply an in-place orthogonal Sylvester Hadamard rotation (QuaRot / SpinQuant) and quantize rows to `Q8_0` blocks:

```csharp
using Glacier.Quant.Kernels;

float[] weights = new float[16_384];
for (int i = 0; i < weights.Length; i++)
{
    weights[i] = ((i % 29) - 14) * 0.1f;
}

// Normalized block FWHT (H * H = I)
HadamardTransform.ApplySylvesterInPlace(weights, blockLen: 512);

// Quantize 32-element blocks to Q8_0 using AVX-512 / AVX2
var q8Blocks = new BlockQ8_0[weights.Length / BlockQ8_0.BlockSize];
SimdQuantizer.QuantizeRowQ8_0(weights, q8Blocks);
```

Decode a NariQ `16x16` trellis tile (`TRL3`, 3 bits/weight):

```csharp
using Glacier.Quant.Kernels;

int wordsPerTile = NariQTrellisCodec.GetTileWordCount(bits: 3);
uint[] packedTile = new uint[wordsPerTile];
sbyte[] decoded = new sbyte[NariQTrellisCodec.TileElements];

NariQTrellisCodec.DecodeTileInt8(packedTile, bits: 3, decoded);
```

---

## What You Can Do

- **Edge Affine Quantization & `int32` GEMM (`Glacier.Quant.Affine`):** Calibrate per-tensor and per-channel symmetric or asymmetric INT8/UINT8 ranges with `MinMax` or `Percentile` clipping, run AVX2 round-to-nearest-even `Quantize`/`Dequantize`, and execute `int32`-accumulated `QuantizedGemmInt8` with Q0.31 fixed-point multiplier requantization.
- **Block & Scalar Quantization (`SimdQuantizer`, `Fp8DynamicScaler`):** Quantize and dequantize `Q4_K_M`, `Q8_0`, `FP8_E4M3` (canonical GGUF type ID `43u` with legacy `104u` read compatibility), and 1-bit binary blocks (`BlockBinary1Bit`).
- **Hadamard Outlier Suppression (`HadamardTransform`):** Run register-fused AVX-512 / AVX2 normalized block Sylvester FWHT (`H * H = I`), Paley Type-I (`m in {12, 20, 68}`), tiled Kronecker Paley-Sylvester transforms (`m * 2^p`), and randomized sign rotations.
- **TriAttention KV Calibration (`TriAttentionCalibrator`):** Compute offline pre-RoPE query centers and frequency-wise Mean Resultant Lengths (`R_f in [0, 1]`, arXiv:2604.04921) with GQA KV-head pooling and partial-RoPE/NoPE support, exporting compact `GLTRIA01` binary sidecars, `triattention.*` GGUF KV metadata, and NativeAOT JSON.
- **CSV-SVD `lm_head` Sidecar Builder (`CsvSvdSidecarBuilder`):** Build Strix-compatible `STXCSV64` v1 branch-and-bound sidecars (randomized rank-`r` SVD `V_r`, GGML `Q8_0` projected rows + `delta`, FP16 orthogonal k-means centroids, ceiling-rounded FP16 residual norms `FloatToHalfCeil`, and exact soundness verification).
- **NariQ Trellis Codecs (`NariQTrellisCodec`):** Decode `TRL1..TRL6` circular bitstreams via portable 32-bit SWAR (`0x83DCD12Du`), compute `TileMatVecAdd`, and measure `TileErrorMetrics` (RMSE, MAE, SNR).
- **LittleBit-2 Sub-1-Bit Quantization (`LittleBit2Quantizer`):** Factor matrices via Dual-SVID, Joint-ITQ, ADMM refinement, activation column scale folding, and Samsung checkpoint interop (`LittleBit2SamsungCodec`).
- **PTQ Calibration, Evaluation & Export:** Run `AwqCalibrator`, `GptqCalibrator`, `ImatrixCalibrator`, and `ActivationSalientSelector`, evaluate quality with `KlDivergenceEvaluator` (`Log1p`-stabilized) and `QuantQualityChecker`, and export checkpoints with `GgufWriter` / `SafetensorsWriter`.

---

## Platform & Compatibility

- **Runtime:** .NET 10 (`net10.0`), Native AOT compatible (`IsAotCompatible=true`).
- **SIMD & GPU Dispatch:** AVX-512F, AVX2/FMA, and `TensorPrimitives` across CPU cores; optional CUDA dispatch hooks in `GpuQuantizationDispatcher`.
- **Cross-Platform:** Tested on Windows and Linux x64 in GitHub Actions CI.

---

## Benchmarks

Measured in `Release` on Windows 11 with an AMD Ryzen AI 9 HX 370 (AVX-512F, 24 threads). Reproduce with `dotnet run --project benchmarks/Glacier.Quant.Benchmarks/Glacier.Quant.Benchmarks.csproj -c Release`:

| Kernel / Workload | Shape / Scope | Latency | Throughput / Metric |
| :--- | :--- | ---: | :--- |
| `HadamardTransform.ApplySylvesterInPlace` | 16,384 floats, `blockLen = 128` | 2.25 us | 29.13 GB/s (2.47x vs 5.55 us) |
| `HadamardTransform.ApplySylvesterInPlace` | 16,384 floats, `blockLen = 512` | 3.22 us | 20.37 GB/s (2.13x vs 6.86 us) |
| `HadamardTransform.ApplySylvesterInPlace` | 16,384 floats, `blockLen = 4096` | 3.25 us | 20.14 GB/s (2.43x vs 7.90 us) |
| `HadamardTransform.ApplyKroneckerPaleyInPlace` | `5120` (`20 * 256`) | 5.41 us | 3.79 GB/s (3.84x vs 20.79 us) |
| `HadamardTransform.ApplyKroneckerPaleyInPlace` | `17408` (`68 * 256`) | 45.40 us | 1.53 GB/s (4.76x vs 216.11 us) |
| `NariQTrellisCodec.DecodeStateSwar` vs `Scalar` | 65,536-state codebook | 0.594 vs 0.911 ns/state | 1.53x SWAR speedup |
| `TriAttentionCalibrator.Calibrate` | `L=16, H_kv=4, H_q=32, D=128, rope=64`, 512 tokens | 93.81 ms | 5,458 tok/s (`24.1 KB` sidecar) |
| `CsvSvdSidecarBuilder.Build` | `4096 x 512, r=64, C=256` (`STXCSV64`) | 315.1 ms | `0` violations, `16/16` exact, `1.56%` mean eval |
| `AffineQuantizer.QuantizePerTensor` (INT8 AVX2) | `65,536` floats (`ShortRun`) | 7.780 us | `0 B` alloc |
| `AffineQuantizer.DequantizePerTensor` (INT8 AVX2) | `65,536` floats (`ShortRun`) | 3.933 us | `0 B` alloc |
| `AffineQuantizer.QuantizePerChannel` (INT8) | `64 x 1024` (`ShortRun`) | 7.223 us | `0 B` alloc |
| `QuantizedGemmInt8.MatMulInt8` (VNNI / AVX2) | `32x128 * 128x128` (`ShortRun`) | 7.710 us (was `18.844 us`) | `0 B` alloc (`2.44x`) |
| `QuantizedGemmInt8.MatMulRequantizeInt8` (Vectorized) | `32x128 * 128x128` (`ShortRun`) | 12.811 us (was `429.280 us`) | `0 B` alloc (`33.51x`, `1.66x` of `MatMulInt8`) |

See [the full benchmark suite](docs/benchmarks.md) for all measured block lengths and bitrates.

---

## Documentation

- [User Manual](docs/manual.md) — API reference for kernels, Hadamard rotations, NariQ trellis, LittleBit-2, calibrators, evaluators, and GGUF/Safetensors I/O
- [Architecture](docs/architecture.md) — Block formats, SWAR/SIMD kernel designs, ADMM/Cholesky calibration, and streaming writers
- [Benchmarks](docs/benchmarks.md) — Workstation specs, reproduction command, and complete kernel benchmark tables
- [Changelog](CHANGELOG.md) — Version history (`v1.3.0` to `v1.6.1`)

---

## License & Credits

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.

Developed by Ian Cowley, Antigravity (Google DeepMind) and Claude.
